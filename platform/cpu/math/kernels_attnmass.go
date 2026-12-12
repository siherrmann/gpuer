package math

import (
	gomath "math"
	"sync"

	"github.com/siherrmann/gpuer/backend"
)

// attn_block_mass_kernel (program.OP_ATTN_BLOCK_MASS, layout and semantics in backend/attnmass.go): CPU reference of the attention measurement tap. For the
// question rows of sequence 0 it computes the softmax over all visible keys of every head and adds the mass per key segment to the detail tensor and, with the
// slot weight / head mean / optional block-length normalisation, to the reduced vector. The GPU kernels (rocm/cuda/metal) mirror this function.
//
// Buffers: 0 q [B][nHeads][hd], 1 K cache (fp32, or q8_0 / q4_1 blocks for the _q8_0 / _q4_1 kernels), 2 accumulator buffer (read-write), 3 state; scalars 4.. B nHeads nKVHeads hd window scale softcap ring slot; 13 sink logits (or none), 14 seqPos.

func init() {
	regKernel(string(backend.KERNEL_ATTN_BLOCK_MASS), func(a *kargs) error { return attnBlockMass(a, "") })
	regKernel(string(backend.AttnMassKernel("q8_0")), func(a *kargs) error { return attnBlockMass(a, "q8_0") })
	regKernel(string(backend.AttnMassKernel("q4_1")), func(a *kargs) error { return attnBlockMass(a, "q4_1") })
}

// attnBlockMass runs the kernel for the K cache format kvFmt ("" = fp32; "q8_0" / "q4_1": blocks of 32 values, dequantized per key row as read).
func attnBlockMass(a *kargs, kvFmt string) error {
	name := string(backend.AttnMassKernel(kvFmt))
	q := attnSpanF32(a, 0)
	var kc []float32
	var kq []byte
	if kvFmt == "" {
		kc = attnSpanF32(a, 1)
	} else {
		kq = attnSpanBytes(a, 1)
	}
	mb := attnSpanBytes(a, 2)
	B, nHeads, nKV, hd, window := a.n(4), a.n(5), a.n(6), a.n(7), a.n(8)
	scale, softcap := a.fl(9), a.fl(10)
	ring, slot := max(a.n(11), 0), a.n(12)
	if a.err != nil {
		return a.err
	}
	var seqPos []int32
	if a.has(14) {
		seqPos = a.i32(14)
	}
	var sink []float32 // learned attention-sink logits (nil: none)
	if a.has(13) {
		sink = attnSpanF32(a, 13)
	}
	if len(mb) < backend.AttnMassDetail*4 {
		return attnNeed(name, "accumulator buffer", len(mb)/4, backend.AttnMassDetail)
	}
	w, f := attnU32View(mb), attnF32View(mb)
	nSeg, nBkt, qStart, qEnd, nLast := int(w[0]), int(w[1]), int(w[2]), int(w[3]), int(w[4])
	nSlots, maxHeads, flags := int(w[5]), int(w[6]), w[7]
	detail := flags&backend.AttnMassFlagDetail != 0
	lenExp := f[8]
	if nSeg < 1 || nSeg > backend.AttnMassMaxSeg || nBkt < 3 || nBkt > backend.AttnMassMaxBuckets || slot < 0 || slot >= nSlots || nHeads > maxHeads || maxHeads > backend.AttnMassMaxHeads {
		return attnNeed(name, "valid accumulator header", 0, 1)
	}
	if detail {
		if err := attnNeed(name, "detail tensor", len(f)-backend.AttnMassDetail, backend.AttnMassDetailGroups*nSlots*maxHeads*nBkt); err != nil {
			return err
		}
	}
	tokenPos, maxSeqLen := attnState(a, 3, 0), attnState(a, 3, 1)
	T := max(attnState(a, 3, 13), 1)
	if attnState(a, 3, 14) != 0 {
		return attnNeed(name, "a non-tree tile (tree verification is not supported)", 0, 1)
	}
	if B < 1 || nHeads < 1 || hd < 1 {
		return nil
	}
	if err := attnNeed(name, "q", len(q), B*nHeads*hd); err != nil {
		return err
	}
	gqa := max(nHeads/max(nKV, 1), 1)
	headStride := maxSeqLen
	if ring > 0 {
		headStride = ring
	}
	segStart, segBucket := w[backend.AttnMassSegStart:backend.AttnMassSegStart+nSeg], w[backend.AttnMassSegBucket:backend.AttnMassSegBucket+nSeg]
	wrow := f[backend.AttnMassWeight+slot*backend.AttnMassMaxHeads : backend.AttnMassWeight+(slot+1)*backend.AttnMassMaxHeads]
	nBlocks := nBkt - 2
	var mu sync.Mutex
	parallelMACsT(B*nHeads, 4*hd*max(qEnd, 1), memThreads(), func(lo, hi int) {
		scores := make([]float32, 0, 4096)
		e := make([]float64, nSeg)
		var kbuf []float32
		if kvFmt != "" {
			kbuf = make([]float32, hd)
		}
		// keyRow returns key row r (= kvHead*headStride + slot): a view of the fp32 cache, or the dequantized blocks of the quantized one
		keyRow := func(r int) []float32 {
			if kvFmt == "" {
				return kc[r*hd : (r+1)*hd]
			}
			bph := hd / 32
			for b := 0; b < bph; b++ {
				if kvFmt == "q4_1" {
					kvDequantQ4_1(kq[(r*bph+b)*24:], kbuf[b*32:b*32+32])
				} else {
					kvDequantQ8_0(kq[(r*bph+b)*36:], kbuf[b*32:b*32+32])
				}
			}
			return kbuf
		}
		for it := lo; it < hi; it++ {
			bt, h := it/nHeads, it%nHeads
			if bt/T != 0 {
				continue
			}
			pos := tokenPos
			if seqPos != nil {
				pos = int(seqPos[bt])
				if bt%T > 0 && seqPos[bt-1] == seqPos[bt] {
					continue
				}
			}
			if pos < qStart || pos >= qEnd {
				continue
			}
			seqLen := pos + 1
			sStart := 0
			if window > 0 && seqLen > window {
				sStart = seqLen - window
			}
			kvRow0 := (h / gqa) * headStride
			wgt := wrow[h]
			if !detail && wgt == 0 {
				continue // the reduced vector does not count this (layer, head)
			}
			qv := q[(bt*nHeads+h)*hd : (bt*nHeads+h+1)*hd]
			scores = scores[:0]
			mx := float32(-3.0e38)
			var sinkV float32
			if sink != nil {
				sinkV = sink[h]
				mx = sinkV
			}
			for s := sStart; s < seqLen; s++ {
				sl := s
				if ring > 0 {
					sl = s % ring
				}
				sc := dotF32(qv, keyRow(kvRow0+sl)) * scale
				if softcap > 0 {
					sc = softcap * float32(gomath.Tanh(float64(sc/softcap)))
				}
				scores = append(scores, sc)
				mx = max(mx, sc)
			}
			var l, lb float64
			for i := 0; i < nSeg; i++ {
				s0 := max(int(segStart[i]), sStart)
				s1 := seqLen
				if i+1 < nSeg {
					s1 = min(int(segStart[i+1]), seqLen)
				}
				var sum float64
				for s := s0; s < s1; s++ {
					sum += gomath.Exp(float64(scores[s-sStart] - mx))
				}
				e[i] = sum
				l += sum
				if int(segBucket[i]) < nBlocks {
					lb += sum
				}
			}
			if sink != nil {
				l += gomath.Exp(float64(sinkV - mx)) // the sink takes its share of the denominator, no bucket
			}
			mu.Lock()
			for dg := 0; dg < backend.AttnMassDetailGroups; dg++ {
				if dg&1 == 1 && (nLast <= 0 || pos < qEnd-nLast) {
					continue
				}
				if dg >= 2 && !detail {
					continue
				}
				for i := 0; i < nSeg; i++ {
					bk := int(segBucket[i])
					if dg >= 2 {
						if bk < nBlocks && lb > 0 {
							f[backend.AttnMassDetail+((dg*nSlots+slot)*maxHeads+h)*nBkt+bk] += float32(e[i] / lb)
						}
						continue
					}
					g := dg
					if detail {
						f[backend.AttnMassDetail+((g*nSlots+slot)*maxHeads+h)*nBkt+bk] += float32(e[i] / l)
					}
					den := l
					v := e[i]
					if flags&backend.AttnMassFlagRenorm != 0 {
						if bk >= nBlocks {
							continue
						}
						den = lb
					}
					if den <= 0 {
						continue
					}
					if bk < nBlocks && lenExp != 0 {
						segLen := seqLen
						if i+1 < nSeg {
							segLen = int(segStart[i+1])
						}
						segLen -= int(segStart[i])
						v /= gomath.Pow(float64(max(segLen, 1)), float64(lenExp))
					}
					f[backend.AttnMassReduced+g*backend.AttnMassMaxBuckets+bk] += float32(float64(wgt) * float64(f[backend.AttnMassScale+bk]) * v / den)
				}
			}
			mu.Unlock()
		}
	})
	return nil
}
