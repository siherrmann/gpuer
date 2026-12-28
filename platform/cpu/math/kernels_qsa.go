package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// Qwen4's QSA indexer (see program.OP_QSA_GROUP_KEY): the group keys of the index layer's V plane, the per-row group
// scores, the budget selection as a threshold, and the attention restricted to it (fdQSA in kernels_attention.go).

func init() {
	regKernel(backend.KERNEL_QSA_SELECT, qsaSelect)
	for _, f := range []string{"", "q8_0", "q4_1"} {
		gk, sc, pa := backend.QSAGroupKeyKernel(f), backend.QSAScoreKernel(f), backend.FlashDecodePartialQSAKernel(f)
		regKernel(gk, func(a *kargs) error { return qsaGroupKey(a, string(gk), f) })
		regKernel(sc, func(a *kargs) error { return qsaScore(a, string(sc), f) })
		regKernel(pa, func(a *kargs) error { return flashDecodeBatchedPartialImpl(a, string(pa), f, fdQSA) })
	}
}

// qsaRowSel is one row's QSA selection: the group scores, the threshold of qsa_select_kernel and the complete group
// count. A key at position s attends when its group is not complete yet (the tail) or passes the threshold.
type qsaRowSel struct {
	scores   []float32
	thr, tie uint32
	group    int
	complete int
}

// attends reports whether the key at position s takes part in the row's attention.
func (q qsaRowSel) attends(s int) bool {
	if q.group == 0 {
		return true
	}
	g := s / q.group
	if g >= q.complete {
		return true
	}
	return qsaTaken(q.scores[g], intconv.To[uint32](g), q.thr, q.tie)
}

// qsaTaken reports whether a group of score sc and index g passes the threshold (thr, tie): a score above thr, or
// equal to it with an index no later than tie. Scores are non-negative, so their bits order like their values.
func qsaTaken(sc float32, g, thr, tie uint32) bool {
	b := math.Float32bits(sc)
	return b > thr || (b == thr && g <= tie)
}

// qsaRowPos is the position of row r: seqPos[r] when given, else the state block's token position.
func qsaRowPos(seqPos []int32, tokenPos, r int) int {
	if seqPos != nil {
		return int(seqPos[r])
	}
	return tokenPos
}

// qsaPlane reads and writes head rows of one index-layer plane of the KV pool, fp32 or quantized.
type qsaPlane struct {
	f32   []float32
	q     []byte
	quant string
	hd    int
}

// newQSAPlane views argument buffer i as a plane of quant ("" = fp32) rows of hd floats.
func newQSAPlane(a *kargs, i int, quant string, hd int) qsaPlane {
	if quant == "" {
		return qsaPlane{f32: attnSpanF32(a, i), hd: hd}
	}
	return qsaPlane{q: attnSpanBytes(a, i), quant: quant, hd: hd}
}

// floats is the number of floats the plane holds.
func (p qsaPlane) floats() int {
	if p.quant == "" {
		return len(p.f32)
	}
	return len(p.q) / kvBlkBytes(p.quant) * 32
}

// read copies the row at float offset off into dst.
func (p qsaPlane) read(off int, dst []float32) {
	if p.quant == "" {
		copy(dst, p.f32[off:off+p.hd])
		return
	}
	bb := kvBlkBytes(p.quant)
	for b := 0; b < p.hd/32; b++ {
		blk := p.q[(off/32+b)*bb:]
		if p.quant == "q4_1" {
			kvDequantQ4_1(blk, dst[b*32:b*32+32])
		} else {
			kvDequantQ8_0(blk, dst[b*32:b*32+32])
		}
	}
}

// write stores src as the row at float offset off.
func (p qsaPlane) write(off int, src []float32) {
	if p.quant == "" {
		copy(p.f32[off:off+p.hd], src)
		return
	}
	bb := kvBlkBytes(p.quant)
	for b := 0; b < p.hd/32; b++ {
		kvQuantBlock(p.quant, src[b*32:b*32+32], p.q[(off/32+b)*bb:])
	}
}

// qsaSeqBase is the float offset of sequence b's (single) head in an index plane, from the state block's per-sequence
// floats (state[12]) or, when that is 0, maxSeqLen rows.
func qsaSeqBase(a *kargs, b, hd int) int {
	perSeq := attnState(a, 3, 12)
	if perSeq == 0 {
		perSeq = attnState(a, 3, 1) * hd
	}
	return b * perSeq
}

// qsaGroupKey is qsa_group_key_kernel: for every row whose position ends a group, the mean of the group's raw keys
// (K plane, arg 0), RMS-normalised with gain (arg 2; (1 + gain) for normType 0) and rotated over the leading rotaryDim
// dims, stored in the V plane (arg 1) at the row's own slot. The rotation is by the group's first position or, with an
// axis stride (arg 11), by the T, H and W position of its first token, which every row has in blockPos (arg 15).
func qsaGroupKey(a *kargs, name, quant string) error {
	rows, hd, G, rot := a.n(4), a.n(5), a.n(6), a.n(7)
	theta, eps, normType := a.fl(8), a.fl(9), a.n(10)
	stride, pairsH, pairsW := a.n(11), a.n(12), a.n(13)
	gain := attnSpanF32(a, 2)
	if a.err != nil {
		return a.err
	}
	if G < 1 || hd < 1 || hd%32 != 0 || rot%2 != 0 || rot > hd {
		return fmt.Errorf("cpu %s: group size %d / head dim %d / rotary dims %d", name, G, hd, rot)
	}
	raw, out := newQSAPlane(a, 0, quant, hd), newQSAPlane(a, 1, quant, hd)
	if err := attnNeed(name, "gain", len(gain), hd); err != nil {
		return err
	}
	var seqPos []int32
	if a.has(14) {
		seqPos = a.i32(14)
		if err := attnNeed(name, "seqPos", len(seqPos), rows); err != nil {
			return err
		}
	}
	var blockPos []int32
	if stride > 0 {
		blockPos = a.i32(15)
		if err := attnNeed(name, "blockPos", len(blockPos), 2*stride+rows); err != nil {
			return err
		}
	}
	tokenPos, T := attnState(a, 3, 0), max(attnState(a, 3, 13), 1)
	x, k := make([]float32, hd), make([]float32, hd)
	for r := 0; r < rows; r++ {
		p := qsaRowPos(seqPos, tokenPos, r)
		if p < 0 || (p+1)%G != 0 {
			continue
		}
		base, first := qsaSeqBase(a, r/T, hd), p+1-G
		if err := attnNeed(name, "index planes", min(raw.floats(), out.floats()), base+(p+1)*hd); err != nil {
			return err
		}
		clear(x)
		for j := 0; j < G; j++ {
			raw.read(base+(first+j)*hd, k)
			for d := range x {
				x[d] += k[d]
			}
		}
		var ss float64
		for d := range x {
			x[d] /= float32(G)
			ss += float64(x[d]) * float64(x[d])
		}
		inv := float32(1 / math.Sqrt(ss/float64(hd)+float64(eps)))
		for d := range x {
			g := gain[d]
			if normType == 0 {
				g += 1
			}
			x[d] *= inv * g
		}
		qsaRope(x, rot, theta, func(i int) int {
			if stride == 0 {
				return first
			}
			return int(blockPos[ropeAxis(i, pairsH, pairsW)*stride+r])
		})
		out.write(base+p*hd, x)
	}
	return nil
}

// qsaRope rotates the first rot dims of x (dim i with dim i + rot/2), frequency i at position pos(i).
func qsaRope(x []float32, rot int, theta float32, pos func(i int) int) {
	half := rot / 2
	for i := 0; i < half; i++ {
		freq := math.Pow(float64(theta), -2*float64(i)/float64(rot))
		s, c := math.Sincos(float64(pos(i)) * freq)
		x0, x1 := float64(x[i]), float64(x[i+half])
		x[i] = float32(x0*c - x1*s)
		x[i+half] = float32(x1*c + x0*s)
	}
}

// qsaScore is qsa_score_kernel: scores[r][g] = scale * sum_h relu(<q[r][h], key_g>) for every complete group g of
// row r, key_g the V-plane row (arg 1) at the slot of g's last position. Entries past the row's complete groups are
// left as they are.
func qsaScore(a *kargs, name, quant string) error {
	q, scores := attnSpanF32(a, 0), attnSpanF32(a, 2)
	rows, heads, hd, G, stride := a.n(4), a.n(5), a.n(6), a.n(7), a.n(8)
	scale := a.fl(9)
	if a.err != nil {
		return a.err
	}
	if G < 1 || stride < 1 || hd < 1 || (quant != "" && hd%32 != 0) {
		return fmt.Errorf("cpu %s: group size %d / stride %d / head dim %d", name, G, stride, hd)
	}
	keys := newQSAPlane(a, 1, quant, hd)
	if err := attnNeed(name, "q", len(q), rows*heads*hd); err != nil {
		return err
	}
	if err := attnNeed(name, "scores", len(scores), rows*stride); err != nil {
		return err
	}
	var seqPos []int32
	if a.has(10) {
		seqPos = a.i32(10)
		if err := attnNeed(name, "seqPos", len(seqPos), rows); err != nil {
			return err
		}
	}
	tokenPos, T := attnState(a, 3, 0), max(attnState(a, 3, 13), 1)
	for r := 0; r < rows; r++ {
		complete := min((qsaRowPos(seqPos, tokenPos, r)+1)/G, stride)
		if complete <= 0 {
			continue
		}
		base := qsaSeqBase(a, r/T, hd)
		if err := attnNeed(name, "group keys", keys.floats(), base+(complete*G)*hd); err != nil {
			return err
		}
	}
	parallelMACs(rows, stride*heads*hd*2, func(lo, hi int) {
		k := make([]float32, hd)
		for r := lo; r < hi; r++ {
			complete := min((qsaRowPos(seqPos, tokenPos, r)+1)/G, stride)
			base := qsaSeqBase(a, r/T, hd)
			for g := 0; g < complete; g++ {
				keys.read(base+(g*G+G-1)*hd, k)
				var acc float32
				for h := 0; h < heads; h++ {
					if d := dotF32(q[(r*heads+h)*hd:(r*heads+h+1)*hd], k); d > 0 {
						acc += d
					}
				}
				scores[r*stride+g] = acc * scale
			}
		}
	})
	return nil
}

// qsaSelect is qsa_select_kernel: sel[r] = (thr, tie) such that qsaTaken keeps exactly budget of row r's complete
// groups, the highest-scoring ones, ties broken towards the lower index; (0, max) keeps every group when there are
// no more than budget.
func qsaSelect(a *kargs) error {
	const name = backend.KERNEL_QSA_SELECT
	scores, sel := attnSpanF32(a, 0), attnU32View(attnSpanBytes(a, 1))
	rows, G, stride, budget := a.n(3), a.n(4), a.n(5), a.n(6)
	if a.err != nil {
		return a.err
	}
	if G < 1 || stride < 1 || budget < 1 {
		return fmt.Errorf("cpu %s: group size %d / stride %d / budget %d", name, G, stride, budget)
	}
	if err := attnNeed(name, "scores", len(scores), rows*stride); err != nil {
		return err
	}
	if err := attnNeed(name, "sel", len(sel), 2*rows); err != nil {
		return err
	}
	var seqPos []int32
	if a.has(7) {
		seqPos = a.i32(7)
		if err := attnNeed(name, "seqPos", len(seqPos), rows); err != nil {
			return err
		}
	}
	tokenPos := attnState(a, 2, 0)
	for r := 0; r < rows; r++ {
		n := min(max((qsaRowPos(seqPos, tokenPos, r)+1)/G, 0), stride)
		sel[2*r], sel[2*r+1] = qsaThreshold(scores[r*stride:r*stride+n], budget)
	}
	return nil
}

// qsaThreshold is the selection of qsa_select_kernel over one row's complete-group scores, built bit by bit the way
// the kernel builds it: thr is the bit pattern of the budget-th largest score, tie the index of the last group equal
// to it that is still taken.
func qsaThreshold(scores []float32, budget int) (thr, tie uint32) {
	if len(scores) <= budget {
		return 0, math.MaxUint32
	}
	count := func(pred func(g int, b uint32) bool) int {
		c := 0
		for g, s := range scores {
			if pred(g, math.Float32bits(s)) {
				c++
			}
		}
		return c
	}
	for bit := 31; bit >= 0; bit-- {
		cand := thr | 1<<uint(bit)
		if count(func(_ int, b uint32) bool { return b >= cand }) >= budget {
			thr = cand
		}
	}
	need := budget - count(func(_ int, b uint32) bool { return b > thr })
	lo, hi := 0, len(scores)-1
	for lo < hi {
		mid := (lo + hi) / 2
		if count(func(g int, b uint32) bool { return g <= mid && b == thr }) >= need {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	return thr, uint32(lo)
}
