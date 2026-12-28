package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

// init registers the GPU top-K kernels (nn.metal: topk_*): the host sampler works on the
// top-K candidates the GPU pre-filters, so the logits never leave the device in full. The
// GPU-resident decode loop's kernels (advance_pos, check_eos, lm_head_sample_batched_step/reduce)
// were removed with the folded decode that was their only caller.
func init() {
	regKernel(backend.KERNEL_TOPK_BATCH, gpuTopKBatchKernel)
	regKernel(backend.KERNEL_TOPK_STAGE1, gpuTopKStage1Kernel)
	regKernel(backend.KERNEL_TOPK_STAGE2, gpuTopKStage2Kernel)
}

func unsafeF32(b []byte) []float32 {
	_ = b[0] // an empty buffer is a mistake of the caller
	return membytes.As[float32](b)
}

func unsafeI32(f []float32) []int32 {
	_ = f[0] // an empty buffer is a mistake of the caller
	return membytes.As[int32](membytes.Of(f))
}

func errShort(what string, have, need int) error {
	return fmt.Errorf("%s: buffer holds %d elements, need %d", what, have, need)
}

// ksTopK is a descending (value, index) list of fixed length K seeded with the
// (-Inf, -1) "no candidate" sentinel the GPU kernels report. Ties keep arrival
// order, so the lowest index wins; -Inf and NaN are never offered a slot.
type ksTopK struct {
	vals []float32
	idx  []int32
}

func newKsTopK(k int) ksTopK {
	t := ksTopK{vals: make([]float32, k), idx: make([]int32, k)}
	for i := range t.vals {
		t.vals[i], t.idx[i] = float32(math.Inf(-1)), -1
	}
	return t
}

func (t *ksTopK) offer(v float32, i int32) {
	last := len(t.vals) - 1
	if last < 0 || !(v > t.vals[last]) {
		return
	}
	p := last
	for p > 0 && v > t.vals[p-1] {
		t.vals[p], t.idx[p] = t.vals[p-1], t.idx[p-1]
		p--
	}
	t.vals[p], t.idx[p] = v, i
}

// scanRange offers every candidate in row[lo:hi] to t.
func (t *ksTopK) scanRange(row []float32, lo, hi int) {
	last := len(t.vals) - 1
	for i := lo; i < hi; i++ {
		if v := row[i]; v > t.vals[last] {
			t.offer(v, intconv.To[int32](i))
		}
	}
}

// gpuTopKBatchKernel is topk_batch_kernel: finds each row's top-K logits
// (splitting each row into parallel chunks merged afterward) and writes
// their descending values/indices, masking the chosen logits to -Inf.
func gpuTopKBatchKernel(a *kargs) error {
	logits, outV, outI := a.f32(0), a.f32(1), a.i32(2)
	vocab, K := a.n(3), a.n(4)
	if a.err != nil {
		return a.err
	}
	rows := int(a.kc.Grid[0])
	if K <= 0 || vocab <= 0 {
		return nil
	}
	if len(logits) < rows*vocab || len(outV) < rows*K || len(outI) < rows*K {
		return fmt.Errorf("topk_batch_kernel: buffers too small for %d rows x vocab %d x K %d", rows, vocab, K)
	}
	for r := 0; r < rows; r++ {
		row := logits[r*vocab : (r+1)*vocab]
		nChunks := 1
		if vocab >= 1<<15 {
			nChunks = max(1, min(threadCount()*2, vocab/(1<<14)))
		}
		size := (vocab + nChunks - 1) / nChunks
		parts := make([]ksTopK, nChunks)
		parallelFor(nChunks, 1, func(clo, chi int) {
			for c := clo; c < chi; c++ {
				t := newKsTopK(K)
				t.scanRange(row, min(c*size, vocab), min((c+1)*size, vocab))
				parts[c] = t
			}
		})
		res := parts[0]
		for _, p := range parts[1:] {
			for k := 0; k < K && p.idx[k] >= 0; k++ {
				res.offer(p.vals[k], p.idx[k])
			}
		}
		copy(outV[r*K:(r+1)*K], res.vals)
		copy(outI[r*K:(r+1)*K], res.idx)
		for _, i := range res.idx {
			if i >= 0 {
				row[i] = float32(math.Inf(-1))
			}
		}
	}
	return nil
}

// gpuTopKStage1Kernel is topk_stage1_kernel: the first pass of a
// two-stage top-K, finding the top-K of each of G chunks per row and
// masking the chosen logits to -Inf.
func gpuTopKStage1Kernel(a *kargs) error {
	logits, partV, partI := a.f32(0), a.f32(1), a.i32(2)
	vocab, K, G := a.n(3), a.n(4), a.n(5)
	if a.err != nil {
		return a.err
	}
	rows := max(1, int(a.kc.Grid[1]))
	if K <= 0 || G <= 0 || vocab <= 0 {
		return nil
	}
	if len(logits) < rows*vocab || len(partV) < rows*G*K || len(partI) < rows*G*K {
		return fmt.Errorf("topk_stage1_kernel: buffers too small for %d rows x vocab %d, G %d x K %d", rows, vocab, G, K)
	}
	chunk := (vocab + G - 1) / G
	parallelFor(rows*G, 1, func(lo, hi int) {
		for w := lo; w < hi; w++ {
			r, g := w/G, w%G
			row := logits[r*vocab : (r+1)*vocab]
			t := newKsTopK(K)
			t.scanRange(row, min(g*chunk, vocab), min((g+1)*chunk, vocab))
			base := (r*G + g) * K
			copy(partV[base:base+K], t.vals)
			copy(partI[base:base+K], t.idx)
			for _, i := range t.idx {
				if i >= 0 {
					row[i] = float32(math.Inf(-1))
				}
			}
		}
	})
	return nil
}

// gpuTopKStage2Kernel is topk_stage2_kernel: the second pass of a
// two-stage top-K, merging each row's nCand stage-1 candidates down to the
// final top-K and masking the chosen candidates to -Inf.
func gpuTopKStage2Kernel(a *kargs) error {
	partV, partI, outV, outI := a.f32(0), a.i32(1), a.f32(2), a.i32(3)
	nCand, K := a.n(4), a.n(5)
	if a.err != nil {
		return a.err
	}
	rows := int(a.kc.Grid[0])
	if K <= 0 || nCand <= 0 {
		return nil
	}
	if len(partV) < rows*nCand || len(partI) < rows*nCand || len(outV) < rows*K || len(outI) < rows*K {
		return fmt.Errorf("topk_stage2_kernel: buffers too small for %d rows x nCand %d x K %d", rows, nCand, K)
	}
	parallelFor(rows, 1, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			pv := partV[r*nCand : (r+1)*nCand]
			pi := partI[r*nCand : (r+1)*nCand]
			t := newKsTopK(K)
			pos := make([]int32, K)
			for j, v := range pv {
				if v > t.vals[K-1] {
					last := K - 1
					p := last
					for p > 0 && v > t.vals[p-1] {
						t.vals[p], t.idx[p], pos[p] = t.vals[p-1], t.idx[p-1], pos[p-1]
						p--
					}
					t.vals[p], t.idx[p], pos[p] = v, pi[j], int32(j)
				}
			}
			copy(outV[r*K:(r+1)*K], t.vals)
			copy(outI[r*K:(r+1)*K], t.idx)
			for k := 0; k < K; k++ {
				if t.idx[k] >= 0 {
					pv[pos[k]] = float32(math.Inf(-1))
				}
			}
		}
	})
	return nil
}
