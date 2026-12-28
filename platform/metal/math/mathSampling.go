//go:build metal || darwin

package math

import (
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathSampling.go: the Metal implementations of backend.Sampling.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

// GatherLogits copies the n logits at indices from logits into out for each of batchTokens rows, on the GPU.
func (e *MathEngine) GatherLogits(ctx backend.DriverContext, logits, indices, out backend.DevicePtr, n, vocabSize, batchTokens int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	if batchTokens < 1 {
		batchTokens = 1
	}
	ps := e.getKernelPS(backend.KERNEL_GATHER_LOGITS)
	buffers := []backend.DevicePtr{logits, indices, out}
	args := []any{int32(n), int32(vocabSize), int32(batchTokens)}
	return e.dispatch1D(ctx, ps, batchTokens*n, buffers, args)
}

// GPUTopKBatch finds the top-K logits (and their indices) per row across batchTokens rows of vocabSize logits, using the two-stage reduction for large vocabularies and falling back to the single-kernel path otherwise.
func (e *MathEngine) GPUTopKBatch(ctx backend.DriverContext, logits, outVals, outIdx backend.DevicePtr, K, vocabSize, batchTokens int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	if batchTokens < 1 {
		batchTokens = 1
	}

	const twoStageMinVocab = 8192
	if vocabSize >= twoStageMinVocab {
		if err := e.topKTwoStage(ctx, logits, outVals, outIdx, K, vocabSize, batchTokens); err == nil {
			return nil
		} else if !errors.Is(err, errTopKFallback) {
			return err
		}
	}

	ps := e.getKernelPS(backend.KERNEL_TOPK_BATCH)
	if ps == 0 {
		return fmt.Errorf("topk_batch_kernel not found")
	}
	args := []any{uint32(vocabSize), uint32(K)}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32(batchTokens), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{logits, outVals, outIdx}, args, e.getQueue(ctx))
}

// errTopKFallback signals that the two-stage path could not run (scratch could
// not be allocated) and the caller should use the single-kernel path.
var errTopKFallback = errors.New("topk: two-stage unavailable")

// topKGroups rounds 8 x cores up to the nearest power of two between 16 and 128, giving the stage-1 group count for
// two-stage top-K. Stage 1 is bound by the latency of its few passes over a chunk, so several threadgroups per core
// (shorter chunks) beat one; the larger candidate set this leaves stage 2 costs less than it saves (128 vs 16 groups on
// a 16-core M2 Pro: 1.3-1.7x faster at K = 256 for one row, see platform/KERNEL_OPTIMIZATION.md).
func topKGroups(cores int) int {
	g := 16
	for g < 8*cores && g < 128 {
		g <<= 1
	}
	return g
}

func (e *MathEngine) topKTwoStage(ctx backend.DriverContext, logits, outVals, outIdx backend.DevicePtr, K, vocabSize, batchTokens int) error {
	ps1 := e.getKernelPS(backend.KERNEL_TOPK_STAGE1)
	ps2 := e.getKernelPS(backend.KERNEL_TOPK_STAGE2)
	if ps1 == 0 || ps2 == 0 {
		return errTopKFallback
	}
	G, nCand := e.topKCandidates(K, vocabSize)

	partV, partI, err := e.ensureTopKScratch(batchTokens * nCand)
	if err != nil {
		return errTopKFallback
	}

	if err := e.loader.DispatchCompute(ps1,
		[3]uint32{uint32(G), uint32(batchTokens), 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{logits, partV, partI},
		[]any{uint32(vocabSize), uint32(K), uint32(G)}, e.getQueue(ctx)); err != nil {
		return err
	}
	return e.loader.DispatchCompute(ps2,
		[3]uint32{uint32(batchTokens), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{partV, partI, outVals, outIdx},
		[]any{uint32(nCand), uint32(K)}, e.getQueue(ctx))
}

// ensureTopKScratch returns value/index scratch buffers sized for at least n elements, (re)allocating them if the cached pair is too small; a replaced buffer is retired rather than freed since a captured ICB may still reference it.
func (e *MathEngine) ensureTopKScratch(n int) (backend.DevicePtr, backend.DevicePtr, error) {
	if n <= e.topkScratchN && e.topkPartV != nil && e.topkPartI != nil {
		return e.topkPartV, e.topkPartI, nil
	}
	// A replaced buffer is retired, not freed: an indirect command buffer that captured its address keeps replaying with it.
	if e.topkPartV != nil {
		e.topkRetired = append(e.topkRetired, e.topkPartV)
		e.topkPartV = nil
	}
	if e.topkPartI != nil {
		e.topkRetired = append(e.topkRetired, e.topkPartI)
		e.topkPartI = nil
	}
	v, err := e.driver.Alloc(int64(n) * 4)
	if err != nil {
		return nil, nil, err
	}
	i, err := e.driver.Alloc(int64(n) * 4)
	if err != nil {
		_ = e.driver.Free(v)
		return nil, nil, err
	}
	e.topkPartV, e.topkPartI, e.topkScratchN = v, i, n
	return v, i, nil
}

func (e *MathEngine) EmbeddingLookup(ctx backend.DriverContext, table, out backend.DevicePtr, tokenID, embDim int, quantType backend.QuantType, scale float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_EMBEDDING_LOOKUP)

	qType := 3
	switch quantType {
	case backend.QUANT_Q_4_0:
		qType = 0
	case backend.QUANT_Q_8_0:
		qType = 1
	case backend.QUANT_FP_8:
		qType = 2
	case backend.QUANT_Q_4_K:
		qType = 12
	case backend.QUANT_Q_5_K:
		qType = 13
	case backend.QUANT_Q_6_K:
		qType = 14
	case backend.QUANT_BF_16:
		qType = 30
	case backend.QUANT_PQ_2_0:
		qType = 142
	case backend.QUANT_Q_4_1:
		qType = 33
	case backend.QUANT_FP_16:
		qType = 4
	}

	if scale == 0.0 {
		scale = 1.0
	}

	buffers := []backend.DevicePtr{table, out}
	args := []any{
		int32(tokenID),
		int32(embDim),
		int32(qType),
		scale,
	}
	threadgroup := [3]uint32{256, 1, 1}
	grid := [3]uint32{1, 1, 1}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) BatchEmbeddingLookup(ctx backend.DriverContext, table, out, tokenIDs backend.DevicePtr, seqLen, embDim int, quantType backend.QuantType, scale float32) error {
	if seqLen <= 0 {
		return nil
	}
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_EMBEDDING_LOOKUP_BATCHED)

	qType := 3
	switch quantType {
	case backend.QUANT_Q_4_0:
		qType = 0
	case backend.QUANT_Q_8_0:
		qType = 1
	case backend.QUANT_FP_8:
		qType = 2
	case backend.QUANT_Q_4_K:
		qType = 12
	case backend.QUANT_Q_5_K:
		qType = 13
	case backend.QUANT_Q_6_K:
		qType = 14
	case backend.QUANT_BF_16:
		qType = 30
	case backend.QUANT_PQ_2_0:
		qType = 142
	case backend.QUANT_Q_4_1:
		qType = 33
	case backend.QUANT_FP_16:
		qType = 4
	}

	if scale == 0.0 {
		scale = 1.0
	}

	buffers := []backend.DevicePtr{table, out, tokenIDs}
	args := []any{
		uint32(seqLen),
		uint32(embDim),
		uint32(qType),
		scale,
	}
	threadgroup := [3]uint32{256, 1, 1}
	grid := [3]uint32{uint32(seqLen), 1, 1}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

// topKCandidates returns the stage-1 group count of the two-stage top-K and the candidates per token it leaves for stage 2.
func (e *MathEngine) topKCandidates(K, vocabSize int) (G, nCand int) {
	G = topKGroups(e.driver.CoreCount())
	for G > 1 && vocabSize/G < K {
		G >>= 1
	}
	return G, G * K
}

// PrepareCall implements backend.CallPreparer: the two-stage top-K scratch is allocated when the op is recorded into a program,
// not while its indirect command buffer is captured.
func (e *MathEngine) PrepareCall(method string, args []any) error {
	if method != "GPUTopKBatch" || len(args) != 6 {
		return nil
	}
	K, _ := args[3].(int)
	vocab, _ := args[4].(int)
	batch, _ := args[5].(int)
	if vocab < 8192 {
		return nil
	}
	_, nCand := e.topKCandidates(K, vocab)
	_, _, err := e.ensureTopKScratch(max(batch, 1) * nCand)
	return err
}
