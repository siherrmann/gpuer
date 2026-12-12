package backend

import "io"

// Memory head (W13). A head sits between the LM head and the sampler: it reads the head input h of m rows (the final-norm output, after the Hadamard rotation of
// Hadamard checkpoints) and the model's logits of the same rows and, where the store holds evidence, replaces the logits by log p' with p' the model's distribution
// corrected by the stored places. It never touches weights, KV or the sampler. It is ONE operator: no mode switch (quote / paraphrase / fact); how strongly it acts
// follows from the evidence (kernel masses of its scales) and from the model's own certainty. A row without evidence is left untouched, bit for bit; a model
// without a head is exactly today's model. Apply is a pure function of (store, h, logits): it changes no store state, so the rows of a draft tree / speculative
// verification tile can be corrected independently and the verification is lossless against the corrected distribution.
//
// The implementation lives in gpuer/core/memhead (TwoScale); modalities/llm sees only this interface (BatchedExtras.MemHead / PrefillSink), the memory brain creates
// the head, feeds it at ingest and passes it to the model runner. Platform ops: memhead_scatter_kernel, memhead_dict_add_kernel, memhead_mix_kernel
// (platform/rocm/shaders/memhead.hip, its CUDA mirror and the CPU twin platform/cpu/math/kernels_memhead.go); a platform without them reports it (no fallback).

// MemHeadKernels are the platform kernels a head needs; HasKernel of backend.KernelSupport answers for each.
var MemHeadKernels = []KernelName{KERNEL_MEMHEAD_SCATTER, KERNEL_MEMHEAD_DICT_ADD, KERNEL_MEMHEAD_MIX}

// MemHeadStatsPerRow floats are written per row to the stats buffer of the mix kernel:
// Ze (exact mass: 1 = one exact match), N(0)/n (coarse density), max p of the model, c0 (the model's pseudocount), mixture weight of the memory, log-sum-exp of the logits, 0, 0.
const MemHeadStatsPerRow = 8

// MemHeadParamLen is the length of the float32 parameter record of memhead_mix_kernel:
// [0] softcap (0 = none), [1] kappa, [2] eps, [3] gE, [4] gC, [5] n (live places), [6], [7] reserved.
const MemHeadParamLen = 8

// MemHeadEvidence is what Apply reports per row (host copy of the stats; only read when a caller asks for it).
type MemHeadEvidence struct {
	Ze, Density, PMax, C0, Weight float32
}

// MemHeadBatch is the unit of writing: the head inputs of one prefill span (device buffers; no host copies of tensors). Keys [N, d] are the UNnormalised head inputs
// (the head owns centring and normalisation); Tokens[i] is the token that FOLLOWED position i (-1 = none, the row is ignored).
type MemHeadBatch struct {
	Keys   DevicePtr
	N      int
	Tokens []int32 // host index data, len N
}

// MemoryHead is the contract of an exchangeable head: two heads with the same Fingerprint can be merged.
type MemoryHead interface {
	// Fingerprint identifies everything that makes two heads addable (kernel family and sharpness, dimensions, centring vector, feature seed); Merge/Unmarshal refuse others.
	Fingerprint() [32]byte
	// Write adds the batch under tag (sign +1) or retracts exactly what was written under that tag (sign -1; a tag that is not live is an error). Order independent; retraction restores
	// the store up to float rounding. A tag is the unit of change: a replaced block is Write(old, -1) then Write(new, +1).
	Write(ctx DriverContext, b MemHeadBatch, tag uint64, sign int8) error
	// Retract removes everything written under tag; Restore brings it back (both without recomputation of the keys).
	Retract(ctx DriverContext, tag uint64) error
	Restore(ctx DriverContext, tag uint64) error
	// Apply corrects the logits of m rows given the head inputs h [m, d]: logits [m, vocab] are replaced by log p' where there is evidence. Pure function of (store, h, logits).
	Apply(ctx DriverContext, h, logits DevicePtr, m, vocab int) error
	// Len reports the live places and the device bytes held.
	// Merge adds the places of another head of the same fingerprint (commutative, associative: the stores are sums over places); tags must differ.
	Merge(ctx DriverContext, other MemoryHead) error
	Len() (places int64, bytes int64)
	// Marshal / Unmarshal persist the keys, tokens, tags and parameters (the sums are rebuilt on load); the fingerprint is checked first.
	Marshal(w io.Writer) error
	Unmarshal(ctx DriverContext, r io.Reader) error
	Close() error
}

// PrefillSink receives the head input of every prefill tile of a batched call (BatchedExtras.PrefillSink): the production replacement of the W12 DEBUG tap. The buffer is
// valid only during the call. Pos/Tok are the sequence position and the input token of every row (rows of padding repeat the last real position); Row0 is the index of the
// first row's sequence (batch row) so that a sink can tell the sequences of one call apart.
type PrefillSink interface {
	Prefill(ctx DriverContext, h DevicePtr, rows, d int, seq []int, pos, tok []int32) error
}

// MemHeadOps are the three platform kernels of the head (see MemHeadKernels). R [m, vocab] and Ze [m] must be zero on entry of MemHeadScatter; MemHeadMix clears them again.
type MemHeadOps interface {
	MemHeadScatter(ctx DriverContext, scores, tok, wt, R, Ze DevicePtr, m, n, vocab int, kb float32) error
	MemHeadDictAdd(ctx DriverContext, S, phi, didx DevicePtr, sign float32, n, dp int) error
	MemHeadMix(ctx DriverContext, logits, R, Ze, N, dictIdx, params, stats DevicePtr, m, vocab, dictCap int) error
}
