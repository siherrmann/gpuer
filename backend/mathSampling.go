package backend

// samplingOps covers GPU-resident token sampling and embedding-table lookups —
// the LM-head / vocabulary-facing edges of the transformer.
//
// GPUSample / GPUSampleBatch were removed in the Round 4 kernel audit. They had
// no callers outside each backend's own math_test.go, and their Metal kernels
// scanned the entire vocabulary in a SINGLE threadgroup — the same defect that
// made the top-K filter cost 31 ms of a 62 ms decode step before it was
// parallelised. Keeping an unused primitive in that shape was a trap for
// whoever eventually reached for it. Sampling in production goes through
// GPUTopKBatch plus a host sampler, or, for the fully GPU-resident decode
// loop, lm_head_sample_batched_step_kernel / lm_head_sample_batched_reduce_kernel
// (the single-sequence lm_head_sample_step_kernel / lm_head_reduce_and_
// lookup_kernel pair this used to name was removed as dead code —
// kernel-cleanup-consolidation — leaving the batched pair as the only
// production GPU-resident sampling path).
//
// Of what remains, the embedding lookups (EmbeddingLookup / GPUEmbeddingLookup
// / BatchEmbeddingLookup) have production callers (PLE, streamed/batched decode
// setup, vision token splicing); ArgMax is exercised by the backend tests and
// the profiler pass-through.
type samplingOps interface {

	// GPUTopKBatch reduces a [batchTokens x vocabSize] logits buffer (MUTATED in
	// place) to descending (value, index) pairs in outVals/outIdx ([batchTokens x
	// K]) — the GPU pre-filter so the host sampler works on K candidates, not the
	// whole vocabulary.
	GPUTopKBatch(ctx DriverContext, logits, outVals, outIdx DevicePtr, K, vocabSize, batchTokens int) error

	// GatherLogits reads n named vocabulary entries per row out of a
	// [batchTokens x vocabSize] logits buffer into a dense [batchTokens x n]
	// buffer: out[b*n+i] = logits[b*vocabSize + indices[b*n+i]].
	//
	// It is the constrained-decoding counterpart to GPUTopKBatch, and it exists
	// because that pre-filter answers the wrong question when a grammar is in
	// force. Top-K asks "what are the best K tokens"; a constrained decoder
	// already knows which tokens are legal — typically fewer than ten — and only
	// needs their scores. Running a 262144-entry reduction to rank nine values is
	// pure waste, and worse, it is not merely slow but incorrect: a legal token
	// the model scored below the cut is absent from the result entirely, so no
	// amount of host-side filtering can recover it.
	//
	// indices is [batchTokens x n] int32, per row, because each sequence in a
	// batch can be at a different point in the grammar and so have a different
	// legal set. A negative index marks an unused slot — the same convention
	// GPUTopKBatch uses — and writes -Inf, so a short legal set pads to the
	// common stride without the caller needing a second length buffer.
	//
	// The logits buffer is NOT mutated, unlike GPUTopKBatch's, so a caller may
	// gather and then still fall back to the full pre-filter on the same buffer.
	GatherLogits(ctx DriverContext, logits, indices, out DevicePtr, n, vocabSize, batchTokens int) error

	// EmbeddingLookup extracts and dequantizes a single token embedding row directly into output buffer on GPU.
	EmbeddingLookup(ctx DriverContext, table, out DevicePtr, tokenID, embDim int, quantType QuantType, scale float32) error

	// BatchEmbeddingLookup extracts and dequantizes an array of token embedding rows directly into output buffer matrix on GPU.
	BatchEmbeddingLookup(ctx DriverContext, table, out, tokenIDs DevicePtr, seqLen, embDim int, quantType QuantType, scale float32) error
}
