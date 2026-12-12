package backend

// CachedSelfAttentionMaxHeadDim is the widest head CachedSelfAttention and CachedSelfAttentionBatched take. Their kernels
// size threadgroup memory at launch as 32 lane accumulators per head element plus 96 stats floats, (32*headDim+96)*4
// bytes, and that has to fit the 32 KB every platform grants a threadgroup (Apple GPUs' limit; CUDA allows 48 KB
// without opting in, ROCm 64 KB). A wider head would fail the launch or overrun the scratch.
const CachedSelfAttentionMaxHeadDim = (32*1024/4 - 96) / 32

// attentionOps covers the standalone (non-VM) attention primitives —
// the LLM transformer's own self-attention now runs entirely through the
// gpuer/core/engine's VM (see coreOps.DispatchKernel and gpuer/core/engine); these
// survive because diffusion/VLM cross-attention (modelrunner/modalities/
// diffusion/blocks.go, vlm/dispatch.go) call them directly.
type attentionOps interface {
	// Softmax computes the scaled softmax along the last dimension of the input.
	Softmax(ctx DriverContext, in, out DevicePtr, rows, cols int, scale float32) error

	// CrossAttention computes cross-attention where query sequence length differs from key/value sequence length.
	//
	// q, k, v and out are all [batch, nHeads, seqLen, headDim] — head-major,
	// NOT the [batch, seqLen, nHeads, headDim] the LLM graphs use elsewhere.
	// The distinction is invisible at nHeads == 1, so a caller that gets it
	// wrong sees correct results in the simplest case and silently wrong ones
	// as soon as there is more than one head.
	CrossAttention(ctx DriverContext, q, k, v, out DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32) error

	// CrossAttentionCausal computes cross-attention with optional causal masking for autoregressive self-attention.
	CrossAttentionCausal(ctx DriverContext, q, k, v, out DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32, isCausal bool) error

	// CachedSelfAttention computes attention for ONE query token against a
	// KV cache allocated at capacity and filled incrementally:
	//
	//   q       [nHeads, headDim]
	//   kCache  [cacheCapacity, nHeads, headDim]   (POSITION-major)
	//   vCache  [cacheCapacity, nHeads, headDim]
	//   out     [nHeads, headDim]
	//
	// with positions [windowStart, validLen) attended. windowStart is 0
	// for unbounded causal attention and validLen-context for a sliding
	// window.
	//
	// This exists rather than being folded into CrossAttentionCausal
	// because that one derives its per-head stride from seqLenKV, so it
	// can only address a TIGHTLY packed key/value buffer, and is
	// head-major besides. A streaming decoder's cache is strided by its
	// capacity, so handing it to CrossAttentionCausal reads whatever
	// follows in memory as if it were this head's later positions --
	// which produces attention output of the right shape, and speech in
	// nobody's voice.
	//
	// Position-major is chosen so that appending one token is a single
	// contiguous write, and so that Pocket TTS's own voice files (saved
	// as [2, 1, T, H, D]) upload without a transpose.
	//
	// Written for modelrunner/modalities/tts, whose flow LM and codec
	// transformer both decode one frame at a time against a voice-seeded
	// cache.
	CachedSelfAttention(ctx DriverContext, q, kCache, vCache, out DevicePtr, nHeads, headDim, cacheCapacity, validLen, windowStart int, scale float32) error

	// CachedSelfAttentionBatched is CachedSelfAttention for SEVERAL query
	// rows at once, against a cache whose keys for those rows are already
	// stored. Query row r is at absolute position queryStart+r and
	// attends keys up to and including its own -- causal WITH AN OFFSET,
	// so a block of queries after an already-populated prefix is masked
	// correctly.
	//
	//   q    [numQueries, nHeads, headDim]
	//   kv   [cacheCapacity, nHeads, headDim]
	//   out  [numQueries, nHeads, headDim]
	//
	// context is the sliding-window span in positions, or 0 for
	// unbounded. CrossAttentionCausal cannot substitute: its mask is
	// aligned to the query block, so it assumes the first query sees
	// exactly one key, when here it already sees an entire voice prefix.
	CachedSelfAttentionBatched(ctx DriverContext, q, kCache, vCache, out DevicePtr, nHeads, headDim, cacheCapacity, queryStart, numQueries, context int, scale float32) error

	// WindowedAttention computes ordinary bidirectional attention
	// independently within each [segs[w], segs[w+1]) window of tokens (every
	// token attends only to tokens in its OWN window), for every (token,
	// head) in one dispatch -- Qwen2.5-VL-family vision towers' windowed-
	// attention pattern. numSegs==1 with segs=[0,numTokens] is plain full
	// bidirectional attention (the degenerate case).
	//
	// q, k, v, out are [numTokens, nHeads, headDim] TOKEN-major (unlike
	// CrossAttentionCausal's head-major convention) -- the layout a plain
	// linear-projection GEMM already produces, so no transpose in or out is
	// needed. segs is a device int32 buffer of numSegs+1 sorted, ascending
	// raw-token-index boundaries (segs[0]==0, segs[numSegs]==numTokens).
	//
	// queryStart/queryCount restrict this call to computing query tokens
	// [queryStart, queryStart+queryCount) -- q/k/v/out/segs are still passed
	// in full (unsliced); only which rows get computed narrows. A caller
	// bounding one physically-large dispatch's own duration (e.g. a full-
	// attention layer spanning thousands of tokens, which a real macOS GPU
	// watchdog trip confirmed matters -- see the Metal kernel's doc comment)
	// calls this in a query-chunked loop; passing queryStart=0,
	// queryCount=numTokens computes the whole thing in one call. Chunking
	// changes nothing about any individual row's result (attention is
	// independent per query row).
	WindowedAttention(ctx DriverContext, q, k, v, segs, out DevicePtr, numSegs, numTokens, nHeads, headDim int, scale float32, queryStart, queryCount int) error
}
