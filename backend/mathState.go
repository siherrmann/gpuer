package backend

import (
	"fmt"
	"unsafe"

	"github.com/siherrmann/gpuer/core/membytes"
)

// The state block: ONE mechanism for everything that changes from one decode step to the next (position, length) without the
// program being re-recorded. A compiled program (HIP / CUDA graph, Metal indirect command buffer) bakes its scalar arguments, so
// a value that moves every step lives in a small device buffer that the kernels READ; the host rewrites the buffer with one
// copy before each replay.
//
// The LLM decode program has used this from the start (VMRuntimeState, 64 bytes, read by every ICB kernel as `state[i]`). The
// state block of the generic recorder is that same 16-word layout, so the same buffer can drive both: the words below are the
// ones the "Dev" ops read; the remaining words belong to the LLM kernels (TestStateBlockLayout pins the offsets).
//
//	word 0  token position of the step (== VMRuntimeState.TokenPos, kernels' state[0])
//	word 1  capacity in positions       (== VMRuntimeState.MaxSeqLen, state[1])
//	word 3  active batch rows           (== VMRuntimeState.ActiveBatchSize, state[3])
const (
	StateTokenPos    = 0
	StateMaxSeqLen   = 1
	StateActiveBatch = 3
	StateWords       = 16 // 64 bytes
)

// StateAttnMaxHeadDim is the widest head the state-block attention ops take. Their threadgroup scratch holds one
// accumulator per lane and head element; the kernels declare it statically for this bound and the ops refuse a wider
// head instead of reading past it.
const StateAttnMaxHeadDim = 160

// stateOps are the MathEngine ops whose position/length comes from a state block instead of a scalar argument ("Dev" variants of
// the scalar ops; same arithmetic, same kernels' device function): a program recorded once serves every step.
type stateOps interface {
	// CachedSelfAttentionDev is CachedSelfAttention for the query token at position state[StateTokenPos]: validLen = pos+1 and
	// windowStart = max(0, validLen-window) for window > 0 (window == 0: unbounded). headDim must be at most
	// StateAttnMaxHeadDim.
	CachedSelfAttentionDev(ctx DriverContext, q, kCache, vCache, out, state DevicePtr, nHeads, headDim, cacheCapacity, window int, scale float32) error

	// CachedSelfAttentionBatchedDev is CachedSelfAttentionBatched with queryStart = state[StateTokenPos]. headDim must be
	// at most StateAttnMaxHeadDim.
	CachedSelfAttentionBatchedDev(ctx DriverContext, q, kCache, vCache, out, state DevicePtr, nHeads, headDim, cacheCapacity, numQueries, context int, scale float32) error

	// RoPEInterleavedDev is RoPEInterleaved at position state[StateTokenPos].
	RoPEInterleavedDev(ctx DriverContext, q, k, state DevicePtr, numHeads, numKVHeads, headDim int, theta float32) error

	// RoPEInterleavedBatchedDev is RoPEInterleavedBatched with startPos = state[StateTokenPos].
	RoPEInterleavedBatchedDev(ctx DriverContext, q, k, state DevicePtr, numRows, numHeads, numKVHeads, headDim int, theta float32) error

	// WriteRowsDev stores rows rows of rowElems float32 from src at row position state[StateTokenPos] of dst (dst[(state[0]+r)*rowElems+i] = src[r*rowElems+i]):
	// the KV-cache append of a decode step whose position lives in the state block.
	WriteRowsDev(ctx DriverContext, src, dst, state DevicePtr, rows, rowElems int) error
}

// StateBlock is the host handle of a state block on the device.
type StateBlock struct {
	drv  GPUDriver
	ptr  DevicePtr
	host [StateWords]int32
}

// NewStateBlock allocates a zeroed state block.
func NewStateBlock(drv GPUDriver) (*StateBlock, error) {
	if unsafe.Sizeof([StateWords]int32{}) != 64 {
		return nil, fmt.Errorf("state block must be 64 bytes")
	}
	p, err := drv.Alloc(StateWords * 4)
	if err != nil {
		return nil, err
	}
	return &StateBlock{drv: drv, ptr: p}, nil
}

// Ptr is the device buffer the Dev ops read (register it with Rec.Ext).
func (s *StateBlock) Ptr() DevicePtr { return s.ptr }

// Set stores a word; Upload makes it visible to the next replay.
func (s *StateBlock) Set(word int, v int32) { s.host[word] = v }

// Upload copies the block to the device with ONE asynchronous copy on stream (ordered before the next replay on that stream).
// It is NOT ordered after replays already launched: on unified memory (Metal) the copy is a direct host write, so a
// caller that rewrites the block while an earlier replay may still read it must synchronise the device first.
func (s *StateBlock) Upload(stream Stream) error {
	b := membytes.Of(s.host[:])[:StateWords*4]
	return s.drv.MemcpyH2DAsync(s.ptr, b, stream)
}

// Free releases the device buffer.
func (s *StateBlock) Free() {
	if s != nil && s.ptr != nil {
		_ = s.drv.Free(s.ptr)
		s.ptr = nil
	}
}
