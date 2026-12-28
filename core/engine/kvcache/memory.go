package kvcache

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	// WEIGHT_CHUNK_SAFETY_BYTES is the size a pool must stay under to be bound
	// as one buffer. Apple Silicon wraps a bound buffer's kernel argument
	// offset modulo 2^32 bytes, so a pool that grows past this is split into
	// chunks (WeightChunks, KVChunks) and the compiler addresses the chunk a
	// tensor falls into.
	WEIGHT_CHUNK_SAFETY_BYTES = int64(3500) * 1024 * 1024
	// KV_CHUNK_SAFETY_BYTES is the same bound for the KV pool.
	KV_CHUNK_SAFETY_BYTES = WEIGHT_CHUNK_SAFETY_BYTES
)

// MemoryManager holds the device buffers every compiled program of a model
// shares: the runtime state block, the activation pool and the per-layer
// embedding tables. It allocates on demand (EnsureBuffers) and grows a buffer
// when a later program needs more.
type MemoryManager struct {
	driver backend.GPUDriver

	dStateBuf     backend.DevicePtr
	dActPoolBuf   backend.DevicePtr
	dPLETokenEmbd backend.DevicePtr
	dPLEModelProj backend.DevicePtr
	dPLEProjNorm  backend.DevicePtr

	mu sync.Mutex
}

// NewMemoryManager is a manager on driver with nothing allocated yet.
func NewMemoryManager(driver backend.GPUDriver) *MemoryManager {
	return &MemoryManager{driver: driver}
}

// ActivationScratchpad is the scratch region the compiled programs use for
// their intermediates, nil before EnsureBuffers.
func (m *MemoryManager) ActivationScratchpad() backend.DevicePtr {
	if m == nil {
		return nil
	}
	return m.dActPoolBuf
}

// StateBuffer is the runtime state block the host rewrites between launches,
// nil before EnsureBuffers.
func (m *MemoryManager) StateBuffer() backend.DevicePtr {
	if m == nil {
		return nil
	}
	return m.dStateBuf
}

// SetPLEBuffers takes the per-layer-embedding buffers of the model, which the
// model loader allocates itself.
func (m *MemoryManager) SetPLEBuffers(dTokenEmbd, dModelProj, dProjNorm backend.DevicePtr) {
	if m != nil {
		m.dPLETokenEmbd = dTokenEmbd
		m.dPLEModelProj = dModelProj
		m.dPLEProjNorm = dProjNorm
	}
}

// PLETokenEmbd is the per-layer token embedding table, nil when unset.
func (m *MemoryManager) PLETokenEmbd() backend.DevicePtr {
	if m == nil {
		return nil
	}
	return m.dPLETokenEmbd
}

// PLEModelProj is the per-layer model projection, nil when unset.
func (m *MemoryManager) PLEModelProj() backend.DevicePtr {
	if m == nil {
		return nil
	}
	return m.dPLEModelProj
}

// PLEProjNorm is the norm of the per-layer projection, nil when unset.
func (m *MemoryManager) PLEProjNorm() backend.DevicePtr {
	if m == nil {
		return nil
	}
	return m.dPLEProjNorm
}

// EnsureBuffers makes the state block hold 1024 runtime states and the
// activation pool at least actPoolFloats floats, reallocating a buffer that
// is too small (its contents are not kept).
func (m *MemoryManager) EnsureBuffers(actPoolFloats int) error {
	if m == nil || m.driver == nil {
		return errors.New("memory manager or driver is nil")
	}
	if err := m.ensure(&m.dStateBuf, int64(1024*unsafe.Sizeof(program.VMRuntimeState{}))); err != nil {
		return fmt.Errorf("state buffer: %w", err)
	}
	if err := m.ensure(&m.dActPoolBuf, int64(actPoolFloats*4)); err != nil {
		return fmt.Errorf("activation pool: %w", err)
	}
	return nil
}

// ensure reallocates *buf when it holds fewer than size bytes.
func (m *MemoryManager) ensure(buf *backend.DevicePtr, size int64) error {
	if *buf != nil && (*buf).Size() >= size {
		return nil
	}
	if *buf != nil {
		_ = m.driver.Free(*buf)
		*buf = nil
	}
	b, err := m.driver.Alloc(size)
	if err != nil {
		return err
	}
	*buf = b
	return nil
}

// BufferPool recycles transient device buffers by exact size, so a caller that
// repeatedly needs a scratch buffer of the same shape does not allocate and
// free one per call.
type BufferPool struct {
	driver backend.GPUDriver
	mu     sync.Mutex
	free   map[int64][]backend.DevicePtr
}

// NewBufferPool is an empty pool of reusable device buffers on a driver.
func NewBufferPool(driver backend.GPUDriver) *BufferPool {
	return &BufferPool{
		driver: driver,
		free:   make(map[int64][]backend.DevicePtr),
	}
}

// Get is a buffer of exactly size bytes, reused from the pool when one is
// free and allocated otherwise.
func (p *BufferPool) Get(size int64) (backend.DevicePtr, error) {
	if p == nil || p.driver == nil {
		return nil, errors.New("nil driver in BufferPool")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if list := p.free[size]; len(list) > 0 {
		ptr := list[len(list)-1]
		p.free[size] = list[:len(list)-1]
		return ptr, nil
	}
	return p.driver.Alloc(size)
}

// Put hands a buffer back for reuse.
func (p *BufferPool) Put(ptr backend.DevicePtr) {
	if p == nil || p.driver == nil || ptr == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	size := ptr.Size()
	p.free[size] = append(p.free[size], ptr)
}

// Clear frees every buffer the pool holds.
func (p *BufferPool) Clear() error {
	if p == nil || p.driver == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, list := range p.free {
		for _, ptr := range list {
			_ = p.driver.Free(ptr)
		}
	}
	p.free = make(map[int64][]backend.DevicePtr)
	return nil
}

type TransformerWeightsLayout struct {
	HiddenDim             int
	NumHeads              int
	NumKVHeads            int
	HeadDim               int
	IntermediateDim       int
	InputRMSNormOffset    int64
	WqOffset              int64
	WqBiasOffset          int64
	WkOffset              int64
	WkBiasOffset          int64
	WvOffset              int64
	WvBiasOffset          int64
	WoOffset              int64
	PostRMSNormOffset     int64
	PostAttnRMSNormOffset int64
	FFNRMSNormOffset      int64
	PostFFWRMSNormOffset  int64
	PostLayerNormOffset   int64
	PostNormOffset        int64
	WgateOffset           int64
	WupOffset             int64
	WdownOffset           int64
	InpGateOffset         int64
	ProjOffset            int64
	WqNormOffset          int64
	WkNormOffset          int64
	TotalBytes            int64
	WqQuant               backend.QuantType
	WkQuant               backend.QuantType
	WvQuant               backend.QuantType
	WoQuant               backend.QuantType
	WgateQuant            backend.QuantType
	WupQuant              backend.QuantType
	WdownQuant            backend.QuantType
	InpGateQuant          backend.QuantType
	ProjQuant             backend.QuantType
	LayerOutputScale      float32
	QKScale               float32
	AttnSoftcap           float32
	RMSNormEPS            float32
	RoPETheta             float32
	RotaryDim             int
	IsSWA                 bool
	SlidingWindow         int
	NormType              uint32
	RefKVLayer            int

	// RoPEHalfSplit selects the NeoX/rotate_half pairing (x_i, x_{i+headDim/2})
	// for plain and M-RoPE rotation instead of the interleaved-pair default
	// (x_2i, x_2i+1). Both conventions compute the SAME mathematical rotation,
	// but only when applied to a matching Q/K weight layout: llama.cpp's GGUF
	// conversion un-permutes Q/K weight rows back to interleaved-native layout
	// (the original LLaMA/GPT-NeoX RoPE design), while HF safetensors
	// checkpoints keep the rows permuted for HF's own rotate_half
	// implementation (see transformers' apply_rotary_pos_emb /
	// apply_multimodal_rotary_pos_emb, both built on rotate_half). Applying
	// interleaved rotation to a safetensors-native (half-split-permuted) Q/K
	// buffer is a no-op at position 0 (cos=1,sin=0) and diverges further as
	// position grows -- silently correct-looking for short prompts, then
	// degrading into garbage for long ones. Set true only for
	// safetensors-loaded layouts (see modalities/llm/resolver.go); GGUF
	// layouts leave this at its zero value.
	RoPEHalfSplit bool

	// Gated DeltaNet (linear/state-space attention) fields -- populated only
	// when IsLinearAttn is true (e.g. Qwen3.5's "qwen35" arch), alongside
	// InputRMSNormOffset/PostAttnRMSNormOffset above, which this layer type
	// reuses unchanged. See modelrunner/modalities/llm/graphs/qwen35.go and
	// gpuer/platform/metal/math/shaders/deltanet.metal.
	IsLinearAttn    bool
	NumVHeads       int // ssm.time_step_rank
	NumKHeads       int // ssm.group_count (repeat-interleaved up to NumVHeads)
	SSMStateSize    int // ssm.state_size == head_k_dim == head_v_dim
	SSMConvKernel   int // ssm.conv_kernel
	SSMConv1DOffset int64
	SSMQKVOffset    int64 // attn_qkv.weight: produces concatenated Q,K,V (not Z)
	SSMGateOffset   int64 // attn_gate.weight: produces Z separately
	SSMAlphaOffset  int64 // ssm_alpha.weight -> pre-softplus "a"
	SSMBetaOffset   int64 // ssm_beta.weight -> pre-sigmoid "b"
	SSMAOffset      int64 // ssm_a: raw per-v-head param, ALREADY -exp(A_log) (no runtime exp/neg -- see qwen35.go)
	SSMDtBiasOffset int64 // ssm_dt.bias: raw per-v-head param
	SSMNormOffset   int64 // ssm_norm.weight: RMSNormGated weight, shared across heads
	SSMOutOffset    int64 // ssm_out.weight: out_proj
	SSMQKVQuant     backend.QuantType
	SSMGateQuant    backend.QuantType
	SSMAlphaQuant   backend.QuantType
	SSMBetaQuant    backend.QuantType
	SSMOutQuant     backend.QuantType

	// LoRA: the low-rank adapter slots of this layer, keyed by tensor role ("attn_q", "attn_k",
	// "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "attn_qkv", "attn_gate",
	// "ssm_out"). Empty unless the model was loaded with LoRA support. Offsets are floats into
	// compile.PlannedBuffers.LoRA; the pool holds A [LoRARank,in] then B [out,LoRARank] (fp32)
	// per slot, B already carrying the adapter's alpha/rank scale.
	LoRARank int
	LoRA     map[string]LoRASlot

	// Routed mixture-of-experts feed-forward (Recursive Flint). When IsMoE, the Wgate/Wup/Wdown fields describe the
	// always-on shared expert (IntermediateDim is its width) and the routed experts live outside the layer blob,
	// in the model-level expert store addressed through the pointer table; RouterOffset locates the router weight.
	IsMoE        bool
	RouterOffset int64
	RouterQuant  backend.QuantType
	NumExperts   int
	ExpertsUsed  int

	// HasSinks: the layer carries a learned per-head attention sink (nHeads fp32 logits at SinksOffset).
	HasSinks    bool
	SinksOffset int64

	// NoRoPE: no positional encoding on this layer (Recursive Flint global-attention layers).
	NoRoPE bool

	// Extra: architecture-specific tensors of the layer blob by role name (Inkling 2: the relative-position bias, the
	// short convolutions, the block attention residual queries, the loop controllers ...); nil for every other model.
	Extra map[string]ExtraTensor
}

// ExtraTensor locates one architecture-specific tensor in a layer blob.
type ExtraTensor struct {
	Offset int64             // byte offset in the layer blob
	Quant  backend.QuantType // storage format (QUANT_FP_32 for the small vectors and tables)
}

// ExtraOffset returns the byte offset of the extra tensor role, or -1 when the layer has none.
func (l *TransformerWeightsLayout) ExtraOffset(role string) int64 {
	if l == nil || l.Extra == nil {
		return -1
	}
	t, ok := l.Extra[role]
	if !ok {
		return -1
	}
	return t.Offset
}

func NewTransformerWeightsLayout(hiddenDim, intermediateDim, numHeads, numKVHeads, headDim int) TransformerWeightsLayout {
	return TransformerWeightsLayout{
		HiddenDim:        hiddenDim,
		IntermediateDim:  intermediateDim,
		NumHeads:         numHeads,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		TotalBytes:       int64(hiddenDim * intermediateDim * 4),
		LayerOutputScale: 1.0,
		RMSNormEPS:       1e-6,
		RoPETheta:        10000.0,
		RotaryDim:        headDim,
		RefKVLayer:       -1,
	}
}

func NewTransformerWeightsLayoutQuantized(hiddenDim, intermediateDim, numHeads, numKVHeads, headDim int, quantType string) TransformerWeightsLayout {
	return NewTransformerWeightsLayout(hiddenDim, intermediateDim, numHeads, numKVHeads, headDim)
}

// Close frees the buffers the manager allocated; the per-layer-embedding
// buffers belong to the model loader.
func (m *MemoryManager) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	var errs []error
	for _, buf := range []*backend.DevicePtr{&m.dStateBuf, &m.dActPoolBuf} {
		if *buf != nil {
			errs = append(errs, m.driver.Free(*buf))
			*buf = nil
		}
	}
	if err := errors.Join(errs...); err != nil {
		return fmt.Errorf("close memory manager: %w", err)
	}
	return nil
}

// ==============================================================================
// WEIGHT CHUNKING -- working around a real Metal/hardware buffer-offset limit.
// ==============================================================================

// WeightChunkSafetyBytes is the largest offset this engine will ever bind
// into a single Metal buffer via setBuffer:offset:atIndex: / setKernelBuffer:
// offset:atIndex: (used by both the regular compute-encoder path and the
// production ICB path). Real Apple Silicon hardware silently wraps a bound
// buffer offset modulo 2^32 -- confirmed directly via an isolated
// reproduction (gpuer/tests/shaders/icb_bigoffset_test.go: a plain
// Alloc->MemcpyH2D->MemcpyD2H round trip at a 4.4GB offset preserves a
// marker value perfectly, but ANY GPU dispatch -- both
// TestICBCompiler_BigBufferOffsetPast4GB and
// TestRegularEncoder_BigBufferOffsetPast4GB -- reads back exactly what you'd
// get from the offset wrapping at 2^32, not the marker). This is a hardware/
// OS-level constraint, not a bug reachable by widening our own offset
// fields (program.VMMicroOp's offset fields are already uint64/full 64-bit) -- the
// only real fix is to never let a bound buffer argument's offset reach this
// ceiling, by splitting weight residence into multiple buffers instead of
// one arbitrarily large one. Picked with a comfortable margin below the
// real 2^32 wraparound point (~800MB) so even the largest single tensor
// role within one layer can never push a bound offset over the edge.

// WeightChunks maps ONE flat "logical" byte address space -- spanning every
// resident layer, numbered exactly as if all weights lived in one giant
// buffer -- onto however many real MTLBuffer allocations it actually takes
// to keep every one of them under WeightChunkSafetyBytes. Bases[i] is chunk
// i's starting logical offset; Buffers[i] is its backing buffer (logical
// offset Bases[i] == byte 0 of Buffers[i]). Callers that build the logical
// address space (PlanWeightChunks) always cut chunk boundaries on LAYER
// boundaries, so a single layer's tensors never straddle two chunks and
// icb_compile.go's wByte only ever needs to find the ONE chunk a given
// (layerBase+role-offset) value falls in.
//
// The zero value (nil Buffers) means "no chunking" -- wByte falls back to
// PlannedBuffers.Weights directly, so every existing single-buffer caller
// (any model whose resident weights fit under the safety cap -- every
// architecture this engine has run to date except Qwen3.5's 65-layer,
// ~14GB Q4_0 checkpoint) is completely unaffected: same code path, same
// byte-for-byte behaviour as before chunking existed.
type WeightChunks struct {
	Bases   []uint64
	Buffers []backend.DevicePtr
}

// Resolve maps a logical byte offset in the whole weight space to the chunk
// buffer it lives in and the offset inside that buffer.
func (w WeightChunks) Resolve(logical uint64) (backend.DevicePtr, uint64) {
	if len(w.Buffers) == 0 {
		return nil, 0
	}
	idx := 0
	for i := len(w.Bases) - 1; i >= 0; i-- {
		if logical >= w.Bases[i] {
			idx = i
			break
		}
	}
	return w.Buffers[idx], logical - w.Bases[idx]
}

// AppendChunk adds one more independently-allocated buffer at the given
// logical base. Callers must append in increasing logical-base order (layer
// promotion always extends the resident prefix upward, so this holds
// naturally) -- Resolve's reverse scan assumes Bases stays sorted.
func (w *WeightChunks) AppendChunk(logicalBase uint64, buf backend.DevicePtr) {
	w.Bases = append(w.Bases, logicalBase)
	w.Buffers = append(w.Buffers, buf)
}

// RemoveLastChunk drops the highest-based chunk (the most recently promoted
// layer, for eviction) and returns its buffer so the caller can free it.
// Returns nil if there are no chunks.
func (w *WeightChunks) RemoveLastChunk() backend.DevicePtr {
	if len(w.Buffers) == 0 {
		return nil
	}
	buf := w.Buffers[len(w.Buffers)-1]
	w.Bases = w.Bases[:len(w.Bases)-1]
	w.Buffers = w.Buffers[:len(w.Buffers)-1]
	return buf
}

// PlanWeightChunks packs against WEIGHT_CHUNK_SAFETY_BYTES -- the Apple
// Silicon/Metal buffer-offset limit (see that constant's doc comment). Kept
// as-is for existing callers/tests; callers that know their backend doesn't
// need that limit (anything binding kernel args as raw pointers rather than
// Metal-style buffer+offset -- see backend.GPUDriver's optional
// NeedsPointerArgICBKernels capability) should call
// PlanWeightChunksWithLimit with a much larger limit instead, to avoid
// splitting a model's weights across more buffers than the hardware
// actually requires.
func PlanWeightChunks(perLayerBytes []int64) (chunkOfLayer []int, offsetInChunk []int64, logicalOffset []uint64, chunkSizes []int64, chunkLogicalBase []uint64) {
	return PlanWeightChunksWithLimit(perLayerBytes, WEIGHT_CHUNK_SAFETY_BYTES)
}

// PlanWeightChunksWithLimit is PlanWeightChunks with the per-buffer safety
// limit as a parameter instead of the hardcoded Metal-specific
// WEIGHT_CHUNK_SAFETY_BYTES. Confirmed via tests/shaders/icbBigoffset_test.go
// and a one-off 7GB-offset probe that ROCm (this engine's other production
// backend) does not reproduce the Metal 2^32 buffer-offset wraparound at
// all -- it binds kernel arguments as raw pointers computed once at compile
// time (NeedsPointerArgICBKernels), never through a Metal-style bound
// buffer+offset, so the hardware limit this chunking works around simply
// doesn't apply. Splitting a >3.5GB model into several separate VRAM
// allocations anyway, on a backend that doesn't need it, was found to cost
// real decode throughput: allocating those chunks at different points in
// time (e.g. one at initial load, another only once promotion reaches it)
// let the driver's own allocator place them far apart in address space,
// which alone measured a ~60-90% slower gemv_pq2_0_icb_kernel even with
// byte-identical weights and an identical compiled program -- and closing
// that gap by allocating every chunk back-to-back only helps until some
// OTHER model's allocations land in the same process between them (a real
// scenario for coder's multi-model design). One buffer for the whole
// model, when the hardware allows it, sidesteps the problem entirely.
func PlanWeightChunksWithLimit(perLayerBytes []int64, safetyBytes int64) (chunkOfLayer []int, offsetInChunk []int64, logicalOffset []uint64, chunkSizes []int64, chunkLogicalBase []uint64) {
	n := len(perLayerBytes)
	chunkOfLayer = make([]int, n)
	offsetInChunk = make([]int64, n)
	logicalOffset = make([]uint64, n)

	var curChunk int
	var curChunkUsed int64
	var curLogical uint64
	chunkLogicalBase = append(chunkLogicalBase, 0)

	for i, sz := range perLayerBytes {
		if sz > 0 && curChunkUsed > 0 && curChunkUsed+sz > safetyBytes {
			chunkSizes = append(chunkSizes, curChunkUsed)
			curChunk++
			curChunkUsed = 0
			chunkLogicalBase = append(chunkLogicalBase, curLogical)
		}
		chunkOfLayer[i] = curChunk
		offsetInChunk[i] = curChunkUsed
		logicalOffset[i] = curLogical
		curChunkUsed += sz
		curLogical += intconv.To[uint64](sz)
	}
	if curChunkUsed > 0 || len(chunkSizes) == 0 {
		chunkSizes = append(chunkSizes, curChunkUsed)
	}
	return chunkOfLayer, offsetInChunk, logicalOffset, chunkSizes, chunkLogicalBase
}

// ==============================================================================
// KV-CACHE CHUNKING -- the SAME real Metal/hardware buffer-offset limit
// (WeightChunkSafetyBytes' doc comment above), now confirmed for the KV pool
// too.
// ==============================================================================
//
// The weights pool got WeightChunks in the round that discovered this limit;
// the KV pool did not, because at the time no real model's KV pool crossed
// the ~4GB wraparound point in a single buffer. Gemma-4 E4B at kvSlots=32768
// does: kvlayout.Build's global layout is [K-region (all NumLayers' K-planes,
// back to back), V-region (same, immediately after)], so a bound V-cache
// offset is TotalKFloats + KOffset(layer) -- and for E4B's real 42-layer,
// nKVHeads=2, mixed-256/512-headDim shape, layer 13's V-region offset lands
// at EXACTLY 4,294,967,296 bytes (2^32) at maxSeqLen=32768, one 32KB step
// short of it at maxSeqLen=32767. Confirmed directly, independent of any
// model or attention math, by gpuer/tests/shaders/fourGiBBoundaryProbe_test.go:
// a plain KVStore GPU op (the real op family layer 13's decode write uses)
// writes a known sentinel at a chosen byte offset and reads it back --
// correct at 2^32-16, silently reads back zero (write lost) at 2^32 and
// 2^32+16. This is exactly the "resolved KV context length of exactly 32768
// slots deterministically corrupts decode starting at a specific SWA layer"
// symptom the investigation chased through eleven earlier isolated probes
// (all of which, in hindsight, either stayed at a small enough scale to
// never reach 2^32, or used a wrong offset convention that also happened to
// stay under it) before this one reproduced it.
//
// KVChunkSafetyBytes reuses WeightChunkSafetyBytes' exact value: it is the
// same hardware ceiling, so there is no reason for a second number that could
// drift out of sync with it.

// KVChunks is WeightChunks under a name that reads correctly at KV-pool call
// sites. The type (Bases/Buffers, and the Resolve method) is 100% generic --
// "map a flat logical byte offset onto whichever real MTLBuffer holds it" --
// it was never actually specific to weights, so this is a type alias, not a
// new implementation: KVChunks and WeightChunks share Resolve verbatim, and
// a kvcache.WeightChunks{} zero value satisfies both.
type KVChunks = WeightChunks

// PlanKVChunks splits the KV regions over as few buffers as the per-buffer
// safety limit allows, the same plan PlanWeightChunks builds for the weights.
func PlanKVChunks(regionBytes []int64) (regionChunk []int, offsetInChunk []int64, logicalOffset []uint64, chunkSizes []int64, chunkLogicalBase []uint64) {
	return PlanWeightChunks(regionBytes)
}

// LoRASlot is where one projection's adapter matrices live in the LoRA pool.
type LoRASlot struct {
	AOff, BOff uint64 // float offsets of A [rank,In] and B [Out,rank]
	In, Out    int
}

// HasLoRA reports whether the layer has an adapter slot for role.
func (l *TransformerWeightsLayout) HasLoRA(role string) bool {
	if l == nil || l.LoRARank <= 0 {
		return false
	}
	_, ok := l.LoRA[role]
	return ok
}
