package engine

import (
	"errors"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

// ==============================================================================
// 3. STRUCTURED ACTIVATION SCRATCHPAD MEMORY PLAN
// ==============================================================================

// Fields here that get passed directly as offset arguments to program.ProgramBuilder
// methods are uint64, matching program.VMMicroOp's widened *Offset fields.
// GridBarrierOffset/TotalAllocFloats stay uint32: the former feeds
// program.VMRuntimeState.Pad[0] (a real, separate uint32 field, unrelated to this
// pass), the latter is just a pool-size count -- an activation scratch pool
// realistically never approaches the billions-of-floats range that would
// need 64 bits, unlike the multi-GB weights/KV/DeltaNet-state buffers this
// pass targets.
type ActivationMemoryPlan struct {
	HiddenIn          uint64
	NormIn            uint64
	ActQ              uint64
	ActK              uint64
	ActV              uint64
	AttnScores        uint64
	AttnOut           uint64
	PostAttnNorm      uint64
	FFNIn             uint64
	FFNGate           uint64
	FFNUp             uint64
	FFNActOut         uint64
	FFNDownOut        uint64
	PLEScratch        uint64
	PLEGate           uint64 // the per-layer embedding gate, at most pleGateFloats per token
	HiddenOut         uint64
	FinalNormWeights  uint64
	GridBarrierOffset uint32
	TotalAllocFloats  uint32
	TokenIds          uint64

	// LoRATmp / LoRADelta: scratch of the low-rank adapter branch, set by WithLoRA.
	LoRATmp   uint64
	LoRADelta uint64

	// MoELogits / MoEScratch / MoEAct / MoEY: routed-expert regions, set by WithMoE.
	MoELogits  uint64
	MoEScratch uint64
	MoEAct     uint64
	MoEY       uint64
}

const (
	// attnSplits is into how many parts the decode attention kernels split a head's keys; each part leaves headDim+2
	// floats per row.
	attnSplits = 16
	// pleGateFloats is the widest gate of a per-layer embedding.
	pleGateFloats = 512
)

// CreateActivationMemoryPlan lays out the activations of batchSize rows. The dimensions are the largest of any layer;
// pleFloats is what the per-layer embeddings of a row take, 0 for a model without them.
func CreateActivationMemoryPlan(hiddenDim, intermediateDim, nHeads, nKVHeads, headDim, pleFloats int, batchSize int) ActivationMemoryPlan {
	if batchSize <= 0 {
		batchSize = 1
	}
	var curr uint32
	p := ActivationMemoryPlan{}

	p.HiddenIn = uint64(curr)
	curr += intconv.To[uint32](hiddenDim * batchSize)
	p.NormIn = uint64(curr)
	curr += intconv.To[uint32](hiddenDim * batchSize)
	p.ActQ = uint64(curr)
	curr += intconv.To[uint32](nHeads * headDim * batchSize)
	p.ActK = uint64(curr)
	curr += intconv.To[uint32](nKVHeads * headDim * batchSize)
	p.ActV = uint64(curr)
	curr += intconv.To[uint32](nKVHeads * headDim * batchSize)
	p.AttnScores = uint64(curr)
	curr += intconv.To[uint32](nHeads * attnSplits * (headDim + 2) * batchSize)
	p.AttnOut = uint64(curr)
	curr += intconv.To[uint32](nHeads * headDim * batchSize)
	p.PostAttnNorm = uint64(curr)
	curr += intconv.To[uint32](hiddenDim * batchSize)
	p.FFNIn = uint64(curr)
	curr += intconv.To[uint32](hiddenDim * batchSize)
	p.FFNGate = uint64(curr)
	curr += intconv.To[uint32](intermediateDim * batchSize)
	p.FFNUp = uint64(curr)
	curr += intconv.To[uint32](intermediateDim * batchSize)
	p.FFNActOut = uint64(curr)
	curr += intconv.To[uint32](intermediateDim * batchSize)
	p.FFNDownOut = uint64(curr)
	curr += intconv.To[uint32](hiddenDim * batchSize)
	p.PLEScratch = uint64(curr)
	curr += intconv.To[uint32](pleFloats * batchSize)
	p.PLEGate = uint64(curr)
	curr += uint32(pleGateFloats * batchSize)
	p.HiddenOut = uint64(curr)
	curr += intconv.To[uint32](hiddenDim * batchSize)
	p.FinalNormWeights = uint64(curr)
	curr += intconv.To[uint32](hiddenDim)

	p.TokenIds = uint64(curr)
	curr += uint32(batchSize * 4)

	p.GridBarrierOffset = curr
	curr += 64
	p.TotalAllocFloats = curr
	return p
}

// ==============================================================================
// 6. VM RUNNER (Single purego dispatch for multiple/all layers)
// ==============================================================================

// managedDispatcher is the optional MathEngine capability for llama.cpp-style
// concurrent-encoder + caller-managed barriers on a multi-stage plan.
type managedDispatcher interface {
	SetManagedDispatch(backend.DriverContext, bool)
	EncoderMemoryBarrier(backend.DriverContext)
}

type VMRunner struct {
	driver     backend.GPUDriver
	mathEngine backend.MathEngine
	memory     *kvcache.MemoryManager

	// Resolved once from mathEngine (avoids a type assertion per dispatch).
	md      managedDispatcher
	gpuProf backend.GPUProfiler

	// graph is where this runner's programs are compiled, cached and executed
	// (vmRunnerPlanned.go). One graph per runner: it owns the compiled-region cache,
	// invalidates on a buffer rebind, bounds itself and retires safely, so this
	// runner does not carry a second copy of any of that.
	graph *graph.Graph
	// cacheLimit overrides graph.DefaultCacheLimit for this runner's graph;
	// 0 means unset (use the default). See SetGraphCacheLimit.
	cacheLimit int

	// stateRing: pinned staging ring for the per-dispatch runtime-state upload (see
	// uploadState). Lazily created; nil until first use or when the driver has no
	// AsyncCopier.
	stateRing *stateRing

	// State-upload elision (see uploadState): the last bytes written to the device
	// state buffer.
	lastState []byte
}

// VMBuffers names the device buffers a program execution needs beyond the
// program bytecode and runtime state, which ExecutePlanned threads through
// separately since they come from the kvcache.MemoryManager / program itself rather
// than the caller. Grouping them here means adding a new buffer touches this
// struct once, not every call site — see the gpuer restructure Tier 3c.
type VMBuffers struct {
	// RowsPerSeq: see compile.PlannedBuffers.RowsPerSeq -- the tile length T of a batched-prefill
	// program; 0 for everything else.
	RowsPerSeq int

	Weights, KV, OutputRing, ReadyCount, PinnedRows backend.DevicePtr
	// KVQuant: quantized decode KV pool (see compile.PlannedBuffers.KVQuant). Non-nil only
	// for the decode program when --kv-quant q8_0/q4_1 is active.
	KVQuant         backend.DevicePtr
	KVQuantFmt      string // "q8_0" | "q4_1"
	KVQuantBlkBytes int    // 36 | 24
	// SeqPos: optional [B]int32 buffer of per-sequence absolute positions for
	// the batched-decode kernels (KVStore / RoPE / flash-decode-batched). When
	// nil those kernels use state[0] for every sequence (uniform-position
	// batch, B=1, and every non-batched path). Set only by the batched runner
	// for ragged / continuous batching.
	SeqPos backend.DevicePtr

	// DeltaNetState / DeltaNetConvHistory: Gated DeltaNet (Qwen3.5 "qwen35")
	// persistent buffers (see compile.PlannedBuffers) -- nil for every other
	// architecture.
	DeltaNetState       backend.DevicePtr
	DeltaNetConvHistory backend.DevicePtr

	// HadamardSigns: see compile.PlannedBuffers.HadamardSigns.
	HadamardSigns backend.DevicePtr

	// MoETable / MoEUsage: see compile.PlannedBuffers.MoETable.
	MoETable backend.DevicePtr
	MoEUsage backend.DevicePtr

	// LoRA: see compile.PlannedBuffers.LoRA.
	LoRA backend.DevicePtr

	// WeightChunks: see compile.PlannedBuffers.WeightChunks -- set only when the
	// resident weights pool exceeds kvcache.WEIGHT_CHUNK_SAFETY_BYTES and had to be
	// split across multiple buffers. Empty (the common case) means Weights
	// above is used directly, unchanged from before chunking existed.
	WeightChunks kvcache.WeightChunks

	// KVChunks: see compile.PlannedBuffers.KVChunks -- WeightChunks' exact
	// counterpart for the KV pool, set only when the KV pool exceeds
	// kvcache.KV_CHUNK_SAFETY_BYTES (long context, many layers -- Gemma-4 E4B at
	// kvSlots>=~24576 crosses it) and had to be split across multiple
	// buffers to avoid a real Metal/hardware buffer-offset wraparound at
	// 2^32 bytes (kvcache.PlanKVChunks' doc comment; confirmed by
	// gpuer/tests/shaders/fourGiBBoundaryProbe_test.go and
	// realWeightChainChunkedFix_test.go). Empty (the common case) means KV
	// above is used directly, unchanged from before chunking existed.
	KVChunks kvcache.WeightChunks

	// MRoPEPositions: see compile.PlannedBuffers.MRoPEPositions -- set only for an
	// image-bearing prefill program (program.OP_M_RO_PE_ROTATE present); nil otherwise.
	MRoPEPositions backend.DevicePtr

	// MRoPEBlockPositions: see compile.PlannedBuffers.MRoPEBlockPositions -- set only for a program with a QSA group key
	// that rotates by three-axis positions; nil otherwise.
	MRoPEBlockPositions backend.DevicePtr

	// AttnMass: see compile.PlannedBuffers.AttnMass -- set only for a prefill program built with the attention measurement tap.
	AttnMass backend.DevicePtr
}

// NewVMRunner is a runner on a driver and math engine with its own memory
// manager.
func NewVMRunner(driver backend.GPUDriver, mathEngine backend.MathEngine) *VMRunner {
	r := &VMRunner{driver: driver, mathEngine: mathEngine}
	if driver != nil {
		r.memory = kvcache.NewMemoryManager(driver)
	}
	r.resolveEngineCaps()
	return r
}

func (r *VMRunner) resolveEngineCaps() {
	r.md, _ = any(r.mathEngine).(managedDispatcher)
	r.gpuProf, _ = any(r.mathEngine).(backend.GPUProfiler)
}

func (r *VMRunner) SetMemoryManager(mem *kvcache.MemoryManager) {
	if r != nil {
		r.memory = mem
	}
}

func (r *VMRunner) Memory() *kvcache.MemoryManager {
	if r == nil {
		return nil
	}
	return r.memory
}

func (r *VMRunner) SetPLEBuffers(dTokenEmbd, dModelProj, dProjNorm backend.DevicePtr) {
	if r != nil && r.memory != nil {
		r.memory.SetPLEBuffers(dTokenEmbd, dModelProj, dProjNorm)
	}
}

// ClearGraphCache drops every compiled program this runner has cached. See
// graph.Graph.Clear's doc comment for why this exists: freeing a weight
// buffer a cached program still references (ModelRunner.PromoteLayer/
// EvictLayer, modelrunner) has no per-slot rebind to invalidate against.
// No-op if no program has been compiled yet (graph is created lazily, on
// first ExecutePlanned).
func (r *VMRunner) ClearGraphCache() {
	if r.graph != nil {
		r.graph.Clear()
	}
}

func (r *VMRunner) SetGraphCacheLimit(n int) {
	if r == nil || n <= 0 {
		return
	}
	r.cacheLimit = n
	if r.graph != nil {
		r.graph.CacheLimit = n
	}
}

// EnsureBuffers makes the runner's state block and an activation pool of at
// least actPoolFloats floats exist (kvcache.MemoryManager.EnsureBuffers).
func (r *VMRunner) EnsureBuffers(actPoolFloats int) error {
	if r == nil || r.memory == nil {
		return errors.New("nil runner or memory manager")
	}
	return r.memory.EnsureBuffers(actPoolFloats)
}

func (r *VMRunner) ActivationPool() backend.DevicePtr {
	if r == nil || r.memory == nil {
		return nil
	}
	return r.memory.ActivationScratchpad()
}

func (r *VMRunner) ReadState(state *program.VMRuntimeState) error {
	if r == nil || r.memory == nil || r.memory.StateBuffer() == nil || state == nil {
		return nil
	}
	stateBytes := membytes.OfValue(state)
	return r.driver.MemcpyD2H(stateBytes, r.memory.StateBuffer())
}

func (r *VMRunner) Close() error {
	if r == nil {
		return nil
	}
	if r.stateRing != nil {
		if r.stateRing.free != nil {
			r.stateRing.free()
		}
		r.stateRing = nil
	}
	if r.graph != nil {
		_ = r.graph.Close()
		r.graph = nil
	}
	if r.memory != nil {
		return r.memory.Close()
	}
	return nil
}

// WithLoRA reserves the two scratch regions of the low-rank adapter branch after the plan's
// existing regions: Tmp holds the rank-wide intermediate A.x of every row, Delta the full
// projection-wide B.(A.x). maxOut is the widest projection output the adapter touches. It
// returns the plan unchanged for rank <= 0, so a model loaded without LoRA pays nothing.
func (p ActivationMemoryPlan) WithLoRA(rows, rank, maxOut int) ActivationMemoryPlan {
	if rank <= 0 {
		return p
	}
	p.LoRATmp = uint64(p.TotalAllocFloats)
	p.LoRADelta = p.LoRATmp + intconv.To[uint64](rows*rank)
	p.TotalAllocFloats = intconv.To[uint32](p.LoRADelta + intconv.To[uint64](rows*maxOut))
	return p
}

// WithMoE reserves the scratch of one routed-expert layer for `rows` token rows after the plan's existing regions:
// router logits [rows, experts], the routing block (program.MoEScratchLayout), the per-pair expert activations
// [rows*topK, expertInter] and per-pair expert outputs [rows*topK, hidden]. The regions are reused by every layer,
// so the cost does not grow with depth. It returns the plan unchanged for experts <= 0.
func (p ActivationMemoryPlan) WithMoE(rows, experts, topK, expertInter, hidden int) ActivationMemoryPlan {
	if experts <= 0 || topK <= 0 {
		return p
	}
	sc := program.MoEScratchLayout(rows, topK)
	p.MoELogits = uint64(p.TotalAllocFloats)
	p.MoEScratch = p.MoELogits + intconv.To[uint64](rows*experts)
	p.MoEAct = p.MoEScratch + sc.Floats
	p.MoEY = p.MoEAct + intconv.To[uint64](rows*topK*expertInter)
	p.TotalAllocFloats = intconv.To[uint32](p.MoEY + intconv.To[uint64](rows*topK*hidden))
	return p
}
