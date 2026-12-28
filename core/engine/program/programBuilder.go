package program

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	FLASH_WINDOW_MASK               = uint32(0xFFFFF) // the sliding-window size lives in the low 20 bits of the flags
	RMS_NORM_ADD_RESIDUAL_BIT       = uint32(1) << 10 // the op adds the residual branch before normalising
	RMS_NORM_WEIGHT_IN_ACT_POOL_BIT = uint32(1) << 9  // the gain lives in the activation pool, not in the weights
	QK_NORM_FUSE_V_CACHE_BIT        = uint32(1) << 16 // the op also writes V into the cache
	QK_NORM_CIRCULAR_BIT            = uint32(1) << 17 // the fused cache write wraps in a circular window
	RO_PE_FUSE_K_CACHE_BIT          = uint32(1) << 8  // the op also writes the rotated K into the cache
	RO_PE_CIRCULAR_BIT              = uint32(1) << 9  // the fused cache write wraps in a circular window
	// RoPEBatchedDecodeBit: non-fused RoPE for batched decode — B sequences
	// all at the SAME position (state tokenPos), rows striped by b. icb_compile
	// folds it into the kernel's `mode` arg as bit8 (0x100); rope_pairwise_
	// kernel masks RoPEMode with 0xFF. Distinct from the batched-PREFILL path
	// (posB = tokenPos + b), which needs no flag.
	RO_PE_BATCHED_DECODE_BIT = uint32(1) << 10 // rows are striped by sequence, all at the state token position
	FLASH_SPLIT_PARTIAL_BIT  = uint32(1) << 21 // the partial pass of a split flash attention
	FLASH_SPLIT_MERGE_BIT    = uint32(1) << 22 // the merge pass of a split flash attention
	FLASH_BATCHED_DECODE_BIT = uint32(1) << 23 // one query row per sequence of the batch
	// FLASH_SINK_BIT: the op carries a learned per-head attention sink (nHeads fp32 values at weight byte
	// offset Pad[2] | Pad[3]<<32); selects the sink merge / sink prefill kernels.
	FLASH_SINK_BIT         = uint32(1) << 24
	GEMV_PINNED_SPLIT_BIT  = uint32(1) << 16 // the pinned rows come from their own dense copy
	GEMV_RESIDUAL_ADD_BIT  = uint32(1) << 17 // the op adds the residual branch to its output
	GEMM_B_IN_ACT_POOL_BIT = uint32(1) << 18 // the fp32 B operand lives in the activation pool
	// GEMM_B_IN_LORA_POOL_BIT: like GEMM_B_IN_ACT_POOL_BIT but the fp32 B operand lives in
	// PlannedBuffers.LoRA (the persistent, swappable low-rank adapter pool) at a float offset.
	GEMM_B_IN_LORA_POOL_BIT          = uint32(1) << 19
	QUICK_GELU_PLAIN_BIT             = uint32(1) << 1                // plain quick GELU, without the gate of a GLU pair
	GROUP_NORM_NUM_GROUPS_SHIFT      = 16                            // the group count sits above this bit of the flags
	GROUP_NORM_HAS_GAMMA_BIT         = uint32(1) << 0                // the op carries a gain
	GROUP_NORM_HAS_BETA_BIT          = uint32(1) << 1                // the op carries a bias
	CONV_2D_PARAM_BITS               = 4                             // bits per packed convolution parameter (stride, padding, dilation)
	CONV_2D_PARAM_MAX                = (1 << CONV_2D_PARAM_BITS) - 1 // largest value a packed convolution parameter can hold
	CONV_2D_HAS_BIAS_BIT             = uint32(1) << 24               // the op carries a per-channel bias
	CONV_2_D_WEIGHTS_IN_ACT_POOL_BIT = uint32(1) << 25               // the filter lives in the activation pool, not in the weights
	DENSE_ATTN_CAUSAL_BIT            = uint32(1) << 16               // the dense attention is masked causally
	SOFTMAX_CAUSAL_BIT               = uint32(1) << 0                // the row softmax is masked causally
	POOL_2_D_IS_MAX_BIT              = uint32(1) << 24               // max pooling instead of average pooling
)

// ==============================================================================
// PROGRAM BUILDER: fluent Go API for assembling a sequence of ops into a
// KernelProgram, later lowered to concrete kernel dispatches by the compiler.
// ==============================================================================

// KernelProgram is a built sequence of operations, ready to be compiled for a
// backend.
//
// It used to also carry a device buffer holding its own bytecode: a persistent
// GPU kernel looped over that buffer and interpreted the opcodes on-device.
// That kernel is gone -- every op is resolved to a concrete kernel dispatch on
// the host now -- so the upload was DMA and device memory spent on something
// nothing read.
type KernelProgram struct {
	ops []VMMicroOp
}

// Ops are the micro-ops of the program, nil for a nil program.
func (p *KernelProgram) Ops() []VMMicroOp {
	if p == nil {
		return nil
	}
	return p.ops
}

// Len is the number of micro-ops of the program, zero for a nil program.
func (p *KernelProgram) Len() int {
	if p == nil {
		return 0
	}
	return len(p.ops)
}

// ProgramBuilder provides a fluent builder for assembling a sequence of ops
// into a KernelProgram, later lowered to concrete kernel dispatches by the
// compiler.
type ProgramBuilder struct {
	bytecode []VMMicroOp
	err      error
	// consumed is set once Build() has handed the bytecode slice's backing
	// array to a KernelProgram without copying. Guards against a second Build()
	// (or a Clear()+reuse) aliasing that array and corrupting the first
	// program's bytecode out from under it.
	consumed bool
}

// A sliding-window layer keeps its KV in a RING of ringSlots positions per head
// (slot = position % ringSlots, head stride = ringSlots) instead of maxSeqLen
// positions. Every op that touches such a cache takes the ring length next to the
// window: the window is the attention span, the ring is the storage, and the ring
// must hold the window plus every position one dispatch writes before it reads
// (ringSlots >= window + tile - 1). ringSlots == 0 is the plain linear cache
// (slot = position, head stride = maxSeqLen). The store ops (KVStore, the fused
// RoPE K write, the fused QK-norm V write) carry the ring length in the slot
// where they carry a window, flagged circular; FlashAttentionBatchedDecodeSplit
// carries it in Pad[1].

// NewProgramBuilder starts an empty program.
func NewProgramBuilder() *ProgramBuilder {
	return &ProgramBuilder{
		bytecode: make([]VMMicroOp, 0, 128),
	}
}

// Build closes the program and returns it, or the first error of the build.
// A builder that was already built hands out a copy of its micro-ops, so the
// caller cannot change a program that is in use.
func (b *ProgramBuilder) Build() (*KernelProgram, error) {
	if b == nil {
		return nil, fmt.Errorf("ProgramBuilder is nil")
	}
	if b.err != nil {
		return nil, b.err
	}
	if b.consumed {
		ops := make([]VMMicroOp, len(b.bytecode))
		copy(ops, b.bytecode)
		return &KernelProgram{ops: ops}, nil
	}
	b.consumed = true
	return &KernelProgram{ops: b.bytecode}, nil
}

func (b *ProgramBuilder) Bytecode() []VMMicroOp {
	return b.bytecode
}

// AppendRaw appends micro-ops the caller has already encoded, for a program
// that was dumped and is replayed.
func (b *ProgramBuilder) AppendRaw(ops ...VMMicroOp) *ProgramBuilder {
	b.bytecode = append(b.bytecode, ops...)
	return b
}

func (b *ProgramBuilder) Len() int {
	return len(b.bytecode)
}

func (b *ProgramBuilder) Clear() {
	if b.consumed {
		b.bytecode = nil
		b.consumed = false
	} else {
		b.bytecode = b.bytecode[:0]
	}
	b.err = nil
}

// RMSNorm appends the OP_RMS_NORM micro-op for a single row.
func (b *ProgramBuilder) RMSNorm(inOffset, weightOffset, outOffset uint64, dim int, eps float32, normType uint32) *ProgramBuilder {
	return b.RMSNormBatched(inOffset, weightOffset, outOffset, dim, eps, normType, 1)
}

func (b *ProgramBuilder) RMSNormBatched(inOffset, weightOffset, outOffset uint64, dim int, eps float32, normType uint32, batchSize int) *ProgramBuilder {
	if batchSize <= 0 {
		batchSize = 1
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_RMS_NORM),
		InAOffset:    inOffset,
		InBOffset:    weightOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](dim),
		DimK:         int32(batchSize),
		ScalarParam1: eps,
		Flags:        normType,
	})
	return b
}

// RMSNormAddResidualBit fuses a residual add into RMSNormBatched's own
// output write: out[p] = actPool[residualOffset+p] + normed(in)[p]. 0x200 is
// already used by AppendLMHeadSample's "read weight from actPool" flag on
// this same opcode; the shader masks normType with &0xFF, so anything above
// that is safe from colliding with a normType value.

// RMSNormWeightInActPoolBit marks an OP_RMS_NORM whose gamma lives in the
// ACTIVATION pool (a float offset) rather than the static Weights buffer (a
// byte offset). Package-scoped
// because both the plain OP_RMS_NORM path and the add-then-norm fusion in
// CompileProgram have to resolve the same weight pointer.

// RMSNormBatchedWithResidualAdd appends the OP_RMS_NORM micro-op: RMS normalisation of every row.
func (b *ProgramBuilder) RMSNormBatchedWithResidualAdd(inOffset, weightOffset, outOffset, residualOffset uint64, dim int, eps float32, normType uint32, batchSize int) *ProgramBuilder {
	if batchSize <= 0 {
		batchSize = 1
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_RMS_NORM),
		InAOffset:    inOffset,
		InBOffset:    weightOffset,
		OutOffset:    outOffset,
		IndexOffset:  residualOffset,
		DimM:         intconv.To[int32](dim),
		DimK:         int32(batchSize),
		ScalarParam1: eps,
		Flags:        normType | RMS_NORM_ADD_RESIDUAL_BIT,
	})
	return b
}

func (b *ProgramBuilder) GemmaRMSNorm(inOffset, weightOffset, outOffset uint64, dim int, eps float32) *ProgramBuilder {
	return b.RMSNorm(inOffset, weightOffset, outOffset, dim, eps, 0)
}

// LayerNorm appends the OP_LAYER_NORM micro-op: LayerNorm of every row (gain and bias).
func (b *ProgramBuilder) LayerNorm(inOffset, gammaOffset, betaOffset, outOffset uint64,
	rows, dim int, eps float32) *ProgramBuilder {
	if rows < 1 {
		rows = 1
	}
	if gammaOffset == 0 || betaOffset == 0 {
		b.err = fmt.Errorf("LayerNorm: gamma and beta are both required (got gamma=%d beta=%d); "+
			"an absent gamma means scale-by-one, which a zero region cannot express",
			gammaOffset, betaOffset)
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_LAYER_NORM),
		InAOffset:    inOffset,
		InBOffset:    gammaOffset,
		AuxOffset:    betaOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](dim),
		DimK:         int32(rows),
		ScalarParam1: eps,
	})
	return b
}

func (b *ProgramBuilder) QKNorm(qOffset, kOffset, wQNormOffset, wKNormOffset uint64, nHeads, nKVHeads, headDim int, eps float32, normType int) *ProgramBuilder {
	return b.QKVNorm(qOffset, kOffset, 0, wQNormOffset, wKNormOffset, nHeads, nKVHeads, headDim, eps, normType)
}

func (b *ProgramBuilder) QKVNorm(qOffset, kOffset, vOffset, wQNormOffset, wKNormOffset uint64, nHeads, nKVHeads, headDim int, eps float32, normType int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_QK_NORM),
		OutOffset:    qOffset,
		InAOffset:    kOffset,
		InBOffset:    wQNormOffset,
		AuxOffset:    wKNormOffset,
		DimN:         intconv.To[int32](nHeads),
		DimM:         intconv.To[int32](nKVHeads),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: eps,
		ScalarParam2: float32(vOffset),
		Flags:        intconv.To[uint32](normType),
	})
	return b
}

// QKNormFuseVCacheBit / QKNormCircularBit: deliberately high bits (existing
// normType callers already OR in low bits up to 0x100 — see attention.go's
// `0x100|1` — so anything below 0x10000 risks colliding with a normType
// encoding and silently miscompiling as "fusion always/never on" instead of
// erroring). The shader already masks normType with &0xFF when extracting
// it for mg_qknorm_op, so these bits are only ever seen by the new
// fusion check, never by the norm math.

// QKVNormWithVCacheFusion appends the OP_QK_NORM micro-op: per-head RMS normalisation of Q and K.
func (b *ProgramBuilder) QKVNormWithVCacheFusion(qOffset, kOffset, vOffset, wQNormOffset, wKNormOffset uint64, nHeads, nKVHeads, headDim int, eps float32, normType int, vCacheOffset uint64, windowSize int, circular bool) *ProgramBuilder {
	flags := intconv.To[uint32](normType) | QK_NORM_FUSE_V_CACHE_BIT
	if circular {
		flags |= QK_NORM_CIRCULAR_BIT
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_QK_NORM),
		OutOffset:    qOffset,
		InAOffset:    kOffset,
		InBOffset:    wQNormOffset,
		AuxOffset:    wKNormOffset,
		IndexOffset:  vCacheOffset,
		DimN:         intconv.To[int32](nHeads),
		DimM:         intconv.To[int32](nKVHeads),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: eps,
		ScalarParam2: float32(vOffset),
		ScalarParam3: float32(windowSize),
		Flags:        flags,
	})
	return b
}

// RoPE appends the OP_RO_PE_ROTATE micro-op: rotary position embedding of Q and K.
func (b *ProgramBuilder) RoPE(qOffset, kOffset uint64, nHeads, nKVHeads, headDim int, thetaBase float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_RO_PE_ROTATE),
		OutOffset:    qOffset,
		InAOffset:    kOffset,
		DimN:         intconv.To[int32](nHeads),
		DimM:         intconv.To[int32](nKVHeads),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: thetaBase,
	})
	return b
}

func (b *ProgramBuilder) DynamicRoPE(qOffset, kOffset uint64, nHeads, nKVHeads, headDim int, thetaBase float32, isSWA bool) *ProgramBuilder {
	return b.RoPEAdvanced(qOffset, kOffset, nHeads, nKVHeads, headDim, RoPEConfig{
		Mode:      RO_PE_INTERLEAVED,
		ThetaBase: thetaBase,
	})
}

// RoPEFuseKCacheBit / RoPECircularBit occupy Flags bits above the low byte
// (RoPEMode only ever needs 0-3), so the shader must mask ropeMode with
// 0xFF before comparing it.

// RoPEAdvanced appends the OP_RO_PE_ROTATE micro-op described by cfg.
func (b *ProgramBuilder) RoPEAdvanced(qOffset, kOffset uint64, nHeads, nKVHeads, headDim int, cfg RoPEConfig) *ProgramBuilder {
	rotDim := cfg.RotaryDim
	if rotDim <= 0 || rotDim > headDim {
		rotDim = headDim
	}
	pad, err := cfg.axisPad(rotDim)
	if err != nil {
		b.setErr(err)
		return b
	}
	theta := cfg.ThetaBase
	if theta <= 0 {
		theta = 10000.0
	}
	auxOff := uint64(0)
	if cfg.Mode == RO_PE_2_D_SPATIAL {
		auxOff = uint64((intconv.To[uint32](cfg.SpatialH) << 16) | (intconv.To[uint32](cfg.SpatialW) & 0xFFFF))
	}
	flags := uint32(cfg.Mode)
	indexOff := uint64(0)
	if cfg.FuseKCache && cfg.Mode == RO_PE_NEO_X {
		flags |= RO_PE_FUSE_K_CACHE_BIT
		if cfg.Circular {
			flags |= RO_PE_CIRCULAR_BIT
		}
		auxOff = cfg.KCacheOffset
		indexOff = intconv.To[uint64](cfg.WindowSize)
	} else if cfg.BatchedDecode {
		flags |= RO_PE_BATCHED_DECODE_BIT
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_RO_PE_ROTATE),
		OutOffset:    qOffset,
		InAOffset:    kOffset,
		AuxOffset:    auxOff,
		IndexOffset:  indexOff,
		DimN:         intconv.To[int32](nHeads),
		DimM:         intconv.To[int32](nKVHeads),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: theta,
		ScalarParam2: float32(rotDim),
		Flags:        flags,
		Pad:          pad,
	})
	return b
}

// axisPad checks what only RO_PE_LEADING takes and packs its axes over rotDim rotated dims into the op's Pad words: the
// frequencies of the H and the W axis and the row count, all 0 for a rotation by one position per row.
func (cfg RoPEConfig) axisPad(rotDim int) (pad [8]uint32, err error) {
	t, h := cfg.AxisPairs[0], cfg.AxisPairs[1]
	axes := t != 0 || h != 0
	if cfg.Mode != RO_PE_LEADING {
		if axes {
			return pad, fmt.Errorf("RoPEConfig: AxisPairs need RO_PE_LEADING, not mode %d", cfg.Mode)
		}
		return pad, nil
	}
	if cfg.FuseKCache || rotDim%2 != 0 {
		return pad, fmt.Errorf("RoPEConfig: RO_PE_LEADING needs an even rotary dim (%d) and a K store of its own", rotDim)
	}
	if !axes {
		return pad, nil
	}
	w := rotDim/2 - t - h
	if t < 0 || h < 0 || w < 0 || h+w == 0 || cfg.AxisRows < 1 {
		return pad, fmt.Errorf("RoPEConfig: %d and %d of %d frequencies for the T and H axes over %d rows", t, h, rotDim/2, cfg.AxisRows)
	}
	return [8]uint32{intconv.To[uint32](h), intconv.To[uint32](w), intconv.To[uint32](cfg.AxisRows)}, nil
}

func (b *ProgramBuilder) RoPE2D(qOffset, kOffset uint64, nHeads, nKVHeads, headDim, spatialH, spatialW int, thetaBase float32) *ProgramBuilder {
	return b.RoPEAdvanced(qOffset, kOffset, nHeads, nKVHeads, headDim, RoPEConfig{
		Mode:      RO_PE_2_D_SPATIAL,
		ThetaBase: thetaBase,
		SpatialH:  spatialH,
		SpatialW:  spatialW,
	})
}

// MRoPE appends the OP_M_RO_PE_ROTATE micro-op: multimodal rotary position embedding (per-axis sections).
func (b *ProgramBuilder) MRoPE(qOffset, kOffset uint64, nHeads, nKVHeads, headDim, numRows int, sections [2]int, thetaBase float32, mode RoPEMode) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_M_RO_PE_ROTATE),
		InAOffset:    qOffset,
		InBOffset:    kOffset,
		DimN:         intconv.To[int32](nHeads),
		DimM:         intconv.To[int32](nKVHeads),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: thetaBase,
		ScalarParam2: float32(sections[0]),
		ScalarParam3: float32(sections[1]),
		ScalarParam4: float32(numRows),
		Flags:        uint32(mode),
	})
	return b
}

func (b *ProgramBuilder) KVStore(kOffset, vOffset, kCacheOffset, vCacheOffset uint64, nKVHeads, headDim, windowSize int, isCircular bool) *ProgramBuilder {
	return b.kvStore(kOffset, vOffset, kCacheOffset, vCacheOffset, nKVHeads, headDim, windowSize, isCircular, false)
}

// KVStoreBatchedDecode appends the OP_KV_STORE micro-op for a batch of decode
// tokens, each writing at its own sequence position.
func (b *ProgramBuilder) KVStoreBatchedDecode(kOffset, vOffset, kCacheOffset, vCacheOffset uint64, nKVHeads, headDim, windowSize int, isCircular bool) *ProgramBuilder {
	return b.kvStore(kOffset, vOffset, kCacheOffset, vCacheOffset, nKVHeads, headDim, windowSize, isCircular, true)
}

// kvStoreBatchedDecodeBit — flags bit1, mirrors KV_STORE_BATCHED_DECODE in
// kv_cache.metal (bit0 stays circular-SWA).

func (b *ProgramBuilder) kvStore(kOffset, vOffset, kCacheOffset, vCacheOffset uint64, nKVHeads, headDim, windowSize int, isCircular, batchedDecode bool) *ProgramBuilder {
	const kvStoreBatchedDecodeBit = uint32(1) << 1
	flags := uint32(0)
	if isCircular {
		flags = 1
	}
	if batchedDecode {
		flags |= kvStoreBatchedDecodeBit
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_KV_STORE),
		InAOffset:    kOffset,
		InBOffset:    vOffset,
		AuxOffset:    kCacheOffset,
		OutOffset:    vCacheOffset,
		DimM:         intconv.To[int32](nKVHeads),
		DimK:         intconv.To[int32](headDim),
		ScalarParam2: float32(windowSize),
		Flags:        flags,
	})
	return b
}

// --- Attention & Reductions ---

// FlashSplitPartialBit / FlashSplitMergeBit select the two phases of the
// split-KV flash-decode. They sit above flashWindowMask (0xFFFFF) and
// flashWindowCircularBit (1<<20) in the OP_FLASH_ATTENTION Flags word.

// FlashBatchedDecodeBit selects the batched split-KV decode kernels
// (flash_decode_partial_kernel + flash_decode_merge_kernel):
// B independent sequences, each attending to its own [nKVHeads, maxSeqLen,
// headDim] KV region, with the SAME adaptive KV-split as the single-sequence
// path (nSplits = clamp(totalSimdGroups/(B*nHeads), …)), so B=1 is bit-for-bit
// the non-batched path. Combined with FlashSplitPartialBit / FlashSplitMergeBit
// to pick the phase. B travels in VMMicroOp.Pad[0].

// FlashAttentionBatchedDecodeSplit appends the OP_FLASH_ATTENTION micro-op of
// a batched decode step over a linear cache, split into partials and a merge.
func (b *ProgramBuilder) FlashAttentionBatchedDecodeSplit(qOffset, kCacheOffset, vCacheOffset, attnOutOffset, partialsOffset uint64, batch, nHeads, nKVHeads, headDim int, scale, softcap float32, windowSize int) *ProgramBuilder {
	return b.FlashAttentionBatchedDecodeSplitRing(qOffset, kCacheOffset, vCacheOffset, attnOutOffset, partialsOffset, batch, nHeads, nKVHeads, headDim, scale, softcap, windowSize, 0)
}

// FlashAttentionBatchedDecodeSplitRing is FlashAttentionBatchedDecodeSplit over a
// cache whose layer region is a ring of ringSlots positions per head (0 = linear).
func (b *ProgramBuilder) FlashAttentionBatchedDecodeSplitRing(qOffset, kCacheOffset, vCacheOffset, attnOutOffset, partialsOffset uint64, batch, nHeads, nKVHeads, headDim int, scale, softcap float32, windowSize, ringSlots int) *ProgramBuilder {
	baseFlags := intconv.To[uint32](windowSize) & FLASH_WINDOW_MASK
	baseFlags |= FLASH_BATCHED_DECODE_BIT
	if batch < 1 {
		batch = 1
	}
	mk := func(extra uint32) VMMicroOp {
		op := VMMicroOp{
			OpCode:       uint32(OP_FLASH_ATTENTION),
			InAOffset:    qOffset,
			InBOffset:    vCacheOffset,
			AuxOffset:    kCacheOffset,
			OutOffset:    attnOutOffset,
			DimN:         intconv.To[int32](nHeads),
			DimM:         intconv.To[int32](nKVHeads),
			DimK:         intconv.To[int32](headDim),
			ScalarParam1: scale,
			ScalarParam2: softcap,
			Flags:        baseFlags | extra,
			IndexOffset:  partialsOffset,
		}
		op.Pad[0] = intconv.To[uint32](batch)
		op.Pad[1] = intconv.To[uint32](ringSlots)
		return op
	}
	b.bytecode = append(b.bytecode, mk(FLASH_SPLIT_PARTIAL_BIT), mk(FLASH_SPLIT_MERGE_BIT))
	return b
}

// DenseGEMV appends the OP_DENSE_GEMV micro-op: GEMV against fp32 weights.
func (b *ProgramBuilder) DenseGEMV(inOffset, weightOffset, outOffset uint64, inDim, outDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_DENSE_GEMV),
		InAOffset: inOffset,
		InBOffset: weightOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
	})
	return b
}

func (b *ProgramBuilder) Q4KGEMV(inOffset, weightOffset, outOffset uint64, inDim, outDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_Q_4_KGEMV),
		InAOffset: inOffset,
		InBOffset: weightOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
	})
	return b
}

func (b *ProgramBuilder) Q6KGEMV(inOffset, weightOffset, outOffset uint64, inDim, outDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_Q_6_KGEMV),
		InAOffset: inOffset,
		InBOffset: weightOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
	})
	return b
}

// GEMV_PINNED_SPLIT_BIT in a GEMV op's Flags word marks a pinned-split GEMV:
// output rows [0, DimK) read their weights from the pinned-row buffer
// (kvcache.PinnedRows) at byte offset AuxOffset, rows [DimK, DimN) from the
// weights buffer at InBOffset, which still holds the whole matrix. The pinned
// rows are a byte copy of the matrix's first DimK rows, so the result is the
// same as a plain GEMV; the split only keeps those rows on the device while the
// rest of a streamed layer comes from host memory or a mapped file.

// QuantizedGEMVPinnedSplit appends the GEMV micro-op of quantType with the pinned
// rows read from their own dense copy and the rest from the quantised weights.
func (b *ProgramBuilder) QuantizedGEMVPinnedSplit(inOffset, weightOffset, outOffset, pinnedOffset uint64, inDim, outDim, pinnedRows int, quantType VMQuantType) *ProgramBuilder {
	op := uint32(OP_DENSE_GEMV)
	fl := GEMV_PINNED_SPLIT_BIT
	switch quantType {
	case QUANT_Q_6_K:
		op = uint32(OP_Q_6_KGEMV)
	case QUANT_Q_4_K:
		op = uint32(OP_Q_4_KGEMV)
	default:
		fl |= uint32(quantType)
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    op,
		InAOffset: inOffset,
		InBOffset: weightOffset,
		OutOffset: outOffset,
		AuxOffset: pinnedOffset,
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
		DimK:      intconv.To[int32](pinnedRows),
		Flags:     fl,
	})
	return b
}

// GemvResidualAddBit in an OP_Q4K_GEMV op's Flags word (mutually exclusive
// with GEMV_PINNED_SPLIT_BIT) fuses a residual add into the GEMV's own output
// write: outVec[row] = dot(row) + actPool[IndexOffset + row].

// GemmBInActPoolBit marks a GEMM/GEMV whose B operand (normally a packed
// weight, resolved by byte offset in PlannedBuffers.Weights) instead lives in the
// ACTIVATION pool as a float offset.
//
// Every LLM matmul multiplies activations by a packed weight, which is why the
// compiler resolves B through the weights pool unconditionally. Attention does
// not: `Q x K^T` and `scores x V` multiply two COMPUTED tensors, so the
// diffusion U-Net's transformer blocks cannot be expressed at all without this.
// Only valid together with QuantFP32 — a computed tensor is never block-
// quantised — which CompileProgram enforces rather than trusting.

// QuantizedGEMMActB appends the OP_DENSE_GEMM micro-op: GEMM against fp32 weights.
func (b *ProgramBuilder) QuantizedGEMMActB(inOffset, bOffset, outOffset uint64,
	batchM, inDim, outDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_DENSE_GEMM),
		InAOffset: inOffset,
		InBOffset: bOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
		DimK:      intconv.To[int32](batchM),
		Flags:     uint32(QUANT_FP_32) | GEMM_B_IN_ACT_POOL_BIT,
	})
	return b
}

// Q4KGEMVWithResidualAdd appends the OP_Q_4_KGEMV micro-op: GEMV against q4_K weights.
func (b *ProgramBuilder) Q4KGEMVWithResidualAdd(inOffset, weightOffset, outOffset, residualOffset uint64, inDim, outDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:      uint32(OP_Q_4_KGEMV),
		InAOffset:   inOffset,
		InBOffset:   weightOffset,
		OutOffset:   outOffset,
		IndexOffset: residualOffset,
		DimM:        intconv.To[int32](inDim),
		DimN:        intconv.To[int32](outDim),
		Flags:       GEMV_RESIDUAL_ADD_BIT,
	})
	return b
}

func (b *ProgramBuilder) QuantizedGEMV(inOffset, weightOffset, outOffset uint64, inDim, outDim int, quantType VMQuantType) *ProgramBuilder {
	if quantType == QUANT_Q_6_K {
		return b.Q6KGEMV(inOffset, weightOffset, outOffset, inDim, outDim)
	}
	if quantType == QUANT_Q_4_K {
		return b.Q4KGEMV(inOffset, weightOffset, outOffset, inDim, outDim)
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_DENSE_GEMV),
		InAOffset: inOffset,
		InBOffset: weightOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
		Flags:     uint32(quantType),
	})
	return b
}

func (b *ProgramBuilder) Q4KGEMM(inOffset, weightOffset, outOffset uint64, batchM, inDim, outDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_Q_4_KGEMM),
		InAOffset: inOffset,
		InBOffset: weightOffset,
		OutOffset: outOffset,
		DimK:      intconv.To[int32](batchM),
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
	})
	return b
}

func (b *ProgramBuilder) QuantizedGEMM(inOffset, weightOffset, outOffset uint64, batchM, inDim, outDim int, quantType VMQuantType) *ProgramBuilder {
	if quantType == QUANT_Q_4_K {
		return b.Q4KGEMM(inOffset, weightOffset, outOffset, batchM, inDim, outDim)
	}
	if quantType == QUANT_Q_6_K {
		return b.Q6KGEMM(inOffset, weightOffset, outOffset, batchM, inDim, outDim)
	}
	if quantType == QUANT_FP_32 {
		return b.DenseGEMM(inOffset, weightOffset, outOffset, batchM, inDim, outDim)
	}
	if quantType == QUANT_Q_8_0 || quantType == QUANT_Q_4_0 || quantType == QUANT_Q_5_K || quantType == QUANT_BF_16 || quantType == QUANT_FP_16 || quantType == QUANT_PQ_2_0 || quantType == QUANT_Q_4_1 {
		b.bytecode = append(b.bytecode, VMMicroOp{
			OpCode:    uint32(OP_DENSE_GEMM),
			InAOffset: inOffset,
			InBOffset: weightOffset,
			OutOffset: outOffset,
			DimM:      intconv.To[int32](inDim),
			DimN:      intconv.To[int32](outDim),
			DimK:      intconv.To[int32](batchM),
			Flags:     uint32(quantType),
		})
		return b
	}
	return b.QuantizedGEMV(inOffset, weightOffset, outOffset, inDim, outDim, quantType)
}

func (b *ProgramBuilder) Q6KGEMM(inOffset, weightOffset, outOffset uint64, batchM, inDim, outDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_Q_6_KGEMM),
		InAOffset: inOffset,
		InBOffset: weightOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
		DimK:      intconv.To[int32](batchM),
	})
	return b
}

func (b *ProgramBuilder) DenseGEMM(inOffset, weightOffset, outOffset uint64, batchM, inDim, outDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_DENSE_GEMM),
		InAOffset: inOffset,
		InBOffset: weightOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
		DimK:      intconv.To[int32](batchM),
	})
	return b
}

// GeGLU appends the OP_GE_GLU micro-op: GELU-gated linear unit over a gate/up pair.
func (b *ProgramBuilder) GeGLU(gateOffset, upOffset, outOffset uint64, dim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_GE_GLU),
		InAOffset: gateOffset,
		InBOffset: upOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](dim),
	})
	return b
}

func (b *ProgramBuilder) SwiGLU(gateOffset, upOffset, outOffset uint64, dim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_SWI_GLU),
		InAOffset: gateOffset,
		InBOffset: upOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](dim),
	})
	return b
}

// QuickGELUPlainBit selects the PLAIN activation x*sigmoid(1.702x) over the
// gated two-input form. The plain form is what a CLIP/ViT MLP uses, and
// quick_gelu_kernel implements exactly it.

// QuickGELUPlain appends the OP_QUICK_GELU micro-op: quick GELU activation (x * sigmoid(1.702 x)).
func (b *ProgramBuilder) QuickGELUPlain(inOffset, outOffset uint64, dim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_QUICK_GELU),
		InAOffset: inOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](dim),
		Flags:     QUICK_GELU_PLAIN_BIT,
	})
	return b
}

func (b *ProgramBuilder) QuickGELU(gateOffset, upOffset, outOffset uint64, dim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_QUICK_GELU),
		InAOffset: gateOffset,
		InBOffset: upOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](dim),
	})
	return b
}

func (b *ProgramBuilder) ReGLU(gateOffset, upOffset, outOffset uint64, dim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_RE_GLU),
		InAOffset: gateOffset,
		InBOffset: upOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](dim),
	})
	return b
}

func (b *ProgramBuilder) GELU(inOffset, outOffset uint64, dim int) *ProgramBuilder {
	if dim <= 0 {
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_GELU),
		InAOffset: inOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](dim),
	})
	return b
}

func (b *ProgramBuilder) SiLU(inOffset, outOffset uint64, dim int) *ProgramBuilder {
	if dim <= 0 {
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_SI_LU),
		InAOffset: inOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](dim),
	})
	return b
}

func (b *ProgramBuilder) Sigmoid(inOffset, outOffset uint64, dim int) *ProgramBuilder {
	if dim <= 0 {
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_SIGMOID),
		InAOffset: inOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](dim),
	})
	return b
}

func (b *ProgramBuilder) ElementwiseMul(inAOffset, inBOffset, outOffset uint64, dim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_ELEMENTWISE_MUL),
		InAOffset: inAOffset,
		InBOffset: inBOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](dim),
	})
	return b
}

// --- PLE & Residuals ---
// PLEHighway was removed here (opcode 21) — its only Metal backing was an
// empty function body. See vmRunner.go's opcode table comment.

func (b *ProgramBuilder) ResidualAdd(inAOffset, inBOffset, outOffset uint64, dim int, scaleB float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_ADD_RESIDUAL),
		InAOffset:    inAOffset,
		InBOffset:    inBOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](dim),
		ScalarParam1: scaleB,
	})
	return b
}

// AddBias appends the OP_ADD_BIAS micro-op: adds a per-column bias.
func (b *ProgramBuilder) AddBias(inOffset, biasByteOffset, outOffset uint64, rows, cols int) *ProgramBuilder {
	if rows < 1 {
		rows = 1
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_ADD_BIAS),
		InAOffset: inOffset,
		InBOffset: biasByteOffset,
		OutOffset: outOffset,
		DimM:      int32(rows),
		DimN:      intconv.To[int32](cols),
	})
	return b
}

func (b *ProgramBuilder) Scale(inOffset, outOffset uint64, dim int, scale float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_SCALE),
		InAOffset:    inOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](dim),
		ScalarParam1: scale,
	})
	return b
}

// --- Control Flow, AltUp & Per-layer embeddings ---

// PLEUpdateWithScale appends the OP_PLE_UPDATE micro-op: per-layer-embedding update.
func (b *ProgramBuilder) PLEUpdateWithScale(hiddenInOffset, pleScratchOffset, tokenIdsOffset uint64, numLayers, pleDim, hiddenDim int, projScale float32, quantType VMQuantType) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_PLE_UPDATE),
		InAOffset:    hiddenInOffset,
		IndexOffset:  tokenIdsOffset,
		OutOffset:    pleScratchOffset,
		DimM:         intconv.To[int32](numLayers),
		DimN:         intconv.To[int32](pleDim),
		DimK:         intconv.To[int32](hiddenDim),
		ScalarParam1: projScale,
		Flags:        uint32(quantType),
	})
	return b
}

func (b *ProgramBuilder) PLEUpdate(hiddenInOffset, pleScratchOffset, tokenIdsOffset uint64, numLayers, pleDim, hiddenDim int, quantType VMQuantType) *ProgramBuilder {
	return b.PLEUpdateWithScale(hiddenInOffset, pleScratchOffset, tokenIdsOffset, numLayers, pleDim, hiddenDim, 0.0, quantType)
}

// ThreadgroupBarrier appends the OP_GRID_SYNC micro-op: barrier between the dispatches before and after it.
func (b *ProgramBuilder) ThreadgroupBarrier() *ProgramBuilder {
	if len(b.bytecode) > 0 {
		b.bytecode[len(b.bytecode)-1].Flags |= 0x80
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_GRID_SYNC),
		Flags:  0x80,
	})
	return b
}

// GridSync appends the OP_GRID_SYNC micro-op: barrier between the dispatches before and after it.
func (b *ProgramBuilder) GridSync() *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_GRID_SYNC),
		Flags:  0x80,
	})
	return b
}

// Barrier is GridSync under the name the callers of the compiler use.
func (b *ProgramBuilder) Barrier() *ProgramBuilder {
	return b.GridSync()
}

func (b *ProgramBuilder) Halt() *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_HALT),
	})
	return b
}

// ==============================================================================
// GATED DELTANET (Qwen3.5 "qwen35" hybrid architecture) -- see
// gpuer/platform/metal/math/shaders/deltanet.metal for the kernel bodies and
// modelrunner/modalities/llm/graphs/qwen35.go for the graph builder.
// ==============================================================================

// CausalConv1DSiLU appends the OP_CAUSAL_CONV_1_D_SI_LU micro-op: causal depthwise 1D convolution with SiLU.
func (b *ProgramBuilder) CausalConv1DSiLU(mixedInOffset, convWeightOffset, historyOffset, mixedOutOffset uint64, numRows, convDim, convKernel, rowsPerSeq int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_CAUSAL_CONV_1_D_SI_LU),
		InAOffset:    mixedInOffset,
		InBOffset:    convWeightOffset,
		AuxOffset:    historyOffset,
		OutOffset:    mixedOutOffset,
		DimM:         intconv.To[int32](numRows),
		DimN:         intconv.To[int32](convDim),
		DimK:         intconv.To[int32](convKernel),
		ScalarParam1: float32(rowsPerSeq),
	})
	return b
}

// L2NormQK appends the OP_L_2_NORM_QK micro-op: L2 normalisation of Q and K.
func (b *ProgramBuilder) L2NormQK(qkOffset uint64, seqLen, numHeads, headDim int, eps float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_L_2_NORM_QK),
		OutOffset:    qkOffset,
		DimM:         intconv.To[int32](seqLen),
		DimN:         intconv.To[int32](numHeads),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: eps,
	})
	return b
}

// GatedDeltaRule appends the OP_GATED_DELTA_RULE micro-op: gated delta rule recurrence of DeltaNet, its RMSNormGated
// output gated by gate (silu for Qwen3.5, sigmoid for Qwen4).
func (b *ProgramBuilder) GatedDeltaRule(stateOffset, qkvBetaAlphaZBaseOffset, ssmABiasNormOffset, outOffset uint64, batchB, rowsPerSeq, numVHeads, numKHeads, headDim int, normEps float32, gate backend.DeltaNetGate) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_GATED_DELTA_RULE),
		AuxOffset:    stateOffset,
		InAOffset:    qkvBetaAlphaZBaseOffset,
		InBOffset:    ssmABiasNormOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](numVHeads),
		DimN:         intconv.To[int32](numKHeads),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: float32(rowsPerSeq),
		ScalarParam2: normEps,
		ScalarParam3: float32(batchB),
		Flags:        uint32(gate),
	})
	return b
}

// DeinterleaveHalves appends the OP_DEINTERLEAVE_HALVES micro-op: splits an interleaved pair of halves apart.
func (b *ProgramBuilder) DeinterleaveHalves(inOffset, outAOffset, outBOffset uint64, seqLen, numHeads, headDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_DEINTERLEAVE_HALVES),
		InAOffset: inOffset,
		OutOffset: outAOffset,
		AuxOffset: outBOffset,
		DimM:      intconv.To[int32](seqLen),
		DimN:      intconv.To[int32](numHeads),
		DimK:      intconv.To[int32](headDim),
	})
	return b
}

// DeinterleaveQKV appends the OP_DEINTERLEAVE_QKV micro-op: splits a fused QKV projection into Q, K and V.
func (b *ProgramBuilder) DeinterleaveQKV(inOffset, outOffset uint64, rows, keyDim, valueDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_DEINTERLEAVE_QKV),
		InAOffset: inOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](rows),
		DimN:      intconv.To[int32](keyDim),
		DimK:      intconv.To[int32](valueDim),
	})
	return b
}

// ---------------------------------------------------------------------------
// Diffusion / U-Net ops.
//
// These opcodes have existed in the VM enum (29, 33, 34) and have had working
// Metal kernels since the diffusion modality was written, but no emitter — so
// no KernelProgram could ever contain one, and CompileProgram's default
// case rejected them by construction rather than by omission (see its own
// 2026-09-03 audit note). The diffusion modality dispatched them imperatively
// through MathEngine instead, which is why it is the one modality that cannot
// run on the ICB.
//
// Adding the emitters is the first half of putting diffusion on the ICB: it
// makes the ops *expressible* as a program. The second half — rewriting the
// U-Net's imperative MathEngine calls into graph construction — is separate,
// much larger, and not done here.

// GroupNormNumGroupsShift packs numGroups into the high half of Flags. Bits
// 0..1 are hasGamma/hasBeta and bit 9 is RMSNormWeightInActPoolBit (reused
// verbatim, so gamma/beta resolve exactly the way an RMSNorm's gamma does),
// which leaves the top 16 bits free for a small group count.

// GroupNorm appends the OP_GROUP_NORM micro-op: GroupNorm over the channel groups.
func (b *ProgramBuilder) GroupNorm(inOffset, gammaOffset, betaOffset, outOffset uint64,
	batch, channels, height, width, numGroups int, eps float32, weightsInActPool bool) *ProgramBuilder {
	if numGroups <= 0 {
		numGroups = 1
	}
	flags := uint32(numGroups) << GROUP_NORM_NUM_GROUPS_SHIFT
	if gammaOffset != 0 {
		flags |= GROUP_NORM_HAS_GAMMA_BIT
	}
	if betaOffset != 0 {
		flags |= GROUP_NORM_HAS_BETA_BIT
	}
	if weightsInActPool {
		flags |= RMS_NORM_WEIGHT_IN_ACT_POOL_BIT
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_GROUP_NORM),
		InAOffset:    inOffset,
		InBOffset:    gammaOffset,
		AuxOffset:    betaOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](channels),
		DimN:         intconv.To[int32](height),
		DimK:         intconv.To[int32](width),
		ScalarParam1: eps,
		Flags:        flags,
		Pad:          [8]uint32{intconv.To[uint32](batch)},
	})
	return b
}

// NearestUpsample2D appends the OP_UPSAMPLE_2_D micro-op: nearest-neighbour 2D upsampling.
func (b *ProgramBuilder) NearestUpsample2D(inOffset, outOffset uint64,
	batch, channels, inH, inW, scaleFactor int) *ProgramBuilder {
	if scaleFactor <= 0 {
		scaleFactor = 1
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_UPSAMPLE_2_D),
		InAOffset: inOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](channels),
		DimN:      intconv.To[int32](inH),
		DimK:      intconv.To[int32](inW),
		Flags:     uint32(scaleFactor),
		Pad:       [8]uint32{intconv.To[uint32](batch)},
	})
	return b
}

// CFGGuidance appends the OP_CFG_GUIDANCE micro-op: classifier-free guidance of the two branches.
func (b *ProgramBuilder) CFGGuidance(condOffset, uncondOffset, outOffset uint64,
	numElements int, scale float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_CFG_GUIDANCE),
		InAOffset:    condOffset,
		InBOffset:    uncondOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](numElements),
		ScalarParam1: scale,
	})
	return b
}

// CFGRescale appends the OP_CFG_RESCALE micro-op: rescales the guided branch to the conditional norm.
func (b *ProgramBuilder) CFGRescale(condOffset, outOffset uint64,
	numElements int, rescaleFactor float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_CFG_RESCALE),
		InAOffset:    condOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](numElements),
		ScalarParam1: rescaleFactor,
	})
	return b
}

// ConcatDualEmb appends the OP_CONCAT_DUAL_EMB micro-op: concatenates the two embedding streams.
func (b *ProgramBuilder) ConcatDualEmb(aOffset, bOffset, outOffset uint64,
	contextLen, dim1, dim2 int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_CONCAT_DUAL_EMB),
		InAOffset: aOffset,
		InBOffset: bOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](contextLen),
		DimN:      intconv.To[int32](dim1),
		DimK:      intconv.To[int32](dim2),
	})
	return b
}

// Conv2DPack packs the six small conv geometry parameters into VMMicroOp.Flags,
// 4 bits each: kH | kW<<4 | sH<<8 | sW<<12 | pH<<16 | pW<<20.
//
// Four bits caps each at 15, which covers every value a U-Net or ViT stem uses
// (kernels 1/3/5/7, strides 1/2, padding 0..3). Conv2D rejects anything larger
// rather than silently truncating — a wrapped stride would produce plausible
// but wrong output, which is the worst failure mode for a packing like this.

func Conv2DPack(kH, kW, sH, sW, pH, pW int) (uint32, bool) {
	for _, v := range [...]int{kH, kW, sH, sW, pH, pW} {
		if v < 0 || v > CONV_2D_PARAM_MAX {
			return 0, false
		}
	}
	return intconv.To[uint32](kH) | intconv.To[uint32](kW)<<4 | intconv.To[uint32](sH)<<8 |
		intconv.To[uint32](sW)<<12 | intconv.To[uint32](pH)<<16 | intconv.To[uint32](pW)<<20, true
}

func Conv2DUnpack(f uint32) (kH, kW, sH, sW, pH, pW int32) {
	return int32(f & CONV_2D_PARAM_MAX), int32((f >> 4) & CONV_2D_PARAM_MAX),
		int32((f >> 8) & CONV_2D_PARAM_MAX), int32((f >> 12) & CONV_2D_PARAM_MAX),
		int32((f >> 16) & CONV_2D_PARAM_MAX), int32((f >> 20) & CONV_2D_PARAM_MAX)
}

// Conv2D appends the OP_CONV_2_D micro-op: 2D convolution.
func (b *ProgramBuilder) Conv2D(inOffset, weightOffset, biasOffset, outOffset uint64,
	batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int, weightsInActPool bool) *ProgramBuilder {
	flags, ok := Conv2DPack(kH, kW, sH, sW, pH, pW)
	if !ok {
		b.err = fmt.Errorf("Conv2D: geometry out of range for the 4-bit packing "+
			"(kH=%d kW=%d sH=%d sW=%d pH=%d pW=%d, max %d each)",
			kH, kW, sH, sW, pH, pW, CONV_2D_PARAM_MAX)
		return b
	}
	if biasOffset == 0 {
		b.err = fmt.Errorf("Conv2D: biasOffset is required (point it at %d zeroed floats "+
			"for a bias-free convolution) -- conv2d_kernel always adds bias[oc]", outChan)
		return b
	}
	if weightsInActPool {
		flags |= CONV_2_D_WEIGHTS_IN_ACT_POOL_BIT
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_CONV_2_D),
		InAOffset:    inOffset,
		InBOffset:    weightOffset,
		AuxOffset:    biasOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](inChan),
		DimN:         intconv.To[int32](inH),
		DimK:         intconv.To[int32](inW),
		ScalarParam2: float32(outChan),
		Flags:        flags,
		Pad:          [8]uint32{intconv.To[uint32](batch)},
	})
	return b
}

// Conv2D's own flag bits live ABOVE the packed geometry (bits 0..23).
//
// They cannot reuse RMSNormWeightInActPoolBit the way GroupNorm does: that is
// bit 9, which here is inside sH's 4-bit field (bits 8..11), so setting it would
// silently corrupt the stride into something plausible-but-wrong. Distinct bits.

// ComputeEulerSchedule appends the OP_COMPUTE_EULER_SCHEDULE micro-op: builds the Euler sigma schedule on the device.
func (b *ProgramBuilder) ComputeEulerSchedule(timestepsOffset, sigmasOffset, dtCoeffsOffset,
	sqrtOneMinusAlphaOffset, sqrtAlphaOffset uint64,
	numTrainTimesteps, numInferenceSteps int, betaStart, betaEnd float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_COMPUTE_EULER_SCHEDULE),
		InAOffset:    timestepsOffset,
		InBOffset:    sigmasOffset,
		AuxOffset:    dtCoeffsOffset,
		IndexOffset:  sqrtOneMinusAlphaOffset,
		OutOffset:    sqrtAlphaOffset,
		DimM:         intconv.To[int32](numTrainTimesteps),
		DimN:         intconv.To[int32](numInferenceSteps),
		ScalarParam1: betaStart,
		ScalarParam2: betaEnd,
	})
	return b
}

// ElementwiseAdd appends the OP_ELEMENTWISE_ADD micro-op: element-wise sum.
func (b *ProgramBuilder) ElementwiseAdd(inAOffset, inBOffset, outOffset uint64, numElements int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_ELEMENTWISE_ADD), InAOffset: inAOffset, InBOffset: inBOffset,
		OutOffset: outOffset, DimM: intconv.To[int32](numElements),
	})
	return b
}

// Clamp appends the OP_CLAMP micro-op: clamps every element into a range.
func (b *ProgramBuilder) Clamp(inOffset, outOffset uint64, numElements int, minVal, maxVal float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_CLAMP), InAOffset: inOffset, OutOffset: outOffset,
		DimM: intconv.To[int32](numElements), ScalarParam1: minVal, ScalarParam2: maxVal,
	})
	return b
}

// BiasAddNCHW appends the OP_BIAS_ADD_NCHW micro-op: adds a per-channel bias to an NCHW tensor.
func (b *ProgramBuilder) BiasAddNCHW(inOffset, biasOffset, outOffset uint64,
	batch, channels, spatial int, biasInActPool bool) *ProgramBuilder {
	var flags uint32
	if biasInActPool {
		flags |= RMS_NORM_WEIGHT_IN_ACT_POOL_BIT
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_BIAS_ADD_NCHW), InAOffset: inOffset, InBOffset: biasOffset,
		OutOffset: outOffset, DimM: intconv.To[int32](batch), DimN: intconv.To[int32](channels),
		DimK: intconv.To[int32](spatial), Flags: flags,
	})
	return b
}

// Slice appends the OP_SLICE micro-op: copies a sub-range out of a tensor.
func (b *ProgramBuilder) Slice(inOffset, outOffset uint64, outerDim, innerDim, sliceStart, sliceLen int) *ProgramBuilder {
	if sliceStart < 0 || sliceLen <= 0 || sliceStart+sliceLen > innerDim {
		b.err = fmt.Errorf("Slice: [%d,%d) out of range for innerDim=%d", sliceStart, sliceStart+sliceLen, innerDim)
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_SLICE), InAOffset: inOffset, OutOffset: outOffset,
		DimM: intconv.To[int32](outerDim), DimN: intconv.To[int32](innerDim), DimK: intconv.To[int32](sliceStart),
		Pad: [8]uint32{intconv.To[uint32](sliceLen)},
	})
	return b
}

// TransposePermute appends the OP_TRANSPOSE_PERMUTE micro-op: permutes the axes of a tensor.
func (b *ProgramBuilder) TransposePermute(inOffset, outOffset uint64, shape, perm []int) *ProgramBuilder {
	if len(shape) != len(perm) || len(shape) < 1 || len(shape) > 4 {
		b.err = fmt.Errorf("TransposePermute: shape/perm must be equal length in 1..4 (got %d/%d)", len(shape), len(perm))
		return b
	}
	var sh4 [4]int32
	var p4 [4]int
	offset := 4 - len(shape)
	for i := 0; i < offset; i++ {
		sh4[i], p4[i] = 1, i
	}
	seen := map[int]bool{}
	for i, s := range shape {
		if s <= 0 {
			b.err = fmt.Errorf("TransposePermute: shape[%d]=%d must be positive", i, s)
			return b
		}
		if perm[i] < 0 || perm[i] >= len(perm) || seen[perm[i]] {
			b.err = fmt.Errorf("TransposePermute: perm must be a permutation of 0..%d (bad entry %d at %d)", len(perm)-1, perm[i], i)
			return b
		}
		seen[perm[i]] = true
		sh4[offset+i] = intconv.To[int32](s)
		p4[offset+i] = perm[i] + offset
	}
	var flags uint32
	for i := 0; i < 4; i++ {
		flags |= uint32(p4[i]&0x3) << (uint(i) * 2)
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_TRANSPOSE_PERMUTE), InAOffset: inOffset, OutOffset: outOffset,
		DimM: sh4[0], DimN: sh4[1], DimK: sh4[2], Pad: [8]uint32{intconv.Wrap[uint32](sh4[3])},
		Flags: flags,
	})
	return b
}

// Hadamard appends the OP_HADAMARD micro-op: fast Walsh-Hadamard transform of every row.
func (b *ProgramBuilder) Hadamard(inOffset, outOffset uint64, rows, width, block int, flags uint32, signsOffset uint32, perm uint32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_HADAMARD), InAOffset: inOffset, OutOffset: outOffset,
		DimM: intconv.To[int32](rows), DimN: intconv.To[int32](width), DimK: intconv.To[int32](block), Flags: flags,
		Pad: [8]uint32{signsOffset, perm},
	})
	return b
}

// SoftmaxCausalBit selects the causally-masked softmax; rowOffset (the absolute
// position of this block's first row) travels in Pad[0].

// SoftmaxRows appends the OP_SOFTMAX_ROWS micro-op: softmax of every row.
func (b *ProgramBuilder) SoftmaxRows(inOffset, outOffset uint64, rows, cols int, scale float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_SOFTMAX_ROWS), InAOffset: inOffset, OutOffset: outOffset,
		DimM: intconv.To[int32](rows), DimN: intconv.To[int32](cols), ScalarParam1: scale,
	})
	return b
}

// SoftmaxRowsCausal appends the OP_SOFTMAX_ROWS micro-op: softmax of every row.
func (b *ProgramBuilder) SoftmaxRowsCausal(inOffset, outOffset uint64, rows, cols, rowOffset int, scale float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_SOFTMAX_ROWS), InAOffset: inOffset, OutOffset: outOffset,
		DimM: intconv.To[int32](rows), DimN: intconv.To[int32](cols), ScalarParam1: scale,
		Flags: SOFTMAX_CAUSAL_BIT, Pad: [8]uint32{intconv.To[uint32](rowOffset)},
	})
	return b
}

// ConvTranspose2D appends the OP_CONV_TRANSPOSE_2_D micro-op: transposed 2D convolution.
func (b *ProgramBuilder) ConvTranspose2D(inOffset, weightOffset, biasOffset, outOffset uint64,
	batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int, weightsInActPool bool) *ProgramBuilder {
	flags, ok := Conv2DPack(kH, kW, sH, sW, pH, pW)
	if !ok {
		b.err = fmt.Errorf("ConvTranspose2D: geometry out of range for the 4-bit packing "+
			"(kH=%d kW=%d sH=%d sW=%d pH=%d pW=%d, max %d each)", kH, kW, sH, sW, pH, pW, CONV_2D_PARAM_MAX)
		return b
	}
	if biasOffset == 0 {
		b.err = fmt.Errorf("ConvTranspose2D: biasOffset is required (point it at %d zeroed floats)", outChan)
		return b
	}
	if weightsInActPool {
		flags |= CONV_2_D_WEIGHTS_IN_ACT_POOL_BIT
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_CONV_TRANSPOSE_2_D), InAOffset: inOffset, InBOffset: weightOffset,
		AuxOffset: biasOffset, OutOffset: outOffset,
		DimM: intconv.To[int32](inChan), DimN: intconv.To[int32](inH), DimK: intconv.To[int32](inW),
		ScalarParam2: float32(outChan), Flags: flags, Pad: [8]uint32{intconv.To[uint32](batch)},
	})
	return b
}

// Pool2DIsMaxBit selects max-pooling over average-pooling. It sits clear of the
// packed geometry (bits 0..23) like Conv2D's own flags.

// Pool2D appends the OP_POOL_2_D micro-op: 2D pooling.
func (b *ProgramBuilder) Pool2D(inOffset, outOffset uint64,
	batch, channels, inH, inW, kH, kW, sH, sW, pH, pW int, isMax bool) *ProgramBuilder {
	flags, ok := Conv2DPack(kH, kW, sH, sW, pH, pW)
	if !ok {
		b.err = fmt.Errorf("Pool2D: geometry out of range for the 4-bit packing "+
			"(kH=%d kW=%d sH=%d sW=%d pH=%d pW=%d, max %d each)", kH, kW, sH, sW, pH, pW, CONV_2D_PARAM_MAX)
		return b
	}
	if isMax {
		flags |= POOL_2_D_IS_MAX_BIT
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_POOL_2_D), InAOffset: inOffset, OutOffset: outOffset,
		DimM: intconv.To[int32](channels), DimN: intconv.To[int32](inH), DimK: intconv.To[int32](inW),
		Flags: flags, Pad: [8]uint32{intconv.To[uint32](batch)},
	})
	return b
}

// LoRAGEMM multiplies activations by an fp32 matrix that lives in the LoRA pool
// (PlannedBuffers.LoRA), out[batchM, outDim] = in[batchM, inDim] . B^T with B stored
// [outDim, inDim] row-major at float offset bOffset. It is the building block of the
// low-rank branch y += B2 (B1 x): because the adapter matrices are plain buffer contents
// at fixed offsets, swapping or clearing an adapter is a memory upload and never
// recompiles a program. batchM == 1 compiles to the dense GEMV kernel, small batches to
// the batched dense GEMV, larger ones to the matrix-unit GEMM.
func (b *ProgramBuilder) LoRAGEMM(inOffset, bOffset, outOffset uint64, batchM, inDim, outDim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_DENSE_GEMM),
		InAOffset: inOffset,
		InBOffset: bOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](inDim),
		DimN:      intconv.To[int32](outDim),
		DimK:      intconv.To[int32](batchM),
		Flags:     uint32(QUANT_FP_32) | GEMM_B_IN_LORA_POOL_BIT,
	})
	return b
}

// FlashAttentionBatchedDecodeSplitRingSink is FlashAttentionBatchedDecodeSplitRing for an attention layer with a
// learned per-head sink: nHeads fp32 logits stored in the weights pool at sinkWeightOffset join each head's softmax
// denominator (and have no value). Models without a sink never call this, so their programs are unchanged.
func (b *ProgramBuilder) FlashAttentionBatchedDecodeSplitRingSink(qOffset, kCacheOffset, vCacheOffset, attnOutOffset, partialsOffset uint64, batch, nHeads, nKVHeads, headDim int, scale, softcap float32, windowSize, ringSlots int, sinkWeightOffset uint64) *ProgramBuilder {
	n := len(b.bytecode)
	b.FlashAttentionBatchedDecodeSplitRing(qOffset, kCacheOffset, vCacheOffset, attnOutOffset, partialsOffset, batch, nHeads, nKVHeads, headDim, scale, softcap, windowSize, ringSlots)
	for i := n; i < len(b.bytecode); i++ {
		b.bytecode[i].Flags |= FLASH_SINK_BIT
		b.bytecode[i].Pad[2] = intconv.Wrap[uint32](sinkWeightOffset)
		b.bytecode[i].Pad[3] = uint32(sinkWeightOffset >> 32)
	}
	return b
}
