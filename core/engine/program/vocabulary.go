// Package program is the bytecode vocabulary CompileProgram (core/engine/compile)
// and Graph (core/engine/graph) both operate on: the opcode enumeration, the
// quantization/RoPE types, the runtime-state layout, and VMMicroOp itself.
// Split out of core/engine/vmRunner.go and engine/programBuilder.go so those two
// packages (and engine's own top-level VMRunner) can share it without a
// cyclic import -- see the gpuer restructure "compile/graph/kvcache
// subpackages" round.
package program

const (
	OP_HALT VMOpCode = 0 // ends the program
	// Normalizations
	OP_RMS_NORM   VMOpCode = 1 // RMS normalisation of every row
	OP_LAYER_NORM VMOpCode = 2 // LayerNorm of every row (gain and bias)
	OP_QK_NORM    VMOpCode = 3 // per-head RMS normalisation of Q and K
	// RoPE & KV-Cache
	OP_RO_PE_ROTATE VMOpCode = 4 // rotary position embedding of Q and K
	OP_KV_STORE     VMOpCode = 5 // writes the new K/V rows into the cache
	// Opcodes 6-8 (OpAttnQKSoftcap, OpSoftmax, OpAttnVAccum) were the
	// pre-flash-attention three-stage attention pipeline (score, softmax,
	// weighted-V-accumulate as separate dispatches). Fully superseded by
	// OpFlashAttention (35) once fused flash attention landed — removed
	// (along with their ProgramBuilder methods and their on-GPU dispatch
	// entries, which had already been dropped) since neither had any caller
	// left anywhere in the tree. Values 6-8 are intentionally left unused
	// rather than recycled, so old bytecode/dumps referencing them fail
	// loudly instead of silently reinterpreting as a different op.
	// Elementwise & Activations
	OP_GE_GLU  VMOpCode = 9  // GELU-gated linear unit over a gate/up pair
	OP_SWI_GLU VMOpCode = 10 // SiLU-gated linear unit over a gate/up pair
	// Opcode 11 (OpSparseSwiGLU) was removed in the Round 4 kernel audit —
	// zero callers, and no sparse/MoE model is wired up. See opcode 21 below
	// for the same treatment.
	OP_GELU    VMOpCode = 12 // GELU activation
	OP_SI_LU   VMOpCode = 13 // SiLU activation
	OP_RE_LU   VMOpCode = 14 // ReLU activation
	OP_SIGMOID VMOpCode = 15 // sigmoid activation
	OP_SOFTCAP VMOpCode = 16 // tanh soft cap of the logits
	// GEMV
	OP_DENSE_GEMV VMOpCode = 17 // GEMV against fp32 weights
	OP_Q_4_KGEMV  VMOpCode = 18 // GEMV against q4_K weights
	// Opcodes 19 (OpLowRankPredict) and 20 (OpSparseGEMV) were removed in the
	// Round 4 kernel audit: zero callers, and low_rank_predict_kernel ran its
	// entire computation on a single thread (grid = tg = {1,1,1}), which would
	// have been a trap for anyone who eventually wired sparsity up.
	// PLE & Residuals
	// Opcode 21 (formerly OpPLEHighway) had an exported ProgramBuilder emitter
	// but its only Metal backing, mg_ple_highway, was an empty function body
	// — any program using it would silently no-op instead of computing
	// anything. Removed (see the repo cleanup pass); value
	// intentionally retired rather than recycled, same convention as 6-8
	// above.
	OP_ADD_RESIDUAL VMOpCode = 22 // adds the residual branch back
	// Control Flow, Sampling & Advanced Optimizations
	OP_GRID_SYNC VMOpCode = 23 // barrier between the dispatches before and after it
	// Opcode 24 (formerly OpLMHeadSample) was the single-sequence,
	// non-batched LM-head sampling op — BuildGemma4ELayered's headVocab tail
	// param was its only production wiring, and headVocab is always 0 in
	// production (batched.go), so it had zero live callers. Removed as dead
	// code (kernel-cleanup-consolidation); OpLMHeadSampleBatched is the only
	// production GPU-resident LM-head sampling path now. Value intentionally
	// retired rather than recycled -- same convention as 6-8, 11, 19-21,
	// 25-28 above.
	// Opcodes 25-28 (OpAltUpUpdate, OpLatentAttention, OpSpeculativeVerify,
	// OpJacobiStep) were removed: none had a ProgramBuilder emitter, so no
	// program could ever construct one, and none had a caller anywhere in the
	// tree. 27/28's Metal backing (mg_speculative_verify, mg_jacobi_shift) had
	// already been deleted in the round-88 jacobi-kernel removal; 26 never
	// had any; and 25's only backing, mg_altup_update (nn.metal), was itself
	// never dispatched and is deleted with them. Values intentionally retired
	// rather than recycled -- same convention as 6-8, 11, 19-21 above, so old
	// bytecode or dumps referencing them fail loudly instead of silently
	// reinterpreting as a different op.
	// Diffusion, UNet & DiT
	OP_GROUP_NORM   VMOpCode = 29 // GroupNorm over the channel groups
	OP_CFG_GUIDANCE VMOpCode = 31 // classifier-free guidance of the two branches
	// Opcode 32 (OpDiffusionStep) retired with 25-28 above: no emitter, no
	// caller, and no Metal backing ever existed for it. The actual denoising
	// step is OpComputeEulerSchedule (42) plus the scheduler's own kernels.
	OP_CONV_2_D               VMOpCode = 33 // 2D convolution
	OP_UPSAMPLE_2_D           VMOpCode = 34 // nearest-neighbour 2D upsampling
	OP_FLASH_ATTENTION        VMOpCode = 35 // fused flash attention over the KV cache
	OP_Q_6_KGEMV              VMOpCode = 36 // GEMV against q6_K weights
	OP_ELEMENTWISE_MUL        VMOpCode = 37 // element-wise product
	OP_QUICK_GELU             VMOpCode = 38 // quick GELU activation (x * sigmoid(1.702 x))
	OP_RE_GLU                 VMOpCode = 39 // ReLU-gated linear unit over a gate/up pair
	OP_PLE_UPDATE             VMOpCode = 40 // per-layer-embedding update
	OP_SCALE                  VMOpCode = 41 // scales every element by a constant
	OP_COMPUTE_EULER_SCHEDULE VMOpCode = 42 // builds the Euler sigma schedule on the device
	OP_Q_4_KGEMM              VMOpCode = 44 // GEMM against q4_K weights
	OP_Q_6_KGEMM              VMOpCode = 45 // GEMM against q6_K weights
	OP_DENSE_GEMM             VMOpCode = 46 // GEMM against fp32 weights
	// Opcodes 43 (OpAdvancePos) and 47 (OpLMHeadSampleBatched) were the GPU-resident
	// decode loop's tail; removed with the single-dispatch folded decode, values
	// retired rather than recycled.
	// Gated DeltaNet (Qwen3.5 "qwen35" hybrid linear-attention architecture)
	// -- see gpuer/platform/metal/math/shaders/deltanet.metal and
	// modelrunner/modalities/llm/graphs/qwen35.go. Purely additive: no
	// existing op, kernel, or graph builder is touched by these three.
	OP_CAUSAL_CONV_1_D_SI_LU VMOpCode = 48 // causal depthwise 1D convolution with SiLU
	OP_L_2_NORM_QK           VMOpCode = 49 // L2 normalisation of Q and K
	OP_GATED_DELTA_RULE      VMOpCode = 50 // gated delta rule recurrence of DeltaNet
	OP_DEINTERLEAVE_HALVES   VMOpCode = 51 // splits an interleaved pair of halves apart
	OP_DEINTERLEAVE_QKV      VMOpCode = 52 // splits a fused QKV projection into Q, K and V
	// OpAddBias adds a per-column bias vector to a [rows, cols] activation,
	// broadcasting it across rows. Architectures whose Q/K/V (or FFN)
	// projections carry a bias term need it -- Qwen2 / Qwen2.5 and the
	// Qwen2.5-VL vision tower, where every attention projection is
	// `x @ W.T + b`. LLaMA, Mistral, Gemma and Qwen3 have no such bias, which
	// is why nothing needed this op before.
	//
	// Dropping the bias does not crash and does not obviously misbehave at load
	// time: it produces fluent-looking but wrong logits. See
	// modelrunner/graph/blocks LayerConfig.HasQKVBias, which gates it.
	OP_ADD_BIAS VMOpCode = 53 // adds a per-column bias
	// OpMRoPERotate applies Qwen2-VL/Qwen2.5-VL's multimodal RoPE (M-RoPE) to
	// Q/K: standard rotate_half (NeoX) pairing, but the frequency for pair i
	// (i in [0, headDim/2)) comes from whichever of a token's THREE position
	// coordinates (temporal, height, width) the model's rope.dimension_sections
	// config (e.g. [16,24,24] for olmOCR-2/Qwen2.5-VL-7B) assigns to i's
	// section -- see modelrunner/modalities/vlm/mrope.go for how those three
	// per-token positions are computed, and gpuer/platform/metal/math/shaders/
	// rope.metal's mg_mrope_rotate_op for the exact derivation from
	// transformers' apply_multimodal_rotary_pos_emb, which this was verified
	// against element-for-element.
	//
	// Text-only input degenerates to plain 1-D RoPE (all three coordinates
	// equal for every token, so the section split is invisible) -- which is
	// why this op only needs to run during an image-bearing PREFILL: once
	// past the image, every later token (including every decoded one) has
	// three equal coordinates and the existing scalar-position RoPENeoX path
	// already computes the identical rotation, just faster (see
	// MRoPEPositions.NextDecodePosition's doc comment in mrope.go).
	OP_M_RO_PE_ROTATE VMOpCode = 54 // multimodal rotary position embedding (per-axis sections)
	// --- Tensor-plumbing ops (55-58) ---------------------------------------
	//
	// These have had working Metal kernels and MathEngine methods since the
	// vision/diffusion work, but no opcode: the diffusion modality dispatched
	// them imperatively, which is the reason it is the one modality that cannot
	// run on the ICB. Adding the opcodes (plus emitters and ICB cases) makes a
	// U-Net expressible as a KernelProgram.
	OP_ELEMENTWISE_ADD VMOpCode = 55 // element-wise sum
	OP_CLAMP           VMOpCode = 56 // clamps every element into a range
	OP_BIAS_ADD_NCHW   VMOpCode = 57 // adds a per-channel bias to an NCHW tensor
	OP_SLICE           VMOpCode = 58 // copies a sub-range out of a tensor
	// --- Vision / U-Net layout + pooling ops (59-62) ------------------------
	OP_TRANSPOSE_PERMUTE  VMOpCode = 59 // permutes the axes of a tensor
	OP_SOFTMAX_ROWS       VMOpCode = 60 // softmax of every row
	OP_CONV_TRANSPOSE_2_D VMOpCode = 61 // transposed 2D convolution
	OP_POOL_2_D           VMOpCode = 62 // 2D pooling
	// OpCFGRescale is the second half of classifier-free guidance with
	// stddev rescaling: after OpCFGGuidance has combined the two branches, it
	// rescales the result toward the conditional branch's standard deviation.
	// Separate from OpCFGGuidance because the rescale is optional (rescale
	// factor 0 skips it) and because it is a single-threadgroup reduction,
	// not an elementwise pass.
	OP_CFG_RESCALE VMOpCode = 63 // rescales the guided branch to the conditional norm
	// OpConcatDualEmb concatenates two per-token embedding tensors along the
	// feature dimension: out[t, 0:dim1] = a[t], out[t, dim1:dim1+dim2] = b[t].
	// SDXL's text conditioning is two CLIP encoders' outputs joined this way.
	// DimM = contextLen, DimN = dim1, DimK = dim2.
	OP_CONCAT_DUAL_EMB VMOpCode = 64 // concatenates the two embedding streams
	// OpHadamard applies the blockwise normalized Walsh-Hadamard transform Prism's Hadamard-folded
	// ternary checkpoints need on the activation side of a matmul (see hadamard.hip):
	// out[r] = H_block (signs .* perm(in[r])), per DimK-wide block, one row per token.
	// InAOffset=in, OutOffset=out (may alias in when there is no permutation), DimM=rows,
	// DimN=width, DimK=block, Flags&HadamardSignsBefore/After select where the sign vector
	// (PlannedBuffers.HadamardSigns, float offset Pad[0], one entry per feature) is applied,
	// Pad[1] = packed grouped-value-head permutation (hd | nk<<12 | rep<<22, 0 = none).
	OP_HADAMARD           VMOpCode    = 66        // fast Walsh-Hadamard transform of every row
	HADAMARD_SIGNS_BEFORE             = uint32(1) // apply the sign vector before the transform
	HADAMARD_SIGNS_AFTER              = uint32(2) // apply the sign vector after the transform
	QUANT_FP_32           VMQuantType = 0         // dense float32 weights
	QUANT_FP_16           VMQuantType = 1         // dense float16 weights
	QUANT_Q_4_K           VMQuantType = 2         // llama.cpp q4_K blocks
	QUANT_Q_8_0           VMQuantType = 3         // llama.cpp q8_0 blocks
	QUANT_Q_6_K           VMQuantType = 4         // llama.cpp q6_K blocks
	QUANT_BF_16           VMQuantType = 5         // dense bfloat16 weights
	QUANT_Q_5_K           VMQuantType = 6         // llama.cpp q5_K blocks
	// QuantQ4_0: legacy 4-bit (block_q4_0, 18 B / 32). Only the ICB batched
	// GEMV path (q4_0_gemv[_batched]_kernel) consumes it — the deleted on-GPU
	// interpreter never had a q4_0 branch, so it must not reach that path.
	QUANT_Q_4_0 VMQuantType = 7 // llama.cpp q4_0 blocks
	// QuantPQ2_0: Prism ternary g128 (block_pq2_0, 34 B / 128: half scale | 32 B of 2-bit codes,
	// w = (code-1)*scale). The GEMM kernels address it as quantType 8.
	QUANT_PQ_2_0 VMQuantType = 8 // product-quantised 2-bit blocks
	// QuantQ4_1: block_q4_1 (fp16 d, fp16 m, 16 nibble bytes = 20 B / 32, w = d*q + m). GEMM quantType 9.
	QUANT_Q_4_1 VMQuantType = 9 // llama.cpp q4_1 blocks
	// QUANT_MOE_TIER: routed experts in tiered units (backend.MoETierUnit), each matrix t3_2 or p5_1 as the unit's
	// header says. Only OP_MOE_GATE_UP and OP_MOE_DOWN take it.
	QUANT_MOE_TIER VMQuantType = 10 // tiered expert units (t3_2 and p5_1)
	// QUANT_P_5_1, QUANT_FP_8_B and QUANT_MX_FP_4 are formats of plain expert units (backend.MoEFormats); only the expert ops
	// take them.
	QUANT_P_5_1   VMQuantType = 11 // five-level blocks
	QUANT_FP_8_B  VMQuantType = 12 // block-scaled FP8
	QUANT_MX_FP_4 VMQuantType = 13 // block-scaled 4-bit floats
	// RoPEInterleaved pairs adjacent dimensions (x_2i, x_2i+1). Used in LLaMA 1/2/3, Mistral, Mixtral, Qwen 1/2, DeepSeek V2/V3.
	RO_PE_INTERLEAVED RoPEMode = 0 // pairs the neighbouring elements of a head (GPT-NeoX off)
	// RoPENeoX splits vector into halves [0..d/2-1] and [d/2..d-1] pairing (x_i, x_{i+d/2}). Used in Gemma 1/2/4, GPT-NeoX, StableLM, StarCoder, ChatGLM.
	RO_PE_NEO_X RoPEMode = 1 // pairs an element with the one half a head away
	// RoPE2DSpatial splits head into 2D spatial grid coordinates (y, x). Used in Vision & Diffusion models (Qwen2-VL, InternVL, Pixtral, FLUX.1, SD3).
	RO_PE_2_D_SPATIAL RoPEMode = 2 // two spatial axes, each over half of the head
	// RoPELeading rotates the first RotaryDim dims of a head as if they were a head of their own: it pairs (x_i, x_{i+RotaryDim/2}),
	// where RoPENeoX pairs (x_i, x_{i+d/2}) whatever RotaryDim is. Partial rotary of the Qwen 3.5 and 4 families; both are the
	// same rotation when RotaryDim is the whole head.
	RO_PE_LEADING RoPEMode = 3 // pairs an element with the one half of the rotated dims away
)

// ==============================================================================
// 1. OPCODE ENUMERATION & QUANTIZATION TYPES (Go Binding)
// ==============================================================================

type VMOpCode uint32

// Flags for OpHadamard.

type VMQuantType uint32

// RoPEMode specifies the exact mathematical coordinate & rotation scheme.
type RoPEMode uint32

// RoPEConfig provides fine-grained control over RoPE rotation parameters.
type RoPEConfig struct {
	Mode      RoPEMode
	ThetaBase float32 // Base angle frequency (e.g. 10,000 for SWA, 1,000,000 for Global/LLaMA-3)
	RotaryDim int     // Number of rotated dimensions (0 = full headDim, >0 = partial rotary like 64 in Phi-2/3)
	Scale     float32 // Context extension scale (e.g. 1.0 or 4.0 for YaRN)
	SpatialH  int     // Spatial grid height for 2D RoPE
	SpatialW  int     // Spatial grid width for 2D RoPE

	// FuseKCache (RoPENeoX mode only; mutually exclusive with RoPE2DSpatial's
	// use of the same AuxOffset slot — never set both): write K's rotated
	// value straight into the KV cache at KCacheOffset instead of back into
	// the scratch buffer, skipping a separate OP_KV_STORE op + grid_barrier.
	// Only correct for the single-position decode path where nothing else
	// reads the scratch K buffer after RoPE (batchSize<=1, !isSharedKV — see
	// BuildAttentionBlock, the only caller that sets this). Caller must also
	// skip its own KVStore call for K when this is set.
	FuseKCache   bool
	KCacheOffset uint64
	WindowSize   int  // sliding-window size, 0 = none/global attention
	Circular     bool // true = circular SWA ring buffer, false = linear

	// BatchedDecode: non-fused RoPE for batched decode — the ActiveBatchSize
	// query/key rows are B independent sequences all at the SAME position
	// (state tokenPos), not M consecutive positions of one sequence. Mutually
	// exclusive with FuseKCache (batched decode uses a separate KVStore).
	BatchedDecode bool

	// AxisPairs (RoPELeading only): non-zero rotates by three-axis positions (T, H, W) from PlannedBuffers.MRoPEPositions
	// (QSAGroupKey: MRoPEBlockPositions) instead of the one position of a row: the frequencies of the T and the H axis, W has the rest of RotaryDim/2. The
	// axes take turns over the frequencies (T H W T H W ...) until H and W have theirs; MRoPE deals them out in contiguous
	// sections instead. AxisRows is the row count of the dispatch, the length of one axis in the position buffer.
	AxisPairs [2]int
	AxisRows  int
}

// ==============================================================================
// 2. 64-BYTE ALIGNED DATA STRUCTURES
// ==============================================================================

// VMRuntimeState is 64 bytes, and several surviving kernels read its fields
// as raw words at fixed byte offsets (tokenPos/maxSeqLen at words 0-1,
// activeBatchSize at word 3, sampledToken at word 10 -- see e.g.
// attention.metal's "read LIVE from VMRuntimeState" comments), so its Go
// layout is still load-bearing even though no Metal source declares a
// matching named struct any more.
type VMRuntimeState struct {
	TokenPos int32
	// MaxSeqLen is the KV slots per head the pool was sized with: a K or V
	// value lives at (head*MaxSeqLen + slot)*headDim + dim. The caller sizes
	// the pool with the same number, because past it a non-circular KV store
	// is skipped, not reported, and the sliding window relies on that.
	MaxSeqLen       int32
	PrefillLength   int32
	ActiveBatchSize int32
	EOSTokenID      int32
	TokensGenerated int32
	MaxTokensToGen  int32
	VocabSize       uint32
	Temperature     float32
	EmbeddingScale  float32
	SampledToken    int32
	Pad             [5]uint32
}

// VMMicroOp is a host-side instruction: CompileProgram reads its fields
// by name to build a concrete dispatch, and nothing on the GPU ever sees its
// raw byte layout (the on-GPU bytecode interpreter that once needed this
// struct to also exist in Metal source, byte-for-byte, is gone). Its five
// *Offset fields are byte/float offsets into a shared pool
// (activation scratch, weights, KV cache, DeltaNet state, ...). They were
// uint32 (a hard ~4.295GB addressing ceiling from any one bound base
// pointer) until a real model's 14GB+ resident weights buffer overflowed it
// at layer 17, silently misdirecting that layer to read another layer's
// weight bytes (wrapped offset) and cascading into NaN. Widened to uint64
// throughout: this struct, every ProgramBuilder method that builds one, and
// every icb_compile.go case that reads one. 80 bytes (was 64) -- the five
// uint64 fields are grouped first so the struct needs no manual padding
// (Go/Metal both naturally align a struct's size to its widest member).
type VMMicroOp struct {
	InAOffset    uint64
	InBOffset    uint64
	OutOffset    uint64
	AuxOffset    uint64
	IndexOffset  uint64
	OpCode       uint32
	DimM         int32
	DimN         int32
	DimK         int32
	ScalarParam1 float32
	ScalarParam2 float32
	ScalarParam3 float32
	ScalarParam4 float32
	Flags        uint32
	// Pad[0]: batch scalar for a couple of ops (see kernel_builder.go's "B
	// travels in VMMicroOp.Pad[0]" comment) -- NOT related to the offset
	// widening above. Do not confuse with VMRuntimeState.Pad (a different,
	// unrelated struct with its own 3-word Pad array).
	Pad [8]uint32
}
