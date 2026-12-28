package backend

const (
	NORM_TYPE_GEMMA    NormType = 0 // RMSNorm with the gain applied as (1 + w), as Gemma stores it
	NORM_TYPE_STANDARD NormType = 1 // RMSNorm with the gain applied as w
	NORM_TYPE_LAYER    NormType = 2 // LayerNorm: mean and variance, gain and bias
)

const (
	QUANT_Q_4_0       QuantType = iota // llama.cpp block_q4_0 weights, 18 B / 32
	QUANT_Q_8_0                        // llama.cpp block_q8_0 weights, 34 B / 32
	QUANT_FP_8                         // 8-bit float weights
	QUANT_FP_32                        // dense float32 weights
	QUANT_FP_16                        // dense float16 weights
	QUANT_TURBO_3_BIT                  // 3-bit Turbo weights
	QUANT_TURBO_4_BIT                  // 4-bit Turbo weights
	QUANT_UNKNOWN                      // the format could not be determined
	QUANT_Q_4_K       QuantType = 12   // llama.cpp block_q4_K weights, 144 B / 256
	QUANT_Q_5_K       QuantType = 13   // llama.cpp block_q5_K weights, 176 B / 256
	QUANT_Q_6_K       QuantType = 14   // llama.cpp block_q6_K weights, 210 B / 256
	QUANT_BF_16       QuantType = 30   // dense bfloat16 weights
	// QuantPQ2_0 is Prism's group-128 ternary/2-bit format (ggml type 142): per 128 weights one
	// fp16 scale then 128 2-bit codes, value = (code-1)*scale.
	QUANT_PQ_2_0 QuantType = 142 // Prism group-128 2-bit weights, fp16 scale + 128 codes
	QUANT_FP_4   QuantType = 31  // 4-bit float weights
	// QuantQ4_1 is ggml type 3 (block_q4_1: fp16 d, fp16 m, 16 nibble bytes per 32 values, w = d*q + m).
	// 3 is taken by QUANT_FP_32 in this enum, hence the distinct value.
	QUANT_Q_4_1 QuantType = 33 // block_q4_1 weights, 20 B / 32
	// QUANT_T_3_2 is TernaryNet's ternary format (their llama.cpp fork, ggml type 67): 512 weights in {-1, 0, 1} in 108
	// bytes, four 128-weight sub-blocks each scaled by T3_2Grid of its 8-bit code. It stores routed experts only.
	QUANT_T_3_2 QuantType = 67 // ternary weights, 108 B / 512
	// QUANT_P_5_1 is TernaryNet's five-level format (ggml type 64): 128 weights in {-2..2} times an fp16 scale in 40
	// bytes. It stores the routed experts the ternary format would lose too much on.
	QUANT_P_5_1 QuantType = 64 // five-level weights, 40 B / 128
	// QUANT_FP_8_B is FP8 (E4M3) with one fp32 scale in front of every 128 values, as the FP8 checkpoints of Hugging Face scale
	// their weights. It stores routed experts only.
	QUANT_FP_8_B QuantType = 65 // block-scaled FP8 weights, 132 B / 128
	// QUANT_MX_FP_4 is ggml type 39: 4-bit floats (E2M1) behind one shared exponent byte per 32 values. It stores routed
	// experts only.
	QUANT_MX_FP_4 QuantType = 39 // block-scaled 4-bit floats, 17 B / 32
)

type QuantType int

// NormType defines the normalization formulation.
type NormType int

// MathEngine defines the execution interface for linear algebra operations
// (primary Path A) and custom transformer components (supplemental Path B).
//
// It is composed from unexported per-domain interfaces (math_core.go,
// math_norm.go, math_attention.go, math_gemm.go, math_activation.go,
// math_elementwise.go, math_vision.go, math_audio.go, math_diffusion.go,
// math_sampling.go) purely for organization — every platform
// (cpu/cuda/rocm/metal/mock) still implements this one interface in full.
// See the gpuer restructure Tier 3a.
type MathEngine interface {
	coreOps
	normOps
	attentionOps
	gemmOps
	activationOps
	elementwiseOps
	visionOps
	audioOps
	diffusionOps
	samplingOps
	packedOps
	tableOps
	actOps
	stateOps
	lstmOps
}
