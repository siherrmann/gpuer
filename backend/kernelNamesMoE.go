package backend

// kernelNamesMoE.go: the routed-expert product kernels over plain expert units, one per product, weight format and
// form. A plain unit is an expert's matrices back to back: gate, up and down, or up and down for experts without a
// gate. A product is the decode form unless it carries _wmma_, the prefill form on matrix units. The kernels of the tiered units
// (MoETierUnit) are named without a variant for t3_2 and p5_1, which is why the plain p5_1 kernels say plain.

const (
	// KERNEL_MOE_GATE_UP_Q4_0 routed-expert q4_0 gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_Q4_0 KernelName = "moe_gate_up_q4_0_kernel"
	// KERNEL_MOE_GATE_UP_Q8_0 routed-expert q8_0 gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_Q8_0 KernelName = "moe_gate_up_q8_0_kernel"
	// KERNEL_MOE_GATE_UP_Q4_K routed-expert q4_K gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_Q4_K KernelName = "moe_gate_up_q4_K_kernel"
	// KERNEL_MOE_GATE_UP_Q5_K routed-expert q5_K gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_Q5_K KernelName = "moe_gate_up_q5_K_kernel"
	// KERNEL_MOE_GATE_UP_Q6_K routed-expert q6_K gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_Q6_K KernelName = "moe_gate_up_q6_K_kernel"
	// KERNEL_MOE_GATE_UP_PQ2_0 routed-expert pq2_0 gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_PQ2_0 KernelName = "moe_gate_up_pq2_0_kernel"
	// KERNEL_MOE_GATE_UP_PLAIN_P5_1 routed-expert p5_1 gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_PLAIN_P5_1 KernelName = "moe_gate_up_plain_p5_1_kernel"
	// KERNEL_MOE_GATE_UP_FP8B routed-expert fp8b gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_FP8B KernelName = "moe_gate_up_fp8b_kernel"
	// KERNEL_MOE_GATE_UP_MXFP4 routed-expert mxfp4 gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_MXFP4 KernelName = "moe_gate_up_mxfp4_kernel"
	// KERNEL_MOE_GATE_UP_F16 routed-expert f16 gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_F16 KernelName = "moe_gate_up_f16_kernel"
	// KERNEL_MOE_GATE_UP_BF16 routed-expert bf16 gate and up GEMVs with SwiGLU.
	KERNEL_MOE_GATE_UP_BF16 KernelName = "moe_gate_up_bf16_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_Q4_0 moe_gate_up_q4_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_Q4_0 KernelName = "moe_gate_up_wmma_q4_0_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_Q8_0 moe_gate_up_q8_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_Q8_0 KernelName = "moe_gate_up_wmma_q8_0_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_Q4_K moe_gate_up_q4_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_Q4_K KernelName = "moe_gate_up_wmma_q4_K_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_Q5_K moe_gate_up_q5_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_Q5_K KernelName = "moe_gate_up_wmma_q5_K_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_Q6_K moe_gate_up_q6_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_Q6_K KernelName = "moe_gate_up_wmma_q6_K_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_PQ2_0 moe_gate_up_pq2_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_PQ2_0 KernelName = "moe_gate_up_wmma_pq2_0_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_PLAIN_P5_1 moe_gate_up_plain_p5_1_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_PLAIN_P5_1 KernelName = "moe_gate_up_wmma_plain_p5_1_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_FP8B moe_gate_up_fp8b_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_FP8B KernelName = "moe_gate_up_wmma_fp8b_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_MXFP4 moe_gate_up_mxfp4_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_MXFP4 KernelName = "moe_gate_up_wmma_mxfp4_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_F16 moe_gate_up_f16_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_F16 KernelName = "moe_gate_up_wmma_f16_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_BF16 moe_gate_up_bf16_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_WMMA_BF16 KernelName = "moe_gate_up_wmma_bf16_kernel"
	// KERNEL_MOE_GATE_UP_SITU_Q4_0 routed-expert q4_0 gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_Q4_0 KernelName = "moe_gate_up_situ_q4_0_kernel"
	// KERNEL_MOE_GATE_UP_SITU_Q8_0 routed-expert q8_0 gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_Q8_0 KernelName = "moe_gate_up_situ_q8_0_kernel"
	// KERNEL_MOE_GATE_UP_SITU_Q4_K routed-expert q4_K gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_Q4_K KernelName = "moe_gate_up_situ_q4_K_kernel"
	// KERNEL_MOE_GATE_UP_SITU_Q5_K routed-expert q5_K gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_Q5_K KernelName = "moe_gate_up_situ_q5_K_kernel"
	// KERNEL_MOE_GATE_UP_SITU_Q6_K routed-expert q6_K gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_Q6_K KernelName = "moe_gate_up_situ_q6_K_kernel"
	// KERNEL_MOE_GATE_UP_SITU_PQ2_0 routed-expert pq2_0 gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_PQ2_0 KernelName = "moe_gate_up_situ_pq2_0_kernel"
	// KERNEL_MOE_GATE_UP_SITU_PLAIN_P5_1 routed-expert p5_1 gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_PLAIN_P5_1 KernelName = "moe_gate_up_situ_plain_p5_1_kernel"
	// KERNEL_MOE_GATE_UP_SITU_FP8B routed-expert fp8b gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_FP8B KernelName = "moe_gate_up_situ_fp8b_kernel"
	// KERNEL_MOE_GATE_UP_SITU_MXFP4 routed-expert mxfp4 gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_MXFP4 KernelName = "moe_gate_up_situ_mxfp4_kernel"
	// KERNEL_MOE_GATE_UP_SITU_F16 routed-expert f16 gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_F16 KernelName = "moe_gate_up_situ_f16_kernel"
	// KERNEL_MOE_GATE_UP_SITU_BF16 routed-expert bf16 gate and up GEMVs with the SiTU activation.
	KERNEL_MOE_GATE_UP_SITU_BF16 KernelName = "moe_gate_up_situ_bf16_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_Q4_0 moe_gate_up_situ_q4_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_Q4_0 KernelName = "moe_gate_up_situ_wmma_q4_0_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_Q8_0 moe_gate_up_situ_q8_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_Q8_0 KernelName = "moe_gate_up_situ_wmma_q8_0_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_Q4_K moe_gate_up_situ_q4_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_Q4_K KernelName = "moe_gate_up_situ_wmma_q4_K_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_Q5_K moe_gate_up_situ_q5_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_Q5_K KernelName = "moe_gate_up_situ_wmma_q5_K_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_Q6_K moe_gate_up_situ_q6_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_Q6_K KernelName = "moe_gate_up_situ_wmma_q6_K_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_PQ2_0 moe_gate_up_situ_pq2_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_PQ2_0 KernelName = "moe_gate_up_situ_wmma_pq2_0_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_PLAIN_P5_1 moe_gate_up_situ_plain_p5_1_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_PLAIN_P5_1 KernelName = "moe_gate_up_situ_wmma_plain_p5_1_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_FP8B moe_gate_up_situ_fp8b_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_FP8B KernelName = "moe_gate_up_situ_wmma_fp8b_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_MXFP4 moe_gate_up_situ_mxfp4_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_MXFP4 KernelName = "moe_gate_up_situ_wmma_mxfp4_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_F16 moe_gate_up_situ_f16_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_F16 KernelName = "moe_gate_up_situ_wmma_f16_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_BF16 moe_gate_up_situ_bf16_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_GATE_UP_SITU_WMMA_BF16 KernelName = "moe_gate_up_situ_wmma_bf16_kernel"
	// KERNEL_MOE_UP_Q4_0 routed-expert q4_0 up GEMV of experts without a gate.
	KERNEL_MOE_UP_Q4_0 KernelName = "moe_up_q4_0_kernel"
	// KERNEL_MOE_UP_Q4_1 routed-expert q4_1 up GEMV of experts without a gate.
	KERNEL_MOE_UP_Q4_1 KernelName = "moe_up_q4_1_kernel"
	// KERNEL_MOE_UP_Q8_0 routed-expert q8_0 up GEMV of experts without a gate.
	KERNEL_MOE_UP_Q8_0 KernelName = "moe_up_q8_0_kernel"
	// KERNEL_MOE_UP_Q4_K routed-expert q4_K up GEMV of experts without a gate.
	KERNEL_MOE_UP_Q4_K KernelName = "moe_up_q4_K_kernel"
	// KERNEL_MOE_UP_Q5_K routed-expert q5_K up GEMV of experts without a gate.
	KERNEL_MOE_UP_Q5_K KernelName = "moe_up_q5_K_kernel"
	// KERNEL_MOE_UP_Q6_K routed-expert q6_K up GEMV of experts without a gate.
	KERNEL_MOE_UP_Q6_K KernelName = "moe_up_q6_K_kernel"
	// KERNEL_MOE_UP_PQ2_0 routed-expert pq2_0 up GEMV of experts without a gate.
	KERNEL_MOE_UP_PQ2_0 KernelName = "moe_up_pq2_0_kernel"
	// KERNEL_MOE_UP_PLAIN_P5_1 routed-expert p5_1 up GEMV of experts without a gate.
	KERNEL_MOE_UP_PLAIN_P5_1 KernelName = "moe_up_plain_p5_1_kernel"
	// KERNEL_MOE_UP_FP8B routed-expert fp8b up GEMV of experts without a gate.
	KERNEL_MOE_UP_FP8B KernelName = "moe_up_fp8b_kernel"
	// KERNEL_MOE_UP_MXFP4 routed-expert mxfp4 up GEMV of experts without a gate.
	KERNEL_MOE_UP_MXFP4 KernelName = "moe_up_mxfp4_kernel"
	// KERNEL_MOE_UP_F16 routed-expert f16 up GEMV of experts without a gate.
	KERNEL_MOE_UP_F16 KernelName = "moe_up_f16_kernel"
	// KERNEL_MOE_UP_BF16 routed-expert bf16 up GEMV of experts without a gate.
	KERNEL_MOE_UP_BF16 KernelName = "moe_up_bf16_kernel"
	// KERNEL_MOE_UP_WMMA_Q4_0 moe_up_q4_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_Q4_0 KernelName = "moe_up_wmma_q4_0_kernel"
	// KERNEL_MOE_UP_WMMA_Q4_1 moe_up_q4_1_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_Q4_1 KernelName = "moe_up_wmma_q4_1_kernel"
	// KERNEL_MOE_UP_WMMA_Q8_0 moe_up_q8_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_Q8_0 KernelName = "moe_up_wmma_q8_0_kernel"
	// KERNEL_MOE_UP_WMMA_Q4_K moe_up_q4_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_Q4_K KernelName = "moe_up_wmma_q4_K_kernel"
	// KERNEL_MOE_UP_WMMA_Q5_K moe_up_q5_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_Q5_K KernelName = "moe_up_wmma_q5_K_kernel"
	// KERNEL_MOE_UP_WMMA_Q6_K moe_up_q6_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_Q6_K KernelName = "moe_up_wmma_q6_K_kernel"
	// KERNEL_MOE_UP_WMMA_PQ2_0 moe_up_pq2_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_PQ2_0 KernelName = "moe_up_wmma_pq2_0_kernel"
	// KERNEL_MOE_UP_WMMA_PLAIN_P5_1 moe_up_plain_p5_1_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_PLAIN_P5_1 KernelName = "moe_up_wmma_plain_p5_1_kernel"
	// KERNEL_MOE_UP_WMMA_FP8B moe_up_fp8b_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_FP8B KernelName = "moe_up_wmma_fp8b_kernel"
	// KERNEL_MOE_UP_WMMA_MXFP4 moe_up_mxfp4_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_MXFP4 KernelName = "moe_up_wmma_mxfp4_kernel"
	// KERNEL_MOE_UP_WMMA_F16 moe_up_f16_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_F16 KernelName = "moe_up_wmma_f16_kernel"
	// KERNEL_MOE_UP_WMMA_BF16 moe_up_bf16_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_UP_WMMA_BF16 KernelName = "moe_up_wmma_bf16_kernel"
	// KERNEL_MOE_DOWN_Q4_0 routed-expert q4_0 down GEMV.
	KERNEL_MOE_DOWN_Q4_0 KernelName = "moe_down_q4_0_kernel"
	// KERNEL_MOE_DOWN_Q8_0 routed-expert q8_0 down GEMV.
	KERNEL_MOE_DOWN_Q8_0 KernelName = "moe_down_q8_0_kernel"
	// KERNEL_MOE_DOWN_Q4_K routed-expert q4_K down GEMV.
	KERNEL_MOE_DOWN_Q4_K KernelName = "moe_down_q4_K_kernel"
	// KERNEL_MOE_DOWN_Q5_K routed-expert q5_K down GEMV.
	KERNEL_MOE_DOWN_Q5_K KernelName = "moe_down_q5_K_kernel"
	// KERNEL_MOE_DOWN_Q6_K routed-expert q6_K down GEMV.
	KERNEL_MOE_DOWN_Q6_K KernelName = "moe_down_q6_K_kernel"
	// KERNEL_MOE_DOWN_PQ2_0 routed-expert pq2_0 down GEMV.
	KERNEL_MOE_DOWN_PQ2_0 KernelName = "moe_down_pq2_0_kernel"
	// KERNEL_MOE_DOWN_PLAIN_P5_1 routed-expert p5_1 down GEMV.
	KERNEL_MOE_DOWN_PLAIN_P5_1 KernelName = "moe_down_plain_p5_1_kernel"
	// KERNEL_MOE_DOWN_FP8B routed-expert fp8b down GEMV.
	KERNEL_MOE_DOWN_FP8B KernelName = "moe_down_fp8b_kernel"
	// KERNEL_MOE_DOWN_MXFP4 routed-expert mxfp4 down GEMV.
	KERNEL_MOE_DOWN_MXFP4 KernelName = "moe_down_mxfp4_kernel"
	// KERNEL_MOE_DOWN_F16 routed-expert f16 down GEMV.
	KERNEL_MOE_DOWN_F16 KernelName = "moe_down_f16_kernel"
	// KERNEL_MOE_DOWN_BF16 routed-expert bf16 down GEMV.
	KERNEL_MOE_DOWN_BF16 KernelName = "moe_down_bf16_kernel"
	// KERNEL_MOE_DOWN_WMMA_Q4_0 moe_down_q4_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_Q4_0 KernelName = "moe_down_wmma_q4_0_kernel"
	// KERNEL_MOE_DOWN_WMMA_Q8_0 moe_down_q8_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_Q8_0 KernelName = "moe_down_wmma_q8_0_kernel"
	// KERNEL_MOE_DOWN_WMMA_Q4_K moe_down_q4_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_Q4_K KernelName = "moe_down_wmma_q4_K_kernel"
	// KERNEL_MOE_DOWN_WMMA_Q5_K moe_down_q5_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_Q5_K KernelName = "moe_down_wmma_q5_K_kernel"
	// KERNEL_MOE_DOWN_WMMA_Q6_K moe_down_q6_K_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_Q6_K KernelName = "moe_down_wmma_q6_K_kernel"
	// KERNEL_MOE_DOWN_WMMA_PQ2_0 moe_down_pq2_0_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_PQ2_0 KernelName = "moe_down_wmma_pq2_0_kernel"
	// KERNEL_MOE_DOWN_WMMA_PLAIN_P5_1 moe_down_plain_p5_1_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_PLAIN_P5_1 KernelName = "moe_down_wmma_plain_p5_1_kernel"
	// KERNEL_MOE_DOWN_WMMA_FP8B moe_down_fp8b_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_FP8B KernelName = "moe_down_wmma_fp8b_kernel"
	// KERNEL_MOE_DOWN_WMMA_MXFP4 moe_down_mxfp4_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_MXFP4 KernelName = "moe_down_wmma_mxfp4_kernel"
	// KERNEL_MOE_DOWN_WMMA_F16 moe_down_f16_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_F16 KernelName = "moe_down_wmma_f16_kernel"
	// KERNEL_MOE_DOWN_WMMA_BF16 moe_down_bf16_kernel on matrix units, for prefill tiles.
	KERNEL_MOE_DOWN_WMMA_BF16 KernelName = "moe_down_wmma_bf16_kernel"
)

// MoEProjection is one product of a routed expert.
type MoEProjection int

const (
	MOE_GATE_UP      MoEProjection = iota // gate and up with SwiGLU fused
	MOE_GATE_UP_SITU                      // gate and up with the SiTU activation fused
	MOE_UP                                // up of an expert without a gate, squared ReLU behind a bound fused
	MOE_DOWN                              // down
)

// moeProjectionNames are the projections as kernel names spell them.
var moeProjectionNames = [...]string{MOE_GATE_UP: "gate_up", MOE_GATE_UP_SITU: "gate_up_situ", MOE_UP: "up", MOE_DOWN: "down"}

// moeFormatNames are the formats of plain expert units as kernel names spell them.
var moeFormatNames = map[QuantType]string{
	QUANT_Q_4_0: "q4_0", QUANT_Q_4_1: "q4_1", QUANT_Q_8_0: "q8_0",
	QUANT_Q_4_K: "q4_K", QUANT_Q_5_K: "q5_K", QUANT_Q_6_K: "q6_K",
	QUANT_PQ_2_0: "pq2_0", QUANT_P_5_1: "plain_p5_1", QUANT_FP_8_B: "fp8b", QUANT_MX_FP_4: "mxfp4",
	QUANT_FP_16: "f16", QUANT_BF_16: "bf16",
}

// MoEExpertKernel is the kernel of one product over plain expert units whose matrices for it are of format qt (one of
// MoEFormats); wmma picks the prefill form on matrix units.
func MoEExpertKernel(p MoEProjection, wmma bool, qt QuantType) KernelName {
	variant := ""
	if wmma {
		variant = "wmma_"
	}
	return KernelName("moe_" + moeProjectionNames[p] + "_" + variant + moeFormatNames[qt] + "_kernel")
}

// MoEExpertKernels lists the kernels of every product and format of plain expert units, in the decode or the wmma form.
func MoEExpertKernels(wmma bool) []KernelName {
	var out []KernelName
	for p := MOE_GATE_UP; p <= MOE_DOWN; p++ {
		for _, qt := range MoEFormats {
			out = append(out, MoEExpertKernel(p, wmma, qt))
		}
	}
	return out
}
