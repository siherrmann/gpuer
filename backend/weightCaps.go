package backend

// weightCaps.go: the platform side of the weight-format rule (modelrunner/core/weightFormat.go, baseline/WeightFormats-report.md).
// The rule decides in which format a weight lives in device memory; it needs two facts from the platform: how a quant type is laid
// out (QuantBlock) and whether the platform multiplies a weight of that type without expanding it (NativeQuantSupport).

// QuantBlock is the block geometry of a quant type as it lies in device memory: elems values are stored in bytes bytes. Dense types
// have elems 1. ok is false for types without a fixed layout (QUANT_UNKNOWN, the turbo formats).
func QuantBlock(qt QuantType) (elems, bytes int, ok bool) {
	switch qt {
	case QUANT_FP_32:
		return 1, 4, true
	case QUANT_FP_16, QUANT_BF_16:
		return 1, 2, true
	case QUANT_FP_8:
		return 1, 1, true
	case QUANT_Q_4_0:
		return 32, 18, true
	case QUANT_Q_4_1:
		return 32, 20, true
	case QUANT_Q_8_0:
		return 32, 34, true
	case QUANT_Q_4_K:
		return 256, 144, true
	case QUANT_Q_5_K:
		return 256, 176, true
	case QUANT_Q_6_K:
		return 256, 210, true
	case QUANT_PQ_2_0:
		return 128, 34, true
	case QUANT_T_3_2:
		return 512, 108, true
	case QUANT_P_5_1:
		return 128, 40, true
	}
	return 0, 0, false
}

// NativeQuantSupport is an optional MathEngine capability: NativeQuantMatMul reports whether QuantizedMatMul (float32 activations x
// weight of type qt, N rows of k values) runs on the stored bytes -- a fused dequantise+GEMV kernel, no expanded copy and no
// allocation while the op runs -- for rows of k values. It is false when k is not a multiple of the block size or the platform has no
// kernel for the type.
type NativeQuantSupport interface {
	NativeQuantMatMul(qt QuantType, k int) bool
}
