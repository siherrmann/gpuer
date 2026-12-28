package backend

import "slices"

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
	case QUANT_FP_8_B:
		return 128, 132, true
	case QUANT_MX_FP_4:
		return 32, 17, true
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

// MoEFormats are the weight formats plain expert units may have, MoECaps.Formats of a platform with the whole family.
var MoEFormats = []QuantType{
	QUANT_Q_4_0, QUANT_Q_4_1, QUANT_Q_8_0, QUANT_Q_4_K, QUANT_Q_5_K, QUANT_Q_6_K,
	QUANT_PQ_2_0, QUANT_P_5_1, QUANT_FP_8_B, QUANT_MX_FP_4, QUANT_FP_16, QUANT_BF_16,
}

// MoEBlock is QuantBlock as the expert kernels read a row of format qt: the dense formats in groups of 32 values. An
// expert row has to be a whole number of these blocks. ok is false for a format plain expert units cannot have.
func MoEBlock(qt QuantType) (elems, bytes int, ok bool) {
	if !slices.Contains(MoEFormats, qt) {
		return 0, 0, false
	}
	elems, bytes, ok = QuantBlock(qt)
	if elems == 1 {
		elems, bytes = 32, 32*bytes
	}
	return elems, bytes, ok
}

// MoECaps is what the routed-expert kernels of a platform read. The tiered units (MoETierUnit) are not part of it:
// every platform has their kernels.
type MoECaps struct {
	// Formats are the weight formats of plain expert units. The gate and up matrices of a layer may have another one
	// than its down matrix.
	Formats []QuantType
	// Gateless reports the up product of experts without a gate matrix.
	Gateless bool
	// MaxExperts is the most experts a routed layer may have.
	MaxExperts int
}

// MoESupport is an optional driver capability: which experts the platform's kernels read beyond what every platform does.
type MoESupport interface {
	MoECaps() MoECaps
}

// MoECapsOf is what the expert kernels of driver read: its MoESupport, or what every platform has (MoEBaseCaps). An expert
// store picks the format of its units by it.
func MoECapsOf(driver GPUDriver) MoECaps {
	if s, ok := driver.(MoESupport); ok {
		return s.MoECaps()
	}
	return MoEBaseCaps()
}

// MoEBaseCaps is what the expert kernels of every platform read: up to 256 experts a layer, with a gate, in q4_1.
func MoEBaseCaps() MoECaps {
	return MoECaps{Formats: []QuantType{QUANT_Q_4_1}, MaxExperts: 256}
}

// MoEAllCaps is the MoECaps of a platform that has every expert kernel.
func MoEAllCaps() MoECaps {
	return MoECaps{Formats: MoEFormats, Gateless: true, MaxExperts: 512}
}
