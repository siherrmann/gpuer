package backend

// MoEGroupedRowsPerBlock is the output rows one grouped threadgroup covers (MG_MMA_NR0 in the shader).
const MoEGroupedRowsPerBlock = 64

// MoEGroupedThreads is the threadgroup size the grouped kernels require: mg_gemm_stage_wtile needs exactly this
// many threads to cover its weight tile, and the kernels read the count as a constant rather than an input.
const MoEGroupedThreads = 256

// MoEGroupedKernels lists the grouped family, for a driver capability probe.
func MoEGroupedKernels() []KernelName {
	return []KernelName{
		KERNEL_MOE_GATE_UP_GROUPED_Q4_1,
		KERNEL_MOE_GATE_UP_SITU_GROUPED_Q4_1,
		KERNEL_MOE_DOWN_GROUPED_Q4_1,
	}
}

// MoEGroupedTierKernels lists the grouped family of the tiered expert units (MoETierUnit), for a driver capability
// probe.
func MoEGroupedTierKernels() []KernelName {
	return []KernelName{
		KERNEL_MOE_GATE_UP_GROUPED_T3_2,
		KERNEL_MOE_GATE_UP_GROUPED_P5_1,
		KERNEL_MOE_DOWN_GROUPED_T3_2,
		KERNEL_MOE_DOWN_GROUPED_P5_1,
	}
}

// Minimum pairs per expert for the grouped q4_1 form to be worth taking, measured on T-Qwen4's expert shape (hidden
// 2048, expert intermediate 512, 256 experts, top-8) with BenchmarkMoEFamily_Experts in tests/bench, M2 Pro, ms per
// dispatch:
//
//	pairs/expert        1      2      3      4      5      8     16     32
//	gate_up decode    2.0    3.1    5.7    5.7   12.7   12.9   24.7   49.4
//	gate_up grouped   6.5    6.5    6.6    6.5    6.6    6.6    8.2   16.0
//	down    decode    1.9    2.7    5.0    5.1    9.5    9.6   25.9   52.9
//	down    grouped   4.2    4.1    4.2    4.1    4.3    4.1    5.1    6.8
//
// The decode form costs in steps (it re-reads an expert's weights once per chunk of pairs), the grouped form is
// flat up to its pair tile. Gate/up crosses over at 5 pairs, down at 3. These thresholds belong to a particular
// tiling of both forms and have to be re-measured whenever either changes, not carried over: the kernel
// optimisation pass of platform/KERNEL_OPTIMIZATION.md moved both by one pair.
const (
	MOE_GROUPED_MIN_PAIRS_DOWN    = 3
	MOE_GROUPED_MIN_PAIRS_GATE_UP = 5
)

// MoETierGroupedMinPairs is the pairs per expert from which the grouped form of a tiered gate/up (gateUp) or down
// projection of format qt beats its decode form, measured on T-Qwen4's expert shape (hidden 2048, expert
// intermediate 512, 256 experts, top-8) with BenchmarkMoEFamily_Experts in tests/bench, M2 Pro, ms per dispatch:
//
//	pairs/expert            1      2      4      5      8     16     32
//	T3_2 gate_up decode   2.5    7.5    7.5   33.1   33.3   34.3   68.7
//	T3_2 gate_up grouped  8.0    8.0    8.0    8.1    8.0    9.8   19.2
//	T3_2 down    decode   3.6    8.8    8.8   36.0   35.1   34.9   69.7
//	T3_2 down    grouped  4.9    4.9    4.8    4.9    4.8    5.7    7.3
//	P5_1 gate_up decode   3.0    9.6    9.6   36.1   36.2   36.4   72.5
//	P5_1 gate_up grouped  8.3    8.3    8.3    8.3    8.3    9.8   19.5
//	P5_1 down    decode   3.4    9.7    9.7   40.0   40.1   40.3   80.5
//	P5_1 down    grouped  4.9    4.9    4.9    4.9    4.9    5.8    7.4
//
// The decode form walks an expert's pairs in chunks of 1, 4 or 16 and re-reads the weights once per chunk, so it is
// flat from 2 to 4 pairs and jumps at 5. Since the grouped tier kernels were made branch-free and tile-blocked, every
// grouped form beats the 4-pair chunk except T3_2's gate/up (0.93x), whose decode form is the cheapest, so that one
// crosses over at 5 and all others at 2.
func MoETierGroupedMinPairs(gateUp bool, qt QuantType) int {
	if gateUp && qt == QUANT_T_3_2 {
		return 5
	}
	return 2
}
