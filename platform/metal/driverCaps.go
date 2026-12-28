//go:build metal || darwin

package metal

import (
	"sync"

	"github.com/siherrmann/gpuer/backend"
)

// Kernel-family capabilities of the Metal driver. core/engine/compile and the quantised GEMV dispatch ask the driver (optional
// interfaces) whether a kernel family exists and then emit it; each answer is probed once from the pipeline-state lookup of the
// math engine, so it follows the library that was really compiled. Everything lives in the one Metal library (platform/metal/
// math/shaders); there is no second, separately compiled library any more (W35). UNTESTED ON APPLE HARDWARE.
//
// Deliberately NOT reported (the GPU families these accelerate have no Metal counterpart; core/engine/compile then emits the
// portable decode-form kernels, which cover prefill rows too): FlashPrefillWMMA, MoEWMMA, Conv2DWMMA. Nor MoECaps: the expert
// kernels here read q4_1 and the tiered units, which is backend.MoEBaseCaps.
//
// MoEGroupedQ41 is this backend's own answer to MoEWMMA: not the moe_*_wmma_* contract (a token-window grid
// over 128 pairs), but a grouped GEMM over each expert's pair list, which is the shape a 128-expert top-8 routing
// actually has. See backend/kernelNamesMoEGrouped.go for the measurements that gate it. MoEGroupedTier is the same
// form for the tiered expert units.

type driverCaps struct {
	once  sync.Once
	tree  bool
	pleGV bool
	pleWM bool
	moeG  bool
	moeGT bool
}

func (d *Driver) hasKernels(names ...string) bool {
	if d == nil || d.engine == nil {
		return false
	}
	for _, n := range names {
		if d.engine.GetKernel(n) == 0 {
			return false
		}
	}
	return true
}

func (d *Driver) probeCaps() {
	if d == nil || d.engine == nil {
		return // not probed yet: every capability reads false until the math engine is attached
	}
	d.caps.once.Do(func() {
		d.caps.tree = d.hasKernels(backend.KERNEL_KV_TREE_COMPACT, backend.KERNEL_KV_TREE_COMPACT_QUANT)
		d.caps.pleGV = d.hasKernels(backend.KERNEL_PLE_PROJ_GEMV, backend.KERNEL_PLE_FINISH)
		d.caps.pleWM = d.hasKernels(backend.KERNEL_PLE_PROJ_WMMA, backend.KERNEL_PLE_FINISH)
		d.caps.moeG = d.hasKernels(kernelStrings(backend.MoEGroupedKernels())...)
		d.caps.moeGT = d.hasKernels(kernelStrings(backend.MoEGroupedTierKernels())...)
	})
}

// kernelStrings is names as the math engine's kernel lookup takes them.
func kernelStrings(names []backend.KernelName) []string {
	out := make([]string, len(names))
	for i, n := range names {
		out[i] = string(n)
	}
	return out
}

// PadRowSkip reports that the recurrent (DeltaNet) kernels, the KV store and the attention kernels treat a row
// whose position is negative as padding: causal_conv1d_silu_kernel writes a zero row, the conv history update and
// gated_delta_rule_kernel leave the state alone, kv_store_kernel and the quantised stores store nothing, and the
// decode attention reads no key for it (see the ROCm driver's PadRowSkip for why batched prefill and speculative
// decoding of a hybrid model need it). These kernels are part of the one Metal library, so unlike the probed
// capabilities below the answer does not wait for the math engine.
func (d *Driver) PadRowSkip() bool { return true }

// TreeAttention reports that the batched KV store and decode attention kernels implement tree
// verification (state[14] != 0: seqPos carries position, KV slot and an ancestor mask per row)
// and that kv_tree_compact_kernel exists.
func (d *Driver) TreeAttention() bool {
	d.probeCaps()
	return d.caps.tree
}

// PLEProjGEMV reports that ple_proj_gemv_kernel + ple_finish_kernel (shaders/ple_gemv.metal, the fp32
// per-layer-embedding projection for decode / verification rows) are available.
func (d *Driver) PLEProjGEMV() bool {
	d.probeCaps()
	return d.caps.pleGV
}

// PLEProjWMMA reports that ple_proj_wmma_kernel + ple_finish_kernel (shaders/ple_gemv.metal, the simdgroup-matrix
// projection for prefill tiles) are available.
func (d *Driver) PLEProjWMMA() bool {
	d.probeCaps()
	return d.caps.pleWM
}

// MoEGroupedQ41 reports that the grouped-GEMM routed-expert family moe_*_grouped_*_q4_1 (shaders/
// quantization_moe_grouped.metal) is available: a prefill form for the expert projections that tiles an expert's
// pair list on the simdgroup matrix units instead of one output row per thread.
func (d *Driver) MoEGroupedQ41() bool {
	d.probeCaps()
	return d.caps.moeG
}

// MoEGroupedTier reports that the grouped-GEMM form of the tiered expert units, moe_*_grouped_{t3_2,p5_1}
// (shaders/quantization_moe_grouped.metal), is available: the same tiling as MoEGroupedQ41 with a ternary or
// five-level weight-tile dequantiser.
func (d *Driver) MoEGroupedTier() bool {
	d.probeCaps()
	return d.caps.moeGT
}
