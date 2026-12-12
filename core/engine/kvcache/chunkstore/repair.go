package chunkstore

import (
	"math"
	"sort"
)

// CacheBlend seam repair: which tokens of a loaded free chunk to recompute. The RoPE shift of the chunk K is a device
// operation (KVWriter.ShiftK -> backend.KShiftOps); its host oracle lives in repair_oracle_test.go.

// Recompute ratio bounds of seam repair (CacheBlend).
const (
	RepairRatioDefault = 0.15
	RepairRatioMin     = 0.05
	RepairRatioMax     = 0.30
)

// ClampRepairRatio forces r into [RepairRatioMin, RepairRatioMax]; 0 means the default.
func ClampRepairRatio(r float64) float64 {
	if r <= 0 {
		return RepairRatioDefault
	}
	return math.Min(RepairRatioMax, math.Max(RepairRatioMin, r))
}

// SelectRepairTokens picks the tokens to recompute through every layer: the
// ceil(ratio x n) with the highest deviation, plus every token in mustInclude
// (the uncached suffix, seam-adjacent tokens). The result is ascending. Ties are
// broken toward the earlier token so the choice is deterministic.
func SelectRepairTokens(dev []float32, ratio float64, mustInclude []int) []int {
	ratio = ClampRepairRatio(ratio)
	n := len(dev)
	k := int(math.Ceil(ratio * float64(n)))
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return dev[idx[a]] > dev[idx[b]] })
	if k > n {
		k = n
	}
	set := map[int]bool{}
	for _, i := range idx[:k] {
		set[i] = true
	}
	for _, i := range mustInclude {
		if i >= 0 && i < n {
			set[i] = true
		}
	}
	out := make([]int, 0, len(set))
	for i := range set {
		out = append(out, i)
	}
	sort.Ints(out)
	return out
}

// Repairer is implemented by the LoadHandle of a free-chunk load: the forward
// pass reports the per-token deviation it measured at its check layer (CacheBlend
// recomputes the early layers to find them), and RepairSet then returns the
// selected tokens for every later layer.
type Repairer interface {
	ObserveDeviation(layer int, dev []float32, ratio float64, mustInclude []int) []int
}

// ObserveDeviation implements Repairer.
func (h *loadHandle) ObserveDeviation(layer int, dev []float32, ratio float64, mustInclude []int) []int {
	sel := SelectRepairTokens(dev, ratio, mustInclude)
	h.repairMu.Lock()
	h.repairSel, h.repairAt = sel, layer+1
	h.repairMu.Unlock()
	return sel
}
