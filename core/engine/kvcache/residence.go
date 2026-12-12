package kvcache

import "fmt"

// ResidencePlan describes which transformer layers stay pinned in VRAM and which
// are streamed through a bounded window, given a VRAM budget, plus an optional
// pinned row prefix of every cold layer's FFN matrices.
type ResidencePlan struct {
	NumResident   int     // layers [0, NumResident) pinned; [NumResident, N) streamed
	ResidentBytes int64   // total bytes of the pinned layers
	SlotBytes     int64   // size of each of the 2 stream slots (= max streamed-layer bytes)
	FixedBytes    int64   // caller's non-layer fixed cost (KV, scratch, embed, PLE, …)
	LimitBytes    int64   // the hard VRAM ceiling
	PinnedRatio   float32 // fraction of each cold layer's FFN rows pinned in VRAM (0 = none)
	PinnedBytes   int64   // VRAM reserved for the pinned row prefixes of the cold layers
}

// Streaming reports whether the plan leaves layers off the device, so they
// have to be streamed in while decoding.
func (p ResidencePlan) Streaming(totalLayers int) bool { return p.NumResident < totalLayers }

// PlanResidence decides how many layers stay on the device inside limitBytes,
// after the fixed allocations, keeping pinnedRatio of the remaining budget free
// for the pinned rows of the streamed layers.
func PlanResidence(perLayerBytes []int64, fixedBytes, limitBytes int64, pinnedRatio float32) (ResidencePlan, error) {
	n := len(perLayerBytes)
	plan := ResidencePlan{NumResident: n, FixedBytes: fixedBytes, LimitBytes: limitBytes}
	if pinnedRatio < 0 {
		pinnedRatio = 0
	}
	if pinnedRatio > 0.95 {
		pinnedRatio = 0.95
	}
	if limitBytes <= 0 || n == 0 {
		for _, b := range perLayerBytes {
			plan.ResidentBytes += b
		}
		return plan, nil
	}

	var maxLayer, totalLayers int64
	for _, b := range perLayerBytes {
		if b > maxLayer {
			maxLayer = b
		}
		totalLayers += b
	}

	if fixedBytes+totalLayers <= limitBytes {
		plan.ResidentBytes = totalLayers
		return plan, nil
	}

	slot := maxLayer
	avail := limitBytes - fixedBytes - 2*slot
	if avail < 3*maxLayer {
		return plan, fmt.Errorf(
			"VRAM limit %d MB too small: fixed cost %d MB + 2 stream slots (%d MB) leaves %d MB, "+
				"need room for at least 3 resident layers (%d MB). Reduce --ctx or use --kv-quant.",
			limitBytes>>20, fixedBytes>>20, (2*slot)>>20, avail>>20, (3*maxLayer)>>20)
	}

	used := perLayerBytes[0]
	res := 1
	for res < n {
		next := perLayerBytes[res]
		var coldAfter int64
		for k := res; k < n; k++ {
			coldAfter += perLayerBytes[k]
		}
		pinnedAfter := int64(float32(coldAfter-next) * pinnedRatio)
		if used+next+pinnedAfter > avail {
			break
		}
		used += next
		res++
	}

	var coldBytes int64
	for k := res; k < n; k++ {
		coldBytes += perLayerBytes[k]
	}
	pinned := int64(float32(coldBytes) * pinnedRatio)
	if used+pinned > avail {
		pinned = avail - used
		if pinned < 0 {
			pinned = 0
		}
	}

	plan.NumResident = res
	plan.ResidentBytes = used
	plan.SlotBytes = slot
	plan.PinnedRatio = pinnedRatio
	plan.PinnedBytes = pinned
	return plan, nil
}
