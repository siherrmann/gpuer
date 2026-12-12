package adapter

import (
	"fmt"
	"sort"
	"strconv"
)

// Part is one adapter of a composition with the factor its update is multiplied by (the request's strength; 1 = as trained).
type Part struct {
	File  *File
	Scale float32
}

// Compose stacks adapters into ONE adapter of rank totalRank that applies the sum of their updates,
//
//	y += s1 * B1 A1 x + s2 * B2 A2 x + ...  =  [B1' B2'] [A1; A2] x
//
// by concatenating the A matrices along the rank dimension and the (pre-scaled) B matrices along their columns. The result has
// alpha == rank (Scale() == 1) because every adapter's own alpha/rank and the part's Scale are folded into its B. Ranks that sum to less
// than totalRank are padded with zeros (zero B columns are exact no-ops), so a runner loaded once with a fixed pool rank can run any
// combination of adapters (reader + scope adapters) without being recompiled.
//
// This is weight-file packaging at install time (once per swap), not part of the inference path.
func Compose(parts []Part, totalRank int) (*File, error) {
	sum := 0
	for _, p := range parts {
		if p.File == nil {
			return nil, fmt.Errorf("lorafile: nil part")
		}
		sum += p.File.Rank()
	}
	if totalRank < sum {
		return nil, fmt.Errorf("lorafile: parts need rank %d, the runner has %d", sum, totalRank)
	}
	type shape struct{ in, out int }
	shapes := map[string]shape{}
	pairs := make([][]Pair, len(parts))
	for i, p := range parts {
		ps, err := p.File.Pairs()
		if err != nil {
			return nil, err
		}
		pairs[i] = ps
		for _, pr := range ps {
			sh := shape{pr.A.Shape[1], pr.B.Shape[0]}
			if old, ok := shapes[pr.Base]; ok && old != sh {
				return nil, fmt.Errorf("lorafile: %s has shape %v in one adapter and %v in another", pr.Base, old, sh)
			}
			shapes[pr.Base] = sh
		}
	}
	bases := make([]string, 0, len(shapes))
	for b := range shapes {
		bases = append(bases, b)
	}
	sort.Strings(bases)
	out := &File{Meta: map[string]string{"rank": strconv.Itoa(totalRank), "alpha": strconv.Itoa(totalRank), "composed": strconv.Itoa(len(parts))}, Tensors: map[string]*Tensor{}}
	for _, base := range bases {
		sh := shapes[base]
		A := &Tensor{Shape: []int{totalRank, sh.in}, Data: make([]float32, totalRank*sh.in)}
		B := &Tensor{Shape: []int{sh.out, totalRank}, Data: make([]float32, sh.out*totalRank)}
		off := 0
		for i, p := range parts {
			r := p.File.Rank()
			for _, pr := range pairs[i] {
				if pr.Base != base {
					continue
				}
				copy(A.Data[off*sh.in:], pr.A.Data) // rows [off, off+r)
				f := p.File.Scale() * p.Scale
				for row := 0; row < sh.out; row++ {
					for k := 0; k < r; k++ {
						B.Data[row*totalRank+off+k] = pr.B.Data[row*r+k] * f
					}
				}
			}
			off += r
		}
		out.Tensors[base+".lora_A"], out.Tensors[base+".lora_B"] = A, B
	}
	return out, nil
}
