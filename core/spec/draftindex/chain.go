package draftindex

import (
	"context"
)

// ProposeChain returns the single path a chain verifier (one candidate per
// position) should draft: the heaviest path of the proposal tree, cut where the
// chance that the model still agrees drops below Options.MinChainProb. A
// verified position costs a fixed slice of a forward pass, so a draft is only
// worth extending while the odds of it being accepted pay for that.
func (ix *Index) ProposeChain(ctx context.Context, s SessionID, ctxToks []int32, maxLen int) ([]int32, error) {
	tr, matchLen, err := ix.propose(ctx, s, ctxToks, 0)
	if err != nil || tr.Len() == 0 || maxLen <= 0 {
		return nil, err
	}
	ch := tr.Children()
	p := Reliability(matchLen)
	var out []int32
	slot := 0
	for len(out) < maxLen {
		best, sum := int32(-1), float32(0)
		for _, c := range ch[slot] {
			sum += tr.Nodes[c].Weight
			if best < 0 || tr.Nodes[c].Weight > tr.Nodes[best].Weight {
				best = c
			}
		}
		if best < 0 {
			break
		}
		frac := float64(tr.Nodes[best].Weight / sum)
		if len(out) == 0 {
			p *= frac
		} else {
			p *= frac * 0.97
		}
		if p < ix.opts.MinChainProb {
			break
		}
		out = append(out, tr.Nodes[best].Token)
		slot = int(best) + 1
	}
	return out, nil
}
