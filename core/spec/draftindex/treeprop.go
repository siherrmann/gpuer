package draftindex

import (
	"context"

	"github.com/siherrmann/gpuer/core/spec/tree"
)

// ProposeWithMatch is Propose that also returns how many context tokens the
// proposal's best match covered (callers turn it into an acceptance estimate for the
// first drafted token, see Reliability). The tree is pruned to the smaller of
// budget and the session's adaptive budget.
func (ix *Index) ProposeWithMatch(ctx context.Context, s SessionID, ctxToks []int32, budget int) (*tree.Tree, int, error) {
	t, m, err := ix.propose(ctx, s, ctxToks, budget)
	return t, m, err
}

// Reliability is the chance that the first drafted token is right given how many
// context tokens matched: a two-token match is a weak hint, a 16-token one is
// nearly always the same text again. It is the estimate ProposeChain cuts its
// chain with; the values were fitted on repeated-code and JSON re-emission
// traffic.
func Reliability(matchLen int) float64 {
	switch {
	case matchLen >= 16:
		return 0.95
	case matchLen >= 8:
		return 0.9
	case matchLen >= 6:
		return 0.8
	case matchLen >= 4:
		return 0.65
	case matchLen >= 3:
		return 0.5
	default:
		return 0.35
	}
}

// MinChainProb is the acceptance probability below which a drafted token no longer
// pays for its slice of a verification pass.
func (ix *Index) MinChainProb() float64 { return ix.opts.MinChainProb }
