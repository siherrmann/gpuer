package tree

import (
	"math"
	"math/rand"
)

// Linear returns the single heaviest root-to-leaf path of at most maxLen
// tokens: the draft a chain verifier (one candidate per position) can use.
func (t *Tree) Linear(maxLen int) []int32 {
	if t.Len() == 0 || maxLen <= 0 {
		return nil
	}
	ch := t.Children()
	var out []int32
	slot := 0
	for len(out) < maxLen {
		best := int32(-1)
		for _, c := range ch[slot] {
			if best < 0 || t.Nodes[c].Weight > t.Nodes[best].Weight {
				best = c
			}
		}
		if best < 0 {
			break
		}
		out = append(out, t.Nodes[best].Token)
		slot = int(best) + 1
	}
	return out
}

// Positions returns the position offset of each node relative to the root
// position: the root is at 0, so a node of depth d sits at position d.
func (t *Tree) Positions() []int { return t.Depths() }

// Mask returns the tree attention mask over len+1 slots (slot 0 the root, slot
// i+1 node i): row r, column c is true when slot r may attend slot c, which is
// exactly when c is r itself or an ancestor of r. The result is a flat
// row-major (len+1)x(len+1) matrix.
func (t *Tree) Mask() []bool {
	n := len(t.Nodes) + 1
	m := make([]bool, n*n)
	m[0] = true
	for i, nd := range t.Nodes {
		r := i + 1
		pr := int(nd.Parent + 1)
		copy(m[r*n:(r+1)*n], m[pr*n:(pr+1)*n])
		m[r*n+r] = true
	}
	return m
}

// AcceptGreedy verifies the tree against the model argmax choices. choice[0]
// is what the model picks after the root, choice[i+1] what it picks after node
// i (given the path to it). It returns the accepted node indices in path order
// and the bonus token the model picks after the last accepted node, so greedy
// decoding with the tree gives exactly the tokens plain decoding would.
func (t *Tree) AcceptGreedy(choice []int32) (accepted []int, bonus int32) {
	ch := t.Children()
	slot := 0
	for {
		want := choice[slot]
		next := int32(-1)
		for _, c := range ch[slot] {
			if t.Nodes[c].Token == want {
				next = c
				break
			}
		}
		if next < 0 {
			return accepted, want
		}
		accepted = append(accepted, int(next))
		slot = int(next) + 1
	}
}

// AcceptSampling verifies the tree under sampling with sequential multi-
// candidate speculative sampling: at each slot the children are tried in turn;
// a child with token x (a point-mass draft) is accepted with the probability
// the current residual gives x, and on rejection x is removed from the residual
// and it is renormalised. If every child is rejected a token is drawn from the
// final residual. dist(slot) returns the model distribution at that slot. The
// emitted sequence is distributed exactly as plain sampling from the model.
func (t *Tree) AcceptSampling(dist func(slot int) []float32, rng *rand.Rand) (accepted []int, bonus int32) {
	ch := t.Children()
	slot := 0
	for {
		p := append([]float32(nil), dist(slot)...)
		picked := int32(-1)
		for _, c := range ch[slot] {
			x := t.Nodes[c].Token
			if rng.Float64() < float64(p[x]) {
				picked = c
				break
			}
			p[x] = 0
			var s float64
			for _, v := range p {
				s += float64(v)
			}
			if s <= 0 {
				break
			}
			inv := float32(1 / s)
			for i := range p {
				p[i] *= inv
			}
		}
		if picked < 0 {
			return accepted, sampleDist(p, rng)
		}
		accepted = append(accepted, int(picked))
		slot = int(picked) + 1
	}
}

func sampleDist(p []float32, rng *rand.Rand) int32 {
	u := rng.Float64()
	var acc float64
	last := int32(0)
	for i, v := range p {
		if v > 0 {
			last = int32(i)
		}
		acc += float64(v)
		if u < acc {
			return int32(i)
		}
	}
	return last
}

// RootEntropy is the entropy in bits of the root-level weights, a cheap
// confidence signal callers use to size budgets.
func (t *Tree) RootEntropy() float64 {
	var tot float64
	var ws []float64
	for _, nd := range t.Nodes {
		if nd.Parent < 0 {
			ws = append(ws, float64(nd.Weight))
			tot += float64(nd.Weight)
		}
	}
	var h float64
	for _, w := range ws {
		if w > 0 {
			p := w / tot
			h -= p * math.Log2(p)
		}
	}
	return h
}
