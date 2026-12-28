// Package tree is the shared draft-tree machinery of the storage-as-compute
// speculator (the brain draft on the draft index): a count-weighted token trie that is
// pruned to a token budget, merged with other trees, turned into a tree
// attention mask and verified against the model own choices.
//
// Nodes 0..n-1 are the drafted tokens only; the confirmed last token (the root)
// is implicit. Parent is the index of the parent node or -1 when the node is a
// child of the root. Parents always have a smaller index than their children,
// so a single forward sweep resolves ancestry.
package tree

import (
	"sort"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Node is one drafted token.
type Node struct {
	Token  int32
	Parent int32   // -1 = child of the root
	Weight float32 // how often this exact path was observed
}

// Tree is a draft tree. The zero value is an empty tree.
type Tree struct {
	Nodes []Node
}

// Len is the number of drafted tokens.
func (t *Tree) Len() int {
	if t == nil {
		return 0
	}
	return len(t.Nodes)
}

// Builder accumulates weighted token paths into a trie.
type Builder struct {
	nodes []Node
	kids  []map[int32]int32 // kids[0] belongs to the root, kids[i+1] to node i
}

// NewBuilder returns an empty builder.
func NewBuilder() *Builder {
	return &Builder{kids: []map[int32]int32{{}}}
}

// Add inserts path (tokens following the root) with weight w; every node on
// the path gains w, so a parent is never lighter than its children.
func (b *Builder) Add(path []int32, w float32) {
	cur := int32(-1)
	for _, tok := range path {
		m := b.kids[cur+1]
		idx, ok := m[tok]
		if !ok {
			idx = intconv.To[int32](len(b.nodes))
			b.nodes = append(b.nodes, Node{Token: tok, Parent: cur})
			b.kids = append(b.kids, map[int32]int32{})
			m[tok] = idx
		}
		b.nodes[idx].Weight += w
		cur = idx
	}
}

// Build prunes to at most budget nodes and returns the tree.
func (b *Builder) Build(budget int) *Tree {
	t := &Tree{Nodes: append([]Node(nil), b.nodes...)}
	return t.Prune(budget)
}

// Prune keeps the budget heaviest nodes (with their ancestors). Ties break
// towards shallower nodes then earlier insertion, so the result is deterministic.
func (t *Tree) Prune(budget int) *Tree {
	n := len(t.Nodes)
	if budget < 0 {
		budget = 0
	}
	if n <= budget {
		return t.compactCopy(nil)
	}
	depth := t.Depths()
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, c int) bool {
		na, nc := t.Nodes[order[a]], t.Nodes[order[c]]
		if na.Weight != nc.Weight {
			return na.Weight > nc.Weight
		}
		return depth[order[a]] < depth[order[c]]
	})
	keep := make([]bool, n)
	kept := 0
	for _, i := range order {
		if kept >= budget {
			break
		}
		var chain []int
		for j := i; j >= 0 && !keep[j]; j = int(t.Nodes[j].Parent) {
			chain = append(chain, j)
		}
		if kept+len(chain) > budget {
			continue
		}
		for _, j := range chain {
			keep[j] = true
		}
		kept += len(chain)
	}
	return t.compactCopy(keep)
}

func (t *Tree) compactCopy(keep []bool) *Tree {
	remap := make([]int32, len(t.Nodes))
	out := &Tree{}
	for i, nd := range t.Nodes {
		if keep != nil && !keep[i] {
			remap[i] = -2
			continue
		}
		p := nd.Parent
		if p >= 0 {
			p = remap[p]
		}
		remap[i] = intconv.To[int32](len(out.Nodes))
		out.Nodes = append(out.Nodes, Node{Token: nd.Token, Parent: p, Weight: nd.Weight})
	}
	return out
}

// Depths returns the depth of every node (children of the root have depth 1).
func (t *Tree) Depths() []int {
	d := make([]int, len(t.Nodes))
	for i, nd := range t.Nodes {
		if nd.Parent < 0 {
			d[i] = 1
		} else {
			d[i] = d[nd.Parent] + 1
		}
	}
	return d
}

// Children returns, per slot, the child node indices; slot 0 is the root and
// slot i+1 is node i.
func (t *Tree) Children() [][]int32 {
	ch := make([][]int32, len(t.Nodes)+1)
	for i, nd := range t.Nodes {
		ch[nd.Parent+1] = append(ch[nd.Parent+1], int32(i))
	}
	return ch
}

// MaxDepth is the longest root-to-leaf path.
func (t *Tree) MaxDepth() int {
	m := 0
	for _, d := range t.Depths() {
		if d > m {
			m = d
		}
	}
	return m
}

// Merge combines trees into one, summing the weights of shared paths, and
// prunes the result to budget nodes.
func Merge(budget int, trees ...*Tree) *Tree {
	type key struct{ parent, tok int32 }
	idx := map[key]int32{}
	out := &Tree{}
	for _, s := range trees {
		if s == nil {
			continue
		}
		m := make([]int32, len(s.Nodes))
		for i, nd := range s.Nodes {
			p := int32(-1)
			if nd.Parent >= 0 {
				p = m[nd.Parent]
			}
			j, ok := idx[key{p, nd.Token}]
			if !ok {
				j = intconv.To[int32](len(out.Nodes))
				out.Nodes = append(out.Nodes, Node{Token: nd.Token, Parent: p})
				idx[key{p, nd.Token}] = j
			}
			out.Nodes[j].Weight += nd.Weight
			m[i] = j
		}
	}
	return out.Prune(budget)
}

// LimitDepth drops every node deeper than maxDepth (children of the root have depth 1); the survivors keep their order.
// A negative or zero limit leaves the empty tree.
func (t *Tree) LimitDepth(maxDepth int) *Tree {
	if t == nil {
		return &Tree{}
	}
	keep := make([]bool, len(t.Nodes))
	for i, d := range t.Depths() {
		keep[i] = d <= maxDepth
	}
	return t.compactCopy(keep)
}
