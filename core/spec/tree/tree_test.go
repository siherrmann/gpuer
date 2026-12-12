package tree

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// sample is the tree of three drafted paths: 1-2-3-4 (weight 5), 1-2-9 (3) and
// 7-8 (1), so the heavy branch is the first one.
func sample() *Builder {
	b := NewBuilder()
	b.Add([]int32{1, 2, 3, 4}, 5)
	b.Add([]int32{1, 2, 9}, 3)
	b.Add([]int32{7, 8}, 1)
	return b
}

// assertParentsBeforeChildren checks the invariant the whole package relies on:
// a parent always has a smaller index than its children.
func assertParentsBeforeChildren(t *testing.T, tr *Tree) {
	t.Helper()
	for i, nd := range tr.Nodes {
		require.Lessf(t, nd.Parent, int32(i), "node %d has a parent at or after it", i)
	}
}

func TestTree_Len(t *testing.T) {
	t.Run("is the number of drafted tokens", func(t *testing.T) {
		assert.Equal(t, 7, sample().Build(100).Len())
	})

	t.Run("is zero for an empty tree", func(t *testing.T) {
		assert.Zero(t, (&Tree{}).Len())
	})

	t.Run("is zero for a nil tree", func(t *testing.T) {
		var tr *Tree
		assert.Zero(t, tr.Len())
	})
}

func TestNewBuilder(t *testing.T) {
	t.Run("starts with the root and no nodes", func(t *testing.T) {
		b := NewBuilder()
		require.NotNil(t, b)
		assert.Empty(t, b.nodes)
		assert.Len(t, b.kids, 1, "only the child table of the root")
	})
}

func TestBuilder_Add(t *testing.T) {
	t.Run("gives every node of the path the weight", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1, 2}, 3)
		tr := b.Build(10)
		require.Equal(t, 2, tr.Len())
		assert.Equal(t, float32(3), tr.Nodes[0].Weight)
		assert.Equal(t, float32(3), tr.Nodes[1].Weight)
	})

	t.Run("shares the prefix of two paths", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1, 2}, 2)
		b.Add([]int32{1, 3}, 4)
		tr := b.Build(10)
		require.Equal(t, 3, tr.Len())
		assert.Equal(t, float32(6), tr.Nodes[0].Weight, "the shared root token carries both")
	})

	t.Run("never leaves a parent lighter than its child", func(t *testing.T) {
		tr := sample().Build(100)
		for i, nd := range tr.Nodes {
			if nd.Parent >= 0 {
				require.GreaterOrEqualf(t, tr.Nodes[nd.Parent].Weight, nd.Weight, "node %d", i)
			}
		}
	})

	t.Run("an empty path adds nothing", func(t *testing.T) {
		b := NewBuilder()
		b.Add(nil, 5)
		assert.Zero(t, b.Build(10).Len())
	})
}

func TestBuilder_Build(t *testing.T) {
	t.Run("keeps every node inside the budget", func(t *testing.T) {
		assert.Equal(t, 7, sample().Build(100).Len())
	})

	t.Run("prunes to the budget and keeps the ancestors", func(t *testing.T) {
		p := sample().Build(4)
		require.Equal(t, 4, p.Len())
		assertParentsBeforeChildren(t, p)
		assert.Equal(t, []int32{1, 2, 3, 4}, p.Linear(8), "the heaviest path survives whole")
	})

	t.Run("does not share nodes with the builder", func(t *testing.T) {
		b := sample()
		first := b.Build(100)
		first.Nodes[0].Weight = 999
		assert.NotEqual(t, float32(999), b.Build(100).Nodes[0].Weight)
	})
}

func TestTree_Prune(t *testing.T) {
	t.Run("keeps the heaviest nodes with their ancestors", func(t *testing.T) {
		p := sample().Build(100).Prune(3)
		require.Equal(t, 3, p.Len())
		assertParentsBeforeChildren(t, p)
		assert.Equal(t, []int32{1, 2, 3}, p.Linear(8))
	})

	t.Run("a budget at or above the size keeps everything", func(t *testing.T) {
		full := sample().Build(100)
		assert.Equal(t, full.Len(), full.Prune(full.Len()).Len())
		assert.Equal(t, full.Len(), full.Prune(1000).Len())
	})

	t.Run("a budget of zero or less empties the tree", func(t *testing.T) {
		full := sample().Build(100)
		assert.Zero(t, full.Prune(0).Len())
		assert.Zero(t, full.Prune(-5).Len())
	})

	t.Run("is deterministic", func(t *testing.T) {
		a := sample().Build(100).Prune(5)
		b := sample().Build(100).Prune(5)
		assert.Equal(t, a.Nodes, b.Nodes)
	})

	t.Run("breaks a weight tie towards the shallower node", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1, 2}, 1)
		b.Add([]int32{3}, 1)
		p := b.Build(100).Prune(2)
		require.Equal(t, 2, p.Len())
		assert.Equal(t, []int32{1, 3}, []int32{p.Nodes[0].Token, p.Nodes[1].Token})
	})
}

func TestTree_compactCopy(t *testing.T) {
	full := sample().Build(100)

	t.Run("a nil keep set copies the whole tree", func(t *testing.T) {
		got := full.compactCopy(nil)
		assert.Equal(t, full.Nodes, got.Nodes)
		assert.NotSame(t, &full.Nodes[0], &got.Nodes[0])
	})

	t.Run("remaps the parents of the nodes it keeps", func(t *testing.T) {
		keep := make([]bool, full.Len())
		keep[0], keep[1] = true, true // the first two of the heavy path
		got := full.compactCopy(keep)
		require.Equal(t, 2, got.Len())
		assert.Equal(t, int32(-1), got.Nodes[0].Parent)
		assert.Equal(t, int32(0), got.Nodes[1].Parent)
	})

	t.Run("dropping everything gives the empty tree", func(t *testing.T) {
		assert.Zero(t, full.compactCopy(make([]bool, full.Len())).Len())
	})
}

func TestTree_Depths(t *testing.T) {
	t.Run("children of the root have depth one", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1, 2}, 1)
		b.Add([]int32{1, 3}, 1)
		assert.Equal(t, []int{1, 2, 2}, b.Build(10).Depths())
	})

	t.Run("is empty for an empty tree", func(t *testing.T) {
		assert.Empty(t, (&Tree{}).Depths())
	})

	t.Run("is one deeper than the parent for every node", func(t *testing.T) {
		tr := sample().Build(100)
		d := tr.Depths()
		for i, nd := range tr.Nodes {
			if nd.Parent >= 0 {
				assert.Equalf(t, d[nd.Parent]+1, d[i], "node %d", i)
			}
		}
	})
}

func TestTree_Children(t *testing.T) {
	t.Run("slot zero holds the children of the root", func(t *testing.T) {
		tr := sample().Build(100)
		ch := tr.Children()
		require.Len(t, ch, tr.Len()+1)
		for _, c := range ch[0] {
			assert.Equal(t, int32(-1), tr.Nodes[c].Parent)
		}
	})

	t.Run("slot i+1 holds the children of node i", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1, 2}, 1)
		b.Add([]int32{1, 3}, 1)
		ch := b.Build(10).Children()
		assert.Equal(t, []int32{0}, ch[0])
		assert.Equal(t, []int32{1, 2}, ch[1])
		assert.Empty(t, ch[2])
	})

	t.Run("lists every node exactly once", func(t *testing.T) {
		tr := sample().Build(100)
		seen := make([]bool, tr.Len())
		for _, cs := range tr.Children() {
			for _, c := range cs {
				require.Falsef(t, seen[c], "node %d listed twice", c)
				seen[c] = true
			}
		}
		for i, s := range seen {
			assert.Truef(t, s, "node %d is in no slot", i)
		}
	})
}

func TestTree_MaxDepth(t *testing.T) {
	t.Run("is the longest path", func(t *testing.T) {
		assert.Equal(t, 4, sample().Build(100).MaxDepth())
	})

	t.Run("is zero for an empty tree", func(t *testing.T) {
		assert.Zero(t, (&Tree{}).MaxDepth())
	})
}

func TestMerge(t *testing.T) {
	t.Run("sums the weights of shared paths", func(t *testing.T) {
		a := NewBuilder()
		a.Add([]int32{1, 2}, 2)
		b := NewBuilder()
		b.Add([]int32{1, 3}, 1)
		b.Add([]int32{1, 2}, 4)
		m := Merge(10, a.Build(10), b.Build(10))
		w := map[int32]float32{}
		for _, nd := range m.Nodes {
			w[nd.Token] += nd.Weight
		}
		assert.Equal(t, 3, m.Len())
		assert.Equal(t, float32(7), w[1])
		assert.Equal(t, float32(6), w[2])
		assert.Equal(t, float32(1), w[3])
	})

	t.Run("prunes the result to the budget", func(t *testing.T) {
		assert.Equal(t, 2, Merge(2, sample().Build(100), sample().Build(100)).Len())
	})

	t.Run("skips a nil tree", func(t *testing.T) {
		one := sample().Build(100)
		assert.Equal(t, one.Len(), Merge(100, nil, one, nil).Len())
	})

	t.Run("merging nothing gives the empty tree", func(t *testing.T) {
		assert.Zero(t, Merge(10).Len())
	})

	t.Run("keeps the parent-before-child order", func(t *testing.T) {
		assertParentsBeforeChildren(t, Merge(100, sample().Build(100), sample().Build(100)))
	})
}

func TestTree_LimitDepth(t *testing.T) {
	// root -> 1 -> 2 -> 3, and root -> 4 -> 5
	tr := &Tree{Nodes: []Node{
		{Token: 1, Parent: -1}, {Token: 2, Parent: 0}, {Token: 3, Parent: 1},
		{Token: 4, Parent: -1}, {Token: 5, Parent: 3},
	}}

	t.Run("drops the nodes deeper than the limit", func(t *testing.T) {
		got := tr.LimitDepth(2)
		assert.Equal(t, 4, got.Len())
		assert.Equal(t, 2, got.MaxDepth())
	})

	t.Run("remaps the parents of the survivors", func(t *testing.T) {
		got := tr.LimitDepth(2)
		require.Equal(t, 4, got.Len())
		assert.Equal(t, int32(2), got.Nodes[3].Parent, "the child of the second root child still points at it")
	})

	t.Run("a limit of zero or less empties the tree", func(t *testing.T) {
		assert.Zero(t, tr.LimitDepth(0).Len())
		assert.Zero(t, tr.LimitDepth(-1).Len())
	})

	t.Run("a limit past the depth keeps everything", func(t *testing.T) {
		assert.Equal(t, 5, tr.LimitDepth(5).Len())
	})

	t.Run("a nil tree gives the empty tree", func(t *testing.T) {
		var nilTree *Tree
		assert.Zero(t, nilTree.LimitDepth(3).Len())
	})
}
