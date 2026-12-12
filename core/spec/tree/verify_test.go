package tree

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTree_Linear(t *testing.T) {
	tr := sample().Build(100)

	t.Run("is the heaviest root-to-leaf path", func(t *testing.T) {
		assert.Equal(t, []int32{1, 2, 3, 4}, tr.Linear(8))
	})

	t.Run("stops at the length it is given", func(t *testing.T) {
		assert.Equal(t, []int32{1, 2}, tr.Linear(2))
	})

	t.Run("is empty for a length of zero or less", func(t *testing.T) {
		assert.Empty(t, tr.Linear(0))
		assert.Empty(t, tr.Linear(-1))
	})

	t.Run("is empty for an empty tree", func(t *testing.T) {
		assert.Empty(t, (&Tree{}).Linear(8))
	})

	t.Run("stops where the path ends", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1, 2}, 1)
		assert.Equal(t, []int32{1, 2}, b.Build(10).Linear(100))
	})
}

func TestTree_Positions(t *testing.T) {
	t.Run("is the depth of every node", func(t *testing.T) {
		tr := sample().Build(100)
		assert.Equal(t, tr.Depths(), tr.Positions())
	})

	t.Run("a child of the root sits one past it", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1, 2}, 1)
		assert.Equal(t, []int{1, 2}, b.Build(10).Positions())
	})
}

func TestTree_Mask(t *testing.T) {
	t.Run("a slot attends itself and its ancestors only", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1, 2}, 1)
		b.Add([]int32{1, 3}, 1)
		tr := b.Build(10)
		n := tr.Len() + 1
		m := tr.Mask()
		at := func(r, c int) bool { return m[r*n+c] }
		assert.True(t, at(2, 1), "node 1 attends its parent")
		assert.True(t, at(2, 0), "and the root")
		assert.False(t, at(2, 3), "but not its sibling")
		assert.False(t, at(3, 2))
		assert.True(t, at(3, 1))
	})

	t.Run("the root attends only itself", func(t *testing.T) {
		tr := sample().Build(100)
		n := tr.Len() + 1
		m := tr.Mask()
		assert.True(t, m[0])
		for c := 1; c < n; c++ {
			assert.Falsef(t, m[c], "the root must not attend slot %d", c)
		}
	})

	t.Run("every slot attends itself", func(t *testing.T) {
		tr := sample().Build(100)
		n := tr.Len() + 1
		m := tr.Mask()
		require.Len(t, m, n*n)
		for r := 0; r < n; r++ {
			assert.Truef(t, m[r*n+r], "slot %d does not attend itself", r)
		}
	})

	t.Run("the attended slots of a node are the depth of that node", func(t *testing.T) {
		tr := sample().Build(100)
		n := tr.Len() + 1
		m := tr.Mask()
		d := tr.Depths()
		for i := range tr.Nodes {
			count := 0
			for c := 0; c < n; c++ {
				if m[(i+1)*n+c] {
					count++
				}
			}
			assert.Equalf(t, d[i]+1, count, "node %d attends the wrong number of slots", i)
		}
	})

	t.Run("an empty tree has the root alone", func(t *testing.T) {
		assert.Equal(t, []bool{true}, (&Tree{}).Mask())
	})
}

func TestTree_AcceptGreedy(t *testing.T) {
	b := NewBuilder()
	b.Add([]int32{5, 6, 7}, 2)
	b.Add([]int32{5, 9}, 1)
	tr := b.Build(10)

	t.Run("accepts the path the model would have taken and reports the bonus", func(t *testing.T) {
		choice := make([]int32, tr.Len()+1)
		choice[0] = 5
		choice[1] = 9
		for i, nd := range tr.Nodes {
			if nd.Token == 9 {
				choice[i+1] = 4
			}
		}
		acc, bonus := tr.AcceptGreedy(choice)
		require.Len(t, acc, 2)
		assert.Equal(t, int32(9), tr.Nodes[acc[1]].Token)
		assert.Equal(t, int32(4), bonus)
	})

	t.Run("accepts nothing when the first choice is not in the tree", func(t *testing.T) {
		choice := make([]int32, tr.Len()+1)
		choice[0] = 42
		acc, bonus := tr.AcceptGreedy(choice)
		assert.Empty(t, acc)
		assert.Equal(t, int32(42), bonus)
	})

	t.Run("accepts the whole branch and then the bonus", func(t *testing.T) {
		choice := make([]int32, tr.Len()+1)
		choice[0] = 5
		for i, nd := range tr.Nodes {
			switch nd.Token {
			case 5:
				choice[i+1] = 6
			case 6:
				choice[i+1] = 7
			case 7:
				choice[i+1] = 11
			}
		}
		acc, bonus := tr.AcceptGreedy(choice)
		require.Len(t, acc, 3)
		assert.Equal(t, []int32{5, 6, 7}, []int32{tr.Nodes[acc[0]].Token, tr.Nodes[acc[1]].Token, tr.Nodes[acc[2]].Token})
		assert.Equal(t, int32(11), bonus)
	})
}

func TestTree_AcceptSampling(t *testing.T) {
	p := []float32{0.4, 0.3, 0.15, 0.1, 0.05}
	b := NewBuilder()
	b.Add([]int32{1}, 3)
	b.Add([]int32{4}, 2)
	b.Add([]int32{0}, 1)
	tr := b.Build(10)

	t.Run("the first emitted token follows the model distribution exactly", func(t *testing.T) {
		rng := rand.New(rand.NewSource(1))
		counts := make([]float64, len(p))
		const n = 200000
		for i := 0; i < n; i++ {
			acc, bonus := tr.AcceptSampling(func(int) []float32 { return p }, rng)
			first := bonus
			if len(acc) > 0 {
				first = tr.Nodes[acc[0]].Token
			}
			counts[first]++
		}
		for i := range p {
			assert.InDeltaf(t, float64(p[i]), counts[i]/n, 0.006, "token %d", i)
		}
	})

	t.Run("accepts a child the model is certain about", func(t *testing.T) {
		certain := []float32{0, 1, 0, 0, 0}
		rng := rand.New(rand.NewSource(2))
		acc, _ := tr.AcceptSampling(func(int) []float32 { return certain }, rng)
		require.NotEmpty(t, acc)
		assert.Equal(t, int32(1), tr.Nodes[acc[0]].Token)
	})

	t.Run("falls back to the residual when the model rules every child out", func(t *testing.T) {
		// Only token 2 has mass, and no child of the root drafts it.
		only2 := []float32{0, 0, 1, 0, 0}
		rng := rand.New(rand.NewSource(3))
		acc, bonus := tr.AcceptSampling(func(int) []float32 { return only2 }, rng)
		assert.Empty(t, acc)
		assert.Equal(t, int32(2), bonus)
	})
}

func TestSampleDist(t *testing.T) {
	t.Run("draws the only token with mass", func(t *testing.T) {
		rng := rand.New(rand.NewSource(1))
		for i := 0; i < 20; i++ {
			assert.Equal(t, int32(2), sampleDist([]float32{0, 0, 1, 0}, rng))
		}
	})

	t.Run("follows the distribution", func(t *testing.T) {
		p := []float32{0.5, 0.25, 0.25}
		rng := rand.New(rand.NewSource(4))
		counts := make([]float64, len(p))
		const n = 100000
		for i := 0; i < n; i++ {
			counts[sampleDist(p, rng)]++
		}
		for i := range p {
			assert.InDeltaf(t, float64(p[i]), counts[i]/n, 0.01, "token %d", i)
		}
	})

	t.Run("falls back to the last token with mass when the draw overshoots", func(t *testing.T) {
		// The mass sums to less than one, so a high draw runs past the end.
		rng := rand.New(rand.NewSource(5))
		got := map[int32]bool{}
		for i := 0; i < 500; i++ {
			got[sampleDist([]float32{0.1, 0.1, 0}, rng)] = true
		}
		assert.NotContains(t, got, int32(2), "a token without mass is never drawn")
	})

	t.Run("an all-zero distribution gives token zero", func(t *testing.T) {
		assert.Zero(t, sampleDist([]float32{0, 0, 0}, rand.New(rand.NewSource(6))))
	})
}

func TestTree_RootEntropy(t *testing.T) {
	t.Run("is zero when one root child has all the weight", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1, 2}, 5)
		assert.InDelta(t, 0.0, b.Build(10).RootEntropy(), 1e-12)
	})

	t.Run("is one bit for two equal root children", func(t *testing.T) {
		b := NewBuilder()
		b.Add([]int32{1}, 1)
		b.Add([]int32{2}, 1)
		assert.InDelta(t, 1.0, b.Build(10).RootEntropy(), 1e-12)
	})

	t.Run("is log2 of the count for n equal root children", func(t *testing.T) {
		b := NewBuilder()
		for tok := int32(1); tok <= 8; tok++ {
			b.Add([]int32{tok}, 1)
		}
		assert.InDelta(t, math.Log2(8), b.Build(20).RootEntropy(), 1e-12)
	})

	t.Run("counts only the root level", func(t *testing.T) {
		deep := NewBuilder()
		deep.Add([]int32{1, 2, 3, 4}, 1)
		assert.InDelta(t, 0.0, deep.Build(10).RootEntropy(), 1e-12)
	})

	t.Run("is zero for an empty tree", func(t *testing.T) {
		assert.Zero(t, (&Tree{}).RootEntropy())
	})
}
