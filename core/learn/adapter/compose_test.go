package adapter

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCompose(t *testing.T) {
	t.Run("applies the sum of the parts' updates", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		a := randFile(r, 4, 6, 5, 8, "blk.0.attn_q", "blk.1.attn_q")
		b := randFile(r, 3, 6, 5, 3, "blk.0.attn_q") // fewer layers, another alpha
		c, err := Compose([]Part{{a, 1}, {b, 0.5}}, 10)
		require.NoError(t, err)
		for _, base := range []string{"blk.0.attn_q", "blk.1.attn_q"} {
			want := delta(a, base, float64(a.Scale()))
			if base == "blk.0.attn_q" {
				wb := delta(b, base, float64(b.Scale())*0.5)
				for o := range want {
					for i := range want[o] {
						want[o][i] += wb[o][i]
					}
				}
			}
			got := delta(c, base, 1)
			for o := range want {
				for i := range want[o] {
					require.InDeltaf(t, want[o][i], got[o][i], 1e-4, "%s [%d,%d]", base, o, i)
				}
			}
		}
	})

	t.Run("the result needs no scaling of its own", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		a := randFile(r, 4, 6, 5, 8, "blk.0.attn_q")
		c, err := Compose([]Part{{a, 1}}, 10)
		require.NoError(t, err)
		assert.Equal(t, 10, c.Rank())
		assert.Equal(t, float32(1), c.Scale())
		assert.Equal(t, "1", c.Meta["composed"])
	})

	t.Run("the result is a valid adapter file", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		c, err := Compose([]Part{{randFile(r, 4, 6, 5, 8, "blk.0.attn_q"), 1}}, 10)
		require.NoError(t, err)
		pairs, err := c.Pairs()
		require.NoError(t, err)
		require.Len(t, pairs, 1)
		assert.Equal(t, []int{10, 6}, pairs[0].A.Shape)
		assert.Equal(t, []int{5, 10}, pairs[0].B.Shape)
	})

	t.Run("the padding rows are zero, so the spare rank is a no-op", func(t *testing.T) {
		r := rand.New(rand.NewSource(2))
		c, err := Compose([]Part{{randFile(r, 2, 4, 3, 2, "blk.0.attn_q"), 1}}, 6)
		require.NoError(t, err)
		A := c.Tensors["blk.0.attn_q.lora_A"]
		for i := 2 * 4; i < len(A.Data); i++ {
			require.Zerof(t, A.Data[i], "A row %d", i/4)
		}
		B := c.Tensors["blk.0.attn_q.lora_B"]
		for row := 0; row < 3; row++ {
			for k := 2; k < 6; k++ {
				require.Zerof(t, B.Data[row*6+k], "B [%d,%d]", row, k)
			}
		}
	})

	t.Run("a scale of zero drops a part without changing the rest", func(t *testing.T) {
		r := rand.New(rand.NewSource(3))
		a := randFile(r, 2, 4, 3, 2, "blk.0.attn_q")
		b := randFile(r, 2, 4, 3, 2, "blk.0.attn_q")
		only, err := Compose([]Part{{a, 1}, {b, 0}}, 6)
		require.NoError(t, err)
		want := delta(a, "blk.0.attn_q", float64(a.Scale()))
		got := delta(only, "blk.0.attn_q", 1)
		for o := range want {
			for i := range want[o] {
				require.InDeltaf(t, want[o][i], got[o][i], 1e-5, "[%d,%d]", o, i)
			}
		}
	})

	t.Run("refuses parts that do not fit the runner's rank", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		a := randFile(r, 4, 6, 5, 8, "blk.0.attn_q")
		b := randFile(r, 3, 6, 5, 3, "blk.0.attn_q")
		_, err := Compose([]Part{{a, 1}, {b, 1}}, 6)
		assert.ErrorContains(t, err, "the runner has 6")
	})

	t.Run("refuses a nil part", func(t *testing.T) {
		_, err := Compose([]Part{{nil, 1}}, 4)
		assert.ErrorContains(t, err, "nil part")
	})

	t.Run("refuses a projection whose shape differs between parts", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		a := randFile(r, 2, 6, 5, 2, "blk.0.attn_q")
		b := randFile(r, 2, 7, 5, 2, "blk.0.attn_q")
		_, err := Compose([]Part{{a, 1}, {b, 1}}, 8)
		assert.ErrorContains(t, err, "in one adapter and")
	})

	t.Run("reports a part whose own pairs do not hold up", func(t *testing.T) {
		broken := sample()
		broken.Meta["rank"] = "3"
		_, err := Compose([]Part{{broken, 1}}, 8)
		assert.Error(t, err)
	})

	t.Run("no part at all is an empty adapter of the pool rank", func(t *testing.T) {
		c, err := Compose(nil, 8)
		require.NoError(t, err)
		assert.Equal(t, 8, c.Rank())
		assert.Empty(t, c.Tensors)
	})
}
