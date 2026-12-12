package agg

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// bloomFilled returns a filter sized for n keys at rate p, the union of two
// halves of the inserted keys, and the keys themselves.
func bloomFilled(t *testing.T, n int, p float64, seed int64) (Bloom, Bits, []uint64) {
	t.Helper()
	b := NewBloom(n, p)
	r := rand.New(rand.NewSource(seed))
	s1, s2 := b.Identity(), b.Identity()
	keys := make([]uint64, n)
	for i := range keys {
		keys[i] = r.Uint64()
		if i%2 == 0 {
			b.Add(s1, keys[i])
		} else {
			b.Add(s2, keys[i])
		}
	}
	return b, mergeAll[Bits](b, s1, s2), keys
}

func TestNewBloom(t *testing.T) {
	t.Run("sizes the filter for the requested rate", func(t *testing.T) {
		b := NewBloom(1000, 0.01)
		assert.Equal(t, 150, b.Words)
		assert.Equal(t, 7, b.K)
	})

	t.Run("a tighter rate needs more words", func(t *testing.T) {
		assert.Greater(t, NewBloom(1000, 0.001).Words, NewBloom(1000, 0.01).Words)
	})

	t.Run("treats a key count below one as one", func(t *testing.T) {
		assert.Equal(t, NewBloom(1, 0.01), NewBloom(0, 0.01))
	})

	t.Run("probes at least once", func(t *testing.T) {
		assert.GreaterOrEqual(t, NewBloom(1000, 0.9).K, 1)
	})
}

func TestBloom_words(t *testing.T) {
	t.Run("keeps the configured word count", func(t *testing.T) {
		assert.Equal(t, 4, Bloom{Words: 4}.words())
	})

	t.Run("is at least one", func(t *testing.T) {
		assert.Equal(t, 1, Bloom{}.words())
	})
}

func TestBloom_k(t *testing.T) {
	t.Run("keeps the configured probe count", func(t *testing.T) {
		assert.Equal(t, 5, Bloom{K: 5}.k())
	})

	t.Run("is at least one", func(t *testing.T) {
		assert.Equal(t, 1, Bloom{}.k())
	})
}

func TestBloom_Identity(t *testing.T) {
	t.Run("is an empty filter of the configured size", func(t *testing.T) {
		assert.Equal(t, make(Bits, 4), Bloom{Words: 4}.Identity())
	})

	t.Run("owns its memory", func(t *testing.T) {
		b := Bloom{Words: 2, K: 3}
		x, y := b.Identity(), b.Identity()
		b.Add(x, 1)
		assert.Equal(t, make(Bits, 2), y)
	})
}

func TestBloom_Clone(t *testing.T) {
	t.Run("copies the bits", func(t *testing.T) {
		b := Bloom{Words: 2, K: 3}
		s := b.Identity()
		b.Add(s, 7)
		assert.Equal(t, s, b.Clone(s))
	})

	t.Run("does not share the word slice", func(t *testing.T) {
		b := Bloom{Words: 2, K: 3}
		s := b.Identity()
		c := b.Clone(s)
		c[0] = 1
		assert.Zero(t, s[0])
	})

	t.Run("gives an independent state", func(t *testing.T) {
		assertCloneIndependent(t, fxBloom())
	})
}

func TestBloom_Merge(t *testing.T) {
	t.Run("is the bitwise union", func(t *testing.T) {
		b := Bloom{Words: 2, K: 3}
		dst := Bits{0b0101, 0}
		b.Merge(&dst, Bits{0b0011, 1})
		assert.Equal(t, Bits{0b0111, 1}, dst)
	})

	t.Run("is idempotent", func(t *testing.T) {
		b := Bloom{Words: 2, K: 3}
		s := b.Identity()
		b.Add(s, 1)
		once := b.Clone(s)
		b.Merge(&s, once)
		assert.Equal(t, once, s)
	})

	t.Run("obeys the monoid laws", func(t *testing.T) {
		assertMonoidLaws(t, fxBloom())
		assertMergeKeepsSrc(t, fxBloom())
	})
}

func TestBloom_Add(t *testing.T) {
	t.Run("sets at most K bits", func(t *testing.T) {
		b := Bloom{Words: 16, K: 5}
		s := b.Identity()
		b.Add(s, 1234)
		assert.LessOrEqual(t, int(b.Fill(s)*float64(len(s)*64)+0.5), 5)
	})

	t.Run("adding the same key twice changes nothing", func(t *testing.T) {
		b := Bloom{Words: 16, K: 5}
		s := b.Identity()
		b.Add(s, 1234)
		once := b.Clone(s)
		b.Add(s, 1234)
		assert.Equal(t, once, s)
	})
}

func TestBloom_Has(t *testing.T) {
	t.Run("finds every inserted key, after a union too", func(t *testing.T) {
		b, u, keys := bloomFilled(t, 1000, 0.01, 5)
		for _, k := range keys {
			require.True(t, b.Has(u, k), "false negative for key %d", k)
		}
	})

	t.Run("says no on an empty filter", func(t *testing.T) {
		b := Bloom{Words: 4, K: 5}
		assert.False(t, b.Has(b.Identity(), 7))
	})

	t.Run("stays within twice the requested false-positive rate", func(t *testing.T) {
		b, u, _ := bloomFilled(t, 1000, 0.01, 5)
		r := rand.New(rand.NewSource(77))
		const probes = 200000
		fp := 0
		for i := 0; i < probes; i++ {
			if b.Has(u, r.Uint64()) {
				fp++
			}
		}
		assert.LessOrEqual(t, float64(fp)/probes, 0.02)
	})
}

func TestBloom_Fill(t *testing.T) {
	t.Run("is zero for an empty filter", func(t *testing.T) {
		b := Bloom{Words: 4, K: 5}
		assert.Zero(t, b.Fill(b.Identity()))
	})

	t.Run("is one for a full filter", func(t *testing.T) {
		b := Bloom{Words: 2, K: 5}
		assert.Equal(t, 1.0, b.Fill(Bits{math.MaxUint64, math.MaxUint64}))
	})

	t.Run("is the fraction of set bits", func(t *testing.T) {
		b := Bloom{Words: 2, K: 5}
		assert.Equal(t, 2.0/128, b.Fill(Bits{0b11, 0}))
	})
}

func TestBloom_FalsePositiveRate(t *testing.T) {
	t.Run("is zero for an empty filter", func(t *testing.T) {
		b := Bloom{Words: 4, K: 5}
		assert.Zero(t, b.FalsePositiveRate(b.Identity()))
	})

	t.Run("is one for a full filter", func(t *testing.T) {
		b := Bloom{Words: 2, K: 5}
		assert.Equal(t, 1.0, b.FalsePositiveRate(Bits{math.MaxUint64, math.MaxUint64}))
	})

	t.Run("predicts the measured rate of a filter at its design load", func(t *testing.T) {
		b, u, _ := bloomFilled(t, 1000, 0.01, 5)
		assert.InDelta(t, 0.01, b.FalsePositiveRate(u), 0.01)
	})
}

func TestBloom_Cardinality(t *testing.T) {
	t.Run("is zero for an empty filter", func(t *testing.T) {
		b := Bloom{Words: 4, K: 5}
		assert.Zero(t, b.Cardinality(b.Identity()))
	})

	t.Run("estimates the inserted keys within ten percent", func(t *testing.T) {
		b, u, keys := bloomFilled(t, 1000, 0.01, 5)
		assert.InEpsilon(t, float64(len(keys)), b.Cardinality(u), 0.1)
	})

	t.Run("is infinite for a saturated filter", func(t *testing.T) {
		b := Bloom{Words: 1, K: 5}
		assert.True(t, math.IsInf(b.Cardinality(Bits{math.MaxUint64}), 1))
	})
}

func TestBloom_Width(t *testing.T) {
	t.Run("is eight bytes per word", func(t *testing.T) {
		assert.Equal(t, 32, Bloom{Words: 4, K: 5}.Width())
	})
}

func TestBloom_Version(t *testing.T) {
	t.Run("is one", func(t *testing.T) {
		assert.Equal(t, uint8(1), Bloom{}.Version())
	})
}

func TestBloom_Spec(t *testing.T) {
	t.Run("carries the word count and the probe count", func(t *testing.T) {
		assert.Equal(t, []byte{idBloom, 1, 4, 5}, Bloom{Words: 4, K: 5}.Spec())
	})
}

func TestBloom_Put(t *testing.T) {
	t.Run("writes the words little-endian", func(t *testing.T) {
		got := Bloom{Words: 1, K: 1}.Put(nil, Bits{0x0201})
		assert.Equal(t, []byte{0x01, 0x02, 0, 0, 0, 0, 0, 0}, got)
	})

	t.Run("panics on a size mismatch", func(t *testing.T) {
		assert.PanicsWithValue(t, "agg: Bloom size mismatch", func() { Bloom{Words: 2}.Put(nil, Bits{1}) })
	})

	t.Run("appends exactly Width bytes", func(t *testing.T) {
		assertPutWidth(t, fxBloom())
	})
}

func TestBloom_Get(t *testing.T) {
	t.Run("reads the words back", func(t *testing.T) {
		b := Bloom{Words: 2, K: 5}
		s := Bits{0x0201, math.MaxUint64}
		got, n, err := b.Get(b.Put(nil, s))
		require.NoError(t, err)
		assert.Equal(t, s, got)
		assert.Equal(t, b.Width(), n)
	})

	t.Run("reports ErrShort below the width", func(t *testing.T) {
		b := Bloom{Words: 2, K: 5}
		_, _, err := b.Get(make([]byte, b.Width()-1))
		assert.ErrorIs(t, err, ErrShort)
	})

	t.Run("round trips what Put wrote", func(t *testing.T) {
		assertGetRoundTrip(t, fxBloom())
	})

	t.Run("decodes arbitrary bytes without panicking", func(t *testing.T) {
		assertRandomBytesDecode(t, fxBloom())
	})
}
