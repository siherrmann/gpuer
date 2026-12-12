package agg

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestHistogram_n(t *testing.T) {
	t.Run("keeps a configured bucket width", func(t *testing.T) {
		assert.Equal(t, 2, Histogram{Bytes: 2}.n())
	})

	t.Run("defaults to four bytes", func(t *testing.T) {
		assert.Equal(t, 4, Histogram{}.n())
		assert.Equal(t, 4, Histogram{Bytes: 9}.n())
	})
}

func TestHistogram_Identity(t *testing.T) {
	t.Run("is one zero counter per bucket", func(t *testing.T) {
		assert.Equal(t, Counts{0, 0, 0}, Histogram{Buckets: 3}.Identity())
	})

	t.Run("owns its memory", func(t *testing.T) {
		h := Histogram{Buckets: 2}
		a, b := h.Identity(), h.Identity()
		a[0] = 5
		assert.Zero(t, b[0])
	})
}

func TestHistogram_Clone(t *testing.T) {
	t.Run("copies the counters", func(t *testing.T) {
		assert.Equal(t, Counts{1, 2}, Histogram{Buckets: 2}.Clone(Counts{1, 2}))
	})

	t.Run("does not share the slice", func(t *testing.T) {
		s := Counts{1, 2}
		c := Histogram{Buckets: 2}.Clone(s)
		c[0] = 99
		assert.Equal(t, uint64(1), s[0])
	})

	t.Run("gives an independent state", func(t *testing.T) {
		assertCloneIndependent(t, fxHist())
	})
}

func TestHistogram_check(t *testing.T) {
	t.Run("accepts a state with the configured bucket count", func(t *testing.T) {
		assert.NotPanics(t, func() { Histogram{Buckets: 2}.check(Counts{0, 0}) })
	})

	t.Run("panics on a bucket mismatch", func(t *testing.T) {
		assert.PanicsWithValue(t, "agg: Histogram bucket mismatch", func() {
			Histogram{Buckets: 2}.check(Counts{0})
		})
	})
}

func TestHistogram_Merge(t *testing.T) {
	h := Histogram{Buckets: 3}

	t.Run("adds the counters bucket by bucket", func(t *testing.T) {
		dst := Counts{1, 2, 3}
		h.Merge(&dst, Counts{10, 20, 30})
		assert.Equal(t, Counts{11, 22, 33}, dst)
	})

	t.Run("panics on a bucket mismatch", func(t *testing.T) {
		dst := h.Identity()
		assert.Panics(t, func() { h.Merge(&dst, Counts{1}) })
	})

	t.Run("obeys the monoid laws", func(t *testing.T) {
		assertMonoidLaws(t, fxHist())
		assertMergeKeepsSrc(t, fxHist())
	})
}

func TestHistogram_Sub(t *testing.T) {
	h := Histogram{Buckets: 3}

	t.Run("subtracts the counters bucket by bucket", func(t *testing.T) {
		dst := Counts{11, 22, 33}
		h.Sub(&dst, Counts{10, 20, 30})
		assert.Equal(t, Counts{1, 2, 3}, dst)
	})

	t.Run("panics on a bucket mismatch", func(t *testing.T) {
		dst := h.Identity()
		assert.Panics(t, func() { h.Sub(&dst, Counts{1}) })
	})

	t.Run("is the exact group inverse of Merge", func(t *testing.T) {
		assertGroupLaws[Counts](t, fxHist(), Histogram{Buckets: 8, Bytes: 4})
	})
}

func TestHistogram_Add(t *testing.T) {
	h := Histogram{Buckets: 3}

	t.Run("adds to the given bucket", func(t *testing.T) {
		s := h.Identity()
		h.Add(s, 1, 5)
		assert.Equal(t, Counts{0, 5, 0}, s)
	})

	t.Run("clamps a negative index to the first bucket", func(t *testing.T) {
		s := h.Identity()
		h.Add(s, -3, 2)
		assert.Equal(t, Counts{2, 0, 0}, s)
	})

	t.Run("clamps an index past the end to the last bucket", func(t *testing.T) {
		s := h.Identity()
		h.Add(s, 99, 2)
		assert.Equal(t, Counts{0, 0, 2}, s)
	})

	t.Run("panics on a bucket mismatch", func(t *testing.T) {
		assert.Panics(t, func() { h.Add(Counts{0}, 0, 1) })
	})
}

func TestHistogram_Width(t *testing.T) {
	t.Run("is one bucket width per bucket", func(t *testing.T) {
		assert.Equal(t, 8*4, Histogram{Buckets: 8, Bytes: 4}.Width())
		assert.Equal(t, 8*2, Histogram{Buckets: 8, Bytes: 2}.Width())
	})
}

func TestHistogram_Version(t *testing.T) {
	t.Run("is one", func(t *testing.T) {
		assert.Equal(t, uint8(1), Histogram{}.Version())
	})
}

func TestHistogram_Spec(t *testing.T) {
	t.Run("carries the bucket count and the bucket width", func(t *testing.T) {
		assert.Equal(t, []byte{idHistogram, 1, 8, 2}, Histogram{Buckets: 8, Bytes: 2}.Spec())
	})
}

func TestHistogram_Put(t *testing.T) {
	t.Run("writes one counter per bucket", func(t *testing.T) {
		got := Histogram{Buckets: 2, Bytes: 2}.Put(nil, Counts{1, 0x0201})
		assert.Equal(t, []byte{1, 0, 0x01, 0x02}, got)
	})

	t.Run("saturates a counter at its bucket width", func(t *testing.T) {
		got := Histogram{Buckets: 1, Bytes: 1}.Put(nil, Counts{1 << 20})
		assert.Equal(t, []byte{0xff}, got)
	})

	t.Run("panics on a bucket mismatch", func(t *testing.T) {
		assert.Panics(t, func() { Histogram{Buckets: 2}.Put(nil, Counts{1}) })
	})

	t.Run("appends exactly Width bytes", func(t *testing.T) {
		assertPutWidth(t, fxHist())
	})
}

func TestHistogram_Get(t *testing.T) {
	t.Run("reads the counters back", func(t *testing.T) {
		h := Histogram{Buckets: 2, Bytes: 2}
		got, n, err := h.Get([]byte{1, 0, 0x01, 0x02, 0xff})
		require.NoError(t, err)
		assert.Equal(t, Counts{1, 0x0201}, got)
		assert.Equal(t, 4, n)
	})

	t.Run("reports ErrShort below the width", func(t *testing.T) {
		_, _, err := Histogram{Buckets: 2, Bytes: 2}.Get([]byte{1, 2, 3})
		assert.ErrorIs(t, err, ErrShort)
	})

	t.Run("round trips what Put wrote", func(t *testing.T) {
		assertGetRoundTrip(t, fxHist())
	})

	t.Run("decodes arbitrary bytes without panicking", func(t *testing.T) {
		assertRandomBytesDecode(t, fxHist())
	})
}
