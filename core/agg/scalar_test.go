package agg

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCount_n(t *testing.T) {
	t.Run("keeps a configured width of one to eight", func(t *testing.T) {
		assert.Equal(t, 1, Count{Bytes: 1}.n())
		assert.Equal(t, 8, Count{Bytes: 8}.n())
	})

	t.Run("defaults to eight bytes", func(t *testing.T) {
		assert.Equal(t, 8, Count{}.n())
		assert.Equal(t, 8, Count{Bytes: 9}.n())
	})
}

func TestCount_Identity(t *testing.T) {
	t.Run("is zero", func(t *testing.T) {
		assert.Equal(t, uint64(0), Count{}.Identity())
	})
}

func TestCount_Merge(t *testing.T) {
	t.Run("adds the two counts", func(t *testing.T) {
		dst := uint64(5)
		Count{}.Merge(&dst, 7)
		assert.Equal(t, uint64(12), dst)
	})

	t.Run("wraps at the uint64 maximum", func(t *testing.T) {
		dst := uint64(math.MaxUint64)
		Count{}.Merge(&dst, 2)
		assert.Equal(t, uint64(1), dst)
	})

	t.Run("obeys the monoid laws", func(t *testing.T) {
		assertMonoidLaws(t, fxCount())
		assertMergeKeepsSrc(t, fxCount())
	})
}

func TestCount_Sub(t *testing.T) {
	t.Run("subtracts the count", func(t *testing.T) {
		dst := uint64(12)
		Count{}.Sub(&dst, 7)
		assert.Equal(t, uint64(5), dst)
	})

	t.Run("is the exact group inverse of Merge", func(t *testing.T) {
		assertGroupLaws[uint64](t, fxCount(), Count{Bytes: 4})
	})
}

func TestCount_Clone(t *testing.T) {
	t.Run("returns the same count", func(t *testing.T) {
		assert.Equal(t, uint64(42), Count{}.Clone(42))
	})

	t.Run("gives an independent state", func(t *testing.T) {
		assertCloneIndependent(t, fxCount())
	})
}

func TestCount_Width(t *testing.T) {
	t.Run("is the encoded width", func(t *testing.T) {
		assert.Equal(t, 4, Count{Bytes: 4}.Width())
		assert.Equal(t, 8, Count{}.Width())
	})
}

func TestCount_Version(t *testing.T) {
	t.Run("is one", func(t *testing.T) {
		assert.Equal(t, uint8(1), Count{}.Version())
	})
}

func TestCount_Spec(t *testing.T) {
	t.Run("carries the type id, the version and the width", func(t *testing.T) {
		assert.Equal(t, []byte{idCount, 1, 4}, Count{Bytes: 4}.Spec())
	})

	t.Run("differs between widths", func(t *testing.T) {
		assert.NotEqual(t, Count{Bytes: 4}.Spec(), Count{Bytes: 8}.Spec())
	})
}

func TestCount_Put(t *testing.T) {
	t.Run("writes the count little-endian", func(t *testing.T) {
		assert.Equal(t, []byte{0x34, 0x12, 0, 0}, Count{Bytes: 4}.Put(nil, 0x1234))
	})

	t.Run("saturates at the encoded width", func(t *testing.T) {
		assert.Equal(t, []byte{0xff, 0xff}, Count{Bytes: 2}.Put(nil, 1<<40))
	})

	t.Run("appends exactly Width bytes", func(t *testing.T) {
		assertPutWidth(t, fxCount())
	})
}

func TestCount_Get(t *testing.T) {
	t.Run("reads the count back", func(t *testing.T) {
		got, n, err := Count{Bytes: 4}.Get([]byte{0x34, 0x12, 0, 0, 0xff})
		require.NoError(t, err)
		assert.Equal(t, uint64(0x1234), got)
		assert.Equal(t, 4, n)
	})

	t.Run("reports ErrShort for a buffer below the width", func(t *testing.T) {
		_, _, err := Count{Bytes: 4}.Get([]byte{1, 2, 3})
		assert.ErrorIs(t, err, ErrShort)
	})

	t.Run("round trips what Put wrote", func(t *testing.T) {
		assertGetRoundTrip(t, fxCount())
	})

	t.Run("decodes arbitrary bytes without panicking", func(t *testing.T) {
		assertRandomBytesDecode(t, fxCount())
	})
}

func TestSum_Identity(t *testing.T) {
	t.Run("is zero", func(t *testing.T) {
		assert.Equal(t, int64(0), Sum{}.Identity())
	})
}

func TestSum_Merge(t *testing.T) {
	t.Run("adds the two sums", func(t *testing.T) {
		dst := int64(-5)
		Sum{}.Merge(&dst, 7)
		assert.Equal(t, int64(2), dst)
	})

	t.Run("obeys the monoid laws", func(t *testing.T) {
		assertMonoidLaws(t, fxSum())
		assertMergeKeepsSrc(t, fxSum())
	})
}

func TestSum_Sub(t *testing.T) {
	t.Run("subtracts the sum", func(t *testing.T) {
		dst := int64(2)
		Sum{}.Sub(&dst, 7)
		assert.Equal(t, int64(-5), dst)
	})

	t.Run("is the exact group inverse of Merge", func(t *testing.T) {
		assertGroupLaws[int64](t, fxSum(), Sum{})
	})
}

func TestSum_Clone(t *testing.T) {
	t.Run("returns the same sum", func(t *testing.T) {
		assert.Equal(t, int64(-42), Sum{}.Clone(-42))
	})

	t.Run("gives an independent state", func(t *testing.T) {
		assertCloneIndependent(t, fxSum())
	})
}

func TestSum_Width(t *testing.T) {
	t.Run("is eight bytes", func(t *testing.T) {
		assert.Equal(t, 8, Sum{}.Width())
	})
}

func TestSum_Version(t *testing.T) {
	t.Run("is one", func(t *testing.T) {
		assert.Equal(t, uint8(1), Sum{}.Version())
	})
}

func TestSum_Spec(t *testing.T) {
	t.Run("carries the type id and the version without parameters", func(t *testing.T) {
		assert.Equal(t, []byte{idSum, 1}, Sum{}.Spec())
	})
}

func TestSum_Put(t *testing.T) {
	t.Run("writes the two's complement little-endian", func(t *testing.T) {
		assert.Equal(t, []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}, Sum{}.Put(nil, -1))
	})

	t.Run("appends exactly Width bytes", func(t *testing.T) {
		assertPutWidth(t, fxSum())
	})
}

func TestSum_Get(t *testing.T) {
	t.Run("reads negative sums back", func(t *testing.T) {
		got, n, err := Sum{}.Get(Sum{}.Put(nil, -1234))
		require.NoError(t, err)
		assert.Equal(t, int64(-1234), got)
		assert.Equal(t, 8, n)
	})

	t.Run("reports ErrShort below eight bytes", func(t *testing.T) {
		_, _, err := Sum{}.Get(make([]byte, 7))
		assert.ErrorIs(t, err, ErrShort)
	})

	t.Run("round trips what Put wrote", func(t *testing.T) {
		assertGetRoundTrip(t, fxSum())
	})

	t.Run("decodes arbitrary bytes without panicking", func(t *testing.T) {
		assertRandomBytesDecode(t, fxSum())
	})
}

func TestRange_Empty(t *testing.T) {
	t.Run("is empty while nothing was observed", func(t *testing.T) {
		assert.True(t, MinMax{}.Identity().Empty())
	})

	t.Run("is not empty after one observation", func(t *testing.T) {
		r := MinMax{}.Identity()
		MinMax{}.Observe(&r, 7)
		assert.False(t, r.Empty())
	})

	t.Run("is not empty for a single point", func(t *testing.T) {
		assert.False(t, Range{Min: 5, Max: 5}.Empty())
	})
}

func TestMinMax_Identity(t *testing.T) {
	t.Run("is the empty range", func(t *testing.T) {
		assert.Equal(t, Range{Min: math.MaxInt64, Max: math.MinInt64}, MinMax{}.Identity())
	})
}

func TestMinMax_Clone(t *testing.T) {
	t.Run("returns the same range", func(t *testing.T) {
		assert.Equal(t, Range{1, 2}, MinMax{}.Clone(Range{1, 2}))
	})

	t.Run("gives an independent state", func(t *testing.T) {
		assertCloneIndependent(t, fxMinMax())
	})
}

func TestMinMax_Merge(t *testing.T) {
	t.Run("widens the range to cover both", func(t *testing.T) {
		dst := Range{Min: 3, Max: 4}
		MinMax{}.Merge(&dst, Range{Min: -1, Max: 9})
		assert.Equal(t, Range{Min: -1, Max: 9}, dst)
	})

	t.Run("leaves a covering range alone", func(t *testing.T) {
		dst := Range{Min: -10, Max: 10}
		MinMax{}.Merge(&dst, Range{Min: 0, Max: 1})
		assert.Equal(t, Range{Min: -10, Max: 10}, dst)
	})

	t.Run("obeys the monoid laws", func(t *testing.T) {
		assertMonoidLaws(t, fxMinMax())
		assertMergeKeepsSrc(t, fxMinMax())
	})
}

func TestMinMax_Observe(t *testing.T) {
	t.Run("folds one value in", func(t *testing.T) {
		r := MinMax{}.Identity()
		MinMax{}.Observe(&r, 5)
		MinMax{}.Observe(&r, -2)
		assert.Equal(t, Range{Min: -2, Max: 5}, r)
	})

	t.Run("observing the same value twice changes nothing", func(t *testing.T) {
		r := MinMax{}.Identity()
		MinMax{}.Observe(&r, 5)
		once := r
		MinMax{}.Observe(&r, 5)
		assert.Equal(t, once, r)
	})
}

func TestMinMax_Width(t *testing.T) {
	t.Run("is sixteen bytes", func(t *testing.T) {
		assert.Equal(t, 16, MinMax{}.Width())
	})
}

func TestMinMax_Version(t *testing.T) {
	t.Run("is one", func(t *testing.T) {
		assert.Equal(t, uint8(1), MinMax{}.Version())
	})
}

func TestMinMax_Spec(t *testing.T) {
	t.Run("carries the type id and the version without parameters", func(t *testing.T) {
		assert.Equal(t, []byte{idMinMax, 1}, MinMax{}.Spec())
	})
}

func TestMinMax_Put(t *testing.T) {
	t.Run("writes the minimum before the maximum", func(t *testing.T) {
		got := MinMax{}.Put(nil, Range{Min: 1, Max: 2})
		require.Len(t, got, 16)
		assert.Equal(t, uint64(1), getU(got, 8))
		assert.Equal(t, uint64(2), getU(got[8:], 8))
	})

	t.Run("appends exactly Width bytes", func(t *testing.T) {
		assertPutWidth(t, fxMinMax())
	})
}

func TestMinMax_Get(t *testing.T) {
	t.Run("reads the range back, the empty one included", func(t *testing.T) {
		id := MinMax{}.Identity()
		got, n, err := MinMax{}.Get(MinMax{}.Put(nil, id))
		require.NoError(t, err)
		assert.Equal(t, id, got)
		assert.Equal(t, 16, n)
	})

	t.Run("reports ErrShort below sixteen bytes", func(t *testing.T) {
		_, _, err := MinMax{}.Get(make([]byte, 15))
		assert.ErrorIs(t, err, ErrShort)
	})

	t.Run("round trips what Put wrote", func(t *testing.T) {
		assertGetRoundTrip(t, fxMinMax())
	})

	t.Run("decodes arbitrary bytes without panicking", func(t *testing.T) {
		assertRandomBytesDecode(t, fxMinMax())
	})
}
