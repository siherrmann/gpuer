package agg

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSumVec_cb(t *testing.T) {
	t.Run("keeps a configured count width", func(t *testing.T) {
		assert.Equal(t, 2, SumVec{CountBytes: 2}.cb())
	})

	t.Run("defaults to four bytes", func(t *testing.T) {
		assert.Equal(t, 4, SumVec{}.cb())
		assert.Equal(t, 4, SumVec{CountBytes: 99}.cb())
	})
}

func TestSumVec_el(t *testing.T) {
	t.Run("is four bytes for an fp32 sum", func(t *testing.T) {
		assert.Equal(t, 4, SumVec{}.el())
	})

	t.Run("is two bytes for a half sum", func(t *testing.T) {
		assert.Equal(t, 2, SumVec{F16: true}.el())
	})
}

func TestSumVec_Identity(t *testing.T) {
	t.Run("is a zero vector of the dimension with no observations", func(t *testing.T) {
		id := SumVec{Dim: 3}.Identity()
		assert.Zero(t, id.N)
		assert.Equal(t, []float32{0, 0, 0}, id.Sum)
	})

	t.Run("owns its memory", func(t *testing.T) {
		v := SumVec{Dim: 2}
		a, b := v.Identity(), v.Identity()
		a.Sum[0] = 5
		assert.Zero(t, b.Sum[0])
	})
}

func TestSumVec_Clone(t *testing.T) {
	t.Run("copies the count and the sum", func(t *testing.T) {
		v := SumVec{Dim: 2}
		s := VecSum{N: 3, Sum: []float32{1, 2}}
		assert.Equal(t, s, v.Clone(s))
	})

	t.Run("does not share the sum slice", func(t *testing.T) {
		v := SumVec{Dim: 2}
		s := VecSum{N: 1, Sum: []float32{1, 2}}
		c := v.Clone(s)
		c.Sum[0] = 99
		assert.Equal(t, float32(1), s.Sum[0])
	})

	t.Run("gives an independent state", func(t *testing.T) {
		assertCloneIndependent(t, fxSumVec(false))
		assertCloneIndependent(t, fxSumVec(true))
	})
}

func TestSumVec_check(t *testing.T) {
	t.Run("accepts a state of the configured dimension", func(t *testing.T) {
		assert.NotPanics(t, func() { SumVec{Dim: 2}.check(VecSum{Sum: []float32{0, 0}}) })
	})

	t.Run("panics on a dimension mismatch", func(t *testing.T) {
		assert.PanicsWithValue(t, "agg: SumVec dimension mismatch", func() {
			SumVec{Dim: 2}.check(VecSum{Sum: []float32{0}})
		})
	})
}

func TestSumVec_Merge(t *testing.T) {
	v := SumVec{Dim: 3}

	t.Run("adds the counts and the vectors element-wise", func(t *testing.T) {
		dst := VecSum{N: 1, Sum: []float32{1, 2, 3}}
		v.Merge(&dst, VecSum{N: 2, Sum: []float32{10, 20, 30}})
		assert.Equal(t, VecSum{N: 3, Sum: []float32{11, 22, 33}}, dst)
	})

	t.Run("panics on a dimension mismatch", func(t *testing.T) {
		dst := v.Identity()
		assert.Panics(t, func() { v.Merge(&dst, VecSum{Sum: []float32{1}}) })
	})

	t.Run("obeys the monoid laws on dyadic values", func(t *testing.T) {
		assertMonoidLaws(t, fxSumVec(false))
		assertMonoidLaws(t, fxSumVec(true))
		assertMergeKeepsSrc(t, fxSumVec(false))
	})

	t.Run("sums 2000 normal vectors over four partitions within fp32 error", func(t *testing.T) {
		const dim = 64
		sv := SumVec{Dim: dim}
		r := rand.New(rand.NewSource(7))
		oracle := make([]float64, dim)
		parts := []VecSum{sv.Identity(), sv.Identity(), sv.Identity(), sv.Identity()}
		for i := 0; i < 2000; i++ {
			vec := make([]float32, dim)
			for j := range vec {
				vec[j] = float32(r.NormFloat64())
				oracle[j] += float64(vec[j])
			}
			sv.Add(&parts[r.Intn(4)], vec)
		}
		s := mergeAll[VecSum](sv, parts...)
		require.Equal(t, uint64(2000), s.N)
		for j := range oracle {
			assert.InDeltaf(t, oracle[j], float64(s.Sum[j]), 1e-3, "element %d", j)
		}
	})
}

func TestSumVec_Sub(t *testing.T) {
	v := SumVec{Dim: 3}

	t.Run("subtracts the counts and the vectors element-wise", func(t *testing.T) {
		dst := VecSum{N: 3, Sum: []float32{11, 22, 33}}
		v.Sub(&dst, VecSum{N: 2, Sum: []float32{10, 20, 30}})
		assert.Equal(t, VecSum{N: 1, Sum: []float32{1, 2, 3}}, dst)
	})

	t.Run("panics on a dimension mismatch", func(t *testing.T) {
		dst := v.Identity()
		assert.Panics(t, func() { v.Sub(&dst, VecSum{Sum: []float32{1}}) })
	})

	t.Run("is the group inverse of Merge on dyadic values", func(t *testing.T) {
		assertGroupLaws[VecSum](t, fxSumVec(false), SumVec{Dim: 8})
		assertGroupLaws[VecSum](t, fxSumVec(true), SumVec{Dim: 8, F16: true})
	})
}

func TestSumVec_Add(t *testing.T) {
	v := SumVec{Dim: 3}

	t.Run("counts the vector and adds it to the sum", func(t *testing.T) {
		s := v.Identity()
		v.Add(&s, []float32{1, 2, 3})
		v.Add(&s, []float32{1, 1, 1})
		assert.Equal(t, VecSum{N: 2, Sum: []float32{2, 3, 4}}, s)
	})

	t.Run("panics when the vector has another dimension", func(t *testing.T) {
		s := v.Identity()
		assert.PanicsWithValue(t, "agg: SumVec dimension mismatch", func() { v.Add(&s, []float32{1, 2}) })
	})
}

func TestSumVec_Mean(t *testing.T) {
	v := SumVec{Dim: 3}

	t.Run("is the sum divided by the count", func(t *testing.T) {
		s := VecSum{N: 4, Sum: []float32{4, 8, 12}}
		assert.Equal(t, []float32{1, 2, 3}, v.Mean(nil, s))
	})

	t.Run("is zero while nothing was observed", func(t *testing.T) {
		assert.Equal(t, []float32{0, 0, 0}, v.Mean(nil, v.Identity()))
	})

	t.Run("appends to dst", func(t *testing.T) {
		got := v.Mean([]float32{9}, VecSum{N: 1, Sum: []float32{1, 2, 3}})
		assert.Equal(t, []float32{9, 1, 2, 3}, got)
	})
}

func TestSumVec_Width(t *testing.T) {
	t.Run("is the count width plus one element per dimension", func(t *testing.T) {
		assert.Equal(t, 4+8*4, SumVec{Dim: 8}.Width())
	})

	t.Run("halves the elements with F16", func(t *testing.T) {
		assert.Equal(t, 4+64*2, SumVec{Dim: 64, F16: true}.Width())
	})
}

func TestSumVec_Version(t *testing.T) {
	t.Run("is one", func(t *testing.T) {
		assert.Equal(t, uint8(1), SumVec{}.Version())
	})
}

func TestSumVec_Spec(t *testing.T) {
	t.Run("carries the dimension, the element format and the count width", func(t *testing.T) {
		assert.Equal(t, []byte{idSumVec, 1, 8, 0, 4}, SumVec{Dim: 8}.Spec())
		assert.Equal(t, []byte{idSumVec, 1, 8, 1, 4}, SumVec{Dim: 8, F16: true}.Spec())
	})
}

func TestSumVec_Put(t *testing.T) {
	t.Run("writes the count and then the elements", func(t *testing.T) {
		got := SumVec{Dim: 1}.Put(nil, VecSum{N: 2, Sum: []float32{1}})
		require.Len(t, got, 8)
		assert.Equal(t, uint64(2), getU(got, 4))
		assert.Equal(t, float32(1), math.Float32frombits(uint32(getU(got[4:], 4))))
	})

	t.Run("panics on a dimension mismatch", func(t *testing.T) {
		assert.Panics(t, func() { SumVec{Dim: 2}.Put(nil, VecSum{Sum: []float32{1}}) })
	})

	t.Run("appends exactly Width bytes", func(t *testing.T) {
		assertPutWidth(t, fxSumVec(false))
		assertPutWidth(t, fxSumVec(true))
	})
}

func TestSumVec_Get(t *testing.T) {
	t.Run("reads the fp32 state back exactly", func(t *testing.T) {
		v := SumVec{Dim: 3}
		s := VecSum{N: 7, Sum: []float32{1.5, -2.25, 1e10}}
		got, n, err := v.Get(v.Put(nil, s))
		require.NoError(t, err)
		assert.Equal(t, s, got)
		assert.Equal(t, v.Width(), n)
	})

	t.Run("rounds the half state to the nearest representable value", func(t *testing.T) {
		v := SumVec{Dim: 1, F16: true}
		got, _, err := v.Get(v.Put(nil, VecSum{N: 1, Sum: []float32{1.0 / 3}}))
		require.NoError(t, err)
		assert.InDelta(t, 1.0/3, got.Sum[0], 1e-3)
	})

	t.Run("reports ErrShort below the width", func(t *testing.T) {
		v := SumVec{Dim: 3}
		_, _, err := v.Get(make([]byte, v.Width()-1))
		assert.ErrorIs(t, err, ErrShort)
	})

	t.Run("round trips what Put wrote", func(t *testing.T) {
		assertGetRoundTrip(t, fxSumVec(false))
		assertGetRoundTrip(t, fxSumVec(true))
	})

	t.Run("decodes arbitrary bytes without panicking", func(t *testing.T) {
		assertRandomBytesDecode(t, fxSumVec(false))
		assertRandomBytesDecode(t, fxSumVec(true))
	})
}

func TestF32toh(t *testing.T) {
	t.Run("gives every half value back bit for bit", func(t *testing.T) {
		for h := 0; h < 1<<16; h++ {
			f := htof32(uint16(h))
			if math.IsNaN(float64(f)) {
				continue
			}
			require.Equalf(t, uint16(h), f32toh(f), "half %04x -> %v", h, f)
		}
	})

	t.Run("stays within half an ulp over the normal range", func(t *testing.T) {
		r := rand.New(rand.NewSource(6))
		for i := 0; i < 100000; i++ {
			x := float32((r.Float64()*2 - 1) * 1000)
			y := htof32(f32toh(x))
			require.LessOrEqualf(t, math.Abs(float64(y-x)), math.Abs(float64(x))*math.Pow(2, -11)+1e-7, "%v -> %v", x, y)
		}
	})

	t.Run("saturates to infinity above the half range", func(t *testing.T) {
		assert.Equal(t, uint16(0x7c00), f32toh(1e9))
		assert.Equal(t, uint16(0xfc00), f32toh(-1e9))
	})

	t.Run("canonicalises NaN", func(t *testing.T) {
		assert.Equal(t, uint16(0x7e00), f32toh(float32(math.NaN())))
	})
}

func TestHtof32(t *testing.T) {
	t.Run("converts the named values exactly", func(t *testing.T) {
		assert.Equal(t, float32(0), htof32(0x0000))
		assert.Equal(t, float32(1), htof32(0x3c00))
		assert.Equal(t, float32(-2), htof32(0xc000))
		assert.Equal(t, float32(65504), htof32(0x7bff))
	})

	t.Run("expands subnormals", func(t *testing.T) {
		assert.Equal(t, float32(1)/16777216, htof32(0x0001))
		assert.Equal(t, -float32(1)/16777216, htof32(0x8001))
	})

	t.Run("maps the exponent-all-ones values to infinity and NaN", func(t *testing.T) {
		assert.True(t, math.IsInf(float64(htof32(0x7c00)), 1))
		assert.True(t, math.IsInf(float64(htof32(0xfc00)), -1))
		assert.True(t, math.IsNaN(float64(htof32(0x7e00))))
	})
}
