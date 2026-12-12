package math

import (
	stdmath "math"
	"runtime"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMoeRoute(t *testing.T) {
	const nTok, nExperts, topK = 2, 4, 2
	type out struct {
		ids, counts, pairs, active, nActive []int32
		wts                                 []float32
		usage                               []uint32
	}
	route := func(logits []float32, flags uint32, scale float32) (out, error) {
		o := out{
			ids: make([]int32, nTok*topK), wts: make([]float32, nTok*topK), counts: make([]int32, moeMaxExperts),
			pairs: make([]int32, moeMaxExperts*nTok), active: make([]int32, moeMaxExperts), nActive: make([]int32, 1), usage: make([]uint32, moeMaxExperts),
		}
		err := moeRoute(logits, o.ids, o.wts, o.counts, o.pairs, o.active, o.nActive, o.usage, nTok, nExperts, topK, flags, scale)
		return o, err
	}
	logits := []float32{1, 3, 2, 0, 5, 0, 0, 4}

	t.Run("softmax top-k with inverse lists", func(t *testing.T) {
		o, err := route(logits, 0, 1)
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 2, 0, 3}, o.ids)
		assert.Equal(t, []int32{1, 1, 1, 1}, o.counts[:4])
		assert.Equal(t, []int32{2, 0, 1, 3}, []int32{o.pairs[0*nTok], o.pairs[1*nTok], o.pairs[2*nTok], o.pairs[3*nTok]})
		assert.Equal(t, int32(4), o.nActive[0])
		assert.Equal(t, []int32{0, 1, 2, 3}, o.active[:4])
		assert.Equal(t, []uint32{1, 1, 1, 1}, o.usage[:4])
		var sum float64
		for _, v := range []float64{1, 3, 2, 0} {
			sum += stdmath.Exp(v)
		}
		assert.InDelta(t, stdmath.Exp(3)/sum, o.wts[0], 1e-6)
	})
	t.Run("renorm makes the selected weights sum to scale", func(t *testing.T) {
		o, err := route(logits, moeFlagRenorm, 2)
		require.NoError(t, err)
		assert.InDelta(t, 2, o.wts[0]+o.wts[1], 1e-5)
		assert.InDelta(t, 2, o.wts[2]+o.wts[3], 1e-5)
		e := stdmath.Exp(1)
		assert.InDelta(t, 2*e/(1+e), o.wts[0], 1e-5)
	})
	t.Run("sigmoid scores", func(t *testing.T) {
		o, err := route(logits, moeFlagSigmoid, 1)
		require.NoError(t, err)
		assert.InDelta(t, 1/(1+stdmath.Exp(-3)), o.wts[0], 1e-6)
		assert.InDelta(t, 1/(1+stdmath.Exp(-2)), o.wts[1], 1e-6)
	})
	t.Run("ties go to the lowest expert index", func(t *testing.T) {
		o, err := route(make([]float32, nTok*nExperts), 0, 1)
		require.NoError(t, err)
		assert.Equal(t, []int32{0, 1, 0, 1}, o.ids)
		assert.Equal(t, []int32{2, 2}, o.counts[:2])
	})
	t.Run("a row of NaN selects distinct experts, lowest index first", func(t *testing.T) {
		nan := float32(stdmath.NaN())
		o, err := route([]float32{nan, nan, nan, nan, 5, 0, 0, 4}, 0, 1)
		require.NoError(t, err)
		assert.Equal(t, []int32{0, 1, 0, 3}, o.ids)
		assert.Equal(t, []int32{2, 1, 0, 1}, o.counts[:4])
	})
	t.Run("NaN ranks below every finite logit", func(t *testing.T) {
		nan := float32(stdmath.NaN())
		o, err := route([]float32{nan, -5, nan, -7, 5, 0, 0, 4}, moeFlagSigmoid, 1)
		require.NoError(t, err)
		assert.Equal(t, []int32{1, 3}, o.ids[:2])
	})
	t.Run("a row of -inf selects distinct experts", func(t *testing.T) {
		inf := float32(stdmath.Inf(-1))
		o, err := route([]float32{inf, inf, inf, inf, inf, inf, inf, inf}, 0, 1)
		require.NoError(t, err)
		assert.Equal(t, []int32{0, 1, 0, 1}, o.ids)
		assert.InDelta(t, 0.25, o.wts[0], 1e-6)
	})
	t.Run("nil usage is allowed", func(t *testing.T) {
		ids, wts := make([]int32, nTok*topK), make([]float32, nTok*topK)
		err := moeRoute(logits, ids, wts, make([]int32, moeMaxExperts), make([]int32, moeMaxExperts*nTok), make([]int32, moeMaxExperts), make([]int32, 1), nil, nTok, nExperts, topK, 0, 1)
		assert.NoError(t, err)
	})
	t.Run("unsupported geometry", func(t *testing.T) {
		z := make([]int32, moeMaxExperts)
		assert.Error(t, moeRoute(logits, z, make([]float32, 8), z, z, z, z, nil, nTok, nExperts, nExperts+1, 0, 1))
		assert.Error(t, moeRoute(logits, z, make([]float32, 8), z, z, z, z, nil, nTok, moeMaxExperts+1, 2, 0, 1))
		assert.Error(t, moeRoute(logits, z, make([]float32, 8), z, z, z, z, nil, nTok, 32, 17, 0, 1))
	})
}

func TestMoeRouteKey(t *testing.T) {
	t.Run("a finite logit is its own key", func(t *testing.T) {
		assert.Equal(t, float32(-2.5), moeRouteKey(-2.5))
		assert.Equal(t, float32(stdmath.MaxFloat32), moeRouteKey(stdmath.MaxFloat32))
	})
	t.Run("NaN and -inf rank as the lowest finite float", func(t *testing.T) {
		assert.Equal(t, float32(-stdmath.MaxFloat32), moeRouteKey(float32(stdmath.NaN())))
		assert.Equal(t, float32(-stdmath.MaxFloat32), moeRouteKey(float32(stdmath.Inf(-1))))
	})
	t.Run("+inf stays the highest", func(t *testing.T) {
		assert.True(t, stdmath.IsInf(float64(moeRouteKey(float32(stdmath.Inf(1)))), 1))
	})
}

func TestMoeExpertGEMV(t *testing.T) {
	const nTok, inDim, outDim, topK, nExperts = 2, 32, 2, 1, 2
	const matBytes = outDim * inDim / 32 * 20
	const d1 = 0x3c00
	units := make([][]byte, nExperts)
	table := make([]byte, nExperts*8)
	for e := range units {
		g, u, dn := q4_1Rows(outDim, inDim, d1, 0, byte(e+1)), q4_1Rows(outDim, inDim, d1, 0, 2), q4_1Rows(outDim, inDim, d1, 0, byte(e+3))
		units[e] = append(append(g, u...), dn...)
		*(*unsafe.Pointer)(unsafe.Pointer(&table[e*8])) = unsafe.Pointer(&units[e][0])
	}
	counts := make([]int32, moeMaxExperts)
	counts[0], counts[1] = 1, 1
	pairs := make([]int32, moeMaxExperts*nTok)
	pairs[0*nTok], pairs[1*nTok] = 0, 1
	active := []int32{0, 1}
	x := make([]float32, nTok*inDim)
	for i := range x {
		x[i] = 0.01
	}

	t.Run("gate up applies silu(gate) times up", func(t *testing.T) {
		out := make([]float32, nTok*topK*outDim)
		moeExpertGEMV(x, table, counts, pairs, active, 2, out, nTok, inDim, outDim, topK, matBytes, true)
		for pair := 0; pair < nTok; pair++ {
			a := float64(32*(pair+1)) * 0.01
			b := float64(32*2) * 0.01
			want := b * a / (1 + stdmath.Exp(-a))
			for r := 0; r < outDim; r++ {
				assert.InDelta(t, want, out[pair*outDim+r], 1e-4, "pair %d row %d", pair, r)
			}
		}
	})
	t.Run("down projects each pair row", func(t *testing.T) {
		xin := make([]float32, nTok*topK*inDim)
		for i := range xin {
			xin[i] = 0.01
		}
		out := make([]float32, nTok*topK*outDim)
		moeExpertGEMV(xin, table, counts, pairs, active, 2, out, nTok, inDim, outDim, topK, matBytes, false)
		for pair := 0; pair < nTok; pair++ {
			assert.InDelta(t, 32*float64(pair+3)*0.01, out[pair*outDim], 1e-4)
		}
	})
	t.Run("experts without pairs are skipped", func(t *testing.T) {
		c := make([]int32, moeMaxExperts)
		out := make([]float32, nTok*outDim)
		moeExpertGEMV(x, table, c, pairs, active, 2, out, nTok, inDim, outDim, topK, matBytes, false)
		assert.Equal(t, make([]float32, nTok*outDim), out)
	})
	runtime.KeepAlive(units)
}

func TestMoeRouteBias(t *testing.T) {
	const nTok, nExperts, topK = 1, 4, 2
	logits := []float32{3, 1, 2, 0}
	route := func(bias []float32, flags uint32) ([]int32, []float32, error) {
		ids, wts := make([]int32, nTok*topK), make([]float32, nTok*topK)
		err := moeRouteBias(logits, ids, wts, make([]int32, moeMaxExperts), make([]int32, moeMaxExperts*nTok), make([]int32, moeMaxExperts), make([]int32, 1), nil, bias, nTok, nExperts, topK, flags, 8)
		return ids, wts, err
	}
	t.Run("the bias changes the selection, not the weights", func(t *testing.T) {
		ids, wts, err := route([]float32{0, 0, 0, 2}, moeFlagSigmoid|moeFlagRenorm)
		require.NoError(t, err)
		assert.Equal(t, []int32{3, 0}, ids)
		s3, s0 := 1/(1+stdmath.Exp(0)), 1/(1+stdmath.Exp(-3))
		assert.InDelta(t, 8*s3/(s3+s0), wts[0], 1e-5)
		assert.InDelta(t, 8*s0/(s3+s0), wts[1], 1e-5)
	})
	t.Run("nil bias is plain routing", func(t *testing.T) {
		ids, _, err := route(nil, moeFlagSigmoid)
		require.NoError(t, err)
		assert.Equal(t, []int32{0, 2}, ids)
	})
	t.Run("softmax scores are rejected", func(t *testing.T) {
		_, _, err := route([]float32{0, 0, 0, 0}, 0)
		assert.Error(t, err)
	})
}

func TestMoeSiTU(t *testing.T) {
	t.Run("matches the float64 reference of the activation", func(t *testing.T) {
		for _, tc := range []struct{ g, u, beta, lb float64 }{{0.5, 2, 4, 25}, {9, -30, 4, 25}, {-3, 1, 4, 0}} {
			want := tc.beta * stdmath.Tanh(tc.g/tc.beta) / (1 + stdmath.Exp(-tc.g))
			if tc.lb > 0 {
				want *= tc.lb * stdmath.Tanh(tc.u/tc.lb)
			} else {
				want *= tc.u
			}
			assert.InDelta(t, want, moeSiTU(float32(tc.g), float32(tc.u), float32(tc.beta), float32(tc.lb)), 1e-5)
		}
	})
}

func TestMoeExpertGEMVAct(t *testing.T) {
	const nTok, inDim, outDim, topK = 1, 32, 1, 1
	const matBytes = outDim * inDim / 32 * 20
	unit := append(append(q4_1Rows(outDim, inDim, 0x3c00, 0, 1), q4_1Rows(outDim, inDim, 0x3c00, 0, 2)...), q4_1Rows(outDim, inDim, 0x3c00, 0, 1)...)
	table := make([]byte, 8)
	*(*unsafe.Pointer)(unsafe.Pointer(&table[0])) = unsafe.Pointer(&unit[0])
	counts := make([]int32, moeMaxExperts)
	counts[0] = 1
	x := make([]float32, inDim)
	for i := range x {
		x[i] = 0.01
	}
	t.Run("custom activation receives gate and up", func(t *testing.T) {
		out := make([]float32, 1)
		moeExpertGEMVAct(x, table, counts, make([]int32, moeMaxExperts*nTok), []int32{0}, 1, out, nTok, inDim, outDim, topK, matBytes, true,
			func(g, u float32) float32 { return 10*g + u })
		assert.InDelta(t, 10*0.32+0.64, out[0], 1e-4)
	})
	runtime.KeepAlive(unit)
}
