package math

import (
	binenc "encoding/binary"
	stdmath "math"
	"runtime"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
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
		err := moeRoute(logits, o.ids, o.wts, o.counts, o.pairs, o.active, o.nActive, o.usage, nil, moeMaxExperts, nTok, nExperts, topK, flags, scale)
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
	biased := func(bias []float32, flags uint32) ([]int32, []float32, error) {
		ids, wts := make([]int32, topK), make([]float32, topK)
		err := moeRoute([]float32{3, 1, 2, 0}, ids, wts, make([]int32, moeMaxExperts), make([]int32, moeMaxExperts), make([]int32, moeMaxExperts), make([]int32, 1), nil, bias, moeMaxExperts, 1, nExperts, topK, flags, 8)
		return ids, wts, err
	}
	t.Run("the bias changes the selection, not the weights", func(t *testing.T) {
		ids, wts, err := biased([]float32{0, 0, 0, 2}, moeFlagSigmoid|moeFlagRenorm)
		require.NoError(t, err)
		assert.Equal(t, []int32{3, 0}, ids)
		s3, s0 := 1/(1+stdmath.Exp(0)), 1/(1+stdmath.Exp(-3))
		assert.InDelta(t, 8*s3/(s3+s0), wts[0], 1e-5)
		assert.InDelta(t, 8*s0/(s3+s0), wts[1], 1e-5)
	})
	t.Run("nil bias is plain routing", func(t *testing.T) {
		ids, _, err := biased(nil, moeFlagSigmoid)
		require.NoError(t, err)
		assert.Equal(t, []int32{0, 2}, ids)
	})
	t.Run("softmax scores are rejected", func(t *testing.T) {
		_, _, err := biased([]float32{0, 0, 0, 0}, 0)
		assert.Error(t, err)
	})
	t.Run("nil usage is allowed", func(t *testing.T) {
		ids, wts := make([]int32, nTok*topK), make([]float32, nTok*topK)
		err := moeRoute(logits, ids, wts, make([]int32, moeMaxExperts), make([]int32, moeMaxExperts*nTok), make([]int32, moeMaxExperts), make([]int32, 1), nil, nil, moeMaxExperts, nTok, nExperts, topK, 0, 1)
		assert.NoError(t, err)
	})
	t.Run("unsupported geometry", func(t *testing.T) {
		z := make([]int32, moeMaxExperts)
		assert.Error(t, moeRoute(logits, z, make([]float32, 8), z, z, z, z, nil, nil, moeMaxExperts, nTok, nExperts, nExperts+1, 0, 1))
		assert.Error(t, moeRoute(logits, z, make([]float32, 8), z, z, z, z, nil, nil, moeMaxExperts, nTok, moeMaxExperts+1, 2, 0, 1))
		assert.Error(t, moeRoute(logits, z, make([]float32, 8), z, z, z, z, nil, nil, moeMaxExperts, nTok, 32, 17, 0, 1))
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
		require.NoError(t, moeExpertGEMV(backend.MOE_GATE_UP, backend.QUANT_Q_4_1, x, table, counts, pairs, active, 2, out, nTok, inDim, outDim, topK, matBytes, moeSwiGLU))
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
		require.NoError(t, moeExpertGEMV(backend.MOE_DOWN, backend.QUANT_Q_4_1, xin, table, counts, pairs, active, 2, out, nTok, inDim, outDim, topK, matBytes, nil))
		for pair := 0; pair < nTok; pair++ {
			assert.InDelta(t, 32*float64(pair+3)*0.01, out[pair*outDim], 1e-4)
		}
	})
	t.Run("a down matrix of another format lies behind two gate/up matrices", func(t *testing.T) {
		const in, rows, gateBytes = 256, 3, 40
		unit := make([]byte, 2*gateBytes+rows*210)
		for r := 0; r < rows; r++ {
			blk := unit[2*gateBytes+r*210:][:210]
			for i := 192; i < 208; i++ {
				blk[i] = byte(r + 1) // sub-block scales; every value is -32
			}
			blk[209] = 0x3c // scale 1
		}
		tab := make([]byte, 8)
		*(*unsafe.Pointer)(unsafe.Pointer(&tab[0])) = unsafe.Pointer(&unit[0])
		xin := make([]float32, in)
		for i := range xin {
			xin[i] = 0.5
		}
		got := make([]float32, rows)
		require.NoError(t, moeExpertGEMV(backend.MOE_DOWN, backend.QUANT_Q_6_K, xin, tab, []int32{1}, []int32{0}, []int32{0}, 1, got, 1, in, rows, 1, gateBytes, nil))
		assert.Equal(t, []float32{-4096, -8192, -12288}, got)
		runtime.KeepAlive(unit)
	})
	t.Run("up reads the rows of the tokens through one matrix", func(t *testing.T) {
		unit := append([]byte{128}, make([]byte, 16)...) // step 1
		unit[1] = 0x52                                   // values 2 and, 16 further on, 6
		tab := make([]byte, 8)
		*(*unsafe.Pointer)(unsafe.Pointer(&tab[0])) = unsafe.Pointer(&unit[0])
		xin, got := make([]float32, 32), make([]float32, 2)
		xin[0], xin[16] = 1, 0.5
		square := func(u, _ float32) float32 { return u * u }
		require.NoError(t, moeExpertGEMV(backend.MOE_UP, backend.QUANT_MX_FP_4, xin, tab, []int32{2}, []int32{0, 1}, []int32{0}, 1, got, 1, 32, 1, 2, 0, square))
		assert.Equal(t, []float32{25, 25}, got)
		runtime.KeepAlive(unit)
	})
	t.Run("a format without expert kernels is an error", func(t *testing.T) {
		assert.Error(t, moeExpertGEMV(backend.MOE_DOWN, backend.QUANT_FP_32, x, table, counts, pairs, active, 2, nil, nTok, inDim, outDim, topK, matBytes, nil))
	})
	t.Run("experts without pairs are skipped", func(t *testing.T) {
		c := make([]int32, moeMaxExperts)
		out := make([]float32, nTok*outDim)
		require.NoError(t, moeExpertGEMV(backend.MOE_DOWN, backend.QUANT_Q_4_1, x, table, c, pairs, active, 2, out, nTok, inDim, outDim, topK, matBytes, nil))
		assert.Equal(t, make([]float32, nTok*outDim), out)
	})
	runtime.KeepAlive(units)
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

func TestMoeE4M3(t *testing.T) {
	t.Run("signs, subnormals and the largest value", func(t *testing.T) {
		for code, want := range map[byte]float32{0: 0, 1: 1.0 / 512, 7: 7.0 / 512, 0x08: 1.0 / 64, 0x38: 1, 0xB8: -1, 0x3C: 1.5, 0x7E: 448, 0xFE: -448} {
			assert.Equalf(t, want, moeE4M3(code), "code %#x", code)
		}
	})
}

func TestMoeFP8BRow(t *testing.T) {
	t.Run("applies the scale of each block of 128 codes", func(t *testing.T) {
		row := make([]byte, 2*132)
		for b, scale := range []float32{2, 0.5} {
			binenc.LittleEndian.PutUint32(row[b*132:], stdmath.Float32bits(scale))
			row[b*132+4], row[b*132+131] = 0x38, 0xB8
		}
		out := make([]float32, 256)
		moeFP8BRow(row, out, 256)
		assert.Equal(t, []float32{2, -2, 0.5, -0.5}, []float32{out[0], out[127], out[128], out[255]})
		assert.Zero(t, out[1])
	})
}

func TestMoeMXFP4Row(t *testing.T) {
	t.Run("low nibbles first, then high ones, times the shared exponent", func(t *testing.T) {
		row := make([]byte, 2*17)
		row[0], row[1], row[16] = 129, 0x71, 0xF0
		row[17], row[18] = 127, 0x09
		out := make([]float32, 64)
		moeMXFP4Row(row, out, 64)
		assert.Equal(t, []float32{2, 24, 0, -24, -0.5}, []float32{out[0], out[16], out[15], out[31], out[32]})
	})
}

func TestMoeDequantRow(t *testing.T) {
	t.Run("every expert format has a decoder of its block size", func(t *testing.T) {
		for _, qt := range backend.MoEFormats {
			elems, bytes, ok := backend.MoEBlock(qt)
			require.True(t, ok)
			row := make([]byte, 2*bytes)
			for i := range row {
				row[i] = 0x35
			}
			out := make([]float32, 2*elems)
			moeDequantRow(qt, row, out, 2*elems)
			assert.NotEqualf(t, make([]float32, len(out)), out, "%v", qt)
			assert.Equalf(t, out[:elems], out[elems:], "%v: equal blocks decode alike", qt)
		}
	})
}

func TestMoeSwiGLU(t *testing.T) {
	t.Run("is up times silu of gate", func(t *testing.T) {
		assert.InDelta(t, 3*2/(1+stdmath.Exp(-2)), moeSwiGLU(2, 3), 1e-6)
		assert.Zero(t, moeSwiGLU(0, 3))
	})
}

func TestMoeSquareReLU(t *testing.T) {
	t.Run("squares the bounded positive part", func(t *testing.T) {
		assert.InDelta(t, stdmath.Pow(4*stdmath.Tanh(0.5), 2), moeSquareReLU(2, 4), 1e-5)
		assert.Zero(t, moeSquareReLU(-2, 4))
		assert.InDelta(t, 16, moeSquareReLU(1e6, 4), 1e-5)
	})
}

func TestMoeRouteKernel(t *testing.T) {
	const nTok, nExperts, topK = 1, 300, 2
	logits := make([]float32, nExperts)
	logits[299], logits[7] = 3, 2
	route := func(name string, bias []float32) ([]int32, error) {
		ids := make([]int32, topK)
		args := []any{f32Ptr(logits), i32Ptr(ids), f32Ptr(make([]float32, topK)), i32Ptr(make([]int32, moeWideExperts)),
			i32Ptr(make([]int32, moeWideExperts*nTok)), i32Ptr(make([]int32, moeWideExperts)), i32Ptr(make([]int32, 1)), nil}
		if bias != nil {
			args = append(args, f32Ptr(bias))
		}
		args = append(args, uint32(nTok), uint32(nExperts), uint32(topK), uint32(moeFlagSigmoid), float32(1))
		return ids, callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{moeWideExperts, 1, 1}, args...)
	}

	t.Run("the wide router has room for more than 256 experts", func(t *testing.T) {
		ids, err := route(backend.KERNEL_MOE_ROUTE_WIDE, nil)
		require.NoError(t, err)
		assert.Equal(t, []int32{299, 7}, ids)
	})
	t.Run("a bias decides the selection", func(t *testing.T) {
		bias := make([]float32, nExperts)
		bias[280] = 5
		ids, err := route(backend.KERNEL_MOE_ROUTE_BIAS_WIDE, bias)
		require.NoError(t, err)
		assert.Equal(t, []int32{280, 299}, ids)
	})
	t.Run("the plain routers refuse them", func(t *testing.T) {
		_, err := route(backend.KERNEL_MOE_ROUTE, nil)
		assert.ErrorContains(t, err, "unsupported geometry")
		_, err = route(backend.KERNEL_MOE_ROUTE_BIAS, make([]float32, nExperts))
		assert.ErrorContains(t, err, "unsupported geometry")
	})
	t.Run("a biased router needs its bias", func(t *testing.T) {
		z := i32Ptr(make([]int32, 2*moeWideExperts))
		err := callKernel(t, backend.KERNEL_MOE_ROUTE_BIAS, [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1}, f32Ptr(logits), z, f32Ptr(make([]float32, topK)), z, z, z, z, nil, nil,
			uint32(nTok), uint32(8), uint32(topK), uint32(moeFlagSigmoid), float32(1))
		assert.Error(t, err)
	})
}

func TestMoeExpertKernel(t *testing.T) {
	// one expert, two pairs of one token; every weight of the up matrix is 1, of the others 2
	const inDim, outDim = 32, 1
	const matBytes = 20
	one, two := q4_1Rows(outDim, inDim, 0x3c00, 0, 1), q4_1Rows(outDim, inDim, 0x3c00, 0, 2)
	unit := append(append(append([]byte{}, two...), one...), two...)
	table := make([]byte, 8)
	*(*unsafe.Pointer)(unsafe.Pointer(&table[0])) = unsafe.Pointer(&unit[0])
	x := make([]float32, 2*inDim)
	for i := range x {
		x[i] = 1.0 / inDim
	}
	run := func(projection backend.MoEProjection, inDim int, activation ...any) ([]float32, error) {
		out := make([]float32, 2)
		args := append([]any{f32Ptr(x), cpu.WrapBytes(table), i32Ptr([]int32{2}), i32Ptr([]int32{0, 1}), i32Ptr([]int32{0}), i32Ptr([]int32{1}), f32Ptr(out),
			uint32(2), uint32(inDim), uint32(outDim), uint32(2), uint32(matBytes)}, activation...)
		return out, callKernel(t, backend.MoEExpertKernel(projection, false, backend.QUANT_Q_4_1), [3]uint32{1, 1, 1}, [3]uint32{64, 1, 1}, args...)
	}

	t.Run("each projection reads its matrices and applies its activation", func(t *testing.T) {
		silu2 := 2 / (1 + stdmath.Exp(-2))
		for projection, c := range map[backend.MoEProjection]struct {
			activation []any
			want       float64
		}{
			backend.MOE_GATE_UP:      {nil, silu2},
			backend.MOE_GATE_UP_SITU: {[]any{float32(4), float32(25)}, float64(moeSiTU(2, 1, 4, 25))},
			backend.MOE_UP:           {[]any{float32(16)}, float64(moeSquareReLU(2, 16))}, // reads the first matrix
			backend.MOE_DOWN:         {nil, 2},
		} {
			out, err := run(projection, inDim, c.activation...)
			require.NoError(t, err)
			assert.InDeltaSlicef(t, []float64{c.want, c.want}, out, 1e-5, "projection %d", projection)
		}
	})
	t.Run("a width that is no whole block is an error", func(t *testing.T) {
		_, err := run(backend.MOE_DOWN, 31)
		assert.ErrorContains(t, err, "whole number of blocks")
	})
	t.Run("a bound of zero is an error", func(t *testing.T) {
		_, err := run(backend.MOE_UP, inDim, float32(0))
		assert.ErrorContains(t, err, "bound")
		_, err = run(backend.MOE_GATE_UP_SITU, inDim, float32(0), float32(0))
		assert.ErrorContains(t, err, "beta")
	})
	runtime.KeepAlive(unit)
}

// FuzzMoeDequantRow feeds expert rows as they come from a model file: any bytes decode without a panic, and a block
// decodes the same wherever it stands in the row.
func FuzzMoeDequantRow(f *testing.F) {
	f.Add(byte(0), []byte{0x00, 0x3c, 1, 2, 3})
	f.Add(byte(8), []byte{0xff, 0xff, 0xff, 0x7f, 0x38})
	f.Fuzz(func(t *testing.T, format byte, data []byte) {
		qt := backend.MoEFormats[int(format)%len(backend.MoEFormats)]
		elems, bytes, ok := backend.MoEBlock(qt)
		require.True(t, ok)
		row := make([]byte, 2*bytes)
		copy(row, data)
		copy(row[bytes:], row[:bytes])
		out := make([]float32, 2*elems)
		moeDequantRow(qt, row, out, 2*elems)
		for i := range elems {
			assert.Equalf(t, stdmath.Float32bits(out[i]), stdmath.Float32bits(out[elems+i]), "%v: value %d", qt, i)
		}
	})
}
