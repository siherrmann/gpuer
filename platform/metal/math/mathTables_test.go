//go:build metal || darwin

package math

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_tableDispatch(t *testing.T) {
	t.Run("non-positive thread count is a no-op", func(t *testing.T) {
		_, eng, ctx := newTestEngine(t)
		assert.NoError(t, eng.tableDispatch(ctx, backend.KERNEL_HANN_WINDOW, 0, nil, nil))
	})

	t.Run("unknown kernel names itself", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		err := eng.tableDispatch(ctx, "no_such_table_kernel", 4, []backend.DevicePtr{devZeros(t, d, 4)}, nil)
		assert.ErrorContains(t, err, "no_such_table_kernel not found")
	})
}

func TestMathEngine_FirstInSet(t *testing.T) {
	t.Run("returns the first candidate that is in the sorted set", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		topI := devI32(t, d, []int32{5, 7, 9, -1, 4, 2, 8, 8, 8})
		set := devI32(t, d, []int32{7, 9, 11, 1, 2, 3, 0, 1, 2})
		out := devI32(t, d, make([]int32, 3))
		require.NoError(t, eng.FirstInSet(ctx, topI, set, out, 3, 3, 3))
		assert.Equal(t, []int32{7, 2, -1}, readI32(t, d, out, 3))
	})

	t.Run("zero rows is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devI32(t, d, []int32{0})
		assert.NoError(t, eng.FirstInSet(ctx, p, p, p, 0, 1, 1))
	})
}

func TestMathEngine_SinCosTable(t *testing.T) {
	const rows, half = 2, 4
	const base, denom = float32(10000), float32(8)
	pos := []float32{0, 3}
	angle := func(r, i int) float64 {
		return float64(pos[r]) * math.Exp(-math.Log(float64(base))*float64(i)/float64(denom))
	}
	for _, c := range []struct {
		name   string
		layout backend.SinCosLayout
		index  func(i int) (sinAt, cosAt int)
	}{
		{"cos then sin", backend.SINCOS_COS_SIN, func(i int) (int, int) { return half + i, i }},
		{"sin then cos", backend.SINCOS_SIN_COS, func(i int) (int, int) { return i, half + i }},
		{"interleaved pairs", backend.SINCOS_SIN_COS_PAIRS, func(i int) (int, int) { return 2 * i, 2*i + 1 }},
	} {
		t.Run(c.name, func(t *testing.T) {
			d, eng, ctx := newTestEngine(t)
			out := devZeros(t, d, rows*2*half)
			require.NoError(t, eng.SinCosTable(ctx, out, devF32(t, d, pos), devZeros(t, d, half), rows, half, c.layout, base, denom))
			got := readF32(t, d, out, rows*2*half)
			for r := 0; r < rows; r++ {
				for i := 0; i < half; i++ {
					sinAt, cosAt := c.index(i)
					assert.InDelta(t, math.Sin(angle(r, i)), float64(got[r*2*half+sinAt]), 1e-4, "row %d i %d sin", r, i)
					assert.InDelta(t, math.Cos(angle(r, i)), float64(got[r*2*half+cosAt]), 1e-4, "row %d i %d cos", r, i)
				}
			}
		})
	}

	t.Run("empty table is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 1)
		assert.NoError(t, eng.SinCosTable(ctx, p, p, p, 0, half, backend.SINCOS_COS_SIN, 1, 1))
		assert.NoError(t, eng.SinCosTable(ctx, p, p, p, rows, 0, backend.SINCOS_COS_SIN, 1, 1))
	})
}

func TestMathEngine_HannWindow(t *testing.T) {
	t.Run("matches the periodic hann formula", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const n = 16
		out := devZeros(t, d, n)
		require.NoError(t, eng.HannWindow(ctx, out, n, n))
		want := make([]float32, n)
		for i := range want {
			want[i] = float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/n))
		}
		assertClose(t, want, readF32(t, d, out, n), 1e-5)
	})

	t.Run("non-positive n is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		assert.NoError(t, eng.HannWindow(ctx, devZeros(t, d, 1), 0, 1))
	})
}

func TestMathEngine_DftBasis(t *testing.T) {
	t.Run("matches the windowed cos and sin basis", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const bins, frame, fft = 3, 8, 8
		win := ramp(frame, 0.1)
		cosB, sinB := devZeros(t, d, bins*frame), devZeros(t, d, bins*frame)
		require.NoError(t, eng.DftBasis(ctx, devF32(t, d, win), cosB, sinB, bins, frame, fft))
		wantCos, wantSin := make([]float32, bins*frame), make([]float32, bins*frame)
		for k := 0; k < bins; k++ {
			for n := 0; n < frame; n++ {
				ang := 2 * math.Pi * float64((k*n)%fft) / fft
				wantCos[k*frame+n] = float32(float64(win[n]) * math.Cos(ang))
				wantSin[k*frame+n] = float32(float64(win[n]) * math.Sin(ang))
			}
		}
		assertClose(t, wantCos, readF32(t, d, cosB, bins*frame), 1e-4)
		assertClose(t, wantSin, readF32(t, d, sinB, bins*frame), 1e-4)
	})

	t.Run("empty basis is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 1)
		assert.NoError(t, eng.DftBasis(ctx, p, p, p, 0, 8, 8))
		assert.NoError(t, eng.DftBasis(ctx, p, p, p, 3, 0, 8))
	})
}

func TestMathEngine_MelFilterBank(t *testing.T) {
	t.Run("matches the triangular mel filters", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const bins, mels, sr = 33, 6, 16000
		const fLo, fHi = float32(0), float32(8000)
		out := devZeros(t, d, bins*mels)
		require.NoError(t, eng.MelFilterBank(ctx, out, bins, mels, fLo, fHi, sr))
		hz := func(m float64) float64 { return 700 * (math.Pow(10, m/2595) - 1) }
		mel := func(f float64) float64 { return 2595 * math.Log10(1+f/700) }
		edges := make([]float64, mels+2)
		for i := range edges {
			edges[i] = hz(mel(float64(fLo)) + (mel(float64(fHi))-mel(float64(fLo)))*float64(i)/(mels+1))
		}
		want := make([]float32, bins*mels)
		for m := 0; m < mels; m++ {
			for b := 0; b < bins; b++ {
				f := float64(sr/2) * float64(b) / float64(bins-1)
				down := -(edges[m] - f) / (edges[m+1] - edges[m])
				up := (edges[m+2] - f) / (edges[m+2] - edges[m+1])
				want[m*bins+b] = float32(math.Max(0, math.Min(down, up)))
			}
		}
		assertClose(t, want, readF32(t, d, out, bins*mels), 1e-3)
	})

	t.Run("a single bin is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		assert.NoError(t, eng.MelFilterBank(ctx, devZeros(t, d, 1), 1, 4, 0, 8000, 16000))
	})
}
