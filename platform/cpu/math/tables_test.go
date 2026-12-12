package math

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestFirstInSet(t *testing.T) {
	t.Run("random rows agree with a linear scan", func(t *testing.T) {
		rng := rand.New(rand.NewSource(7))
		const rows, k, width, vocab = 40, 64, 90, 400
		topI := make([]int32, rows*k)
		set := make([]int32, rows*width)
		want := make([]int32, rows)
		for r := 0; r < rows; r++ {
			n := rng.Intn(width + 1)
			members := map[int32]bool{}
			var ids []int32
			for len(ids) < n {
				v := int32(rng.Intn(vocab))
				if !members[v] {
					members[v] = true
					ids = append(ids, v)
				}
			}
			sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
			for i := 0; i < width; i++ {
				set[r*width+i] = math.MaxInt32
			}
			copy(set[r*width:], ids)
			want[r] = -1
			for j := 0; j < k; j++ {
				topI[r*k+j] = int32(rng.Intn(vocab+30)) - 20 // some negatives
			}
			for j := 0; j < k; j++ {
				if c := topI[r*k+j]; c >= 0 && members[c] {
					want[r] = c
					break
				}
			}
		}
		out := make([]int32, rows)
		require.NoError(t, firstInSet(topI, set, out, rows, k, width))
		assert.Equal(t, want, out)
	})
	t.Run("first candidate in rank order wins", func(t *testing.T) {
		out := make([]int32, 1)
		require.NoError(t, firstInSet([]int32{9, 5, 3}, []int32{3, 5, 7}, out, 1, 3, 3))
		assert.Equal(t, []int32{5}, out)
	})
	t.Run("no member gives minus one", func(t *testing.T) {
		out := []int32{7}
		require.NoError(t, firstInSet([]int32{1, 2}, []int32{3, 4}, out, 1, 2, 2))
		assert.Equal(t, []int32{-1}, out)
	})
	t.Run("negative candidates are skipped", func(t *testing.T) {
		out := make([]int32, 1)
		require.NoError(t, firstInSet([]int32{-1, 4}, []int32{-1, 4}, out, 1, 2, 2))
		assert.Equal(t, []int32{4}, out)
	})
	t.Run("no rows is a no-op", func(t *testing.T) {
		assert.NoError(t, firstInSet(nil, nil, nil, 0, 4, 4))
	})
	t.Run("buffers too small", func(t *testing.T) {
		assert.Error(t, firstInSet(make([]int32, 1), make([]int32, 4), make([]int32, 1), 1, 2, 4))
		assert.Error(t, firstInSet(make([]int32, 2), make([]int32, 1), make([]int32, 1), 1, 2, 4))
		assert.Error(t, firstInSet(make([]int32, 4), make([]int32, 4), nil, 2, 2, 2))
	})
}

func TestSinCosTable(t *testing.T) {
	t.Run("diffusion timestep embedding cos then sin", func(t *testing.T) {
		ts := []float32{0, 1, 17, 500, 999, 1000}
		for _, dim := range []int{8, 256, 320} {
			half := dim / 2
			out := make([]float32, len(ts)*dim)
			require.NoError(t, sinCosTable(out, ts, ts, len(ts), half, backend.SINCOS_COS_SIN, 10000, float32(half)))
			want := make([]float32, len(ts)*dim)
			for b, tv := range ts {
				for i := 0; i < half; i++ {
					freq := float64(tv) * math.Exp(-math.Log(10000.0)*float64(i)/float64(half))
					want[b*dim+i], want[b*dim+i+half] = float32(math.Cos(freq)), float32(math.Sin(freq))
				}
			}
			assert.Equal(t, want, out, "dim %d", dim)
		}
	})
	t.Run("relative positions interleaved sin cos", func(t *testing.T) {
		hidden, seqLen := 16, 5
		numPos := 2*seqLen - 1
		pos := make([]float32, numPos)
		for p := range pos {
			pos[p] = float32((seqLen - 1) - p)
		}
		out := make([]float32, numPos*hidden)
		require.NoError(t, sinCosTable(out, pos, pos, numPos, hidden/2, backend.SINCOS_SIN_COS_PAIRS, 10000, float32(hidden/2)))
		for p := 0; p < numPos; p++ {
			for i := 0; i < hidden/2; i++ {
				f := float64(pos[p]) * (1.0 / math.Pow(10000.0, float64(2*i)/float64(hidden)))
				assert.InDelta(t, math.Sin(f), float64(out[p*hidden+2*i]), 1e-6, "p %d i %d", p, i)
				assert.InDelta(t, math.Cos(f), float64(out[p*hidden+2*i+1]), 1e-6, "p %d i %d", p, i)
			}
		}
	})
	t.Run("gemma4 audio table sin then cos", func(t *testing.T) {
		hid, nPos := 64, 33
		nTs := hid / 2
		pos := make([]float32, nPos)
		for r := range pos {
			pos[r] = float32(nPos - 1 - r)
		}
		out := make([]float32, nPos*hid)
		require.NoError(t, sinCosTable(out, pos, pos, nPos, nTs, backend.SINCOS_SIN_COS, 10000, float32(nTs-1)))
		inc := math.Log(10000.0) / math.Max(float64(nTs-1), 1)
		want := make([]float32, nPos*hid)
		for r := 0; r < nPos; r++ {
			for tt := 0; tt < nTs; tt++ {
				ang := float64(pos[r]) * math.Exp(-float64(tt)*inc)
				want[r*hid+tt], want[r*hid+nTs+tt] = float32(math.Sin(ang)), float32(math.Cos(ang))
			}
		}
		assert.Equal(t, want, out)
	})
	t.Run("explicit frequencies", func(t *testing.T) {
		freqs := []float32{0.5, 1.25, 3, 7.5}
		tv := []float32{0.25, 0.75}
		out := make([]float32, 2*8)
		require.NoError(t, sinCosTable(out, tv, freqs, 2, 4, backend.SINCOS_COS_SIN, 0, 0))
		want := make([]float32, 2*8)
		for r := range tv {
			for i := range freqs {
				arg := float64(tv[r]) * float64(freqs[i])
				want[r*8+i], want[r*8+4+i] = float32(math.Cos(arg)), float32(math.Sin(arg))
			}
		}
		assert.Equal(t, want, out)
	})
	t.Run("no rows or no half is a no-op", func(t *testing.T) {
		assert.NoError(t, sinCosTable(nil, nil, nil, 0, 4, backend.SINCOS_COS_SIN, 10000, 4))
		assert.NoError(t, sinCosTable(nil, nil, nil, 2, 0, backend.SINCOS_COS_SIN, 10000, 4))
	})
	t.Run("buffers too small", func(t *testing.T) {
		assert.Error(t, sinCosTable(make([]float32, 3), []float32{1}, nil, 1, 2, backend.SINCOS_COS_SIN, 10000, 2))
		assert.Error(t, sinCosTable(make([]float32, 4), nil, nil, 1, 2, backend.SINCOS_COS_SIN, 10000, 2))
		assert.Error(t, sinCosTable(make([]float32, 4), []float32{1}, []float32{1}, 1, 2, backend.SINCOS_COS_SIN, 0, 0))
	})
}

func TestHannWindow(t *testing.T) {
	t.Run("matches the periodic hann definition", func(t *testing.T) {
		const frame = 320
		win := make([]float32, frame)
		require.NoError(t, hannWindow(win, frame, frame))
		want := make([]float32, frame)
		for n := range want {
			want[n] = float32(0.5 - 0.5*math.Cos(2*math.Pi*float64(n)/float64(frame)))
		}
		assert.Equal(t, want, win)
	})
	t.Run("starts at zero and peaks in the middle", func(t *testing.T) {
		win := make([]float32, 8)
		require.NoError(t, hannWindow(win, 8, 8))
		assert.Equal(t, float32(0), win[0])
		assert.InDelta(t, 1, win[4], 1e-6)
	})
	t.Run("non positive length is a no-op", func(t *testing.T) {
		assert.NoError(t, hannWindow(nil, 0, 1))
	})
	t.Run("buffer too small", func(t *testing.T) {
		assert.Error(t, hannWindow(make([]float32, 2), 4, 4))
	})
}

func TestDftBasis(t *testing.T) {
	t.Run("windowed cosine and sine basis", func(t *testing.T) {
		const frame, fft, bins = 320, 512, 257
		win := make([]float32, frame)
		require.NoError(t, hannWindow(win, frame, frame))
		cosB, sinB := make([]float32, bins*frame), make([]float32, bins*frame)
		require.NoError(t, dftBasis(win, cosB, sinB, bins, frame, fft))
		wantC, wantS := make([]float32, bins*frame), make([]float32, bins*frame)
		for n := 0; n < frame; n++ {
			w := float64(win[n])
			for k := 0; k < bins; k++ {
				ang := 2 * math.Pi * float64((k*n)%fft) / float64(fft)
				wantC[k*frame+n], wantS[k*frame+n] = float32(w*math.Cos(ang)), float32(w*math.Sin(ang))
			}
		}
		assert.Equal(t, wantC, cosB)
		assert.Equal(t, wantS, sinB)
	})
	t.Run("empty problem is a no-op", func(t *testing.T) {
		assert.NoError(t, dftBasis(nil, nil, nil, 0, 4, 8))
		assert.NoError(t, dftBasis(nil, nil, nil, 4, 0, 8))
	})
	t.Run("buffers too small or no fft size", func(t *testing.T) {
		win := make([]float32, 4)
		assert.Error(t, dftBasis(win[:2], make([]float32, 8), make([]float32, 8), 2, 4, 8))
		assert.Error(t, dftBasis(win, make([]float32, 4), make([]float32, 8), 2, 4, 8))
		assert.Error(t, dftBasis(win, make([]float32, 8), make([]float32, 8), 2, 4, 0))
	})
}

func TestMelFilterBank(t *testing.T) {
	t.Run("triangular htk filters", func(t *testing.T) {
		const mels, bins = 128, 257
		got := make([]float32, mels*bins)
		require.NoError(t, melFilterBank(got, bins, mels, 0, 8000, 16000))
		htk := func(f float64) float64 { return 2595.0 * math.Log10(1.0+f/700.0) }
		hz := func(m float64) float64 { return 700.0 * (math.Pow(10.0, m/2595.0) - 1.0) }
		melMin, melMax := htk(0), htk(8000)
		ff := make([]float64, mels+2)
		for i := range ff {
			ff[i] = hz(melMin + (melMax-melMin)*float64(i)/float64(mels+1))
		}
		want := make([]float32, mels*bins)
		for b := 0; b < bins; b++ {
			fftHz := float64(16000/2) * float64(b) / float64(bins-1)
			for m := 0; m < mels; m++ {
				down := -(ff[m] - fftHz) / (ff[m+1] - ff[m])
				up := (ff[m+2] - fftHz) / (ff[m+2] - ff[m+1])
				want[m*bins+b] = float32(math.Max(0, math.Min(down, up)))
			}
		}
		assert.Equal(t, want, got)
	})
	t.Run("weights stay within zero and one", func(t *testing.T) {
		got := make([]float32, 8*33)
		require.NoError(t, melFilterBank(got, 33, 8, 0, 4000, 8000))
		for _, v := range got {
			assert.GreaterOrEqual(t, v, float32(0))
			assert.LessOrEqual(t, v, float32(1))
		}
	})
	t.Run("degenerate sizes are a no-op", func(t *testing.T) {
		assert.NoError(t, melFilterBank(nil, 1, 4, 0, 8000, 16000))
		assert.NoError(t, melFilterBank(nil, 33, 0, 0, 8000, 16000))
	})
	t.Run("buffer too small", func(t *testing.T) {
		assert.Error(t, melFilterBank(make([]float32, 4), 33, 8, 0, 8000, 16000))
	})
}

func TestMathEngine_FirstInSet(t *testing.T) {
	e := testEngine()
	t.Run("delegates to firstInSet", func(t *testing.T) {
		out := make([]int32, 2)
		require.NoError(t, e.FirstInSet(backend.DriverContext{}, devI([]int32{9, 5, 6, 1}), devI([]int32{3, 5, 7, 8}), devI(out), 2, 2, 2))
		assert.Equal(t, []int32{5, -1}, out)
	})
	t.Run("buffers too small", func(t *testing.T) {
		assert.Error(t, e.FirstInSet(backend.DriverContext{}, devI(make([]int32, 1)), devI(make([]int32, 4)), devI(make([]int32, 1)), 1, 2, 4))
	})
}

func TestMathEngine_SinCosTable(t *testing.T) {
	e := testEngine()
	t.Run("delegates to sinCosTable", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.SinCosTable(backend.DriverContext{}, devF(out), devF([]float32{2}), devF([]float32{1, 3}), 1, 2, backend.SINCOS_COS_SIN, 0, 0))
		assert.InDeltaSlice(t, []float64{math.Cos(2), math.Cos(6), math.Sin(2), math.Sin(6)}, []float64{float64(out[0]), float64(out[1]), float64(out[2]), float64(out[3])}, 1e-6)
	})
	t.Run("buffers too small", func(t *testing.T) {
		assert.Error(t, e.SinCosTable(backend.DriverContext{}, devF(make([]float32, 1)), devF([]float32{1}), devF([]float32{1}), 1, 2, backend.SINCOS_COS_SIN, 0, 0))
	})
}

func TestMathEngine_HannWindow(t *testing.T) {
	e := testEngine()
	t.Run("delegates to hannWindow", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.HannWindow(backend.DriverContext{}, devF(out), 4, 4))
		assert.InDeltaSlice(t, []float32{0, 0.5, 1, 0.5}, out, 1e-6)
	})
	t.Run("buffer too small", func(t *testing.T) {
		assert.Error(t, e.HannWindow(backend.DriverContext{}, devF(make([]float32, 2)), 4, 4))
	})
}

func TestMathEngine_DftBasis(t *testing.T) {
	e := testEngine()
	t.Run("delegates to dftBasis", func(t *testing.T) {
		win := []float32{1, 1, 1, 1}
		c, s := make([]float32, 2*4), make([]float32, 2*4)
		require.NoError(t, e.DftBasis(backend.DriverContext{}, devF(win), devF(c), devF(s), 2, 4, 4))
		assert.InDeltaSlice(t, []float32{1, 1, 1, 1, 1, 0, -1, 0}, c, 1e-6)
		assert.InDeltaSlice(t, []float32{0, 0, 0, 0, 0, 1, 0, -1}, s, 1e-6)
	})
	t.Run("buffers too small", func(t *testing.T) {
		assert.Error(t, e.DftBasis(backend.DriverContext{}, devF(make([]float32, 4)), devF(make([]float32, 2)), devF(make([]float32, 2)), 2, 4, 4))
	})
}

func TestMathEngine_MelFilterBank(t *testing.T) {
	e := testEngine()
	t.Run("delegates to melFilterBank", func(t *testing.T) {
		want := make([]float32, 4*17)
		require.NoError(t, melFilterBank(want, 17, 4, 0, 4000, 8000))
		got := make([]float32, 4*17)
		require.NoError(t, e.MelFilterBank(backend.DriverContext{}, devF(got), 17, 4, 0, 4000, 8000))
		assert.Equal(t, want, got)
	})
	t.Run("buffer too small", func(t *testing.T) {
		assert.Error(t, e.MelFilterBank(backend.DriverContext{}, devF(make([]float32, 4)), 17, 4, 0, 4000, 8000))
	})
}
