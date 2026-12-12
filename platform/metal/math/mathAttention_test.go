//go:build metal || darwin

package math

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

func tokenMajorToHeadMajor(x []float32, tokens, nHeads, headDim int) []float32 {
	out := make([]float32, len(x))
	for t := 0; t < tokens; t++ {
		for h := 0; h < nHeads; h++ {
			copy(out[(h*tokens+t)*headDim:(h*tokens+t+1)*headDim], x[(t*nHeads+h)*headDim:(t*nHeads+h+1)*headDim])
		}
	}
	return out
}

func headMajorToTokenMajor(x []float32, tokens, nHeads, headDim int) []float32 {
	out := make([]float32, len(x))
	for h := 0; h < nHeads; h++ {
		for t := 0; t < tokens; t++ {
			copy(out[(t*nHeads+h)*headDim:(t*nHeads+h+1)*headDim], x[(h*tokens+t)*headDim:(h*tokens+t+1)*headDim])
		}
	}
	return out
}

func TestMathEngine_Softmax(t *testing.T) {
	t.Run("VerifyHelper", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifySoftmax(d, eng))

	})
}

func TestMathEngine_CrossAttention(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		batch, seqQ, seqKV, nHeads, headDim := 1, 4, 8, 2, 16
		dQ := devZeros(t, d, batch*seqQ*nHeads*headDim)
		dK := devZeros(t, d, batch*seqKV*nHeads*headDim)
		dV := devZeros(t, d, batch*seqKV*nHeads*headDim)
		dOut := devZeros(t, d, batch*seqQ*nHeads*headDim)
		require.NoError(t, eng.CrossAttention(ctx, dQ, dK, dV, dOut, batch, seqQ, seqKV, nHeads, headDim, 0.25))

	})
	t.Run("SingleKeyReturnsValue", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const batch, seqQ, seqKV, nHeads, headDim = 1, 3, 1, 2, 4
		vec := []float32{1, 2, 3, 4}
		v := append(append([]float32{}, vec...), vec...)
		var want []float32
		for i := 0; i < nHeads*seqQ; i++ {
			want = append(want, vec...)
		}
		dQ := devF32(t, d, ramp(batch*seqQ*nHeads*headDim, 0.1))
		dK := devF32(t, d, ramp(batch*seqKV*nHeads*headDim, 0.1))
		dV := devF32(t, d, v)
		dOut := devZeros(t, d, batch*seqQ*nHeads*headDim)
		require.NoError(t, eng.CrossAttention(ctx, dQ, dK, dV, dOut, batch, seqQ, seqKV, nHeads, headDim, 0.5))
		assertClose(t, want, readF32(t, d, dOut, len(want)), 1e-4)

	})
}

func TestMathEngine_CrossAttentionCausal(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		batch, seqQ, seqKV, nHeads, headDim := 1, 4, 8, 2, 16
		dQ := devZeros(t, d, batch*seqQ*nHeads*headDim)
		dK := devZeros(t, d, batch*seqKV*nHeads*headDim)
		dV := devZeros(t, d, batch*seqKV*nHeads*headDim)
		dOut := devZeros(t, d, batch*seqQ*nHeads*headDim)
		require.NoError(t, eng.CrossAttentionCausal(ctx, dQ, dK, dV, dOut, batch, seqQ, seqKV, nHeads, headDim, 0.25, true))

	})
}

func TestMathEngine_WindowedAttention(t *testing.T) {
	t.Run("MatchesPerWindowCrossAttention", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		const (
			nHeads  = 3
			headDim = 5
		)
		segs := []int32{0, 4, 4 + 7, 4 + 7 + 3}
		numTokens := int(segs[len(segs)-1])
		scale := float32(1.0 / math.Sqrt(float64(headDim)))

		hQ := make([]float32, numTokens*nHeads*headDim)
		hK := make([]float32, numTokens*nHeads*headDim)
		hV := make([]float32, numTokens*nHeads*headDim)
		for i := range hQ {
			hQ[i] = float32((i%17)-8) * 0.061
			hK[i] = float32((i%13)-6) * 0.073
			hV[i] = float32((i%11)-5) * 0.089
		}

		dQ, _ := d.Alloc(int64(len(hQ)) * 4)
		dK, _ := d.Alloc(int64(len(hK)) * 4)
		dV, _ := d.Alloc(int64(len(hV)) * 4)
		dSegs, _ := d.Alloc(int64(len(segs)) * 4)
		dOut, _ := d.Alloc(int64(len(hQ)) * 4)
		defer d.Free(dQ)
		defer d.Free(dK)
		defer d.Free(dV)
		defer d.Free(dSegs)
		defer d.Free(dOut)

		_ = d.MemcpyH2D(dQ, testFloat32ToBytes(hQ))
		_ = d.MemcpyH2D(dK, testFloat32ToBytes(hK))
		_ = d.MemcpyH2D(dV, testFloat32ToBytes(hV))
		segsBytes := make([]byte, len(segs)*4)
		for i, v := range segs {
			segsBytes[i*4] = byte(v)
			segsBytes[i*4+1] = byte(v >> 8)
			segsBytes[i*4+2] = byte(v >> 16)
			segsBytes[i*4+3] = byte(v >> 24)
		}
		_ = d.MemcpyH2D(dSegs, segsBytes)

		if err := mathEng.WindowedAttention(ctx, dQ, dK, dV, dSegs, dOut, len(segs)-1, numTokens, nHeads, headDim, scale, 0, numTokens); err != nil {
			require.Failf(t, "failed", "WindowedAttention: %v", err)
		}
		_ = d.SynchronizeDevice()
		got := make([]float32, len(hQ))
		_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)

		want := make([]float32, len(hQ))
		for w := 0; w+1 < len(segs); w++ {
			start, end := int(segs[w]), int(segs[w+1])
			winLen := end - start
			qSlice := hQ[start*nHeads*headDim : end*nHeads*headDim]
			kSlice := hK[start*nHeads*headDim : end*nHeads*headDim]
			vSlice := hV[start*nHeads*headDim : end*nHeads*headDim]

			qHM := tokenMajorToHeadMajor(qSlice, winLen, nHeads, headDim)
			kHM := tokenMajorToHeadMajor(kSlice, winLen, nHeads, headDim)
			vHM := tokenMajorToHeadMajor(vSlice, winLen, nHeads, headDim)

			dQw, _ := d.Alloc(int64(len(qHM)) * 4)
			dKw, _ := d.Alloc(int64(len(kHM)) * 4)
			dVw, _ := d.Alloc(int64(len(vHM)) * 4)
			dOutw, _ := d.Alloc(int64(len(qHM)) * 4)
			_ = d.MemcpyH2D(dQw, testFloat32ToBytes(qHM))
			_ = d.MemcpyH2D(dKw, testFloat32ToBytes(kHM))
			_ = d.MemcpyH2D(dVw, testFloat32ToBytes(vHM))

			if err := mathEng.CrossAttentionCausal(ctx, dQw, dKw, dVw, dOutw, 1, winLen, winLen, nHeads, headDim, scale, false); err != nil {
				require.Failf(t, "failed", "CrossAttentionCausal (window %d): %v", w, err)
			}
			_ = d.SynchronizeDevice()
			outHM := make([]float32, len(qHM))
			_ = d.MemcpyD2H(testFloat32ToBytes(outHM), dOutw)
			d.Free(dQw)
			d.Free(dKw)
			d.Free(dVw)
			d.Free(dOutw)

			outTM := headMajorToTokenMajor(outHM, winLen, nHeads, headDim)
			copy(want[start*nHeads*headDim:end*nHeads*headDim], outTM)
		}

		if err := testAssertDrift(want, got, 1e-3); err != nil {
			require.Failf(t, "failed", "WindowedAttention vs per-window CrossAttentionCausal drift: %v", err)
		}

	})
	t.Run("SingleSegmentIsFullAttention", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		const (
			nHeads    = 2
			headDim   = 4
			numTokens = 11
		)
		segs := []int32{0, numTokens}
		scale := float32(1.0 / math.Sqrt(float64(headDim)))

		hQ := make([]float32, numTokens*nHeads*headDim)
		hK := make([]float32, numTokens*nHeads*headDim)
		hV := make([]float32, numTokens*nHeads*headDim)
		for i := range hQ {
			hQ[i] = float32((i%19)-9) * 0.051
			hK[i] = float32((i%15)-7) * 0.067
			hV[i] = float32((i%9)-4) * 0.091
		}

		dQ, _ := d.Alloc(int64(len(hQ)) * 4)
		dK, _ := d.Alloc(int64(len(hK)) * 4)
		dV, _ := d.Alloc(int64(len(hV)) * 4)
		dSegs, _ := d.Alloc(int64(len(segs)) * 4)
		dOut, _ := d.Alloc(int64(len(hQ)) * 4)
		defer d.Free(dQ)
		defer d.Free(dK)
		defer d.Free(dV)
		defer d.Free(dSegs)
		defer d.Free(dOut)

		_ = d.MemcpyH2D(dQ, testFloat32ToBytes(hQ))
		_ = d.MemcpyH2D(dK, testFloat32ToBytes(hK))
		_ = d.MemcpyH2D(dV, testFloat32ToBytes(hV))
		segsBytes := make([]byte, len(segs)*4)
		for i, v := range segs {
			segsBytes[i*4] = byte(v)
			segsBytes[i*4+1] = byte(v >> 8)
			segsBytes[i*4+2] = byte(v >> 16)
			segsBytes[i*4+3] = byte(v >> 24)
		}
		_ = d.MemcpyH2D(dSegs, segsBytes)

		const chunkSize = 4
		for qs := 0; qs < numTokens; qs += chunkSize {
			qc := chunkSize
			if qs+qc > numTokens {
				qc = numTokens - qs
			}
			if err := mathEng.WindowedAttention(ctx, dQ, dK, dV, dSegs, dOut, 1, numTokens, nHeads, headDim, scale, qs, qc); err != nil {
				require.Failf(t, "failed", "WindowedAttention (chunk [%d,%d)): %v", qs, qs+qc, err)
			}
		}
		_ = d.SynchronizeDevice()
		got := make([]float32, len(hQ))
		_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)

		qHM := tokenMajorToHeadMajor(hQ, numTokens, nHeads, headDim)
		kHM := tokenMajorToHeadMajor(hK, numTokens, nHeads, headDim)
		vHM := tokenMajorToHeadMajor(hV, numTokens, nHeads, headDim)
		dQw, _ := d.Alloc(int64(len(qHM)) * 4)
		dKw, _ := d.Alloc(int64(len(kHM)) * 4)
		dVw, _ := d.Alloc(int64(len(vHM)) * 4)
		dOutw, _ := d.Alloc(int64(len(qHM)) * 4)
		defer d.Free(dQw)
		defer d.Free(dKw)
		defer d.Free(dVw)
		defer d.Free(dOutw)
		_ = d.MemcpyH2D(dQw, testFloat32ToBytes(qHM))
		_ = d.MemcpyH2D(dKw, testFloat32ToBytes(kHM))
		_ = d.MemcpyH2D(dVw, testFloat32ToBytes(vHM))
		if err := mathEng.CrossAttentionCausal(ctx, dQw, dKw, dVw, dOutw, 1, numTokens, numTokens, nHeads, headDim, scale, false); err != nil {
			require.Failf(t, "failed", "CrossAttentionCausal: %v", err)
		}
		_ = d.SynchronizeDevice()
		outHM := make([]float32, len(qHM))
		_ = d.MemcpyD2H(testFloat32ToBytes(outHM), dOutw)
		want := headMajorToTokenMajor(outHM, numTokens, nHeads, headDim)

		if err := testAssertDrift(want, got, 1e-3); err != nil {
			require.Failf(t, "failed", "WindowedAttention (numSegs=1) vs CrossAttentionCausal drift: %v", err)
		}

	})
}

func TestMathEngine_CachedSelfAttention(t *testing.T) {
	t.Run("MatchesFloat64Oracle", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const nHeads, headDim, capacity = 2, 8, 6
		const scale = float32(0.35355339)
		q := ramp(nHeads*headDim, 0.1)
		k := ramp(capacity*nHeads*headDim, 0.07)
		v := ramp(capacity*nHeads*headDim, 0.05)
		cases := []struct {
			name                  string
			validLen, windowStart int
		}{
			{"full prefix", 4, 0},
			{"sliding window", 5, 2},
			{"single key returns its value", 1, 0},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				dQ, dK, dV := devF32(t, d, q), devF32(t, d, k), devF32(t, d, v)
				dOut := devZeros(t, d, nHeads*headDim)
				require.NoError(t, eng.CachedSelfAttention(ctx, dQ, dK, dV, dOut, nHeads, headDim, capacity, c.validLen, c.windowStart, scale))
				want := cachedAttentionOracle(q, k, v, nHeads, headDim, c.windowStart, c.validLen, scale)
				assertClose(t, want, readF32(t, d, dOut, nHeads*headDim), 1e-4)
			})
		}

	})
	t.Run("Errors", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const nHeads, headDim, capacity = 2, 8, 4
		dQ := devZeros(t, d, nHeads*headDim)
		dK := devZeros(t, d, capacity*nHeads*headDim)
		dV := devZeros(t, d, capacity*nHeads*headDim)
		dOut := devZeros(t, d, nHeads*headDim)
		err := eng.CachedSelfAttention(ctx, dQ, dK, dV, dOut, nHeads, headDim, capacity, capacity+1, 0, 1.0)
		assert.ErrorContains(t, err, "exceeds cacheCapacity")
		err = eng.CachedSelfAttention(ctx, dQ, dK, dV, dOut, nHeads, backend.CachedSelfAttentionMaxHeadDim+1, capacity, 1, 0, 1.0)
		assert.ErrorContains(t, err, "headDim=254 outside (0, 253]", "a head whose scratch exceeds 32 KB of threadgroup memory")

	})
}

func TestMathEngine_CachedSelfAttentionBatched(t *testing.T) {
	t.Run("MatchesFloat64Oracle", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const nHeads, headDim, capacity, queryStart, numQueries = 2, 8, 8, 2, 3
		const scale = float32(0.35355339)
		q := ramp(numQueries*nHeads*headDim, 0.1)
		k := ramp(capacity*nHeads*headDim, 0.07)
		v := ramp(capacity*nHeads*headDim, 0.05)
		dQ, dK, dV := devF32(t, d, q), devF32(t, d, k), devF32(t, d, v)
		dOut := devZeros(t, d, numQueries*nHeads*headDim)
		require.NoError(t, eng.CachedSelfAttentionBatched(ctx, dQ, dK, dV, dOut, nHeads, headDim, capacity, queryStart, numQueries, 0, scale))
		got := readF32(t, d, dOut, numQueries*nHeads*headDim)
		rowLen := nHeads * headDim
		for r := 0; r < numQueries; r++ {
			want := cachedAttentionOracle(q[r*rowLen:(r+1)*rowLen], k, v, nHeads, headDim, 0, queryStart+r+1, scale)
			assertClose(t, want, got[r*rowLen:(r+1)*rowLen], 1e-4)
		}

	})
	t.Run("Errors", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const nHeads, headDim, capacity = 2, 8, 4
		dQ := devZeros(t, d, 2*nHeads*headDim)
		dK := devZeros(t, d, capacity*nHeads*headDim)
		dV := devZeros(t, d, capacity*nHeads*headDim)
		dOut := devZeros(t, d, 2*nHeads*headDim)
		t.Run("queries beyond the cache capacity", func(t *testing.T) {
			err := eng.CachedSelfAttentionBatched(ctx, dQ, dK, dV, dOut, nHeads, headDim, capacity, 3, 2, 0, 1.0)
			assert.ErrorContains(t, err, "exceed cacheCapacity")
		})
		t.Run("a head whose scratch exceeds 32 KB of threadgroup memory", func(t *testing.T) {
			err := eng.CachedSelfAttentionBatched(ctx, dQ, dK, dV, dOut, nHeads, backend.CachedSelfAttentionMaxHeadDim+1, capacity, 0, 2, 0, 1.0)
			assert.ErrorContains(t, err, "headDim=254 outside (0, 253]")
		})
		t.Run("zero queries is a no-op", func(t *testing.T) {
			assert.NoError(t, eng.CachedSelfAttentionBatched(ctx, dQ, dK, dV, dOut, nHeads, headDim, capacity, 0, 0, 0, 1.0))
		})

	})
}
