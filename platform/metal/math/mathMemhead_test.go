//go:build metal || darwin

package math

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMathEngine_memheadKernel(t *testing.T) {
	t.Run("resolves a loaded kernel", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		ps, err := eng.memheadKernel("memhead_scatter_kernel")
		require.NoError(t, err)
		assert.NotZero(t, ps)
	})

	t.Run("unknown kernel names itself", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		ps, err := eng.memheadKernel("no_such_memhead_kernel")
		assert.Zero(t, ps)
		assert.ErrorContains(t, err, "no_such_memhead_kernel not loaded")
	})
}

func TestMathEngine_MemHeadScatter(t *testing.T) {
	t.Run("accumulates weighted exponentials per token", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const m, n, vocab = 2, 4, 6
		const kb = float32(2)
		scores := []float32{0.9, 0.5, 1.0, 0.2, 0.1, 0.8, 0.7, 1.0}
		tok := []int32{1, 3, 1, -1}
		wt := []float32{1, 0.5, 2, 1}
		dR, dZe := devZeros(t, d, m*vocab), devZeros(t, d, m)
		require.NoError(t, eng.MemHeadScatter(ctx, devF32(t, d, scores), devI32(t, d, tok), devF32(t, d, wt), dR, dZe, m, n, vocab, kb))
		wantR, wantZe := make([]float32, m*vocab), make([]float32, m)
		for r := 0; r < m; r++ {
			for i := 0; i < n; i++ {
				if tok[i] < 0 || tok[i] >= vocab || wt[i] <= 0 {
					continue
				}
				w := float64(wt[i]) * math.Exp(float64(kb)*(float64(scores[r*n+i])-1))
				wantR[r*vocab+int(tok[i])] += float32(w)
				wantZe[r] += float32(w)
			}
		}
		assertClose(t, wantR, readF32(t, d, dR, m*vocab), 1e-4)
		assertClose(t, wantZe, readF32(t, d, dZe, m), 1e-4)
	})

	t.Run("empty problem is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.NoError(t, eng.MemHeadScatter(ctx, p, p, p, p, p, 0, 4, 4, 1))
		assert.NoError(t, eng.MemHeadScatter(ctx, p, p, p, p, p, 2, 0, 4, 1))
	})
}

func TestMathEngine_MemHeadDictAdd(t *testing.T) {
	t.Run("adds signed rows to their dictionary slot and the total", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const n, dp, dictCap = 3, 4, 3
		phi := ramp(n*dp, 0.5)
		didx := []int32{1, 0, 2}
		const sign = float32(-1)
		dS := devZeros(t, d, dictCap*dp)
		require.NoError(t, eng.MemHeadDictAdd(ctx, dS, devF32(t, d, phi), devI32(t, d, didx), sign, n, dp))
		want := make([]float32, dictCap*dp)
		for i := 0; i < n; i++ {
			if didx[i] < 1 {
				continue
			}
			for j := 0; j < dp; j++ {
				v := sign * phi[i*dp+j]
				want[int(didx[i])*dp+j] += v
				want[j] += v
			}
		}
		assertClose(t, want, readF32(t, d, dS, dictCap*dp), 1e-5)
	})

	t.Run("empty problem is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.NoError(t, eng.MemHeadDictAdd(ctx, p, p, p, 1, 0, 4))
		assert.NoError(t, eng.MemHeadDictAdd(ctx, p, p, p, 1, 2, 0))
	})
}

func TestMathEngine_MemHeadMix(t *testing.T) {
	t.Run("zero rows is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.NoError(t, eng.MemHeadMix(ctx, p, p, p, p, p, p, p, 0, 4, 1))
	})
}
