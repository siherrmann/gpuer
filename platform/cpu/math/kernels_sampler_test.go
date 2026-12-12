package math

import (
	stdmath "math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_SampleRound(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	ids := []int32{10, 11, 12, 13}
	vals := []float32{5, 3, 2, 1}

	t.Run("greedy plain step emits the arg max", func(t *testing.T) {
		s := newSampRound(1, 1, 4, 0)
		s.slot(0, 0, vals, ids)
		require.NoError(t, e.SampleRound(ctx, s.args(1)))
		assert.Equal(t, []int32{0, 1, 10, 0, 10}, s.result(0))
	})
	t.Run("greedy tree accepts the matching draft path and appends the bonus", func(t *testing.T) {
		s := newSampRound(1, 3, 2, 0)
		s.setMeta(0, backend.SamplerMetaNodes, 2)
		s.tree = []int32{20, 21, 0, 0, 1, 0}
		s.slot(0, 0, []float32{2, 1}, []int32{20, 5})
		s.slot(0, 1, []float32{2, 1}, []int32{21, 5})
		s.slot(0, 2, []float32{2, 1}, []int32{99, 5})
		require.NoError(t, e.SampleRound(ctx, s.args(1)))
		r := s.result(0)
		assert.Equal(t, []int32{2, 3}, r[:2])
		assert.Equal(t, []int32{20, 21, 99}, r[2:5])
		assert.Equal(t, []int32{0, 1}, r[5:7])
		assert.Equal(t, []int32{20, 21, 99}, r[8:11])
	})
	t.Run("greedy tree rejects a draft that differs from the arg max", func(t *testing.T) {
		s := newSampRound(1, 2, 2, 0)
		s.setMeta(0, backend.SamplerMetaNodes, 1)
		s.tree = []int32{20, 0, 0, 0}
		s.slot(0, 0, []float32{2, 1}, []int32{30, 20})
		s.slot(0, 1, []float32{2, 1}, []int32{99, 5})
		require.NoError(t, e.SampleRound(ctx, s.args(1)))
		assert.Equal(t, []int32{0, 1, 30}, s.result(0)[:3])
	})
	t.Run("skip flag produces nothing", func(t *testing.T) {
		s := newSampRound(1, 1, 4, 0)
		s.slot(0, 0, vals, ids)
		s.setMeta(0, backend.SamplerMetaFlags, backend.SamplerFlagSkip)
		s.out[0], s.out[1] = 7, 7
		require.NoError(t, e.SampleRound(ctx, s.args(1)))
		assert.Equal(t, []int32{0, 0}, s.result(0)[:2])
	})
	t.Run("grammar flag picks the best legal score", func(t *testing.T) {
		s := newSampRound(1, 1, 4, 0)
		s.slot(0, 0, vals, ids)
		s.setMeta(0, backend.SamplerMetaFlags, backend.SamplerFlagGrammar)
		s.gScores, s.gIdx = []float32{0.1, 0.9}, []int32{7, 8}
		require.NoError(t, e.SampleRound(ctx, s.args(1)))
		assert.Equal(t, []int32{0, 1, 8, 0, 8}, s.result(0))
	})
	t.Run("sampling with top-k 1 is deterministic", func(t *testing.T) {
		s := newSampRound(1, 1, 4, 0)
		s.slot(0, 0, vals, ids)
		s.setMeta(0, backend.SamplerMetaTopK, 1)
		s.setMetaF(0, backend.SamplerMetaTemp, 1)
		require.NoError(t, e.SampleRound(ctx, s.args(42)))
		assert.Equal(t, int32(10), s.result(0)[2])
	})
	t.Run("sampling is reproducible for a seed and stays inside the candidates", func(t *testing.T) {
		run := func(seed uint64) int32 {
			s := newSampRound(1, 1, 4, 0)
			s.slot(0, 0, vals, ids)
			s.setMetaF(0, backend.SamplerMetaTemp, 1)
			require.NoError(t, e.SampleRound(ctx, s.args(seed)))
			return s.result(0)[2]
		}
		for seed := uint64(0); seed < 20; seed++ {
			a := run(seed)
			assert.Equal(t, a, run(seed))
			assert.Contains(t, ids, a)
		}
	})
	t.Run("no rows is a no-op", func(t *testing.T) {
		a := newSampRound(1, 1, 4, 0).args(1)
		a.Rows = 0
		assert.NoError(t, e.SampleRound(ctx, a))
	})
	t.Run("K and tile limits are enforced", func(t *testing.T) {
		for name, mut := range map[string]func(a *backend.SampleRoundArgs){
			"K zero":         func(a *backend.SampleRoundArgs) { a.K = 0 },
			"K too large":    func(a *backend.SampleRoundArgs) { a.K = backend.SamplerMaxCandidates + 1 },
			"tile zero":      func(a *backend.SampleRoundArgs) { a.Tile = 0 },
			"tile too large": func(a *backend.SampleRoundArgs) { a.Tile = backend.SamplerMaxTile + 1 },
		} {
			t.Run(name, func(t *testing.T) {
				a := newSampRound(1, 1, 4, 0).args(1)
				mut(&a)
				assert.Error(t, e.SampleRound(ctx, a))
			})
		}
	})
}

func TestSmpMix(t *testing.T) {
	t.Run("first splitmix64 output for state zero", func(t *testing.T) {
		assert.Equal(t, uint64(0xE220A8397B1DCDAF), smpMix(0))
	})
	t.Run("deterministic and input sensitive", func(t *testing.T) {
		assert.Equal(t, smpMix(5), smpMix(5))
		assert.NotEqual(t, smpMix(5), smpMix(6))
	})
}

func TestSamplerUniform(t *testing.T) {
	t.Run("in the unit interval on a 24 bit grid", func(t *testing.T) {
		for i := int32(0); i < 1000; i++ {
			u := SamplerUniform(7, 3, i, 0)
			assert.GreaterOrEqual(t, u, float32(0))
			assert.Less(t, u, float32(1))
			assert.Equal(t, float64(u), stdmath.Round(float64(u)*(1<<24))/(1<<24))
		}
	})
	t.Run("pure function of its arguments", func(t *testing.T) {
		assert.Equal(t, SamplerUniform(1, 2, 3, 4), SamplerUniform(1, 2, 3, 4))
	})
	t.Run("each argument changes the stream", func(t *testing.T) {
		base := SamplerUniform(1, 2, 3, 4)
		assert.NotEqual(t, base, SamplerUniform(9, 2, 3, 4))
		assert.NotEqual(t, base, SamplerUniform(1, 9, 3, 4))
		assert.NotEqual(t, base, SamplerUniform(1, 2, 9, 4))
		assert.NotEqual(t, base, SamplerUniform(1, 2, 3, 9))
	})
	t.Run("roughly uniform", func(t *testing.T) {
		var sum float64
		const n = 20000
		for i := int32(0); i < n; i++ {
			sum += float64(SamplerUniform(11, 1, i, 0))
		}
		assert.InDelta(t, 0.5, sum/n, 0.02)
	})
}

func TestSmpScratch_prepare(t *testing.T) {
	topV := []float32{4, -2, 1, 3}
	topI := []int32{1, 2, 3, 4}
	prep := func(K int, hist, path []int32, rep, freq, pres, temp float32, doTemp bool) *smpScratch {
		var s smpScratch
		s.prepare(topV, topI, 0, K, hist, path, rep, freq, pres, temp, doTemp)
		return &s
	}
	t.Run("plain logits are copied and unused entries masked", func(t *testing.T) {
		s := prep(4, nil, nil, 1, 0, 0, 1, false)
		assert.Equal(t, []float32{4, -2, 1, 3}, s.l[:4])
		assert.Equal(t, smpNeg, s.l[4])
		assert.Equal(t, smpNeg, s.l[backend.SamplerMaxCandidates-1])
	})
	t.Run("K limits the candidates", func(t *testing.T) {
		assert.Equal(t, smpNeg, prep(2, nil, nil, 1, 0, 0, 1, false).l[2])
	})
	t.Run("repetition penalty divides positives and multiplies negatives", func(t *testing.T) {
		s := prep(4, []int32{1}, []int32{2}, 2, 0, 0, 1, false)
		assert.Equal(t, float32(2), s.l[0])
		assert.Equal(t, float32(-4), s.l[1])
		assert.Equal(t, float32(1), s.l[2])
	})
	t.Run("frequency and presence penalties scale with the count", func(t *testing.T) {
		s := prep(4, []int32{1, 1}, []int32{1}, 1, 0.5, 0.25, 1, false)
		assert.Equal(t, float32(4-(3*0.5+0.25)), s.l[0])
		assert.Equal(t, float32(-2), s.l[1])
	})
	t.Run("temperature scales only when requested", func(t *testing.T) {
		assert.Equal(t, float32(8), prep(4, nil, nil, 1, 0, 0, 0.5, true).l[0])
		assert.Equal(t, float32(4), prep(4, nil, nil, 1, 0, 0, 0.5, false).l[0])
	})
	t.Run("invalid ids and non finite scores are masked", func(t *testing.T) {
		var s smpScratch
		s.prepare([]float32{float32(stdmath.NaN()), 1, -3.4e38}, []int32{1, -1, 3}, 0, 3, nil, nil, 1, 0, 0, 1, false)
		assert.Equal(t, []float32{smpNeg, smpNeg, smpNeg}, s.l[:3])
	})
}

func TestSmpScratch_argmax(t *testing.T) {
	masked := func() *smpScratch {
		var s smpScratch
		for i := range s.l {
			s.l[i] = smpNeg
		}
		return &s
	}
	t.Run("largest logit", func(t *testing.T) {
		s := masked()
		s.l[3], s.l[7] = 1, 2
		assert.Equal(t, 7, s.argmax())
	})
	t.Run("first on ties", func(t *testing.T) {
		s := masked()
		s.l[2], s.l[5] = 1, 1
		assert.Equal(t, 2, s.argmax())
	})
	t.Run("all masked", func(t *testing.T) {
		assert.Equal(t, -1, masked().argmax())
	})
}

func TestSamplerRound(t *testing.T) {
	call := func(s *sampRound, rows uint32) error {
		return callKernel(t, "sampler_round_kernel", [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1},
			f32Ptr(s.topV), i32Ptr(s.topI), i32Ptr(s.meta), i32Ptr(s.tree), i32Ptr(s.hist), f32Ptr(s.gScores), i32Ptr(s.gIdx), i32Ptr(s.out),
			s.tile, s.k, s.histCap, 2, uint32(1), uint32(0))
	}
	t.Run("each row gets its own result record", func(t *testing.T) {
		s := newSampRound(3, 1, 2, 0)
		for r := 0; r < 3; r++ {
			s.slot(r, 0, []float32{2, 1}, []int32{int32(100 + r), 5})
		}
		require.NoError(t, call(s, 3))
		for r := 0; r < 3; r++ {
			assert.Equal(t, int32(100+r), s.result(r)[2])
		}
	})
	t.Run("buffers too small for the grid", func(t *testing.T) {
		assert.Error(t, call(newSampRound(1, 1, 2, 0), 2))
	})
}

func TestSamplerSeq(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("greedy repetition penalty can change the arg max", func(t *testing.T) {
		s := newSampRound(1, 1, 2, 4)
		s.slot(0, 0, []float32{3, 2.5}, []int32{10, 11})
		s.setMeta(0, backend.SamplerMetaHistLen, 1)
		s.setMetaF(0, backend.SamplerMetaRep, 2)
		s.hist[0] = 10
		require.NoError(t, e.SampleRound(ctx, s.args(1)))
		assert.Equal(t, int32(11), s.result(0)[2])
	})
	t.Run("sampled draft node with certain probability is accepted", func(t *testing.T) {
		s := newSampRound(1, 2, 2, 0)
		s.setMeta(0, backend.SamplerMetaNodes, 1)
		s.setMetaF(0, backend.SamplerMetaTemp, 1)
		s.tree = []int32{20, 0, 0, 0}
		s.slot(0, 0, []float32{100, 0}, []int32{20, 5})
		s.slot(0, 1, []float32{100, 0}, []int32{77, 5})
		require.NoError(t, e.SampleRound(ctx, s.args(3)))
		r := s.result(0)
		assert.Equal(t, []int32{1, 2}, r[:2])
		assert.Equal(t, []int32{20, 77}, r[2:4])
	})
	t.Run("sampled draft node with impossible probability is rejected", func(t *testing.T) {
		s := newSampRound(1, 2, 2, 0)
		s.setMeta(0, backend.SamplerMetaNodes, 1)
		s.setMetaF(0, backend.SamplerMetaTemp, 1)
		s.tree = []int32{20, 0, 0, 0}
		s.slot(0, 0, []float32{100, 0}, []int32{5, 6})
		s.slot(0, 1, []float32{100, 0}, []int32{77, 5})
		require.NoError(t, e.SampleRound(ctx, s.args(3)))
		assert.Equal(t, []int32{0, 1, 5}, s.result(0)[:3])
	})
	t.Run("min-p cut keeps only the dominant candidate", func(t *testing.T) {
		for seed := uint64(0); seed < 10; seed++ {
			s := newSampRound(1, 1, 3, 0)
			s.slot(0, 0, []float32{10, 0, -1}, []int32{1, 2, 3})
			s.setMetaF(0, backend.SamplerMetaTemp, 1)
			s.setMetaF(0, backend.SamplerMetaMinP, 0.5)
			require.NoError(t, e.SampleRound(ctx, s.args(seed)))
			assert.Equal(t, int32(1), s.result(0)[2])
		}
	})
	t.Run("top-p cut keeps only the dominant candidate", func(t *testing.T) {
		for seed := uint64(0); seed < 10; seed++ {
			s := newSampRound(1, 1, 3, 0)
			s.slot(0, 0, []float32{10, 0, -1}, []int32{1, 2, 3})
			s.setMetaF(0, backend.SamplerMetaTemp, 1)
			s.setMetaF(0, backend.SamplerMetaTopP, 0.5)
			require.NoError(t, e.SampleRound(ctx, s.args(seed)))
			assert.Equal(t, int32(1), s.result(0)[2])
		}
	})
	t.Run("grammar row without legal ids falls back to token 0", func(t *testing.T) {
		s := newSampRound(1, 1, 2, 0)
		s.setMeta(0, backend.SamplerMetaFlags, backend.SamplerFlagGrammar)
		s.gIdx = []int32{-1, -1}
		require.NoError(t, e.SampleRound(ctx, s.args(1)))
		assert.Equal(t, int32(0), s.result(0)[2])
	})
}
