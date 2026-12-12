package math

import (
	stdmath "math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_MemHeadScatter(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("accumulates weighted exp scores per token", func(t *testing.T) {
		scores := []float32{1, 0.5, 1}
		R, Ze := make([]float32, 4), make([]float32, 1)
		require.NoError(t, e.MemHeadScatter(ctx, devF(scores), devI([]int32{0, 2, 1}), devF([]float32{1, 1, 1}), devF(R), devF(Ze), 1, 3, 4, 2))
		w := float32(stdmath.Exp(-1))
		assert.InDelta(t, 1, R[0], 1e-6)
		assert.InDelta(t, 1, R[1], 1e-6)
		assert.InDelta(t, w, R[2], 1e-6)
		assert.InDelta(t, 2+w, Ze[0], 1e-6)
	})
	t.Run("skips out of range tokens and non positive weights", func(t *testing.T) {
		R, Ze := make([]float32, 4), make([]float32, 1)
		require.NoError(t, e.MemHeadScatter(ctx, devF([]float32{1, 1, 1}), devI([]int32{5, -1, 0}), devF([]float32{1, 1, 0}), devF(R), devF(Ze), 1, 3, 4, 1))
		assert.Equal(t, make([]float32, 4), R)
		assert.Equal(t, float32(0), Ze[0])
	})
	t.Run("adds onto existing contents", func(t *testing.T) {
		R, Ze := []float32{1, 0, 0, 0}, []float32{3}
		require.NoError(t, e.MemHeadScatter(ctx, devF([]float32{1}), devI([]int32{0}), devF([]float32{1}), devF(R), devF(Ze), 1, 1, 4, 1))
		assert.InDelta(t, 2, R[0], 1e-6)
		assert.InDelta(t, 4, Ze[0], 1e-6)
	})
}

func TestMemheadScatter(t *testing.T) {
	t.Run("buffers too small", func(t *testing.T) {
		err := callKernel(t, "memhead_scatter_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
			f32Ptr(make([]float32, 1)), i32Ptr(make([]int32, 3)), f32Ptr(make([]float32, 3)), f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 1)),
			1, 3, 4, float32(1))
		assert.Error(t, err)
	})
	t.Run("missing scalar argument", func(t *testing.T) {
		err := callKernel(t, "memhead_scatter_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
			f32Ptr(make([]float32, 3)), i32Ptr(make([]int32, 3)), f32Ptr(make([]float32, 3)), f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 1)))
		assert.Error(t, err)
	})
}

func TestMathEngine_MemHeadDictAdd(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	phi := []float32{1, 2, 3, 4, 5, 6}
	t.Run("adds into the entry and the total row", func(t *testing.T) {
		S := make([]float32, 6)
		require.NoError(t, e.MemHeadDictAdd(ctx, devF(S), devF(phi), devI([]int32{1, 0, 2}), 1, 3, 2))
		assert.Equal(t, []float32{6, 8, 1, 2, 5, 6}, S)
	})
	t.Run("negative sign removes", func(t *testing.T) {
		S := make([]float32, 6)
		require.NoError(t, e.MemHeadDictAdd(ctx, devF(S), devF(phi), devI([]int32{1, 0, 2}), 1, 3, 2))
		require.NoError(t, e.MemHeadDictAdd(ctx, devF(S), devF(phi), devI([]int32{1, 0, 2}), -1, 3, 2))
		assert.Equal(t, make([]float32, 6), S)
	})
	t.Run("dictionary id outside S", func(t *testing.T) {
		err := e.MemHeadDictAdd(ctx, devF(make([]float32, 6)), devF(phi), devI([]int32{3, 0, 0}), 1, 3, 2)
		assert.Error(t, err)
	})
}

func TestMemheadDictAdd(t *testing.T) {
	t.Run("phi too small", func(t *testing.T) {
		err := callKernel(t, "memhead_dict_add_kernel", [3]uint32{1, 3, 1}, [3]uint32{256, 1, 1},
			f32Ptr(make([]float32, 6)), f32Ptr(make([]float32, 2)), i32Ptr(make([]int32, 3)), float32(1), 3, 2)
		assert.Error(t, err)
	})
}

func TestMathEngine_MemHeadMix(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	mix := func(logits, R, Ze, N []float32, dictIdx []int32, params []float32) []float32 {
		stats := make([]float32, backend.MemHeadStatsPerRow)
		require.NoError(t, e.MemHeadMix(ctx, devF(logits), devF(R), devF(Ze), devF(N), devI(dictIdx), devF(params), devF(stats), 1, len(logits), len(N)))
		return stats
	}
	t.Run("episodic evidence mixes into the distribution and resets", func(t *testing.T) {
		logits, R, Ze := make([]float32, 3), []float32{1, 0, 0}, []float32{1}
		stats := mix(logits, R, Ze, []float32{0, 0}, make([]int32, 3), memheadParams(0, 1, 0, 1, 0, 1))
		assert.InDelta(t, stdmath.Log(0.6), logits[0], 1e-5)
		assert.InDelta(t, stdmath.Log(0.2), logits[1], 1e-5)
		assert.Equal(t, make([]float32, 3), R)
		assert.Equal(t, float32(0), Ze[0])
		assert.InDelta(t, 1, stats[0], 1e-6)
		assert.InDelta(t, 1.0/3, stats[2], 1e-6)
		assert.InDelta(t, 1.5, stats[3], 1e-6)
		assert.InDelta(t, 0.4, stats[4], 1e-6)
		assert.InDelta(t, stdmath.Log(3), stats[5], 1e-6)
	})
	t.Run("dictionary counts mix into the distribution", func(t *testing.T) {
		logits := make([]float32, 3)
		mix(logits, make([]float32, 3), []float32{0}, []float32{1, 2}, []int32{0, 1, 0}, memheadParams(0, 1, 0, 1, 1, 1))
		assert.InDelta(t, stdmath.Log(0.2), logits[0], 1e-5)
		assert.InDelta(t, 0, logits[1], 1e-5)
	})
	t.Run("no evidence leaves the logits unchanged", func(t *testing.T) {
		logits := []float32{0.5, -1, 2}
		stats := mix(logits, make([]float32, 3), []float32{0}, []float32{0, 0}, make([]int32, 3), memheadParams(0, 1, 0, 1, 1, 1))
		assert.Equal(t, []float32{0.5, -1, 2}, logits)
		assert.Equal(t, float32(0), stats[4])
	})
}

func TestMemheadMix(t *testing.T) {
	t.Run("params too short", func(t *testing.T) {
		err := callKernel(t, "memhead_mix_kernel", [3]uint32{1, 1, 1}, [3]uint32{512, 1, 1},
			f32Ptr(make([]float32, 3)), f32Ptr(make([]float32, 3)), f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 2)), i32Ptr(make([]int32, 3)),
			f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 8)), 1, 3, 2)
		assert.Error(t, err)
	})
}
