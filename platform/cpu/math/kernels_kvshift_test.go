package math

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
)

func TestKvShiftVecBytes(t *testing.T) {
	t.Run("fp32 vector", func(t *testing.T) {
		assert.Equal(t, 32, kvShiftVecBytes(8, 0))
	})
	t.Run("q8_0 vector", func(t *testing.T) {
		assert.Equal(t, 72, kvShiftVecBytes(64, 1))
	})
}

func TestKvShiftK(t *testing.T) {
	const heads, stride, hd, slot0, n = 2, 10, 8, 3, 4
	run := func(plane []float32, rot int, neox int, delta int) error {
		return kvShiftK(f32Ptr(plane).Bytes(), slot0, n, heads, stride, hd, rot, neox, 10000, delta, 0)
	}
	check := func(t *testing.T, orig, got []float32, rot int, neox bool, delta int) {
		assertKvShiftPlane(t, orig, got, kvShiftGeometry{heads: heads, stride: stride, hd: hd, slot0: slot0, n: n}, rot, neox, delta, 1e-5)
	}
	for _, neox := range []bool{true, false} {
		name := "interleaved"
		nx := 0
		if neox {
			name, nx = "neox", 1
		}
		t.Run(name+" pairing rotates only the shifted slots", func(t *testing.T) {
			plane := kvShiftPlane(heads * stride * hd)
			orig := append([]float32(nil), plane...)
			require.NoError(t, run(plane, hd, nx, 7))
			check(t, orig, plane, hd, neox, 7)
		})
	}
	t.Run("negative delta rotates backwards", func(t *testing.T) {
		plane := kvShiftPlane(heads * stride * hd)
		orig := append([]float32(nil), plane...)
		require.NoError(t, run(plane, hd, 1, -5))
		check(t, orig, plane, hd, true, -5)
	})
	t.Run("shift and inverse shift restore the plane", func(t *testing.T) {
		plane := kvShiftPlane(heads * stride * hd)
		orig := append([]float32(nil), plane...)
		require.NoError(t, run(plane, hd, 1, 9))
		require.NoError(t, run(plane, hd, 1, -9))
		assert.InDeltaSlice(t, orig, plane, 1e-4)
	})
	t.Run("partial rotary width leaves the tail untouched", func(t *testing.T) {
		plane := kvShiftPlane(heads * stride * hd)
		orig := append([]float32(nil), plane...)
		require.NoError(t, run(plane, 4, 0, 3))
		check(t, orig, plane, 4, false, 3)
	})
	t.Run("rotary width out of range means the whole vector", func(t *testing.T) {
		a := kvShiftPlane(heads * stride * hd)
		b := append([]float32(nil), a...)
		require.NoError(t, run(a, 0, 1, 2))
		require.NoError(t, run(b, hd, 1, 2))
		assert.Equal(t, b, a)
	})
	t.Run("q8_0 plane is rotated and requantised", func(t *testing.T) {
		const qhd, qstride, qslot0, qn, qheads = 32, 6, 1, 3, 2
		src := make([]float32, qheads*qstride*qhd)
		for i := range src {
			src[i] = float32((i*7)%23) - 11
		}
		plane := q8Plane(src)
		orig := q8Decode(plane, len(src))
		require.NoError(t, kvShiftK(plane, qslot0, qn, qheads, qstride, qhd, qhd, 1, 10000, 4, 1))
		got := q8Decode(plane, len(src))
		for h := 0; h < qheads; h++ {
			for s := 0; s < qstride; s++ {
				o := (h*qstride + s) * qhd
				want := f64s32(orig[o : o+qhd])
				if s >= qslot0 && s < qslot0+qn {
					want = kshiftRef(orig[o:o+qhd], qhd, true, 10000, 4)
				}
				for i := range want {
					assert.InDelta(t, want[i], float64(got[o+i]), 0.15, "head %d slot %d dim %d", h, s, i)
				}
			}
		}
	})
	t.Run("no slots or no delta is a no-op", func(t *testing.T) {
		plane := kvShiftPlane(heads * stride * hd)
		orig := append([]float32(nil), plane...)
		require.NoError(t, kvShiftK(f32Ptr(plane).Bytes(), slot0, 0, heads, stride, hd, hd, 1, 10000, 5, 0))
		require.NoError(t, run(plane, hd, 1, 0))
		assert.Equal(t, orig, plane)
	})
	t.Run("bad head dim", func(t *testing.T) {
		plane := make([]byte, 1<<16)
		assert.Error(t, kvShiftK(plane, 0, 1, 1, 1, 0, 0, 0, 10000, 1, 0))
		assert.Error(t, kvShiftK(plane, 0, 1, 1, 1, backend.KShiftMaxHeadDim+2, 0, 0, 10000, 1, 0))
		assert.Error(t, kvShiftK(plane, 0, 1, 1, 1, 48, 0, 0, 10000, 1, 1))
	})
	t.Run("plane too small for the range", func(t *testing.T) {
		assert.Error(t, kvShiftK(make([]byte, 16), 0, 1, 1, 1, hd, hd, 0, 10000, 1, 0))
	})
}

func TestKvShiftKKernel(t *testing.T) {
	const heads, stride, hd, slot0, n, delta = 2, 10, 8, 3, 4, 7
	t.Run("registry form rotates the same slots as the engine method", func(t *testing.T) {
		plane := kvShiftPlane(heads * stride * hd)
		orig := append([]float32(nil), plane...)
		require.NoError(t, callKernel(t, "kv_shift_k_kernel", [3]uint32{n, heads, 1}, [3]uint32{256, 1, 1},
			f32Ptr(plane), int32(slot0), int32(n), int32(stride), int32(hd), int32(hd), int32(1), float32(10000), int32(delta), int32(0)))
		for h := 0; h < heads; h++ {
			for s := 0; s < stride; s++ {
				o := (h*stride + s) * hd
				want := f64s32(orig[o : o+hd])
				if s >= slot0 && s < slot0+n {
					want = kshiftRef(orig[o:o+hd], hd, true, 10000, delta)
				}
				for i := range want {
					assert.InDelta(t, want[i], float64(plane[o+i]), 1e-5, "head %d slot %d dim %d", h, s, i)
				}
			}
		}
	})
	t.Run("missing arguments", func(t *testing.T) {
		assert.Error(t, kvShiftKKernel(newArgs(f32Ptr(make([]float32, 8)), int32(0))))
	})
}

func TestMathEngine_KShift(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	params := func(plane backend.DevicePtr) backend.KShiftParams {
		return backend.KShiftParams{Plane: plane, Slot0: 1, N: 2, Heads: 1, HeadStrideVecs: 4, HeadDim: 4, NeoX: true, Theta: 10000, Delta: 3}
	}
	t.Run("rotates an fp32 plane", func(t *testing.T) {
		plane := kvShiftPlane(16)
		orig := append([]float32(nil), plane...)
		require.NoError(t, e.KShift(ctx, params(devF(plane))))
		want := kshiftRef(orig[4:8], 4, true, 10000, 3)
		for i := range want {
			assert.InDelta(t, want[i], float64(plane[4+i]), 1e-5)
		}
		assert.Equal(t, orig[:4], plane[:4])
		assert.Equal(t, orig[12:], plane[12:])
	})
	t.Run("q8_0 plane", func(t *testing.T) {
		src := make([]float32, 4*32)
		for i := range src {
			src[i] = float32(i%9) - 4
		}
		b := q8Plane(src)
		p := params(cpu.WrapBytes(b))
		p.Quant, p.HeadDim = backend.KV_QUANT_Q_8_0, 32
		require.NoError(t, e.KShift(ctx, p))
		assert.NotEqual(t, q8Plane(src), b)
	})
	t.Run("zero shift is a no-op", func(t *testing.T) {
		plane := kvShiftPlane(16)
		orig := append([]float32(nil), plane...)
		p := params(devF(plane))
		p.Delta = 0
		require.NoError(t, e.KShift(ctx, p))
		assert.Equal(t, orig, plane)
	})
	t.Run("unsupported quantisation", func(t *testing.T) {
		p := params(devF(kvShiftPlane(16)))
		p.Quant = "q4_1"
		assert.Error(t, e.KShift(ctx, p))
	})
	t.Run("plane that is not a cpu buffer", func(t *testing.T) {
		assert.Error(t, e.KShift(ctx, params(cpu.WrapBytes(nil))))
	})
}

// kvShiftGeometry is the slot layout one kvShiftK call works on.
type kvShiftGeometry struct{ heads, stride, hd, slot0, n int }

// assertKvShiftPlane checks that only the slots in the shifted range were
// rotated and that every element matches the float64 reference.
func assertKvShiftPlane(t *testing.T, orig, got []float32, g kvShiftGeometry, rot int, neox bool, delta int, tol float64) {
	t.Helper()
	for h := 0; h < g.heads; h++ {
		for s := 0; s < g.stride; s++ {
			o := (h*g.stride + s) * g.hd
			want := f64s32(orig[o : o+g.hd])
			if s >= g.slot0 && s < g.slot0+g.n {
				want = kshiftRef(orig[o:o+g.hd], rot, neox, 10000, delta)
			}
			for i := range want {
				assert.InDelta(t, want[i], float64(got[o+i]), tol, "head %d slot %d dim %d", h, s, i)
			}
		}
	}
}
