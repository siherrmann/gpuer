//go:build metal || darwin

package math

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

func TestMathEngine_GetKernel(t *testing.T) {
	d := metal.NewDriver()
	if err := d.Init(); err != nil {
		t.Skip("Metal is not supported in this environment")
	}
	mathEng, err := NewMathEngine(d)
	if err != nil {
		require.Failf(t, "failed", "new metal math engine: %v", err)
	}
	defer mathEng.Close()

	t.Run("known kernel resolves to a nonzero pipeline state", func(t *testing.T) {
		ps := mathEng.GetKernel(backend.KERNEL_ADD)
		if ps == 0 {
			require.Failf(t, "failed", "GetKernel(%q) = 0, want nonzero", backend.KERNEL_ADD)
		}
		if mathEng.kernels[backend.KERNEL_ADD] != ps {
			require.Failf(t, "failed", "GetKernel(%q) = %v does not match cached pipeline state %v", backend.KERNEL_ADD, ps, mathEng.kernels[backend.KERNEL_ADD])
		}
	})

	t.Run("unknown kernel name resolves to zero", func(t *testing.T) {
		ps := mathEng.GetKernel("this_kernel_does_not_exist_kernel")
		if ps != 0 {
			require.Failf(t, "failed", "GetKernel(bogus) = %v, want 0", ps)
		}
	})
}

func TestMathEngine_SetKVCachePool(t *testing.T) {
	t.Run("stores and replaces the pool pointer", func(t *testing.T) {
		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		if mathEng.KVCachePool != nil {
			require.Failf(t, "failed", "KVCachePool = %v before SetKVCachePool, want nil", mathEng.KVCachePool)
		}

		pool, err := d.Alloc(4096)
		if err != nil {
			require.Failf(t, "failed", "alloc: %v", err)
		}
		defer d.Free(pool)

		mathEng.SetKVCachePool(pool)
		if mathEng.KVCachePool != pool {
			require.Failf(t, "failed", "KVCachePool = %v after SetKVCachePool(%v), want the same pointer", mathEng.KVCachePool, pool)
		}

		pool2, err := d.Alloc(8192)
		if err != nil {
			require.Failf(t, "failed", "alloc: %v", err)
		}
		defer d.Free(pool2)
		mathEng.SetKVCachePool(pool2)
		if mathEng.KVCachePool != pool2 {
			require.Failf(t, "failed", "KVCachePool = %v after second SetKVCachePool(%v), want the same pointer", mathEng.KVCachePool, pool2)
		}
	})
}

func TestMathEngine_DispatchKernel(t *testing.T) {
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

	dispatchElementwiseAdd := func(t *testing.T, numElements int) {
		t.Helper()
		hA := make([]float32, numElements)
		hB := make([]float32, numElements)
		for i := range hA {
			hA[i] = float32(i%13-6) * 0.25
			hB[i] = float32(i%7-3) * 0.5
		}
		want := make([]float32, numElements)
		for i := range want {
			want[i] = hA[i] + hB[i]
		}

		dA, _ := d.Alloc(int64(numElements * 4))
		dB, _ := d.Alloc(int64(numElements * 4))
		dC, _ := d.Alloc(int64(numElements * 4))
		defer d.Free(dA)
		defer d.Free(dB)
		defer d.Free(dC)
		_ = d.MemcpyH2D(dA, testFloat32ToBytes(hA))
		_ = d.MemcpyH2D(dB, testFloat32ToBytes(hB))

		threadgroup := [3]uint32{256, 1, 1}
		grid := [3]uint32{uint32((numElements + 255) / 256), 1, 1}
		buffers := []backend.DevicePtr{dA, dB, dC}
		args := []any{int32(numElements)}

		if err := mathEng.DispatchKernel(ctx, backend.KERNEL_ADD, grid, threadgroup, buffers, args); err != nil {
			require.Failf(t, "failed", "DispatchKernel(%q): %v", backend.KERNEL_ADD, err)
		}
		_ = d.SynchronizeDevice()

		got := make([]float32, numElements)
		_ = d.MemcpyD2H(testFloat32ToBytes(got), dC)
		if err := testAssertDrift(want, got, 1e-5); err != nil {
			require.Failf(t, "failed", "DispatchKernel(%q) result diverges: %v", backend.KERNEL_ADD, err)
		}
	}

	t.Run("already-cached kernel dispatches correctly", func(t *testing.T) {
		if mathEng.kernels[backend.KERNEL_ADD] == 0 {
			require.Failf(t, "failed", "precondition: %q should already be cached by initLoader", backend.KERNEL_ADD)
		}
		dispatchElementwiseAdd(t, 517)
	})

	t.Run("cache miss recompiles the kernel and then dispatches correctly", func(t *testing.T) {
		delete(mathEng.kernels, backend.KERNEL_ADD)
		if mathEng.kernels[backend.KERNEL_ADD] != 0 {
			require.Failf(t, "failed", "precondition: delete() should have evicted %q", backend.KERNEL_ADD)
		}
		dispatchElementwiseAdd(t, 129)
		if mathEng.kernels[backend.KERNEL_ADD] == 0 {
			require.Failf(t, "failed", "DispatchKernel did not repopulate the kernel cache for %q", backend.KERNEL_ADD)
		}
	})

	t.Run("unknown kernel name errors", func(t *testing.T) {
		dIn, _ := d.Alloc(16)
		dOut, _ := d.Alloc(16)
		defer d.Free(dIn)
		defer d.Free(dOut)
		err := mathEng.DispatchKernel(ctx, "definitely_not_a_real_kernel",
			[3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			[]backend.DevicePtr{dIn, dOut}, []any{int32(4)})
		if err == nil {
			require.Failf(t, "failed", "DispatchKernel(bogus kernel) succeeded, want an error")
		}
	})
}

func TestMathEngine_MaxThreadsPerThreadgroup(t *testing.T) {
	d := metal.NewDriver()
	if err := d.Init(); err != nil {
		t.Skip("Metal is not supported in this environment")
	}
	mathEng, err := NewMathEngine(d)
	if err != nil {
		require.Failf(t, "failed", "new metal math engine: %v", err)
	}
	defer mathEng.Close()

	t.Run("known kernel reports a positive occupancy limit", func(t *testing.T) {
		max := mathEng.MaxThreadsPerThreadgroup(backend.KERNEL_ADD)
		if max <= 0 {
			require.Failf(t, "failed", "MaxThreadsPerThreadgroup(%q) = %d, want > 0", backend.KERNEL_ADD, max)
		}
		max2 := mathEng.MaxThreadsPerThreadgroup(backend.KERNEL_ADD)
		if max2 != max {
			require.Failf(t, "failed", "MaxThreadsPerThreadgroup(%q) = %d then %d, want a stable value", backend.KERNEL_ADD, max, max2)
		}
	})

	t.Run("a kernel not yet in the cache is resolved on demand", func(t *testing.T) {
		delete(mathEng.kernels, backend.KERNEL_RMSNORM)
		max := mathEng.MaxThreadsPerThreadgroup(backend.KERNEL_RMSNORM)
		if max <= 0 {
			require.Failf(t, "failed", "MaxThreadsPerThreadgroup(%q) after cache eviction = %d, want > 0", backend.KERNEL_RMSNORM, max)
		}
		if mathEng.kernels[backend.KERNEL_RMSNORM] == 0 {
			require.Failf(t, "failed", "MaxThreadsPerThreadgroup did not repopulate the kernel cache for %q", backend.KERNEL_RMSNORM)
		}
	})

	t.Run("unknown kernel name reports zero", func(t *testing.T) {
		max := mathEng.MaxThreadsPerThreadgroup("definitely_not_a_real_kernel")
		if max != 0 {
			require.Failf(t, "failed", "MaxThreadsPerThreadgroup(bogus) = %d, want 0", max)
		}
	})
}

func TestMathEngine_HasKernel(t *testing.T) {
	t.Run("defined kernel is available", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		assert.True(t, eng.HasKernel(backend.KERNEL_ADD))
	})

	t.Run("unknown kernel is not available", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		assert.False(t, eng.HasKernel("no_such_kernel"))
	})

	t.Run("nil engine has no kernels", func(t *testing.T) {
		var eng *MathEngine
		assert.False(t, eng.HasKernel(backend.KERNEL_ADD))
	})
}
