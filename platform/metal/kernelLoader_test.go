//go:build metal || darwin

package metal

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

const klAllTypesMSL = `
#include <metal_stdlib>
using namespace metal;
kernel void test_kernel(
    device float* out [[buffer(0)]],
    constant float& f [[buffer(1)]],
    constant int& i [[buffer(2)]],
    constant uint& u [[buffer(3)]],
    constant int& dummy [[buffer(4)]],
    constant ulong& u64 [[buffer(5)]],
    constant long& i64 [[buffer(6)]],
    constant int4& v4i [[buffer(7)]],
    constant float4& v4f [[buffer(8)]],
    uint id [[thread_position_in_grid]]
) {
    out[id] = 42.0 + f + float(i) + float(u) + float(dummy) + float(u64) + float(i64) + float(v4i.x) + v4f.x;
}
`

const klThreadgroupMSL = `
#include <metal_stdlib>
using namespace metal;
kernel void tg_kernel(device float* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    threadgroup float tmp[64];
    tmp[id % 64] = 1.0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[id] = tmp[id % 64];
}
`

// klPipeline compiles source and returns the named kernel's pipeline state; both are released on cleanup.
func klPipeline(t *testing.T, d *Driver, ml *MSLKernelLoader, source, name string) uintptr {
	t.Helper()
	library, err := ml.CompileLibrary(d.device, source)
	require.NoError(t, err)
	pso, err := ml.CreatePipelineState(d.device, library, name)
	require.NoError(t, err)
	t.Cleanup(func() {
		ml.Release(pso, ml.GetSel("release"))
		ml.Release(library, ml.GetSel("release"))
	})
	return pso
}

func TestNewMSLKernelLoader(t *testing.T) {
	t.Run("returns an unloaded loader with empty caches", func(t *testing.T) {
		ml := NewMSLKernelLoader()
		require.NotNil(t, ml)
		assert.False(t, ml.loaded)
		assert.NotNil(t, ml.sels)
		assert.NotNil(t, ml.classes)
	})
}

func TestMSLKernelLoader_Release(t *testing.T) {
	t.Run("nil receiver and zero object are no-ops", func(t *testing.T) {
		var nilLoader *MSLKernelLoader
		assert.NotPanics(t, func() { nilLoader.Release(1, 2) })
		ml := NewMSLKernelLoader()
		assert.NotPanics(t, func() { ml.Release(1, 2) }, "unloaded loader has no release function")
		assert.NotPanics(t, func() { ml.Release(0, 2) })
	})

	t.Run("releases a real object", func(t *testing.T) {
		requireDarwin(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		obj := ml.MsgSendNoArgs(ml.GetClass("NSObject"), ml.GetSel("new"))
		require.NotZero(t, obj)
		assert.NotPanics(t, func() { ml.Release(obj, ml.GetSel("release")) })
	})
}

func TestMSLKernelLoader_GetClass(t *testing.T) {
	t.Run("known class is resolved and cached", func(t *testing.T) {
		requireDarwin(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		cls := ml.GetClass("NSObject")
		assert.NotZero(t, cls)
		assert.Equal(t, cls, ml.GetClass("NSObject"))
		assert.Equal(t, cls, ml.classes["NSObject"])
	})

	t.Run("unknown class resolves to zero", func(t *testing.T) {
		requireDarwin(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		assert.Zero(t, ml.GetClass("GpuerNoSuchClass"))
	})

	t.Run("nil cache map is recreated", func(t *testing.T) {
		requireDarwin(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		ml.classes = nil
		assert.NotZero(t, ml.GetClass("NSObject"))
		assert.NotNil(t, ml.classes)
	})
}

func TestMSLKernelLoader_GetSel(t *testing.T) {
	t.Run("selector is registered and cached", func(t *testing.T) {
		requireDarwin(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		sel := ml.GetSel("newBufferWithLength:options:")
		assert.NotZero(t, sel)
		assert.Equal(t, sel, ml.GetSel("newBufferWithLength:options:"))
		require.NoError(t, LoadMetalSymbols())
		assert.Equal(t, GetSel("newBufferWithLength:options:"), sel, "same runtime selector as the package-level helper")
	})

	t.Run("nil cache map is recreated", func(t *testing.T) {
		requireDarwin(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		ml.sels = nil
		assert.NotZero(t, ml.GetSel("release"))
		assert.NotNil(t, ml.sels)
	})
}

func TestMSLKernelLoader_Init(t *testing.T) {
	t.Run("non-darwin hosts report an error", func(t *testing.T) {
		requireNonDarwin(t)
		ml := NewMSLKernelLoader()
		assert.Error(t, ml.Init())
		assert.False(t, ml.loaded)
	})

	t.Run("darwin loads once and is idempotent", func(t *testing.T) {
		requireDarwin(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		assert.True(t, ml.loaded)
		assert.NotZero(t, ml.libobjc)
		assert.NotZero(t, ml.selDispatchThreadgroups)
		assert.NoError(t, ml.Init())
	})
}

func TestMSLKernelLoader_CompileLibrary(t *testing.T) {
	t.Run("invalid MSL with a zero device errors", func(t *testing.T) {
		ml := NewMSLKernelLoader()
		_ = ml.Init()
		_, err := ml.CompileLibrary(0, "invalid msl")
		assert.Error(t, err)
	})

	t.Run("compile error with invalid MSL on a real device", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		lib, err := ml.CompileLibrary(d.device, "invalid msl shader source")
		assert.Error(t, err)
		assert.ErrorContains(t, err, "MSL Compilation failed")
		assert.Zero(t, lib)
	})

	t.Run("valid MSL yields a library", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		lib, err := ml.CompileLibrary(d.device, klAllTypesMSL)
		require.NoError(t, err)
		assert.NotZero(t, lib)
		ml.Release(lib, ml.GetSel("release"))
	})
}

func TestMSLKernelLoader_CreatePipelineState(t *testing.T) {
	t.Run("zero device and library error", func(t *testing.T) {
		ml := NewMSLKernelLoader()
		_ = ml.Init()
		_, err := ml.CreatePipelineState(0, 0, "dummy")
		assert.Error(t, err)
	})

	t.Run("missing function name errors", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		library, err := ml.CompileLibrary(d.device, klAllTypesMSL)
		require.NoError(t, err)
		defer ml.Release(library, ml.GetSel("release"))

		_, err = ml.CreatePipelineState(d.device, library, "nonexistent")
		assert.ErrorContains(t, err, "not found in library")
	})

	t.Run("existing function yields a pipeline state", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		assert.NotZero(t, klPipeline(t, d, ml, klAllTypesMSL, "test_kernel"))
	})
}

func TestMSLKernelLoader_EncoderMemoryBarrier(t *testing.T) {
	t.Run("unknown stream is a no-op", func(t *testing.T) {
		ml := NewMSLKernelLoader()
		isolateStreams(t)
		assert.NotPanics(t, func() { ml.EncoderMemoryBarrier(fakeStream{handle: 0xdead0001}) })
	})

	t.Run("unloaded loader without selector is a no-op", func(t *testing.T) {
		ml := NewMSLKernelLoader()
		ms := &MetalStream{queue: 0xdead0002}
		isolateStreams(t)
		registerStream(ms)
		assert.NotPanics(t, func() { ml.EncoderMemoryBarrier(ms) })
		assert.Zero(t, ms.activeEncoder)
	})

	t.Run("stream with an open encoder accepts a barrier", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		pso := klPipeline(t, d, ml, klAllTypesMSL, "test_kernel")
		stream := newTestStream(t, d)
		buf, err := d.Alloc(4)
		require.NoError(t, err)
		defer d.Free(buf)

		require.NoError(t, ml.DispatchCompute(pso, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{buf},
			[]any{float32(1), int32(2), uint32(3), int(4), uint64(5), int64(6), [4]int32{7}, [4]float32{8}}, stream))
		assert.NotPanics(t, func() { ml.EncoderMemoryBarrier(stream) })
		require.NoError(t, d.SynchronizeDevice())
	})
}

func TestMSLKernelLoader_DispatchCompute(t *testing.T) {
	t.Run("zero pipeline state errors", func(t *testing.T) {
		ml := NewMSLKernelLoader()
		_ = ml.Init()
		err := ml.DispatchCompute(0, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil, nil)
		assert.Error(t, err)
	})

	t.Run("stream without a command queue errors", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		pso := klPipeline(t, d, ml, klAllTypesMSL, "test_kernel")
		err := ml.DispatchCompute(pso, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil, fakeStream{handle: 0})
		assert.ErrorContains(t, err, "invalid stream command queue")
	})

	t.Run("compile and dispatch compute with all types", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		pso := klPipeline(t, d, ml, klAllTypesMSL, "test_kernel")

		buf, err := d.Alloc(4)
		require.NoError(t, err)
		defer d.Free(buf)
		stream := newTestStream(t, d)

		args := []any{
			float32(1.0),
			int32(2),
			uint32(3),
			int(4),
			uint64(5),
			int64(6),
			[4]int32{7, 0, 0, 0},
			[4]float32{8.0, 0.0, 0.0, 0.0},
		}
		err = ml.DispatchCompute(pso, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{buf}, args, stream)
		require.NoError(t, err)
		require.NoError(t, d.SynchronizeDevice())

		hostBytes := make([]byte, 4)
		require.NoError(t, d.MemcpyD2H(hostBytes, buf))
		val := *(*float32)(unsafe.Pointer(&hostBytes[0]))
		assert.InDelta(t, float32(78.0), val, 1e-4)
	})

	t.Run("unsupported argument type errors", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		pso := klPipeline(t, d, ml, klAllTypesMSL, "test_kernel")
		buf, err := d.Alloc(4)
		require.NoError(t, err)
		defer d.Free(buf)
		stream := newTestStream(t, d)

		err = ml.DispatchCompute(pso, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{buf}, []any{"unsupported string"}, stream)
		assert.ErrorContains(t, err, "unsupported argument type")
		require.NoError(t, d.SynchronizeDevice())
	})

	t.Run("threadgroup memory and profiling record one timing", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		pso := klPipeline(t, d, ml, klThreadgroupMSL, "tg_kernel")
		buf, err := d.Alloc(64 * 4)
		require.NoError(t, err)
		defer d.Free(buf)
		stream := newTestStream(t, d)
		ms := LookupMetalStream(stream)
		require.NotNil(t, ms)
		ms.SetGPUProfiling(true)
		ms.SetProfileLabel("tg")

		err = ml.DispatchCompute(pso, [3]uint32{64, 1, 1}, [3]uint32{64, 1, 1}, []backend.DevicePtr{buf}, nil, stream, 256)
		require.NoError(t, err)
		timings := ms.DrainGPUTimings()
		require.Len(t, timings, 1)
		assert.Equal(t, "tg", timings[0].Label)
		require.NoError(t, d.SynchronizeDevice())

		out := make([]byte, 64*4)
		require.NoError(t, d.MemcpyD2H(out, buf))
		assert.InDelta(t, float32(1), *(*float32)(unsafe.Pointer(&out[0])), 1e-6)
		ms.SetGPUProfiling(false)
	})
}

func TestMSLKernelLoader_MaxTotalThreadsPerThreadgroup(t *testing.T) {
	t.Run("nil loader, zero pipeline and unloaded selector give zero", func(t *testing.T) {
		var nilLoader *MSLKernelLoader
		assert.Equal(t, 0, nilLoader.MaxTotalThreadsPerThreadgroup(1))
		ml := NewMSLKernelLoader()
		assert.Equal(t, 0, ml.MaxTotalThreadsPerThreadgroup(0))
		assert.Equal(t, 0, ml.MaxTotalThreadsPerThreadgroup(1))
	})

	t.Run("real pipeline reports a positive thread limit", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		pso := klPipeline(t, d, ml, klAllTypesMSL, "test_kernel")
		n := ml.MaxTotalThreadsPerThreadgroup(pso)
		assert.Greater(t, n, 0)
		assert.LessOrEqual(t, n, 1024)
	})
}

func TestMSLKernelLoader_StaticThreadgroupMemoryLength(t *testing.T) {
	t.Run("nil loader, zero pipeline and unloaded selector give zero", func(t *testing.T) {
		var nilLoader *MSLKernelLoader
		assert.Equal(t, 0, nilLoader.StaticThreadgroupMemoryLength(1))
		ml := NewMSLKernelLoader()
		assert.Equal(t, 0, ml.StaticThreadgroupMemoryLength(0))
		assert.Equal(t, 0, ml.StaticThreadgroupMemoryLength(1))
	})

	t.Run("pipelines report their static threadgroup memory", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		plain := klPipeline(t, d, ml, klAllTypesMSL, "test_kernel")
		assert.Equal(t, 0, ml.StaticThreadgroupMemoryLength(plain))
		withTG := klPipeline(t, d, ml, klThreadgroupMSL, "tg_kernel")
		assert.GreaterOrEqual(t, ml.StaticThreadgroupMemoryLength(withTG), 64*4)
	})
}

func TestCStringToGoString(t *testing.T) {
	t.Run("nil pointer gives an empty string", func(t *testing.T) {
		assert.Equal(t, "", cStringToGoString(nil))
	})

	t.Run("reads up to the NUL terminator", func(t *testing.T) {
		b := []byte("hello\x00world\x00")
		assert.Equal(t, "hello", cStringToGoString(unsafe.Pointer(&b[0])))
	})

	t.Run("empty C string", func(t *testing.T) {
		b := []byte{0}
		assert.Equal(t, "", cStringToGoString(unsafe.Pointer(&b[0])))
	})
}
