//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathCore.go: the Metal implementations of backend.Core.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

func (e *MathEngine) GetKernel(name string) uintptr {
	return e.getKernelPS(name)
}

func (e *MathEngine) SetKVCachePool(pool backend.DevicePtr) {
	e.KVCachePool = pool
}

func (e *MathEngine) DispatchKernel(ctx backend.DriverContext, kernelName string, grid, threadgroup [3]uint32, buffers []backend.DevicePtr, args []any, tgMemBytes ...int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps, ok := e.kernels[kernelName]
	if !ok || ps == 0 {
		lib, err := e.libraryFor(kernelName)
		if err != nil {
			return fmt.Errorf("kernel %q: %w", kernelName, err)
		}
		pipelineState, err := e.loader.CreatePipelineState(e.driver.DeviceHandle(), lib, kernelName)
		if err != nil {
			return fmt.Errorf("kernel %q not found or failed compilation: %w", kernelName, err)
		}
		e.kernels[kernelName] = pipelineState
		ps = pipelineState
	}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx), tgMemBytes...)
}

// SetManagedDispatch toggles llama.cpp-style concurrent-encoder + caller-managed
// barrier mode on the stream behind ctx (see metal.MetalStream.SetManagedDispatch).
// No-op if ctx has no deferred Metal stream.

func (e *MathEngine) MaxThreadsPerThreadgroup(kernelName string) int {
	if err := e.initLoader(); err != nil {
		return 0
	}
	ps, ok := e.kernels[kernelName]
	if !ok || ps == 0 {
		pipelineState, err := e.loader.CreatePipelineState(e.driver.DeviceHandle(), e.library, kernelName)
		if err != nil {
			return 0
		}
		e.kernels[kernelName] = pipelineState
		ps = pipelineState
	}
	return e.loader.MaxTotalThreadsPerThreadgroup(ps)
}

// PipelineInfo compiles (or reuses) the pipeline state for kernelName and
// returns (maxTotalThreadsPerThreadgroup, staticThreadgroupMemoryLength bytes).
// Both are occupancy proxies: a higher max-threads means lower per-thread
// register pressure, a lower threadgroup-memory footprint means more
// threadgroups fit per GPU core. Zeros if the kernel cannot be resolved.

// HasKernel reports whether the Metal library defines kernel `name` (backend.KernelSupport). The pipeline state is created on
// first lookup and cached, so the answer is also the kernel's real availability on this device. core/engine/compile and the batched
// attention path ask it before choosing quantized-KV kernels (backend.SupportsKVQuant).
func (e *MathEngine) HasKernel(name string) bool {
	if e == nil {
		return false
	}
	return e.getKernelPS(name) != 0
}
