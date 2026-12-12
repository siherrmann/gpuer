package backend

// coreOps covers engine lifecycle, kernel introspection, and the
// dispatch entry point shared by every modality (LLM, diffusion, audio, VLM).
type coreOps interface {
	// SetKVCachePool registers the global KV cache VRAM pool.
	SetKVCachePool(pool DevicePtr)

	Module() Module
	GetKernel(name string) uintptr

	// DispatchKernel dispatches a compiled kernel by name.
	DispatchKernel(ctx DriverContext, kernelName string, grid, threadgroup [3]uint32, buffers []DevicePtr, args []any, tgMemBytes ...int) error

	// MaxThreadsPerThreadgroup reports the hardware/compiler limit on the number
	// of threads a single threadgroup may contain for the given compute kernel
	// (Metal's maxTotalThreadsPerThreadgroup on the compiled pipeline state; the
	// equivalent max block size on CUDA/ROCm). The pipeline is compiled on first
	// use if needed. Returns 0 when the backend cannot report a value, in which
	// case the caller must fall back to its own default.
	MaxThreadsPerThreadgroup(kernelName string) int
}
