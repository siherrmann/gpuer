package backend

// GPUKernelTiming is one committed unit of GPU work and the wall of GPU-side
// time it occupied, measured from the driver's own timestamps (e.g. Metal's
// MTLCommandBuffer GPUStartTime/GPUEndTime) rather than CPU wall-clock. Label is
// whatever the caller set via GPUProfiler.SetProfileLabel before the dispatch.
type GPUKernelTiming struct {
	Label      string
	GPUSeconds float64
}

// GPUProfiler is an optional capability a backend.MathEngine may implement to
// report true GPU execution time per dispatch. Callers type-assert for it:
//
//	if p, ok := eng.(backend.GPUProfiler); ok { p.SetGPUProfiling(ctx, true) }
//
// When profiling is enabled the backend is expected to commit one command
// buffer per dispatch and wait on each — this serializes GPU/CPU and is a
// measurement mode, not a throughput mode. Backends that cannot do this leave
// the interface unimplemented.
type GPUProfiler interface {
	// SetGPUProfiling turns per-dispatch GPU timing on or off for ctx's stream.
	SetGPUProfiling(ctx DriverContext, on bool)
	// SetProfileLabel names the next dispatch's timing entry.
	SetProfileLabel(ctx DriverContext, label string)
	// DrainGPUTimings returns the timings recorded since the last drain and
	// clears the buffer.
	DrainGPUTimings(ctx DriverContext) []GPUKernelTiming
}
