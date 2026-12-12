package backend

// CapturedGraph is a replayable recording of the work enqueued on a stream (a HIP graph on ROCm, a CUDA graph on
// CUDA): the "compiled execution path" for code that launches ordinary kernels and vendor-library calls (cuBLAS,
// hipBLAS) that an indirect command buffer cannot hold.
type CapturedGraph interface {
	// Launch replays the recording on stream with one host call.
	Launch(stream Stream) error
	// Release frees the instantiated graph.
	Release()
}

// StreamGraphCapturer is implemented by drivers whose streams can be captured into a CapturedGraph.
type StreamGraphCapturer interface {
	// CaptureStream runs record while the stream is in capture mode: every launch/async copy it enqueues on stream
	// is recorded instead of executed. record must not synchronise the device or allocate device memory. The
	// returned graph is instantiated and ready to Launch.
	CaptureStream(stream Stream, record func() error) (CapturedGraph, error)
}
