package backend

// audioOps covers audio-signal primitives used by ASR encoders.
type audioOps interface {
	// STFT computes Short-Time Fourier Transform on audio signals.
	STFT(ctx DriverContext, in, out DevicePtr, batch, signalLen, fftSize, hopSize, windowSize int) error
}

// CustomWindowSTFT is an OPTIONAL capability, deliberately separate from
// MathEngine/audioOps rather than a new method on STFT itself: every GPU
// math engine (Metal, and gpubase for ROCm/CUDA) implements it, the CPU
// engine and the mocks do not. A caller type-asserts for this interface and
// falls back to a CPU reference DFT when it isn't satisfied.
//
// Real ASR checkpoints (nvidia/nemotron-3.5-asr-streaming-0.6b, Parakeet/
// Canary-CTC) ship their own trained preprocessor.window tensor, distinct
// from STFT's plain periodic Hann -- STFTWithWindow is what lets the GPU
// path serve that case instead of always falling back to CPU for it (see
// stft_custom_window_kernel's own doc comment in platform/rocm/shaders/
// nn.hip for why the fallback existed).
type CustomWindowSTFT interface {
	// STFTWithWindow is STFT, but multiplying each frame by window
	// ([windowSize]float32, uploaded once by the caller) instead of an
	// in-kernel periodic Hann.
	STFTWithWindow(ctx DriverContext, in, window, out DevicePtr, batch, signalLen, fftSize, hopSize, windowSize int) error
}
