package backend

// Small device operations that replace host float64 loops (plan platform-unification F11 / F13):
//
//	FirstInSet      grammar selection: the first top-k candidate of a row that is a member of a sorted token set
//	SinCosTable     sinusoidal tables (timestep embeddings, relative positional encodings)
//	HannWindow      the Hann window
//	DftBasis        the windowed real-DFT basis (cos and sin matrices) of a spectrogram front end
//	MelFilterBank   the triangular HTK mel filter bank
//
// Every platform implements them (cpu in Go, rocm / cuda / metal as kernels named below). The ROCm and CUDA kernels evaluate the
// angles in double precision (the host code they replace used float64), the CPU twin is float64 Go; Metal has no double, so its
// tables agree to float32 rounding of the angle only.

// SinCosLayout is the output layout of SinCosTable for width = 2*half.
type SinCosLayout int32

const (
	SINCOS_COS_SIN       SinCosLayout = 0 // [cos(a_0..a_half-1) | sin(a_0..a_half-1)]
	SINCOS_SIN_COS       SinCosLayout = 1 // [sin(a_0..a_half-1) | cos(a_0..a_half-1)]
	SINCOS_SIN_COS_PAIRS SinCosLayout = 2 // sin(a_0), cos(a_0), sin(a_1), cos(a_1), ...
)

type tableOps interface {
	// FirstInSet, per row r < rows: out[r] = the first candidate topI[r*k+j] (j ascending, negative entries skipped) that is a
	// member of set row r, or -1 when none is. set is [rows x width] int32, each row sorted ascending and padded with
	// 0x7fffffff. topI is [rows x k] int32 (descending by score, as GPUTopKBatch writes it). out is [rows] int32.
	FirstInSet(ctx DriverContext, topI, set, out DevicePtr, rows, k, width int) error

	// SinCosTable writes out[r][...] (float32 [rows x 2*half]) for the angles a_i = pos[r] * f_i, i < half, in the given layout.
	// With base > 0 the frequencies are f_i = exp(-ln(base) * i / denom); with base <= 0 they are read from freqs[i] (float32
	// [half]). pos is float32 [rows]; freqs is ignored when base > 0 (pass any valid buffer).
	SinCosTable(ctx DriverContext, out, pos, freqs DevicePtr, rows, half int, layout SinCosLayout, base, denom float32) error

	// HannWindow writes out[i] = float32(0.5 - 0.5 cos(2 pi i / denom)) for i < n (denom = n for a periodic window, n-1 for a
	// symmetric one).
	HannWindow(ctx DriverContext, out DevicePtr, n int, denom float32) error

	// DftBasis writes the real-DFT basis with the window folded in: cosB / sinB are float32 [bins x frameLen] row-major,
	// cosB[k][n] = win[n] cos(2 pi ((k n) mod fft) / fft), sinB likewise with sin. win is float32 [frameLen].
	DftBasis(ctx DriverContext, win, cosB, sinB DevicePtr, bins, frameLen, fft int) error

	// MelFilterBank writes the HTK triangular filter bank (transformers mel_filter_bank(norm=None, mel_scale="htk")) as float32
	// [mels x bins] row-major: bin b has frequency (sampleRate/2) b/(bins-1); the filter edges are mels+2 points equally spaced on
	// the HTK mel scale between fmin and fmax.
	MelFilterBank(ctx DriverContext, out DevicePtr, bins, mels int, fmin, fmax float32, sampleRate int) error
}
