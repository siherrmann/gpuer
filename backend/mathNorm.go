package backend

// GroupNormThreads is the threadgroup (block) width every launch of groupnorm_kernel uses: one threadgroup normalizes
// one (group, batch) pair, so a 32-group image norm is only 32 threadgroups, and 1024 threads each are what keep a
// GPU's memory system busy with that few (SDXL's VAE at 1024 x 1024 on an M2 Pro: 19.7 ms at 256 threads, 11.4 ms
// at 1024). The kernels reduce through at most 32 simdgroup (warp)
// partials, so 1024 is also their ceiling.
const GroupNormThreads = 1024

// normOps covers the learned-scale normalization formulations (RMSNorm,
// LayerNorm, GroupNorm). Softmax lives in attentionOps — see there for why.
type normOps interface {
	// RMSNorm executes root mean square normalization on 'in' using scale 'gamma', placing results in 'out'.
	// normType optionally selects between standard RMSNorm (1) and Gemma RMSNorm (0). Defaults to Standard (1).
	RMSNorm(ctx DriverContext, in, gamma, out DevicePtr, batchSeq, hiddenDim int, eps float32, normType ...NormType) error

	// LayerNorm executes layer normalization: out = (in - mean) / sqrt(var + eps) * gamma + beta.
	LayerNorm(ctx DriverContext, in, gamma, beta, out DevicePtr, batchSeq, hiddenDim int, eps float32) error

	// GroupNorm executes group normalization across specified channels and spatial dimensions.
	GroupNorm(ctx DriverContext, in, gamma, beta, out DevicePtr, batch, channels, height, width, numGroups int, eps float32) error

	// VarianceNorm executes out = in * alpha * rsqrt(eps + var(in)),
	// reducing over the last dimension of a [batchSeq, hiddenDim] tensor.
	// alpha may be nil for an unscaled normalization.
	//
	// This is NOT RMSNorm, despite the reference implementation it is
	// ported from (pocket_tts.modules.mlp's _rms_norm, the flow head's
	// timestep-embedding norm) calling its module RMSNorm. Three things
	// differ, each of which changes the numbers:
	//
	//  1. It divides by the standard deviation about the mean, not by the
	//     root mean square. Those agree only when the row's mean is zero.
	//  2. The variance is UNBIASED -- divided by (hiddenDim-1), which is
	//     torch.var's default (correction=1).
	//  3. eps is added to the variance BEFORE the square root, not after.
	//
	// The input is not mean-subtracted, which is what still separates it
	// from LayerNorm above. Reaching for RMSNorm here instead produces a
	// plausible-looking but detuned embedding rather than an error, so it
	// is its own entry point rather than a normType flag on RMSNorm.
	VarianceNorm(ctx DriverContext, in, alpha, out DevicePtr, batchSeq, hiddenDim int, eps float32) error

	// BatchNorm1D executes inference-mode 1D batch normalization over a
	// [channels, length] tensor (channel-major, element (c,t) at c*length+t):
	// out[c,t] = (in[c,t] - mean[c]) / sqrt(var[c] + eps) * gamma[c] + beta[c].
	// Unlike GroupNorm/LayerNorm, mean and var are NOT computed from the
	// input -- they are the model's own stored running statistics, so this
	// is a pure per-channel affine transform (no reduction). Used by
	// Conformer-style audio conv blocks (see modelrunner/modalities/audio).
	BatchNorm1D(ctx DriverContext, in, gamma, beta, mean, variance, out DevicePtr, channels, length int, eps float32) error
}
