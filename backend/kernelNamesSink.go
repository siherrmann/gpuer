package backend

// Learned attention sink (gpt-oss / Recursive Flint "softmax_type: learnable"): a per-head logit that joins the
// softmax denominator without a value. Separate kernels (never a flag on the shared ones) so every model without
// a sink runs unchanged kernels.
const (
	// sinkHeadClass is the only head-width class that carries sink prefill kernels today (Flint: head dim 128).
	sinkHeadClass = "h128"
)

// SinkPrefillSupported reports whether a sink variant of the tiled prefill attention exists for headDim.
func SinkPrefillSupported(headDim int) bool {
	return wmmaAttnClasses[wmmaAttnClass(headDim)].suffix == sinkHeadClass
}

// FlashPrefillWMMASinkKernel is FlashPrefillWMMAKernel / FlashPrefillWMMAQuantKernel with a sink buffer after
// `state`. kvFmt is "" for the fp32 pool or a KV quant format name.
func FlashPrefillWMMASinkKernel(headDim int, kvFmt string) KernelName {
	suffix := wmmaAttnClasses[wmmaAttnClass(headDim)].suffix
	if kvFmt == "" {
		return KernelName("flash_prefill_wmma_" + suffix + "_sink_kernel")
	}
	return KernelName("flash_prefill_wmma_" + suffix + "_sink_" + kvFmt + "_kernel")
}
