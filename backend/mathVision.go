package backend

// visionOps covers the convolution/pooling family and the 2D/3D RoPE
// variants: the primitives VLM and diffusion image encoders/decoders are
// built from, plus (Conv1D/ConvTranspose1D) the 1-D stack Mimi's SEANet
// audio codec uses. The 1-D pair lives here rather than in audioOps
// because what makes a convolution hard to get right is the convolution,
// not the modality -- keeping every conv variant's calling convention
// (weight layout, who owns the padding, whether batch is carried)
// side by side in one interface is what makes a mismatch between them
// visible at review time instead of at "the output is plausible but
// wrong" time.
type visionOps interface {
	// RoPE2D3D applies 2D/3D rotary position embeddings to query or key tensors.
	RoPE2D3D(ctx DriverContext, q, k DevicePtr, batchSize, seqLen, numHeads, headDim, dims int, theta float32) error

	// VisionRoPE2D applies split-half ("rotate_half"/NeoX-pairing) 2D rotary
	// position embeddings over a whole batch of tokens at once, given an
	// explicit per-token (height, width) position pair rather than a single
	// scalar sequence position — the convention Qwen2-VL/Qwen2.5-VL's vision
	// transformer rotary embedding uses (see
	// modelrunner/modalities/vlm/qwen25vlVisionRope.go's doc comment for the
	// exact derivation from the reference implementation).
	//
	// This is NOT RoPE2D3D: that one derives position purely from each
	// token's flat sequence index (raster order) and pairs adjacent dims
	// (interleaved, 2i/2i+1) — the LLaMA/Pixtral-family 2D convention. This
	// one takes independent per-token h/w positions from hPos/wPos (so it
	// still works after an arbitrary token reordering, e.g. window
	// attention's permutation) and pairs dim i with dim i+headDim/2 (NeoX
	// rotate_half), matching mg_rope_neox_op's pairing but computing frequency
	// from whichever of hPos/wPos the dim's quarter belongs to instead of
	// mg_rope_neox_op's single global position.
	//
	// q, k are [seqLen, numHeads, headDim] (token-major, heads contiguous
	// per token — the natural output layout of a QKV projection GEMM).
	// hPos, wPos are int32 device buffers of length seqLen. Rotation covers
	// the full headDim (no partial-rotary support — vision transformers
	// rotate every dim, unlike some LLM architectures' partial RoPE).
	VisionRoPE2D(ctx DriverContext, q, k DevicePtr, hPos, wPos DevicePtr, seqLen, numHeads, headDim int, theta float32) error

	// Gemma4VisionRoPE applies Gemma 4's own vision-tower axial 2D rotary
	// embedding, a DIFFERENT pairing from VisionRoPE2D above despite both
	// being "axial 2D RoPE": VisionRoPE2D pairs dim i with dim
	// i+headDim/2 across the WHOLE head (one rotate-half spanning all of
	// headDim, with the per-pair frequency selected by which quarter i
	// falls in). Gemma 4 instead runs two textbook-standard, fully
	// independent rotate-half-(headDim/4) rotations, one confined to
	// dims [0, headDim/2) keyed by xPos, one to [headDim/2, headDim) keyed
	// by yPos -- i.e. dim m pairs with dim (headDim/4)+m within the first
	// half, and dim (headDim/2)+m pairs with (headDim/2)+(headDim/4)+m
	// within the second half. Confirmed by hand-deriving
	// apply_multidimensional_rope's split-then-apply_rotary_pos_emb
	// composition in transformers/models/gemma4/modeling_gemma4.py and
	// diffing it against VisionRoPE2D's already-verified formula -- see
	// modelrunner/modalities/vlm/gemma4VisionEncoder.go's doc comment.
	//
	// inv_freq for offset m (m in [0, headDim/4)) is
	// theta^(-2m/(headDim/2)), the same formula VisionRoPE2D uses, just
	// applied within each half independently instead of across the full
	// head. xPos/wPos are int32 device buffers of length seqLen (a
	// patch's column/row grid index); q/k are [seqLen, numHeads, headDim]
	// token-major. No partial rotation, no KV cache (one-shot vision
	// forward pass, same as VisionRoPE2D).
	Gemma4VisionRoPE(ctx DriverContext, q, k DevicePtr, xPos, yPos DevicePtr, seqLen, numHeads, headDim int, theta float32) error

	// Conv2D executes 2D convolution for vision inputs.
	Conv2D(ctx DriverContext, in, weight, bias, out DevicePtr, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int) error

	// DepthwiseConv2D executes a grouped 2D convolution with groups==channels
	// (PyTorch's nn.Conv2d(channels, channels, ..., groups=channels)): each
	// output channel is produced from exactly its own input channel, unlike
	// Conv2D which always sums over every input channel. weight is
	// [channels, kH, kW] (PyTorch's [channels, 1, kH, kW] squeezed), one
	// filter per channel, not Conv2D's [outChan, inChan, kH, kW].
	//
	// Padding is given as the top/left offset PLUS the caller's own
	// outH/outW, not a single symmetric pH/pW: nvidia/nemotron-3.5-asr-
	// streaming-0.6b's own subsampling front end uses NeMo's CausalConv2D
	// padding (left_padding=kernelSize-1, right_padding=stride-1) -- an
	// ASYMMETRIC pad Conv2D's single symmetric pH/pW cannot express. A
	// symmetric caller just passes padTop==padLeft==pad and computes
	// outH/outW the ordinary way; there was no other caller yet when this
	// was chosen, so there was no reason to keep Conv2D's more restrictive
	// convention.
	//
	// Added for nvidia/nemotron-3.5-asr-streaming-0.6b's FastConformer
	// subsampling and conv-module depthwise convs, both genuinely grouped in
	// the checkpoint (a [channels,1,k] weight, far too small for Conv2D's
	// dense [channels,channels,k] to read without going out of bounds) --
	// batch is always 1 for every current caller (real depthwise convs on a
	// single sequence), so DepthwiseConv2D drops the batch dimension Conv2D
	// carries; a future multi-batch caller can be added the same way Conv2D
	// added it (a new sBatch-strided dispatch), not by faking it here.
	DepthwiseConv2D(ctx DriverContext, in, weight, bias, out DevicePtr, channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW int) error

	// RoPEInterleaved applies rotary position embedding IN PLACE to one
	// token's q [numHeads, headDim] and k [numKVHeads, headDim] at
	// absolute position pos, pairing ADJACENT dimensions (2i, 2i+1).
	//
	// That pairing is the interleaved / LLaMA-family convention, NOT the
	// split-half "rotate_half" one NeoX and Qwen2.5-VL's vision tower use
	// (VisionRoPE2D above). The two are indistinguishable at headDim 2
	// and produce different, non-obviously-wrong activations at every
	// larger size, so the convention is named here rather than left to
	// the caller to infer.
	//
	// k may be nil to rotate queries only. Written for the eager,
	// one-frame-at-a-time decode in modelrunner/modalities/tts; the
	// compiled LLM decode program reaches the same rotation through its
	// own VM opcode.
	RoPEInterleaved(ctx DriverContext, q, k DevicePtr, numHeads, numKVHeads, headDim, pos int, theta float32) error

	// RoPEInterleavedBatched applies RoPEInterleaved to numRows
	// consecutive tokens, row r taking position startPos+r. q is
	// [numRows, numHeads, headDim] and k (which may be nil) is
	// [numRows, numKVHeads, headDim], both row-major.
	RoPEInterleavedBatched(ctx DriverContext, q, k DevicePtr, numRows, numHeads, numKVHeads, headDim, startPos int, theta float32) error

	// Conv1D executes a 1-D convolution over a single sequence:
	//   in     [inChan, inT]                      (channel-major)
	//   weight [outChan, inChan/groups, kernel]   (PyTorch nn.Conv1d layout)
	//   bias   [outChan], may be nil
	//   out    [outChan, outT]
	// with outT = (inT - (kernel-1)*dilation - 1)/stride + 1.
	//
	// There is NO padding argument, and that is deliberate: this is
	// "valid" convolution only. Its caller (Mimi's SEANet codec, see
	// modelrunner/modalities/tts) convolves a STREAM -- each layer keeps
	// the trailing (kernel-1)*dilation + 1 - stride input frames of the
	// previous call in its own state and prepends them, so the left
	// context is real past signal. A pad argument would let a caller pad
	// as well as prepend, which produces no error and no crash, just
	// every output frame shifted by the pad width.
	//
	// Like DepthwiseConv2D, and for the same reason, there is no batch
	// dimension: the caller decodes one stream at a time. A batched
	// caller should add the dimension for real rather than looping.
	Conv1D(ctx DriverContext, in, weight, bias, out DevicePtr, inChan, outChan, inT, kernel, stride, dilation, groups, outT int) error

	// ConvTranspose1D executes a 1-D transposed convolution over a single
	// sequence, the upsampling counterpart of Conv1D:
	//   in     [inChan, inT]
	//   weight [inChan, outChan/groups, kernel]   (PyTorch nn.ConvTranspose1d
	//                                              layout -- INPUT channel
	//                                              leads, unlike Conv1D's)
	//   bias   [outChan], may be nil
	//   out    [outChan, outT], outT = (inT-1)*stride + kernel
	//
	// The full output is returned: no output_padding, and no cropping of
	// the (kernel - stride) tail frames that overlap the next call's
	// output. Streaming callers own that overlap-add themselves (Mimi
	// keeps the tail in its layer state and adds it into the head of the
	// next call), because only the caller knows whether a further call is
	// coming.
	ConvTranspose1D(ctx DriverContext, in, weight, bias, out DevicePtr, inChan, outChan, inT, kernel, stride, groups, outT int) error

	// ConvTranspose2D executes 2D transposed convolution (deconvolution) for upsampling latent features.
	ConvTranspose2D(ctx DriverContext, in, weight, bias, out DevicePtr, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int) error

	// Idefics3Merge executes 4x4 spatial pixel shuffle and patch unrolling on GPU VRAM.
	Idefics3Merge(ctx DriverContext, in, out DevicePtr, gridH, gridW, scaleFactor, channels int) error
}
