package backend

// lstmOps: one step of an LSTM layer with the recurrent state in device buffers, for decoders that advance by one token per call
// (the RNNT prediction network) instead of re-running the whole history. The arithmetic is the one of BiLSTMPacked (same
// accumulation order of the recurrent product, same gate order i,f,g,o and activations), so stepping token by token gives the
// hidden states of the whole-sequence kernel.
type lstmOps interface {
	// LSTMStep computes one step: pre = gx + W_hh^T-product of hIn, gates i,f,g,o = sigmoid, sigmoid, tanh, sigmoid of the four
	// H-wide blocks of pre, cOut = f*cIn + i*g, hOut = o*tanh(cOut). gx is the [4H] input projection of this step with both
	// biases folded in, hhT the [H, 4H] transposed recurrent weight. hOut/cOut must not alias hIn/cIn (every output unit reads
	// the whole previous hidden vector). hiddenDim must be a multiple of 4.
	LSTMStep(ctx DriverContext, gx, hhT, hIn, cIn, hOut, cOut DevicePtr, hiddenDim int) error
}
