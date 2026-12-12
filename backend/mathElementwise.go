package backend

// elementwiseOps covers general-purpose tensor arithmetic, layout, and
// buffer-shaping helpers used across every modality.
type elementwiseOps interface {
	// ResidualAdd adds elements: accum += residual.
	ResidualAdd(ctx DriverContext, accum, residual DevicePtr, size int) error

	// TransposePermute reorders tensor dimensions based on perm.
	TransposePermute(ctx DriverContext, in, out DevicePtr, shape, perm []int) error

	// BiasAddNCHW adds channel bias to a 4D NCHW tensor: out[id] = in[id] + bias[(id / spatial) % channels].
	BiasAddNCHW(ctx DriverContext, in, bias, out DevicePtr, batch, channels, spatial int) error

	// ElementwiseMul performs elementwise multiplication of two float32 tensors: C[i] = A[i] * B[i]
	ElementwiseMul(ctx DriverContext, A, B, C DevicePtr, numElements int) error

	// ElementwiseAdd performs general out-of-place elementwise addition of two float32 tensors: C[i] = A[i] + B[i]
	ElementwiseAdd(ctx DriverContext, A, B, C DevicePtr, numElements int) error

	// Scale multiplies all elements of a float32 tensor by a constant scalar: out[i] = in[i] * factor
	Scale(ctx DriverContext, in, out DevicePtr, numElements int, factor float32) error

	// BiasAdd adds a 1D bias vector to a 2D/3D tensor along the last dimension: out[row, col] = in[row, col] + bias[col]
	BiasAdd(ctx DriverContext, in, bias, out DevicePtr, numRows, numCols int) error

	// RowScale multiplies each ROW of a [rows, cols] matrix by its own
	// factor: out[r][c] = in[r][c] * scale[r].
	//
	// Not the same as Scale (one factor for everything) or
	// ElementwiseMul (a factor per element). Used to fold a
	// transformer's per-channel LayerScale into the weight that produces
	// those channels, which is exactly equivalent and removes a
	// broadcast multiply from every token.
	RowScale(ctx DriverContext, in, scale, out DevicePtr, rows, cols int) error

	// Concat concatenates two float32 tensors along specified inner/outer dimensions.
	Concat(ctx DriverContext, A, B, out DevicePtr, outerDim, innerDimA, innerDimB int) error

	// TensorConcat concatenates multiple tensors along specified dimension (e.g. channel dimension for UNet skip connections).
	TensorConcat(ctx DriverContext, dInputs []DevicePtr, dOut DevicePtr, dim int, shapes [][]int) error

	// Slice extracts a slice from input tensor into output tensor based on outerDim, sliceStart, sliceLen, innerDim.
	Slice(ctx DriverContext, in, out DevicePtr, outerDim, innerDim, sliceStart, sliceLen int) error

	// Sqrt computes elementwise square root: out[i] = sqrt(in[i])
	Sqrt(ctx DriverContext, in, out DevicePtr, numElements int) error

	// Exp computes elementwise exponential: out[i] = exp(in[i])
	Exp(ctx DriverContext, in, out DevicePtr, numElements int) error

	// LogEpsilon computes the elementwise natural log with an additive floor:
	// out[i] = ln(in[i] + floor). It is the log-mel step of the audio front
	// ends (floor keeps silence finite). Every backend implements it.
	LogEpsilon(ctx DriverContext, in, out DevicePtr, numElements int, floor float32) error

	// Clamp clamps elements within range [minVal, maxVal]: out[i] = min(max(in[i], minVal), maxVal)
	Clamp(ctx DriverContext, in, out DevicePtr, numElements int, minVal, maxVal float32) error

	// NearestUpsample2D performs 2D nearest-neighbor spatial upsampling: out[b, c, y, x] = in[b, c, y / scaleFactor, x / scaleFactor]
	NearestUpsample2D(ctx DriverContext, in, out DevicePtr, batch, channels, inH, inW, scaleFactor int) error

	// AddAndScale computes out[i] = (A[i] + B[i]) * scale.
	AddAndScale(ctx DriverContext, A, B, out DevicePtr, scale float32, numElements int) error

	// TransposePLE transforms tensor layout from [seqLen, numLayers, pleDim] to [numLayers, seqLen, pleDim].
	TransposePLE(ctx DriverContext, in, out DevicePtr, seqLen, numLayers, pleDim int) error

	// ConcatDualEmb concatenates dual text embeddings along context dimension.
	ConcatDualEmb(ctx DriverContext, emb1, emb2, out DevicePtr, contextLen, dim1, dim2 int) error
}
