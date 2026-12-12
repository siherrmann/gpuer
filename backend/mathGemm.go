package backend

// gemmOps covers dense and quantized matrix multiplication plus the
// dequantization helpers GEMM callers need.
type gemmOps interface {
	// Gemm performs matrix multiplication: C = alpha * op(A) * op(B) + beta * C.
	// op(X) is X if transX is false, else X^T.
	// A: (m x k) if not transposed, otherwise (k x m)
	// B: (k x n) if not transposed, otherwise (n x k)
	// C: (m x n)
	// lda, ldb, ldc are the leading dimensions of A, B, and C.
	Gemm(transA, transB bool, m, n, k int, alpha float32, A DevicePtr, lda int, B DevicePtr, ldb int, beta float32, C DevicePtr, ldc int, stream Stream) error

	// MatMul performs matrix multiplication C = A * B.
	MatMul(ctx DriverContext, A, B, C DevicePtr, M, N, K int, transposeA, transposeB bool) error

	// MatMulCustom performs matrix multiplication C = A * B using an explicit,
	// non-vendor-library compute kernel rather than any platform matrix
	// library (e.g. Apple's MPSMatrixMultiplication on Metal). Round 108:
	// MPSMatrixMultiplication was found to silently leave part of its result
	// matrix unwritten for large-row diffusion attention-score matmuls at
	// native (512x512+) resolution — callers that have hit that (or want to
	// rule it out) should use this instead of MatMul. On backends with no
	// vendor-library matmul path (CPU, mock, and any GPU backend without an
	// opaque fast-path library), this is simply an alias for MatMul.
	MatMulCustom(ctx DriverContext, A, B, C DevicePtr, M, N, K int, transposeA, transposeB bool) error

	// Dequantize unpacks quantized weights (e.g. Q4_0, Q8_0, FP8) into float32 values.
	Dequantize(ctx DriverContext, in, out DevicePtr, numElements int, quantType QuantType) error

	// QuantizedMatMul multiplies a plain float32 matrix A by a quantized
	// weight matrix B (type quantTypeB): C = op(A) * op(B). B holds
	// N rows of K quantized elements each (GGUF row-major block layout);
	// transposeB has no effect on B's quantized bytes — only on how C's
	// output is laid out — since GGUF quantized weights are always stored
	// per-output-row.
	//
	// This is the convention every real transformer projection wants
	// (float activations x quantized weight) and the one every production
	// caller in modelrunner uses — do not swap it per quant type. Round 106
	// found this exact swap already once (see gpuer/AGENTS.md §6); Round 91
	// found it had crept back for every non-Metal backend, which had kept
	// implementing the *opposite* convention (A quantized) under the same
	// method name — see QuantizedMatMulActQuantized for that shape.
	QuantizedMatMul(ctx DriverContext, A, B, C DevicePtr, M, N, K int, transposeA, transposeB bool, quantTypeB QuantType) error

	// QuantizedMatMulHalf computes C [M, N] = A [M, K] * B^T like QuantizedMatMul without transposes, on the matrix
	// units: A and the dequantized B are rounded to fp16 and the products summed in fp32, the precision a compiled
	// prefill GEMM (gemm_mma_kernel) already has. It reads B once per tile of rows rather than once per row, so a
	// head over many rows is several times faster than QuantizedMatMul, which keeps every caller at fp32. A platform
	// without matrix units computes it in fp32.
	QuantizedMatMulHalf(ctx DriverContext, A, B, C DevicePtr, M, N, K int, quantTypeB QuantType) error
}

// GemmMMAQuantCode is gemm_mma_kernel's quantType scalar for a weight format; ok is false for a format the kernel
// does not read.
func GemmMMAQuantCode(q QuantType) (code uint32, ok bool) {
	switch q {
	case QUANT_FP_32:
		return 0, true
	case QUANT_FP_16:
		return 1, true
	case QUANT_Q_4_K:
		return 2, true
	case QUANT_Q_8_0:
		return 3, true
	case QUANT_BF_16:
		return 5, true
	case QUANT_Q_4_0:
		return 7, true
	case QUANT_PQ_2_0:
		return 8, true
	case QUANT_Q_4_1:
		return 9, true
	case QUANT_Q_5_K:
		return 13, true
	case QUANT_Q_6_K:
		return 14, true
	}
	return 0, false
}
