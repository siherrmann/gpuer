//go:build metal || darwin

package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

// mathGemm.go: the Metal implementations of backend.Gemm.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

func (e *MathEngine) Gemm(transA, transB bool, m, n, k int, alpha float32, A backend.DevicePtr, lda int, B backend.DevicePtr, ldb int, beta float32, C backend.DevicePtr, ldc int, stream backend.Stream) error {
	if err := e.initLoader(); err != nil {
		return err
	}

	if !transA && transB && alpha == 1.0 && beta == 0.0 && m == 1 {
		ps := e.getKernelPS(backend.KERNEL_GEMV_F32)
		if ps != 0 {
			threadgroupsPerGrid := uint32(n)
			if threadgroupsPerGrid > 1024 {
				threadgroupsPerGrid = 1024
			}
			grid := [3]uint32{threadgroupsPerGrid, 1, 1}
			threadgroup := [3]uint32{32, 1, 1}
			buffers := []backend.DevicePtr{A, B, C}
			args := []any{uint32(k), uint32(n)}
			return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(backend.DriverContext{Stream: stream}))
		}
	}

	if (lda*4)%32 != 0 || (ldb*4)%32 != 0 || (ldc*4)%32 != 0 {
		return e.fallbackGemm(transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, stream)
	}

	descClass := metal.GetClass("MPSMatrixDescriptor")
	if descClass == 0 {
		return fmt.Errorf("MPSMatrixDescriptor class not found")
	}

	selDesc := metal.GetSel("matrixDescriptorWithRows:columns:rowBytes:dataType:")

	var rowsA, colsA int
	if transA {
		rowsA, colsA = k, m
	} else {
		rowsA, colsA = m, k
	}

	var rowsB, colsB int
	if transB {
		rowsB, colsB = n, k
	} else {
		rowsB, colsB = k, n
	}

	var offsetA uintptr
	if mPtr, ok := A.(metal.MetalDevicePtr); ok {
		offsetA = uintptr(mPtr.OffsetBytes())
	} else if mPtr, ok := A.(*metal.MetalDevicePtr); ok {
		offsetA = uintptr(mPtr.OffsetBytes())
	}

	var offsetB uintptr
	if mPtr, ok := B.(metal.MetalDevicePtr); ok {
		offsetB = uintptr(mPtr.OffsetBytes())
	} else if mPtr, ok := B.(*metal.MetalDevicePtr); ok {
		offsetB = uintptr(mPtr.OffsetBytes())
	}

	var offsetC uintptr
	if mPtr, ok := C.(metal.MetalDevicePtr); ok {
		offsetC = uintptr(mPtr.OffsetBytes())
	} else if mPtr, ok := C.(*metal.MetalDevicePtr); ok {
		offsetC = uintptr(mPtr.OffsetBytes())
	}

	keyA := descriptorKey{rows: rowsA, cols: colsA, rowBytes: lda * 4}
	e.cacheMu.Lock()
	descA := e.descriptors[keyA]
	if descA == 0 {
		descA = metal.MsgSendMatrixDescriptor(descClass, selDesc, uintptr(rowsA), uintptr(colsA), uintptr(lda*4), 268435488)
		e.descriptors[keyA] = descA
	}

	keyB := descriptorKey{rows: rowsB, cols: colsB, rowBytes: ldb * 4}
	descB := e.descriptors[keyB]
	if descB == 0 {
		descB = metal.MsgSendMatrixDescriptor(descClass, selDesc, uintptr(rowsB), uintptr(colsB), uintptr(ldb*4), 268435488)
		e.descriptors[keyB] = descB
	}

	keyC := descriptorKey{rows: m, cols: n, rowBytes: ldc * 4}
	descC := e.descriptors[keyC]
	if descC == 0 {
		descC = metal.MsgSendMatrixDescriptor(descClass, selDesc, uintptr(m), uintptr(n), uintptr(ldc*4), 268435488)
		e.descriptors[keyC] = descC
	}
	e.cacheMu.Unlock()

	matrixClass := metal.GetClass("MPSMatrix")
	if matrixClass == 0 {
		return fmt.Errorf("MPSMatrix class not found")
	}

	selAlloc := metal.GetSel("alloc")
	selInit := metal.GetSel("initWithBuffer:offset:descriptor:")

	allocA := metal.MsgSendAlloc(matrixClass, selAlloc)
	matrixA := metal.MsgSendInitWithBufferAndOffset(allocA, selInit, A.Uintptr(), offsetA, descA)

	allocB := metal.MsgSendAlloc(matrixClass, selAlloc)
	matrixB := metal.MsgSendInitWithBufferAndOffset(allocB, selInit, B.Uintptr(), offsetB, descB)

	allocC := metal.MsgSendAlloc(matrixClass, selAlloc)
	matrixC := metal.MsgSendInitWithBufferAndOffset(allocC, selInit, C.Uintptr(), offsetC, descC)

	mulClass := metal.GetClass("MPSMatrixMultiplication")
	if mulClass == 0 {
		return fmt.Errorf("MPSMatrixMultiplication class not found")
	}

	tA := uintptr(0)
	if transA {
		tA = 1
	}
	tB := uintptr(0)
	if transB {
		tB = 1
	}

	kernelKey := mpsKernelKey{transA: transA, transB: transB, m: m, n: n, k: k, alphaBits: math.Float32bits(alpha), betaBits: math.Float32bits(beta)}
	e.cacheMu.Lock()
	kernel := e.kernelsMPS[kernelKey]
	selInitMul := metal.GetSel("initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:")
	if kernel == 0 {
		allocMul := metal.MsgSendAlloc(mulClass, selAlloc)
		kernel = metal.MsgSendInitMatrixMultiply(
			allocMul, selInitMul,
			e.driver.DeviceHandle(),
			tA, tB,
			uintptr(m), uintptr(n), uintptr(k),
			float64(alpha), float64(beta),
		)
		e.kernelsMPS[kernelKey] = kernel
	}
	e.cacheMu.Unlock()

	var cmdBuf uintptr
	var isDeferred bool

	ms := metal.LookupMetalStream(stream)
	if ms != nil {
		var err error
		cmdBuf, err = ms.AcquireMPSCommandBuffer()
		if err != nil {
			return err
		}
		isDeferred = true
	} else {
		queue := e.getQueue(backend.DriverContext{Stream: stream})
		cmdBuf = metal.MsgSendNoArgs(queue.Handle(), metal.GetSel("commandBuffer"))
		if cmdBuf == 0 {
			return fmt.Errorf("failed to create command buffer for MPS matrix multiply")
		}
	}
	selEncode := metal.GetSel("encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:")
	metal.MsgSendEncodeMatrixMultiply(kernel, selEncode, cmdBuf, matrixA, matrixB, matrixC)

	metal.MsgSendNoArgs(cmdBuf, metal.GetSel("commit"))
	metal.MsgSendNoArgs(cmdBuf, metal.GetSel("waitUntilCompleted"))
	if isDeferred {
		ms.ReleaseMPSCommandBuffer(cmdBuf)
	}

	rel := metal.GetSel("release")
	e.loader.Release(matrixA, rel)
	e.loader.Release(matrixB, rel)
	e.loader.Release(matrixC, rel)

	return nil
}

func (e *MathEngine) MatMulCustom(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, transposeA, transposeB bool) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	lda := K
	if transposeA {
		lda = M
	}
	ldb := N
	if transposeB {
		ldb = K
	}
	ldc := N
	return e.gemmF32(transposeA, transposeB, M, N, K, A, lda, B, ldb, C, ldc, ctx.Stream)
}

func (e *MathEngine) MatMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, transposeA, transposeB bool) error {
	lda := K
	if transposeA {
		lda = M
	}
	ldb := N
	if transposeB {
		ldb = K
	}
	ldc := N
	return e.Gemm(transposeA, transposeB, M, N, K, 1.0, A, lda, B, ldb, 0.0, C, ldc, ctx.Stream)
}

func (e *MathEngine) Dequantize(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, quantType backend.QuantType) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_DEQUANTIZE)
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(numElements), int32(quantType)}
	return e.dispatch1D(ctx, ps, numElements, buffers, args)
}

// QuantizedMatMul: A is plain float32, B is the quantized weight matrix
// (type quantTypeB), stored GGUF-style as N rows of K quantized elements
// each. See the interface doc (backend/math_gemm.go) for why this operand
// convention is the one every real caller gets — it must never vary by
// quantTypeB. For QuantizedMatMulActQuantized (A quantized), see below.

func (e *MathEngine) QuantizedMatMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, transposeA, transposeB bool, quantTypeB backend.QuantType) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	if transposeA {
		// The fused kernels read A as M rows of K.
		return e.dequantizedMatMul(ctx, A, B, C, M, N, K, transposeA, quantTypeB)
	}

	var ps uintptr
	rowsPerTG := uint32(0)
	switch quantTypeB {
	case backend.QUANT_Q_4_K:
		ps, rowsPerTG = e.getKernelPS(backend.KERNEL_GEMV_Q4_K), 4
	case backend.QUANT_Q_5_K:
		ps, rowsPerTG = e.getKernelPS(backend.KERNEL_GEMV_Q5_K), 4
	case backend.QUANT_Q_6_K:
		ps, rowsPerTG = e.getKernelPS(backend.KERNEL_GEMV_Q6_K), 4
	case backend.QUANT_Q_8_0:
		ps, rowsPerTG = e.getKernelPS(backend.KERNEL_GEMV_Q8_0), 8
	case backend.QUANT_Q_4_0:
		ps, rowsPerTG = e.getKernelPS(backend.KERNEL_GEMV_Q4_0), 8
	case backend.QUANT_Q_4_1:
		ps, rowsPerTG = e.getKernelPS(backend.KERNEL_GEMV_Q4_1), 8
	case backend.QUANT_PQ_2_0:
		ps, rowsPerTG = e.getKernelPS(backend.KERNEL_GEMV_PQ2_0), 8
	case backend.QUANT_BF_16:
		ps = e.getKernelPS(backend.KERNEL_GEMV_BF16)
	case backend.QUANT_FP_16:
		ps = e.getKernelPS(backend.KERNEL_GEMV_F16)
	case backend.QUANT_FP_32:
		ps = e.getKernelPS(backend.KERNEL_GEMV_F32)
	default:
		// No fused kernel for this format (fp8, ...).
		return e.dequantizedMatMul(ctx, A, B, C, M, N, K, transposeA, quantTypeB)
	}
	if ps == 0 {
		return fmt.Errorf("QuantizedMatMul: no Metal kernel available for quant type %v", quantTypeB)
	}

	tgSize := uint32(1024)
	maxAllowed := uint32(e.loader.MaxTotalThreadsPerThreadgroup(ps))
	if maxAllowed > 0 && tgSize > maxAllowed {
		tgSize = maxAllowed
	}

	threadgroup := [3]uint32{tgSize, 1, 1}
	grid := [3]uint32{uint32(N), 1, 1}
	if rowsPerTG > 0 {
		grid = [3]uint32{(uint32(N) + rowsPerTG - 1) / rowsPerTG, 1, 1}
		threadgroup = [3]uint32{64, 1, 1}
	}
	gemvArgs := []any{uint32(K), uint32(N)}

	if M == 1 {
		buffersSimd := []backend.DevicePtr{A, B, C}
		return e.loader.DispatchCompute(ps, grid, threadgroup, buffersSimd, gemvArgs, e.getQueue(ctx))
	}

	if M <= gemvBatchMaxM && !transposeA && !transposeB {
		if bk, bRows := batchedGEMVKernel(quantTypeB); bk != "" {
			if bps := e.getKernelPS(bk); bps != 0 {
				return e.batchedGEMV(ctx, bk, bps, bRows, A, B, C, M, N, K)
			}
		}
	}

	// More rows run one fp32 GEMV each. Chunks of the batched GEMV are no faster (its dense kernels are bound by
	// their inner loop, the quantised ones gain little past 16 rows) and the matrix-unit GEMM, which is, rounds
	// weights and activations to fp16 (BenchmarkMathEngine_QuantizedMatMulMidBatch).
	for m := 0; m < M; m++ {
		rowIn := A.Offset(int64(m*K*4), int64(K*4))
		rowOut := C.Offset(int64(m*N*4), int64(N*4))
		buffersSimd := []backend.DevicePtr{rowIn, B, rowOut}
		if err := e.loader.DispatchCompute(ps, grid, threadgroup, buffersSimd, gemvArgs, e.getQueue(ctx)); err != nil {
			return err
		}
	}
	return nil
}

// QuantizedMatMulHalf runs gemm_mma_kernel: 64x64 tiles of C, A and B staged in fp16, fp32 accumulators.
func (e *MathEngine) QuantizedMatMulHalf(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, quantTypeB backend.QuantType) error {
	code, ok := backend.GemmMMAQuantCode(quantTypeB)
	if !ok {
		return fmt.Errorf("QuantizedMatMulHalf: gemm_mma_kernel does not read quant type %v", quantTypeB)
	}
	return e.DispatchKernel(ctx, backend.KERNEL_GEMM_MMA, [3]uint32{uint32(N+63) / 64, uint32(M+63) / 64, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{A, B, C}, []any{uint32(M), uint32(K), uint32(N), code})
}

// gemvBatchMaxM is the most rows one batched GEMV dispatch takes (MG_GEMV_BATCH_MAXM in shaders/quantization.metal).
const gemvBatchMaxM = 16

// batchedGEMVKernel is the batched GEMV kernel of a weight format and the output rows each of its 64-thread
// threadgroups covers; rows 0 marks a dense-format kernel, which strides the output rows by simdgroup. An empty
// name: the format has none.
func batchedGEMVKernel(q backend.QuantType) (string, uint32) {
	switch q {
	case backend.QUANT_Q_4_K:
		return backend.KERNEL_GEMV_BATCHED_Q4_K, 4
	case backend.QUANT_Q_5_K:
		return backend.KERNEL_GEMV_BATCHED_Q5_K, 4
	case backend.QUANT_Q_6_K:
		return backend.KERNEL_GEMV_BATCHED_Q6_K, 2
	case backend.QUANT_Q_8_0:
		return backend.KERNEL_GEMV_BATCHED_Q8_0, 4
	case backend.QUANT_Q_4_0:
		return backend.KERNEL_GEMV_BATCHED_Q4_0, 4
	case backend.QUANT_Q_4_1:
		return backend.KERNEL_GEMV_BATCHED_Q4_1, 4
	case backend.QUANT_PQ_2_0:
		return backend.KERNEL_GEMV_BATCHED_PQ2_0, 4
	case backend.QUANT_FP_32:
		return backend.KERNEL_GEMV_BATCHED_F32, 0
	case backend.QUANT_BF_16:
		return backend.KERNEL_GEMV_BATCHED_BF16, 0
	case backend.QUANT_FP_16:
		return backend.KERNEL_GEMV_BATCHED_F16, 0
	}
	return "", 0
}

// batchedGEMV dispatches one batched GEMV of at most gemvBatchMaxM rows: kernel bk (pipeline bps) over A [M, K] and
// the weights B [N, K] into C [M, N]; bRows as batchedGEMVKernel reports it.
func (e *MathEngine) batchedGEMV(ctx backend.DriverContext, bk string, bps uintptr, bRows uint32, A, B, C backend.DevicePtr, M, N, K int) error {
	bArgs := []any{uint32(M), uint32(K), uint32(N)}
	grid, tg := [3]uint32{(uint32(N) + bRows - 1) / max(bRows, 1), 1, 1}, [3]uint32{64, 1, 1}
	if bRows == 0 {
		// One simdgroup per output row: the dense kernels stride the rows over every simdgroup of the grid, and one
		// threadgroup per GPU core (their old launch) left a 152k-row LM head to 80 simdgroups, 45x slower at 16
		// rows than at one (BenchmarkMathEngine_QuantizedMatMulMidBatch).
		grid, tg = [3]uint32{(uint32(N) + 7) / 8, 1, 1}, [3]uint32{256, 1, 1}
	}
	return e.loader.DispatchCompute(bps, grid, tg, []backend.DevicePtr{A, B, C}, bArgs, e.getQueue(ctx))
}

// dequantizedMatMul is QuantizedMatMul for what the fused kernels do not
// cover (a transposed A, a format without a fused kernel): B is unpacked to
// fp32 and multiplied by the dense MatMul, B's N rows of K as its transpose.
func (e *MathEngine) dequantizedMatMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, transposeA bool, quantTypeB backend.QuantType) error {
	dqB, err := e.driver.Alloc(int64(N) * int64(K) * 4)
	if err != nil {
		return fmt.Errorf("QuantizedMatMul: dequantized weights: %w", err)
	}
	defer func() { _ = e.driver.Free(dqB) }()
	switch quantTypeB {
	case backend.QUANT_Q_4_0, backend.QUANT_Q_4_1, backend.QUANT_Q_8_0, backend.QUANT_PQ_2_0,
		backend.QUANT_Q_4_K, backend.QUANT_Q_5_K, backend.QUANT_Q_6_K,
		backend.QUANT_FP_8, backend.QUANT_FP_16, backend.QUANT_BF_16, backend.QUANT_FP_32:
	default:
		return fmt.Errorf("QuantizedMatMul: no Metal path for quant type %v", quantTypeB)
	}
	if err := e.Dequantize(ctx, B, dqB, N*K, quantTypeB); err != nil {
		return err
	}
	if err := e.MatMul(ctx, A, dqB, C, M, N, K, transposeA, true); err != nil {
		return err
	}
	// dqB is freed on return: the matmul must have read it by then.
	return e.driver.SynchronizeDevice()
}
