// Package gpubase holds the MathEngine implementation shared by GPU backends
// that dispatch through a vendor BLAS handle plus a single compiled custom-
// kernel module addressed by name (CUDA/cuBLAS+PTX and ROCm/hipBLAS+HSACO).
// The two backends' math.go files were ~96% byte-identical (only the BLAS
// symbol names, the compiled-kernel blob, and a couple of log strings
// differed) — this package is that shared 96%, with the small vendor-specific
// surface injected through BLASVendor.
//
// Metal has a much richer per-op custom-kernel set (ICB, function constants,
// custom-kernel dispatch) that doesn't map onto this shape, and CPU/mock are
// plain Go loops with no module/kernel-name dispatch at all (Round 55) — so
// neither embeds this base; it is CUDA/ROCm only.
package gpubase

import (
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

const (
	WAVEFRONT_SIZE = 64 // the wider of the two vendor wave widths; see the note below reductionThreadsPerBlock
)

// BLASVendor is the vendor-specific surface MathEngineBase needs: BLAS-handle
// lifecycle plus single-precision GEMM. CUDA (cuBLAS) and ROCm (hipBLAS) each
// implement this as a thin wrapper around their own purego function-pointer
// bindings — MathEngineBase itself never touches vendor FFI directly, so the
// mocking pattern each backend's *_test.go already uses (override the
// package-level extern function variables) keeps working unchanged.
type BLASVendor interface {
	// Create initializes a new BLAS handle.
	Create(handle *uintptr) int
	// Destroy releases a BLAS handle.
	Destroy(handle uintptr)
	// SetStream binds the BLAS handle to a device stream (0 = default
	// stream) so GEMM calls order correctly against other work enqueued on
	// a non-default stream.
	SetStream(handle uintptr, stream uintptr) int
	// Sgemm runs single-precision GEMM.
	Sgemm(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int
	// Label names the vendor for error/warning messages ("CUDA", "ROCm").
	Label() string
}

// MathEngineBase implements backend.MathEngine (module loading, kernel
// dispatch by name, and every math op) against a plain backend.GPUDriver plus
// a BLASVendor. A backend embeds *MathEngineBase in its own MathEngine type
// (see cuda.MathEngine / rocm.MathEngine) so the exported type name and
// backend.MathEngine method set stay per-package, while the implementation is
// shared.
type MathEngineBase struct {
	Driver        backend.GPUDriver
	Vendor        BLASVendor
	BlasHandle    uintptr
	CustomMod     backend.Module
	Kernels       map[string]backend.Function
	KVCachePool   backend.DevicePtr
	BlockTableBuf backend.DevicePtr
	BlockTableCap int64
	ZeroBiasCache map[int]backend.DevicePtr
	CacheMu       sync.Mutex

	// Stage-1 partial buffers of the two-stage top-K (see GPUTopKBatch), allocated on
	// first use and reused: the decode loop calls top-K every token.
	topkMu       sync.Mutex
	topkPartV    backend.DevicePtr
	topkPartI    backend.DevicePtr
	topkScratchN int
	// Scratch buffers replaced by a larger one are RETIRED, not freed: a compiled program (graph) that captured their address keeps
	// replaying with it, so an address handed to a kernel stays valid for the life of the engine.
	topkRetired []backend.DevicePtr
}

// NewMathEngineBase creates the vendor BLAS handle (falling back to the
// custom matmul kernel if it is unavailable) and loads kernelBlob's custom
// kernels into a new MathEngineBase.
func NewMathEngineBase(driver backend.GPUDriver, vendor BLASVendor, kernelBlob []byte) (*MathEngineBase, error) {
	var blasHandle uintptr
	if res := vendor.Create(&blasHandle); res != 0 {
		fmt.Printf("Warning: %s BLAS unavailable (code %d) — falling back to the custom matmul kernel for GEMM\n", vendor.Label(), res)
		blasHandle = 0
	}

	e := &MathEngineBase{
		Driver:        driver,
		Vendor:        vendor,
		BlasHandle:    blasHandle,
		Kernels:       make(map[string]backend.Function),
		ZeroBiasCache: make(map[int]backend.DevicePtr),
	}

	if err := e.LoadKernels(kernelBlob); err != nil {
		fmt.Printf("Warning: failed to load %s custom kernels: %v\n", vendor.Label(), err)
	}

	return e, nil
}

// GetZeroBias returns a cached zero-filled device buffer of channels floats,
// allocating and caching it on first use.
func (e *MathEngineBase) GetZeroBias(channels int) backend.DevicePtr {
	e.CacheMu.Lock()
	defer e.CacheMu.Unlock()
	if e.ZeroBiasCache == nil {
		e.ZeroBiasCache = make(map[int]backend.DevicePtr)
	}
	if ptr, ok := e.ZeroBiasCache[channels]; ok && ptr != nil {
		return ptr
	}
	if channels <= 0 {
		return nil
	}
	zeroBias := make([]float32, channels)
	dummy, errAlloc := e.Driver.Alloc(int64(channels * 4))
	if errAlloc == nil && dummy != nil {
		_ = e.Driver.MemcpyH2D(dummy, membytes.Of(zeroBias)[:channels*4])
		e.ZeroBiasCache[channels] = dummy
		return dummy
	}
	return nil
}

// GetBlockTableBuf returns the cached block-table buffer, growing
// (reallocating) it only when the requested size exceeds the current
// capacity.
func (e *MathEngineBase) GetBlockTableBuf(size int64) (backend.DevicePtr, error) {
	if e.BlockTableBuf != nil && e.BlockTableCap >= size {
		return e.BlockTableBuf, nil
	}
	allocSize := size
	if allocSize < 4096 {
		allocSize = 4096
	}
	buf, err := e.Driver.Alloc(allocSize)
	if err != nil {
		// Do not free the old buffer yet: on failure it must stay valid and cached.
		return nil, err
	}
	if e.BlockTableBuf != nil {
		_ = e.Driver.Free(e.BlockTableBuf)
	}
	e.BlockTableBuf = buf
	e.BlockTableCap = allocSize
	return buf, nil
}

func (e *MathEngineBase) Close() error {
	if e.BlasHandle != 0 {
		e.Vendor.Destroy(e.BlasHandle)
		e.BlasHandle = 0
	}
	if e.BlockTableBuf != nil {
		_ = e.Driver.Free(e.BlockTableBuf)
		e.BlockTableBuf = nil
		e.BlockTableCap = 0
	}
	e.CacheMu.Lock()
	for _, ptr := range e.ZeroBiasCache {
		if ptr != nil {
			_ = e.Driver.Free(ptr)
		}
	}
	e.ZeroBiasCache = nil
	e.CacheMu.Unlock()
	return nil
}

// LoadKernels loads kernelBlob as the custom kernel module (if one isn't
// already loaded) and resolves every kernel of backend.KernelNames, and the
// _icb twin a kernel has on this platform, into e.Kernels under its entry
// point name. A kernel this module does not carry (a capability the target
// GPU lacks) is simply absent.
func (e *MathEngineBase) LoadKernels(kernelBlob []byte) error {
	if e.CustomMod == nil && len(kernelBlob) > 0 {
		mod, err := e.Driver.LoadModule(kernelBlob)
		if err != nil {
			return err
		}
		e.CustomMod = mod
	}

	if e.CustomMod != nil {
		for _, kernel := range backend.KernelNames() {
			for _, name := range []string{kernel, icbTwin(kernel)} {
				if fn, err := e.Driver.GetFunction(e.CustomMod, name); err == nil && fn != nil {
					e.Kernels[name] = fn
				}
			}
		}
	}
	return nil
}

// icbTwin is the entry point of kernel's pointer-argument twin.
func icbTwin(kernel backend.KernelName) string {
	return strings.TrimSuffix(kernel, "_kernel") + "_icb_kernel"
}

func (e *MathEngineBase) getKernel(name string) backend.Function {
	return e.Kernels[name]
}

func (e *MathEngineBase) dispatch1D(ctx backend.DriverContext, fn backend.Function, totalThreads int, args ...any) error {
	if fn == nil {
		return errors.New("kernel function not found")
	}
	blockSize := 256
	gridSize := (totalThreads + blockSize - 1) / blockSize
	if gridSize == 0 {
		gridSize = 1
	}
	return e.Driver.LaunchKernel(fn, gridSize, 1, 1, blockSize, 1, 1, 0, ctx.Stream, args...)
}

func (e *MathEngineBase) dispatch2D(ctx backend.DriverContext, fn backend.Function, xCount, yCount int, args ...any) error {
	if fn == nil {
		return errors.New("kernel function not found")
	}
	bx, by := 16, 16
	gx := (xCount + bx - 1) / bx
	gy := (yCount + by - 1) / by
	if gx == 0 {
		gx = 1
	}
	if gy == 0 {
		gy = 1
	}
	return e.Driver.LaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, ctx.Stream, args...)
}

// Gemm runs single-precision GEMM through the vendor BLAS handle, binding it
// to stream and swapping operands/transposes so row-major A*B maps onto the
// vendor's column-major Sgemm; falls back to the custom matmul kernel when no
// BLAS handle is available.
func (e *MathEngineBase) Gemm(transA, transB bool, m, n, k int, alpha float32, A backend.DevicePtr, lda int, B backend.DevicePtr, ldb int, beta float32, C backend.DevicePtr, ldc int, stream backend.Stream) error {
	if e.BlasHandle == 0 {
		return e.gemmCustomFallback(transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, stream)
	}

	if c, ok := e.Driver.(interface{ EnsureCurrent() func() }); ok {
		defer c.EnsureCurrent()()
	}

	var sh uintptr
	if stream != nil {
		sh = stream.Handle()
	}

	if res := e.Vendor.SetStream(e.BlasHandle, sh); res != 0 {
		return fmt.Errorf("%s set stream failed: code %d", e.Vendor.Label(), res)
	}

	ta := 0
	if transA {
		ta = 1
	}
	tb := 0
	if transB {
		tb = 1
	}

	if res := e.Vendor.Sgemm(e.BlasHandle,
		tb, ta,
		n, m, k,
		&alpha,
		B.Uintptr(), ldb,
		A.Uintptr(), lda,
		&beta,
		C.Uintptr(), ldc,
	); res != 0 {
		return fmt.Errorf("%s sgemm failed: code %d", e.Vendor.Label(), res)
	}

	return nil
}

func (e *MathEngineBase) gemmCustomFallback(transA, transB bool, m, n, k int, alpha float32, A backend.DevicePtr, lda int, B backend.DevicePtr, ldb int, beta float32, C backend.DevicePtr, ldc int, stream backend.Stream) error {
	if !transA && transB && alpha == 1.0 && beta == 0.0 && lda == k && ldb == k && ldc == n &&
		m >= 32 && int64(m)*int64(n)*int64(k) >= 1<<24 {
		if rp, ok := e.Driver.(interface{ GEMMRowsPerBlock() int }); ok && rp.GEMMRowsPerBlock() >= 256 {
			if fn := e.getKernel(backend.KERNEL_GEMM_MMA); fn != nil {
				rows := rp.GEMMRowsPerBlock()
				return e.Driver.LaunchKernel(fn, (n+63)/64, (m+rows-1)/rows, 1, 256, 1, 1, 0, stream,
					A, B, C, intconv.To[uint32](m), intconv.To[uint32](k), intconv.To[uint32](n), uint32(0))
			}
		}
	}
	tiled := e.getKernel(backend.KERNEL_GEMM_F32)
	if tiled == nil {
		return fmt.Errorf("%s: no BLAS handle and gemm_f32_kernel not loaded", e.Vendor.Label())
	}
	return e.gemmTiledFallback(tiled, e.getKernel(backend.KERNEL_GEMM_AXPBY), transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, stream)
}

// gemmTiledFallback runs gemm_f32_kernel straight into C when
// alpha=1/beta=0; otherwise it writes to a scratch buffer and combines it
// with C via the axpby kernel to apply alpha/beta.
func (e *MathEngineBase) gemmTiledFallback(tiled, axpby backend.Function, transA, transB bool, m, n, k int, alpha float32, A backend.DevicePtr, lda int, B backend.DevicePtr, ldb int, beta float32, C backend.DevicePtr, ldc int, stream backend.Stream) error {
	ctx := backend.DriverContext{Driver: e.Driver, Stream: stream}
	ta, tb := int32(0), int32(0)
	if transA {
		ta = 1
	}
	if transB {
		tb = 1
	}
	if alpha == 1.0 && beta == 0.0 {
		return e.dispatch2D(ctx, tiled, m, n, A, B, C, intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](k), ta, tb, intconv.To[int32](lda), intconv.To[int32](ldb), intconv.To[int32](ldc))
	}
	if axpby == nil {
		return fmt.Errorf("%s: no BLAS handle and gemm_axpby_kernel, which applies alpha and beta, not loaded", e.Vendor.Label())
	}
	tmp, err := e.Driver.Alloc(int64(m) * int64(n) * 4)
	if err != nil {
		return err
	}
	defer func() { _ = e.Driver.Free(tmp) }()
	if err := e.dispatch2D(ctx, tiled, m, n, A, B, tmp, intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](k), ta, tb, intconv.To[int32](lda), intconv.To[int32](ldb), intconv.To[int32](n)); err != nil {
		return err
	}
	if err := e.dispatch2D(ctx, axpby, m, n, tmp, C, intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](ldc), alpha, beta); err != nil {
		return err
	}
	return e.Driver.SynchronizeDevice()
}

func (e *MathEngineBase) MatMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, transposeA, transposeB bool) error {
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

// MatMulCustom is an alias for MatMul: MatMul already picks the custom-kernel
// path automatically whenever no BLAS handle is available.
func (e *MathEngineBase) MatMulCustom(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, transposeA, transposeB bool) error {
	return e.MatMul(ctx, A, B, C, M, N, K, transposeA, transposeB)
}

func (e *MathEngineBase) RMSNorm(ctx backend.DriverContext, in, gamma, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32, normType ...backend.NormType) error {
	nT := backend.NORM_TYPE_STANDARD
	if len(normType) > 0 {
		nT = normType[0]
	}
	fn := e.getKernel(backend.KERNEL_RMSNORM)
	if fn == nil {
		return errors.New("rmsnorm kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn,
		batchSeq, 1, 1,
		256, 1, 1,
		0, ctx.Stream,
		in, gamma, out, intconv.To[uint32](hiddenDim), uint32(nT), float32(eps),
	)
}

func (e *MathEngineBase) SoftCap(ctx backend.DriverContext, in, out backend.DevicePtr, capVal float32, n int) error {
	fn := e.getKernel(backend.KERNEL_SOFTCAP)
	if fn != nil {
		return e.dispatch1D(ctx, fn, n, in, out, float32(capVal), intconv.To[int32](n))
	}
	return errors.New("softcap kernel not loaded")
}

// wavefrontSize is the widest real hardware warp/wavefront either backend
// this package serves can have: 32 on every NVIDIA GPU (CUDA), 32 or 64 on
// AMD (ROCm) depending on generation, with RDNA/CDNA parts commonly running
// wave64. 64 is a multiple of 32, so rounding up to it is safe for both
// vendors without querying the actual hardware value at dispatch time.

// reductionThreadsPerBlock picks the threads-per-block for a reduction kernel
// over n elements, rounded up to a wavefront multiple and capped at 256.
func reductionThreadsPerBlock(n int) int {
	if n <= 0 {
		return WAVEFRONT_SIZE
	}
	if n >= 256 {
		return 256
	}
	rounded := ((n + WAVEFRONT_SIZE - 1) / WAVEFRONT_SIZE) * WAVEFRONT_SIZE
	if rounded > 256 {
		rounded = 256
	}
	return rounded
}

func (e *MathEngineBase) Softmax(ctx backend.DriverContext, in, out backend.DevicePtr, rows, cols int, scale float32) error {
	fn := e.getKernel(backend.KERNEL_SOFTMAX)
	if fn == nil {
		return errors.New("softmax kernel not loaded")
	}
	threadsPerBlock := reductionThreadsPerBlock(cols)
	return e.Driver.LaunchKernel(fn, rows, 1, 1, threadsPerBlock, 1, 1, 0, ctx.Stream, in, out, intconv.To[int32](rows), intconv.To[int32](cols), float32(scale))
}

func (e *MathEngineBase) SwiGLU(ctx backend.DriverContext, gate, up, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_SWIGLU)
	if fn == nil {
		return errors.New("swiglu kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, gate, up, out, intconv.To[int32](numElements))
}

func (e *MathEngineBase) GeGLU(ctx backend.DriverContext, gate, up, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_GEGLU)
	if fn == nil {
		return errors.New("geglu kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, gate, up, out, intconv.To[int32](numElements))
}

func (e *MathEngineBase) ResidualAdd(ctx backend.DriverContext, accum, residual backend.DevicePtr, size int) error {
	fn := e.getKernel(backend.KERNEL_ADD_SCALED)
	if fn == nil {
		return errors.New("residual_add kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, size, accum, residual, accum, intconv.To[int32](size), float32(1))
}

func (e *MathEngineBase) SetKVCachePool(pool backend.DevicePtr) {
	e.KVCachePool = pool
}

func (e *MathEngineBase) Dequantize(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, quantType backend.QuantType) error {
	fn := e.getKernel(backend.KERNEL_DEQUANTIZE)
	if fn == nil {
		return errors.New("dequantize kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, in, out, intconv.To[int32](numElements), intconv.To[int32](quantType))
}

// QuantizedMatMul multiplies A by quantized B. For the non-transposed case it
// first tries a fused dequantize+GEMV kernel; otherwise (or if that path
// doesn't apply) it dequantizes B into a scratch buffer and runs MatMul.
func (e *MathEngineBase) QuantizedMatMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, transposeA, transposeB bool, quantTypeB backend.QuantType) error {
	if !transposeA && !transposeB {
		if done, err := e.quantizedGEMV(ctx, A, B, C, M, N, K, quantTypeB); done || err != nil {
			return err
		}
	}
	dqB, err := e.Driver.Alloc(int64(N*K) * 4)
	if err != nil {
		return err
	}
	defer func() { _ = e.Driver.Free(dqB) }()

	if err := e.Dequantize(ctx, B, dqB, N*K, quantTypeB); err != nil {
		return err
	}
	return e.MatMul(ctx, A, dqB, C, M, N, K, transposeA, true)
}

// QuantizedMatMulHalf runs gemm_mma_kernel over tiles of 64 weight rows by GEMMRowsPerBlock activation rows (64
// unless the driver says otherwise).
func (e *MathEngineBase) QuantizedMatMulHalf(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, quantTypeB backend.QuantType) error {
	code, ok := backend.GemmMMAQuantCode(quantTypeB)
	if !ok {
		return fmt.Errorf("QuantizedMatMulHalf: gemm_mma_kernel does not read quant type %v", quantTypeB)
	}
	fn := e.getKernel(backend.KERNEL_GEMM_MMA)
	if fn == nil {
		return fmt.Errorf("%s: gemm_mma_kernel not loaded", e.Vendor.Label())
	}
	rows := 64
	if rp, ok := e.Driver.(interface{ GEMMRowsPerBlock() int }); ok && rp.GEMMRowsPerBlock() > 0 {
		rows = rp.GEMMRowsPerBlock()
	}
	return e.Driver.LaunchKernel(fn, (N+63)/64, (M+rows-1)/rows, 1, 256, 1, 1, 0, ctx.Stream, A, B, C, intconv.To[uint32](M), intconv.To[uint32](K), intconv.To[uint32](N), code)
}

// denseGEMV names the GEMV kernels of an unquantised weight format, for one activation row and for up to 16. They launch alike.
func denseGEMV(q backend.QuantType) (single, batched backend.KernelName, ok bool) {
	switch q {
	case backend.QUANT_FP_32:
		return backend.KERNEL_GEMV_F32, backend.KERNEL_GEMV_BATCHED_F32, true
	case backend.QUANT_FP_16:
		return backend.KERNEL_GEMV_F16, backend.KERNEL_GEMV_BATCHED_F16, true
	case backend.QUANT_BF_16:
		return backend.KERNEL_GEMV_BF16, backend.KERNEL_GEMV_BATCHED_BF16, true
	}
	return "", "", false
}

// quantizedGEMV runs a fused dequantize+GEMV kernel for quantTypeB when one
// exists for this shape, picking per-row, batched, or WMMA kernel variants by
// M; it returns done=false when no matching kernel/block size is available so
// the caller falls back to full dequantization.
func (e *MathEngineBase) quantizedGEMV(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, quantTypeB backend.QuantType) (done bool, err error) {
	if M < 1 || N < 1 || K < 1 {
		return false, nil
	}
	if single, batched, dense := denseGEMV(quantTypeB); dense {
		// Dense weights: one 1024-thread block per output row for M=1 (the compiled
		// path's launch), the weight-streaming batched kernel for 2..16 rows, a per-row
		// loop beyond that. No K alignment requirement: the kernels handle any inDim.
		sfn := e.getKernel(single)
		if sfn == nil {
			return false, nil
		}
		stream := ctx.Stream
		if M == 1 {
			return true, e.Driver.LaunchKernel(sfn, N, 1, 1, 1024, 1, 1, 0, stream, A, B, C, intconv.To[uint32](K), uint32(N))
		}
		if M <= 16 {
			if bfn := e.getKernel(batched); bfn != nil {
				groups := (N + 7) / 8 // one warp per output row; the kernel strides rows over every warp of the grid
				if h, ok := e.Driver.(interface{ DenseGEMVRowBlocks() bool }); ok && h.DenseGEMVRowBlocks() {
					groups = N
					if N >= 2048 {
						groups = (N + 7) / 8
					}
				}
				return true, e.Driver.LaunchKernel(bfn, groups, 1, 1, 256, 1, 1, 0, stream, A, B, C, uint32(M), intconv.To[uint32](K), uint32(N))
			}
		}
		for m := 0; m < M; m++ {
			rowIn := A.Offset(int64(m*K*4), int64(K*4))
			rowOut := C.Offset(int64(m*N*4), int64(N*4))
			if err := e.Driver.LaunchKernel(sfn, N, 1, 1, 1024, 1, 1, 0, stream, rowIn, B, rowOut, intconv.To[uint32](K), uint32(N)); err != nil {
				return true, err
			}
		}
		return true, nil
	}
	var single, batched string
	singleRows, batchedRows := uint32(4), uint32(4)
	block := 256
	switch quantTypeB {
	case backend.QUANT_Q_4_K:
		single, batched = "gemv_q4_K_kernel", "gemv_batched_q4_K_kernel"
	case backend.QUANT_Q_5_K:
		single, batched = "gemv_q5_K_kernel", "gemv_batched_q5_K_kernel"
	case backend.QUANT_Q_6_K:
		single, batched, batchedRows = "gemv_q6_K_kernel", "gemv_batched_q6_K_kernel", 2
	case backend.QUANT_Q_8_0:
		single, batched, singleRows, block = backend.KERNEL_GEMV_Q8_0, backend.KERNEL_GEMV_BATCHED_Q8_0, 8, 32
	case backend.QUANT_Q_4_0:
		single, batched, singleRows, block = backend.KERNEL_GEMV_Q4_0, backend.KERNEL_GEMV_BATCHED_Q4_0, 8, 32
	case backend.QUANT_Q_4_1:
		single, batched, singleRows, block = backend.KERNEL_GEMV_Q4_1, backend.KERNEL_GEMV_BATCHED_Q4_1, 8, 32
	case backend.QUANT_PQ_2_0:
		single, batched, singleRows, batchedRows, block = backend.KERNEL_GEMV_PQ2_0, backend.KERNEL_GEMV_BATCHED_PQ2_0, 8, 4, 128
	default:
		return false, nil
	}
	if K%block != 0 {
		return false, nil
	}
	sfn := e.getKernel(single)
	if sfn == nil {
		return false, nil
	}
	const tg = 64
	launch := func(fn backend.Function, rows uint32, args ...any) error {
		grid := (intconv.To[uint32](N) + rows - 1) / rows
		return e.Driver.LaunchKernel(fn, int(grid), 1, 1, tg, 1, 1, 0, ctx.Stream, args...)
	}
	if M == 1 {
		return true, launch(sfn, singleRows, A, B, C, intconv.To[uint32](K), uint32(N))
	}
	if M <= 16 {
		if bfn := e.getKernel(batched); bfn != nil {
			return true, launch(bfn, batchedRows, A, B, C, uint32(M), intconv.To[uint32](K), uint32(N))
		}
	}
	for m := 0; m < M; m++ {
		rowIn := A.Offset(int64(m*K*4), int64(K*4))
		rowOut := C.Offset(int64(m*N*4), int64(N*4))
		if err := launch(sfn, singleRows, rowIn, B, rowOut, intconv.To[uint32](K), uint32(N)); err != nil {
			return true, err
		}
	}
	return true, nil
}

func (e *MathEngineBase) GELU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_GELU)
	if fn == nil {
		return errors.New("gelu kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, in, out, intconv.To[int32](numElements))
}

func (e *MathEngineBase) GELUTanh(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_GELU_TANH)
	if fn == nil {
		return errors.New("gelu_tanh kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, in, out, intconv.To[int32](numElements))
}

func (e *MathEngineBase) QuickGELU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_QUICK_GELU)
	if fn == nil {
		return errors.New("quick_gelu kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, (numElements+3)/4, in, out, intconv.To[int32](numElements))
}

func (e *MathEngineBase) LayerNorm(ctx backend.DriverContext, in, gamma, beta, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32) error {
	fn := e.getKernel(backend.KERNEL_LAYERNORM)
	if fn == nil {
		return errors.New("layernorm kernel not loaded")
	}
	threadsPerBlock := reductionThreadsPerBlock(hiddenDim)
	return e.Driver.LaunchKernel(fn, batchSeq, 1, 1, threadsPerBlock, 1, 1, 0, ctx.Stream, in, gamma, beta, out, intconv.To[int32](hiddenDim), float32(eps))
}

func (e *MathEngineBase) RoPE2D3D(ctx backend.DriverContext, q, k backend.DevicePtr, batchSize, seqLen, numHeads, headDim, dims int, theta float32) error {
	fn := e.getKernel(backend.KERNEL_ROPE2D3D)
	if fn == nil {
		return errors.New("rope2d3d kernel not loaded")
	}
	totalThreads := batchSize * seqLen * numHeads
	return e.dispatch1D(ctx, fn, totalThreads, q, k, intconv.To[int32](batchSize), intconv.To[int32](seqLen), intconv.To[int32](numHeads), intconv.To[int32](headDim), intconv.To[int32](dims), float32(theta))
}

func (e *MathEngineBase) VisionRoPE2D(ctx backend.DriverContext, q, k, hPos, wPos backend.DevicePtr, seqLen, numHeads, headDim int, theta float32) error {
	fn := e.getKernel(backend.KERNEL_VISION_ROPE2D)
	if fn == nil {
		return errors.New("vision_rope2d kernel not loaded")
	}
	totalThreads := seqLen * numHeads * (headDim / 2)
	return e.dispatch1D(ctx, fn, totalThreads, q, k, hPos, wPos, intconv.To[int32](seqLen), intconv.To[int32](numHeads), intconv.To[int32](headDim), float32(theta))
}

func (e *MathEngineBase) Gemma4VisionRoPE(ctx backend.DriverContext, q, k, xPos, yPos backend.DevicePtr, seqLen, numHeads, headDim int, theta float32) error {
	fn := e.getKernel(backend.KERNEL_GEMMA4_VISION_ROPE)
	if fn == nil {
		return errors.New("gemma4_vision_rope kernel not loaded")
	}
	totalThreads := seqLen * numHeads * (headDim / 4)
	return e.dispatch1D(ctx, fn, totalThreads, q, k, xPos, yPos, intconv.To[int32](seqLen), intconv.To[int32](numHeads), intconv.To[int32](headDim), float32(theta))
}

func (e *MathEngineBase) Conv2D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int) error {
	fn := e.getKernel(backend.KERNEL_CONV2D)
	if fn == nil {
		return errors.New("conv2d kernel not loaded")
	}
	outW := (inW+2*pW-kW)/sW + 1
	outH := (inH+2*pH-kH)/sH + 1
	// The grid core/engine/compile.compileConv2D writes for the same kernel: 8 x 8 outputs by 4 tiles of conv2DOCTile
	// output channels per block, so the eager and the compiled convolution are the same reduction.
	ocTiles := (outChan + conv2DOCTile - 1) / conv2DOCTile
	return e.Driver.LaunchKernel(fn, (outW+7)/8, (outH+7)/8, (batch*ocTiles+3)/4, 8, 8, 4, 0, ctx.Stream, in, weight, bias, out, intconv.To[int32](batch), intconv.To[int32](inChan), intconv.To[int32](outChan), intconv.To[int32](inH), intconv.To[int32](inW), intconv.To[int32](kH), intconv.To[int32](kW), intconv.To[int32](sH), intconv.To[int32](sW), intconv.To[int32](pH), intconv.To[int32](pW))
}

// conv2DOCTile is the number of output channels one conv2d_kernel thread computes (MG_CONV_OC_TILE of the shaders).
const conv2DOCTile = 8

func (e *MathEngineBase) DepthwiseConv2D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW int) error {
	fn := e.getKernel(backend.KERNEL_DEPTHWISE_CONV2D)
	if fn == nil {
		return errors.New("depthwise_conv2d kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, (outW+15)/16, (outH+15)/16, channels, 16, 16, 1, 0, ctx.Stream, in, weight, bias, out, intconv.To[int32](channels), intconv.To[int32](inH), intconv.To[int32](inW), intconv.To[int32](kH), intconv.To[int32](kW), intconv.To[int32](sH), intconv.To[int32](sW), intconv.To[int32](padTop), intconv.To[int32](padLeft), intconv.To[int32](outH), intconv.To[int32](outW))
}

// isIdentityPerm reports whether perm leaves every axis in place.
func isIdentityPerm(perm []int) bool {
	for i, p := range perm {
		if p != i {
			return false
		}
	}
	return true
}

func (e *MathEngineBase) TransposePermute(ctx backend.DriverContext, in, out backend.DevicePtr, shape, perm []int) error {
	totalElements := 1
	for _, dim := range shape {
		totalElements *= dim
	}
	if len(shape) == 0 || len(shape) > 4 || len(perm) != len(shape) {
		return fmt.Errorf("transpose_permute: shape %v and permutation %v must have the same length, 1 to 4", shape, perm)
	}
	if isIdentityPerm(perm) {
		return ctx.Driver.MemcpyD2D(out, 0, in, 0, int64(totalElements*4))
	}
	fn := e.getKernel(backend.KERNEL_TRANSPOSE_PERMUTE)
	if fn == nil {
		return errors.New("transpose_permute kernel not loaded")
	}

	sh4 := [4]int{1, 1, 1, 1}
	p4 := [4]int{0, 1, 2, 3}
	offset := 4 - len(shape)
	for i := range shape {
		sh4[offset+i] = shape[i]
		p4[offset+i] = perm[i] + offset
	}
	inS := [4]int32{0, 0, 0, 1}
	inS[2] = intconv.To[int32](sh4[3])
	inS[1] = inS[2] * intconv.To[int32](sh4[2])
	inS[0] = inS[1] * intconv.To[int32](sh4[1])
	outShape := [4]int32{intconv.To[int32](sh4[p4[0]]), intconv.To[int32](sh4[p4[1]]), intconv.To[int32](sh4[p4[2]]), intconv.To[int32](sh4[p4[3]])}
	outS := [4]int32{0, 0, 0, 1}
	outS[2] = outShape[3]
	outS[1] = outS[2] * outShape[2]
	outS[0] = outS[1] * outShape[1]

	return e.dispatch1D(ctx, fn, totalElements, in, out, int32(4), int32(totalElements),
		inS, outS, [4]int32{intconv.To[int32](p4[0]), intconv.To[int32](p4[1]), intconv.To[int32](p4[2]), intconv.To[int32](p4[3])})
}

func (e *MathEngineBase) STFT(ctx backend.DriverContext, in, out backend.DevicePtr, batch, signalLen, fftSize, hopSize, windowSize int) error {
	fn := e.getKernel(backend.KERNEL_STFT)
	if fn == nil {
		return errors.New("stft kernel not loaded")
	}
	numFrames := (signalLen-windowSize)/hopSize + 1
	numFreqs := fftSize/2 + 1
	return e.Driver.LaunchKernel(fn, (numFreqs+15)/16, numFrames, batch, 16, 1, 1, 0, ctx.Stream, in, out, intconv.To[int32](batch), intconv.To[int32](signalLen), intconv.To[int32](fftSize), intconv.To[int32](hopSize), intconv.To[int32](windowSize))
}

// STFTWithWindow runs STFT using an explicit per-frame window buffer instead
// of the kernel's built-in window.
func (e *MathEngineBase) STFTWithWindow(ctx backend.DriverContext, in, window, out backend.DevicePtr, batch, signalLen, fftSize, hopSize, windowSize int) error {
	fn := e.getKernel(backend.KERNEL_STFT_CUSTOM_WINDOW)
	if fn == nil {
		return errors.New("stft_custom_window kernel not loaded")
	}
	numFrames := (signalLen-windowSize)/hopSize + 1
	numFreqs := fftSize/2 + 1
	return e.Driver.LaunchKernel(fn, (numFreqs+15)/16, numFrames, batch, 16, 1, 1, 0, ctx.Stream, in, window, out, intconv.To[int32](batch), intconv.To[int32](signalLen), intconv.To[int32](fftSize), intconv.To[int32](hopSize), intconv.To[int32](windowSize))
}

func (e *MathEngineBase) ElementwiseMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_MUL)
	if fn == nil {
		return errors.New("mul kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, A, B, C, intconv.To[int32](numElements))
}

func (e *MathEngineBase) ElementwiseAdd(ctx backend.DriverContext, A, B, C backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_ADD)
	if fn == nil {
		return errors.New("elementwise_add kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, A, B, C, intconv.To[int32](numElements))
}

func (e *MathEngineBase) Scale(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, factor float32) error {
	fn := e.getKernel(backend.KERNEL_SCALE)
	if fn == nil {
		return errors.New("scale kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, in, out, intconv.To[int32](numElements), factor)
}

func (e *MathEngineBase) BiasAdd(ctx backend.DriverContext, in, bias, out backend.DevicePtr, numRows, numCols int) error {
	fn := e.getKernel(backend.KERNEL_BIAS_ADD)
	if fn == nil {
		return errors.New("bias_add kernel not loaded")
	}
	return e.dispatch2D(ctx, fn, numRows, numCols, in, bias, out, intconv.To[int32](numRows), intconv.To[int32](numCols))
}

func (e *MathEngineBase) ReLU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_RELU)
	if fn == nil {
		return errors.New("relu kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, (numElements+3)/4, in, out, intconv.To[int32](numElements))
}

func (e *MathEngineBase) SiLU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_SILU)
	if fn == nil {
		return errors.New("silu kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, (numElements+3)/4, in, out, intconv.To[int32](numElements))
}

func (e *MathEngineBase) Sigmoid(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_SIGMOID)
	if fn == nil {
		return errors.New("sigmoid kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, (numElements+3)/4, in, out, intconv.To[int32](numElements))
}

// GPUTopKBatch writes the top-K logit values and indices per token, using the
// two-stage reduction for large vocabularies and the single-stage kernel
// otherwise.
func (e *MathEngineBase) GPUTopKBatch(ctx backend.DriverContext, logits, outVals, outIdx backend.DevicePtr, K, vocabSize, batchTokens int) error {
	if batchTokens < 1 {
		batchTokens = 1
	}
	const twoStageMinVocab = 8192
	if vocabSize >= twoStageMinVocab {
		done, err := e.topKTwoStage(ctx, logits, outVals, outIdx, K, vocabSize, batchTokens)
		if done || err != nil {
			return err
		}
	}
	fn := e.getKernel(backend.KERNEL_TOPK_BATCH)
	if fn == nil {
		return errors.New("topk_batch kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, batchTokens, 1, 1, 256, 1, 1, 0, ctx.Stream, logits, outVals, outIdx, intconv.To[int32](vocabSize), intconv.To[int32](K))
}

// topKGroups picks the stage-1 group count for two-stage top-K: a power of
// two between 16 and 64, scaled up toward the GPU's core count.
func topKGroups(cores int) int {
	g := 16
	for g < cores && g < 64 {
		g <<= 1
	}
	return g
}

// topKTwoStage runs the two-stage top-K reduction: stage 1 reduces each
// group's partial top-K into scratch buffers, stage 2 merges the groups'
// candidates into the final result. Returns done=false when either kernel is
// unavailable, so the caller falls back to the single-stage kernel.
func (e *MathEngineBase) topKTwoStage(ctx backend.DriverContext, logits, outVals, outIdx backend.DevicePtr, K, vocabSize, batchTokens int) (bool, error) {
	fn1 := e.getKernel(backend.KERNEL_TOPK_STAGE1)
	fn2 := e.getKernel(backend.KERNEL_TOPK_STAGE2)
	if fn1 == nil || fn2 == nil {
		return false, nil
	}
	G, nCand := e.topKCandidates(K, vocabSize)
	partV, partI, err := e.ensureTopKScratch(batchTokens * nCand)
	if err != nil {
		return false, nil
	}
	if err := e.Driver.LaunchKernel(fn1, G, batchTokens, 1, 256, 1, 1, 0, ctx.Stream,
		logits, partV, partI, intconv.To[uint32](vocabSize), intconv.To[uint32](K), intconv.To[uint32](G)); err != nil {
		return true, err
	}
	return true, e.Driver.LaunchKernel(fn2, batchTokens, 1, 1, 256, 1, 1, 0, ctx.Stream,
		partV, partI, outVals, outIdx, intconv.To[uint32](nCand), intconv.To[uint32](K))
}

func (e *MathEngineBase) ensureTopKScratch(n int) (backend.DevicePtr, backend.DevicePtr, error) {
	e.topkMu.Lock()
	defer e.topkMu.Unlock()
	if n <= e.topkScratchN && e.topkPartV != nil && e.topkPartI != nil {
		return e.topkPartV, e.topkPartI, nil
	}
	if e.topkPartV != nil {
		e.topkRetired = append(e.topkRetired, e.topkPartV)
		e.topkPartV = nil
	}
	if e.topkPartI != nil {
		e.topkRetired = append(e.topkRetired, e.topkPartI)
		e.topkPartI = nil
	}
	v, err := e.Driver.Alloc(int64(n) * 4)
	if err != nil {
		return nil, nil, err
	}
	i, err := e.Driver.Alloc(int64(n) * 4)
	if err != nil {
		_ = e.Driver.Free(v)
		return nil, nil, err
	}
	e.topkPartV, e.topkPartI, e.topkScratchN = v, i, n
	return v, i, nil
}

// GatherLogits copies, per token, the n logits at indices out of the
// vocabSize-wide row into a compact output buffer.
func (e *MathEngineBase) GatherLogits(ctx backend.DriverContext, logits, indices, out backend.DevicePtr, n, vocabSize, batchTokens int) error {
	fn := e.getKernel(backend.KERNEL_GATHER_LOGITS)
	if fn == nil {
		return errors.New("gather_logits kernel not loaded")
	}
	if batchTokens < 1 {
		batchTokens = 1
	}
	return e.dispatch1D(ctx, fn, batchTokens*n, logits, indices, out, intconv.To[int32](n), intconv.To[int32](vocabSize), int32(batchTokens))
}

func (e *MathEngineBase) EmbeddingLookup(ctx backend.DriverContext, table, out backend.DevicePtr, tokenID, embDim int, quantType backend.QuantType, scale float32) error {
	fn := e.getKernel(backend.KERNEL_EMBEDDING_LOOKUP)
	if fn == nil {
		return errors.New("quantized_embedding_lookup kernel not loaded")
	}
	if scale == 0.0 {
		scale = 1.0
	}
	return e.dispatch1D(ctx, fn, embDim, table, out, intconv.To[int32](tokenID), intconv.To[int32](embDim), intconv.To[int32](quantType), float32(scale))
}

func (e *MathEngineBase) BatchEmbeddingLookup(ctx backend.DriverContext, table, out, tokenIDs backend.DevicePtr, seqLen, embDim int, quantType backend.QuantType, scale float32) error {
	fn := e.getKernel(backend.KERNEL_EMBEDDING_LOOKUP_BATCHED)
	if fn == nil {
		return errors.New("embedding_lookup_batched kernel not loaded")
	}
	if scale == 0.0 {
		scale = 1.0
	}
	return e.Driver.LaunchKernel(fn, seqLen, 1, 1, 256, 1, 1, 0, ctx.Stream, table, out, tokenIDs, intconv.To[int32](seqLen), intconv.To[int32](embDim), intconv.To[int32](quantType), float32(scale))
}

func (e *MathEngineBase) GroupNorm(ctx backend.DriverContext, in, gamma, beta, out backend.DevicePtr, batch, channels, height, width, numGroups int, eps float32) error {
	fn := e.getKernel(backend.KERNEL_GROUPNORM)
	if fn == nil {
		return errors.New("groupnorm kernel not loaded")
	}
	hasGamma, hasBeta := int32(1), int32(1)
	if gamma == nil {
		gamma, hasGamma = in, 0
	}
	if beta == nil {
		beta, hasBeta = in, 0
	}
	return e.Driver.LaunchKernel(fn, numGroups, batch, 1, backend.GroupNormThreads, 1, 1, 0, ctx.Stream, in, gamma, beta, out, intconv.To[int32](batch), intconv.To[int32](channels), intconv.To[int32](height), intconv.To[int32](width), intconv.To[int32](numGroups), float32(eps), hasGamma, hasBeta)
}

// BatchNorm1D normalizes a channels x length buffer using precomputed
// per-channel mean and variance.
func (e *MathEngineBase) BatchNorm1D(ctx backend.DriverContext, in, gamma, beta, mean, variance, out backend.DevicePtr, channels, length int, eps float32) error {
	fn := e.getKernel(backend.KERNEL_BATCHNORM1D)
	if fn == nil {
		return errors.New("batchnorm1d kernel not loaded")
	}
	total := channels * length
	return e.dispatch1D(ctx, fn, total, in, gamma, beta, mean, variance, out, intconv.To[int32](channels), intconv.To[int32](length), float32(eps))
}

func (e *MathEngineBase) ConvTranspose2D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int) error {
	fn := e.getKernel(backend.KERNEL_CONV_TRANSPOSE2D)
	if fn == nil {
		return errors.New("conv_transpose2d kernel not loaded")
	}
	outH := (inH-1)*sH - 2*pH + kH
	outW := (inW-1)*sW - 2*pW + kW
	return e.Driver.LaunchKernel(fn, outW, outH, outChan*batch, 1, 1, 1, 0, ctx.Stream, in, weight, bias, out, intconv.To[int32](batch), intconv.To[int32](inChan), intconv.To[int32](outChan), intconv.To[int32](inH), intconv.To[int32](inW), intconv.To[int32](kH), intconv.To[int32](kW), intconv.To[int32](sH), intconv.To[int32](sW), intconv.To[int32](pH), intconv.To[int32](pW))
}

func (e *MathEngineBase) Concat(ctx backend.DriverContext, A, B, out backend.DevicePtr, outerDim, innerDimA, innerDimB int) error {
	fn := e.getKernel(backend.KERNEL_CONCAT)
	if fn == nil {
		return errors.New("concat kernel not loaded")
	}
	totalElements := outerDim * (innerDimA + innerDimB)
	return e.dispatch1D(ctx, fn, totalElements, A, B, out, intconv.To[int32](outerDim), intconv.To[int32](innerDimA), intconv.To[int32](innerDimB))
}

func (e *MathEngineBase) TensorConcat(ctx backend.DriverContext, dInputs []backend.DevicePtr, dOut backend.DevicePtr, dim int, shapes [][]int) error {
	if len(dInputs) == 0 {
		return nil
	}
	if len(dInputs) == 1 {
		return ctx.Driver.MemcpyD2D(dOut, 0, dInputs[0], 0, dInputs[0].Size())
	}
	if len(shapes) < len(dInputs) {
		return fmt.Errorf("TensorConcat: shapes length mismatch")
	}

	outerDim := 1
	for i := 0; i < dim; i++ {
		outerDim *= shapes[0][i]
	}

	inInnerDims := make([]int, len(dInputs))
	totalInner := 0
	for idx, sh := range shapes {
		inner := 1
		for i := dim; i < len(sh); i++ {
			inner *= sh[i]
		}
		inInnerDims[idx] = inner
		totalInner += inner
	}

	if len(dInputs) == 2 {
		return e.Concat(ctx, dInputs[0], dInputs[1], dOut, outerDim, inInnerDims[0], inInnerDims[1])
	}

	for b := 0; b < outerDim; b++ {
		currOffset := int64(b * totalInner * 4)
		for i, dIn := range dInputs {
			inBytes := int64(inInnerDims[i] * 4)
			srcOffset := int64(b * inInnerDims[i] * 4)
			if err := ctx.Driver.MemcpyD2D(dOut, currOffset, dIn, srcOffset, inBytes); err != nil {
				return err
			}
			currOffset += inBytes
		}
	}
	return nil
}

func (e *MathEngineBase) Slice(ctx backend.DriverContext, in, out backend.DevicePtr, outerDim, innerDim, sliceStart, sliceLen int) error {
	fn := e.getKernel(backend.KERNEL_SLICE)
	if fn == nil {
		return errors.New("slice kernel not loaded")
	}
	totalElements := outerDim * sliceLen
	return e.dispatch1D(ctx, fn, totalElements, in, out, intconv.To[int32](outerDim), intconv.To[int32](innerDim), intconv.To[int32](sliceStart), intconv.To[int32](sliceLen))
}

func (e *MathEngineBase) CrossAttention(ctx backend.DriverContext, q, k, v, out backend.DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32) error {
	return e.CrossAttentionCausal(ctx, q, k, v, out, batch, seqLenQ, seqLenKV, nHeads, headDim, scale, false)
}

func (e *MathEngineBase) CrossAttentionCausal(ctx backend.DriverContext, q, k, v, out backend.DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32, isCausal bool) error {
	fn := e.getKernel(backend.KERNEL_CROSS_ATTENTION)
	if fn != nil {
		causalInt := int32(0)
		if isCausal {
			causalInt = 1
		}
		return e.dispatch1D(ctx, fn, batch*seqLenQ*nHeads, q, k, v, out, intconv.To[int32](batch), intconv.To[int32](seqLenQ), intconv.To[int32](seqLenKV), intconv.To[int32](nHeads), intconv.To[int32](headDim), float32(scale), causalInt)
	}
	return errors.New("cross_attention kernel not loaded")
}

// WindowedAttention computes attention restricted to the given segment
// windows, using a WMMA kernel variant when the driver supports dense WMMA
// attention and headDim qualifies, otherwise the generic windowed-attention
// kernel.
func (e *MathEngineBase) WindowedAttention(ctx backend.DriverContext, q, k, v, segs, out backend.DevicePtr, numSegs, numTokens, nHeads, headDim int, scale float32, queryStart, queryCount int) error {
	fn := e.getKernel(backend.KERNEL_WINDOWED_ATTENTION)
	if fn == nil {
		return errors.New("windowed_attention kernel not loaded")
	}
	if dp, ok := e.Driver.(interface{ DenseAttentionWMMA() bool }); ok && dp.DenseAttentionWMMA() && headDim%8 == 0 && headDim <= 512 {
		name, rpw := backend.WindowedAttentionWMMAKernel(headDim)
		if wfn := e.getKernel(string(name)); wfn != nil {
			return e.Driver.LaunchKernel(wfn, (queryCount+rpw-1)/rpw, nHeads, 1, 32, 1, 1, 0, ctx.Stream,
				q, k, v, segs, out, intconv.To[int32](numSegs), intconv.To[int32](numTokens), intconv.To[int32](nHeads), intconv.To[int32](headDim), float32(scale), intconv.To[int32](queryStart), intconv.To[int32](queryCount))
		}
	}
	total := queryCount * nHeads
	blocks := (total + 255) / 256
	return e.Driver.LaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, ctx.Stream,
		q, k, v, segs, out, intconv.To[int32](numSegs), intconv.To[int32](numTokens), intconv.To[int32](nHeads), intconv.To[int32](headDim), float32(scale), intconv.To[int32](queryStart), intconv.To[int32](queryCount))
}

func (e *MathEngineBase) Sqrt(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_SQRT)
	if fn == nil {
		return errors.New("sqrt kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, in, out, intconv.To[int32](numElements))
}

func (e *MathEngineBase) Exp(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	fn := e.getKernel(backend.KERNEL_EXP)
	if fn == nil {
		return errors.New("exp kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, in, out, intconv.To[int32](numElements))
}

func (e *MathEngineBase) LogEpsilon(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, floor float32) error {
	fn := e.getKernel(backend.KERNEL_LOG_EPSILON)
	if fn == nil {
		return errors.New("log_epsilon kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, in, out, intconv.To[int32](numElements), floor)
}

func (e *MathEngineBase) Clamp(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, minVal, maxVal float32) error {
	fn := e.getKernel(backend.KERNEL_CLAMP)
	if fn == nil {
		return errors.New("clamp kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, in, out, minVal, maxVal, intconv.To[int32](numElements))
}

func (e *MathEngineBase) NearestUpsample2D(ctx backend.DriverContext, in, out backend.DevicePtr, batch, channels, inH, inW, scaleFactor int) error {
	fn := e.getKernel(backend.KERNEL_NEAREST_UPSAMPLE2D)
	if fn == nil {
		return errors.New("nearest_upsample2d kernel not loaded")
	}
	totalElements := batch * channels * inH * scaleFactor * inW * scaleFactor
	return e.dispatch1D(ctx, fn, totalElements, in, out, intconv.To[int32](batch), intconv.To[int32](channels), intconv.To[int32](inH), intconv.To[int32](inW), intconv.To[int32](scaleFactor))
}

func (e *MathEngineBase) CFGGuidance(ctx backend.DriverContext, cond, uncond, out backend.DevicePtr, numElements int, scale float32) error {
	fn := e.getKernel(backend.KERNEL_CFG_GUIDANCE)
	if fn == nil {
		return errors.New("cfg_guidance kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, cond, uncond, out, intconv.To[int32](numElements), float32(scale))
}

func (e *MathEngineBase) EulerStep(ctx backend.DriverContext, sample, modelOutput, prevSample backend.DevicePtr, numElements int, sqrtOneMinusAlpha, sqrtAlpha, sigmaT, dtCoeff float32) error {
	fn := e.getKernel(backend.KERNEL_EULER_STEP)
	if fn == nil {
		return errors.New("euler_step kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, numElements, sample, modelOutput, prevSample, intconv.To[int32](numElements), float32(sqrtOneMinusAlpha), float32(sqrtAlpha), float32(sigmaT), float32(dtCoeff))
}

func (e *MathEngineBase) ComputeEulerSchedule(ctx backend.DriverContext, outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha backend.DevicePtr, numTrainTimesteps, numInferenceSteps int, betaStart, betaEnd float32) error {
	fn := e.getKernel(backend.KERNEL_EULER_SCHEDULE)
	if fn == nil {
		return errors.New("euler_schedule kernel not loaded")
	}
	return e.dispatch1D(ctx, fn, 256, outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha, intconv.To[int32](numTrainTimesteps), intconv.To[int32](numInferenceSteps), float32(betaStart), float32(betaEnd))
}

func (e *MathEngineBase) ConcatDualEmb(ctx backend.DriverContext, emb1, emb2, out backend.DevicePtr, contextLen, dim1, dim2 int) error {
	fn := e.getKernel(backend.KERNEL_CONCAT_DUAL_EMB)
	if fn == nil {
		return errors.New("concat_dual_emb kernel not loaded")
	}
	totalDim := dim1 + dim2
	return e.dispatch2D(ctx, fn, contextLen, totalDim, emb1, emb2, out, intconv.To[int32](contextLen), intconv.To[int32](dim1), intconv.To[int32](dim2))
}

func (e *MathEngineBase) BiasAddNCHW(ctx backend.DriverContext, in, bias, out backend.DevicePtr, batch, channels, spatial int) error {
	fn := e.getKernel(backend.KERNEL_BIAS_ADD_NCHW)
	if fn == nil {
		return errors.New("bias_add_nchw kernel not loaded")
	}
	totalElements := batch * channels * spatial
	return e.dispatch1D(ctx, fn, totalElements, in, bias, out, intconv.To[int32](batch), intconv.To[int32](channels), intconv.To[int32](spatial))
}

func (e *MathEngineBase) Idefics3Merge(ctx backend.DriverContext, in, out backend.DevicePtr, gridH, gridW, scaleFactor, channels int) error {
	fn := e.getKernel(backend.KERNEL_IDEFICS3_MERGE)
	if fn != nil {
		groupH := gridH / scaleFactor
		groupW := gridW / scaleFactor
		numTokens := groupH * groupW
		mergedDim := scaleFactor * scaleFactor * channels
		totalElements := numTokens * mergedDim
		return e.dispatch1D(ctx, fn, totalElements, in, out, intconv.To[int32](gridH), intconv.To[int32](gridW), intconv.To[int32](scaleFactor), intconv.To[int32](channels))
	}
	return errors.New("idefics3_merge kernel not loaded")
}

func (e *MathEngineBase) AddAndScale(ctx backend.DriverContext, A, B, out backend.DevicePtr, scale float32, numElements int) error {
	fn := e.getKernel(backend.KERNEL_ADD_AND_SCALE)
	if fn != nil {
		return e.dispatch1D(ctx, fn, numElements, A, B, out, float32(scale), intconv.To[int32](numElements))
	}
	return errors.New("add_and_scale kernel not loaded")
}

func (e *MathEngineBase) TransposePLE(ctx backend.DriverContext, in, out backend.DevicePtr, seqLen, numLayers, pleDim int) error {
	fn := e.getKernel(backend.KERNEL_TRANSPOSE_PLE)
	if fn != nil {
		totalElements := seqLen * numLayers * pleDim
		return e.dispatch1D(ctx, fn, totalElements, in, out, intconv.To[int32](seqLen), intconv.To[int32](numLayers), intconv.To[int32](pleDim))
	}
	return errors.New("transpose_ple kernel not loaded")
}

func (e *MathEngineBase) DispatchKernel(
	ctx backend.DriverContext,
	kernelName string,
	grid, threadgroup [3]uint32,
	buffers []backend.DevicePtr,
	args []any,
	_ ...int,
) error {
	fn := e.getKernel(kernelName)
	if fn == nil {
		return fmt.Errorf("kernel %q not found", kernelName)
	}
	allArgs := make([]any, 0, len(buffers)+len(args))
	for _, b := range buffers {
		allArgs = append(allArgs, b)
	}
	allArgs = append(allArgs, args...)
	return e.Driver.LaunchKernel(fn, int(grid[0]), int(grid[1]), int(grid[2]), int(threadgroup[0]), int(threadgroup[1]), int(threadgroup[2]), 0, ctx.Stream, allArgs...)
}

// Module returns the loaded custom kernel module.
func (e *MathEngineBase) Module() backend.Module { return e.CustomMod }

func (e *MathEngineBase) GetKernel(name string) uintptr { return 0 }

// MaxThreadsPerThreadgroup is a Metal-only concept with no CUDA/ROCm
// equivalent here and always returns 0.
func (e *MathEngineBase) MaxThreadsPerThreadgroup(kernelName string) int { return 0 }

func (e *MathEngineBase) Conv1D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, inChan, outChan, inT, kernel, stride, dilation, groups, outT int) error {
	fn := e.getKernel(backend.KERNEL_CONV1D)
	if fn == nil {
		return errors.New("conv1d kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, (outT+31)/32, (outChan+7)/8, 1, 32, 8, 1, 0, ctx.Stream,
		in, weight, bias, out,
		intconv.To[int32](inChan), intconv.To[int32](outChan), intconv.To[int32](inT), intconv.To[int32](kernel), intconv.To[int32](stride), intconv.To[int32](dilation), intconv.To[int32](groups), intconv.To[int32](outT))
}

func (e *MathEngineBase) ConvTranspose1D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, inChan, outChan, inT, kernel, stride, groups, outT int) error {
	fn := e.getKernel(backend.KERNEL_CONV_TRANSPOSE1D)
	if fn == nil {
		return errors.New("conv_transpose1d kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, (outT+31)/32, (outChan+7)/8, 1, 32, 8, 1, 0, ctx.Stream,
		in, weight, bias, out,
		intconv.To[int32](inChan), intconv.To[int32](outChan), intconv.To[int32](inT), intconv.To[int32](kernel), intconv.To[int32](stride), intconv.To[int32](groups), intconv.To[int32](outT))
}

func (e *MathEngineBase) ELU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, alpha float32) error {
	fn := e.getKernel(backend.KERNEL_ELU)
	if fn == nil {
		return errors.New("elu kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, (numElements+255)/256, 1, 1, 256, 1, 1, 0, ctx.Stream, in, out, intconv.To[int32](numElements), alpha)
}

func (e *MathEngineBase) VarianceNorm(ctx backend.DriverContext, in, alpha, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32) error {
	fn := e.getKernel(backend.KERNEL_VARIANCENORM)
	if fn == nil {
		return errors.New("variancenorm kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, batchSeq, 1, 1, 32, 1, 1, 0, ctx.Stream, in, alpha, out, intconv.To[int32](hiddenDim), eps)
}

// CachedSelfAttention computes single-query attention over the KV cache for
// one decode step, attending to cached positions from windowStart to
// validLen.
func (e *MathEngineBase) CachedSelfAttention(ctx backend.DriverContext, q, kCache, vCache, out backend.DevicePtr, nHeads, headDim, cacheCapacity, validLen, windowStart int, scale float32) error {
	if headDim <= 0 || headDim > backend.CachedSelfAttentionMaxHeadDim {
		return fmt.Errorf("CachedSelfAttention: headDim=%d outside (0, %d]", headDim, backend.CachedSelfAttentionMaxHeadDim)
	}
	fn := e.getKernel(backend.KERNEL_CACHED_SELF_ATTENTION)
	if fn == nil {
		return errors.New("cached_self_attention kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, nHeads, 1, 1, 32, 1, 1, (32*headDim+3*32)*4, ctx.Stream,
		q, kCache, vCache, out,
		intconv.To[int32](nHeads), int32(headDim), intconv.To[int32](cacheCapacity), intconv.To[int32](validLen), intconv.To[int32](windowStart), scale)
}

func (e *MathEngineBase) RoPEInterleaved(ctx backend.DriverContext, q, k backend.DevicePtr, numHeads, numKVHeads, headDim, pos int, theta float32) error {
	fn := e.getKernel(backend.KERNEL_ROPE_INTERLEAVED)
	if fn == nil {
		return errors.New("rope_interleaved kernel not loaded")
	}
	total := numHeads * (headDim / 2)
	return e.Driver.LaunchKernel(fn, (total+255)/256, 1, 1, 256, 1, 1, 0, ctx.Stream,
		q, k, intconv.To[uint32](numHeads), intconv.To[uint32](numKVHeads), intconv.To[uint32](headDim), intconv.To[int32](pos), theta)
}

func (e *MathEngineBase) CachedSelfAttentionBatched(ctx backend.DriverContext, q, kCache, vCache, out backend.DevicePtr, nHeads, headDim, cacheCapacity, queryStart, numQueries, context int, scale float32) error {
	if headDim <= 0 || headDim > backend.CachedSelfAttentionMaxHeadDim {
		return fmt.Errorf("CachedSelfAttentionBatched: headDim=%d outside (0, %d]", headDim, backend.CachedSelfAttentionMaxHeadDim)
	}
	fn := e.getKernel(backend.KERNEL_CACHED_SELF_ATTENTION_BATCHED)
	if fn == nil {
		return errors.New("cached_self_attention_batched kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, nHeads, numQueries, 1, 32, 1, 1, (32*headDim+96)*4, ctx.Stream,
		q, kCache, vCache, out,
		intconv.To[int32](nHeads), int32(headDim), intconv.To[int32](cacheCapacity), intconv.To[int32](queryStart), intconv.To[int32](numQueries), intconv.To[int32](context), scale)
}

func (e *MathEngineBase) RoPEInterleavedBatched(ctx backend.DriverContext, q, k backend.DevicePtr, numRows, numHeads, numKVHeads, headDim, startPos int, theta float32) error {
	fn := e.getKernel(backend.KERNEL_ROPE_INTERLEAVED_BATCHED)
	if fn == nil {
		return errors.New("rope_interleaved_batched kernel not loaded")
	}
	perRow := numHeads * (headDim / 2)
	return e.Driver.LaunchKernel(fn, (perRow+63)/64, numRows, 1, 64, 1, 1, 0, ctx.Stream,
		q, k, intconv.To[uint32](numRows), intconv.To[uint32](numHeads), intconv.To[uint32](numKVHeads), intconv.To[uint32](headDim), intconv.To[int32](startPos), theta)
}

func (e *MathEngineBase) RowScale(ctx backend.DriverContext, in, scale, out backend.DevicePtr, rows, cols int) error {
	fn := e.getKernel(backend.KERNEL_ROW_SCALE)
	if fn == nil {
		return errors.New("row_scale kernel not loaded")
	}
	total := rows * cols
	return e.Driver.LaunchKernel(fn, (total+255)/256, 1, 1, 256, 1, 1, 0, ctx.Stream, in, scale, out, intconv.To[int32](rows), intconv.To[int32](cols))
}

// HasKernel reports whether the named custom kernel was found in the loaded
// module (see backend.KernelSupport).
func (e *MathEngineBase) HasKernel(name string) bool {
	return e.getKernel(name) != nil
}

// KVTreeCompact moves the accepted path of a tree-verification round to its
// contiguous KV slots. table holds nRegions 5-int64 entries {float offset, kv heads,
// head dim, slots per head, ring length}, moves holds rows x (1 + 2*maxMoves) int32
// (count, then (src slot, dst slot) pairs). blockBytes 0 addresses an fp32 pool
// (kv_tree_compact_kernel); otherwise a quantized pool whose 32-float blocks are
// blockBytes bytes (kv_tree_compact_quant_kernel). See kv_cache.hip.
func (e *MathEngineBase) KVTreeCompact(ctx backend.DriverContext, kv, table, moves backend.DevicePtr, nRegions, rows, maxMoves int, perSeqFloats uint64, blockBytes int) error {
	name := backend.KERNEL_KV_TREE_COMPACT
	if blockBytes > 0 {
		name = backend.KERNEL_KV_TREE_COMPACT_QUANT
	}
	fn := e.getKernel(name)
	if fn == nil {
		return errors.New(name + " not loaded")
	}
	if nRegions < 1 || rows < 1 {
		return nil
	}
	if blockBytes > 0 {
		return e.Driver.LaunchKernel(fn, nRegions, rows, 1, 256, 1, 1, 0, ctx.Stream, kv, table, moves, intconv.To[int32](maxMoves), perSeqFloats, intconv.To[int32](blockBytes))
	}
	return e.Driver.LaunchKernel(fn, nRegions, rows, 1, 256, 1, 1, 0, ctx.Stream, kv, table, moves, intconv.To[int32](maxMoves), perSeqFloats)
}

// KShift rotates N slots of every head of a K plane forward by p.Delta positions, in place, in the pool format (fp32 or q8_0).
// One block per (slot, head); see kv_shift_k_kernel in kv_cache.hip / kv_cache.cu and backend.KShiftParams.
func (e *MathEngineBase) KShift(ctx backend.DriverContext, p backend.KShiftParams) error {
	rot, fmtCode, ok, err := p.Check()
	if err != nil || !ok {
		return err
	}
	fn := e.getKernel(backend.KERNEL_KV_SHIFT_K)
	if fn == nil {
		return errors.New("kv_shift_k_kernel not loaded")
	}
	neox := int32(0)
	if p.NeoX {
		neox = 1
	}
	return e.Driver.LaunchKernel(fn, p.N, p.Heads, 1, 256, 1, 1, 0, ctx.Stream,
		p.Plane, intconv.To[int32](p.Slot0), intconv.To[int32](p.N), intconv.To[int32](p.HeadStrideVecs), intconv.To[int32](p.HeadDim), intconv.To[int32](rot), neox, p.Theta, intconv.To[int32](p.Delta), fmtCode)
}

var _ backend.KShiftOps = (*MathEngineBase)(nil)

// topKCandidates returns the stage-1 group count of the two-stage top-K and the candidates per token it leaves for stage 2.
func (e *MathEngineBase) topKCandidates(K, vocabSize int) (G, nCand int) {
	G = topKGroups(e.Driver.CoreCount())
	for G > 1 && vocabSize/G < K {
		G >>= 1
	}
	return G, G * K
}

// PrepareCall implements backend.CallPreparer: ops that allocate lazily get their buffers when the op is RECORDED into a program,
// never while the program is captured (a device allocation inside a stream capture is not allowed).
func (e *MathEngineBase) PrepareCall(method string, args []any) error {
	switch method {
	case "GPUTopKBatch": // (logits, outVals, outIdx, K, vocabSize, batchTokens)
		if len(args) != 6 {
			return nil
		}
		K, _ := args[3].(int)
		vocab, _ := args[4].(int)
		batch, _ := args[5].(int)
		const twoStageMinVocab = 8192
		if vocab >= twoStageMinVocab && e.getKernel(backend.KERNEL_TOPK_STAGE1) != nil && e.getKernel(backend.KERNEL_TOPK_STAGE2) != nil {
			_, nCand := e.topKCandidates(K, vocab)
			_, _, err := e.ensureTopKScratch(max(batch, 1) * nCand)
			return err
		}
	}
	return nil
}
