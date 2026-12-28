//go:build metal || darwin

package math

import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

type descriptorKey struct {
	rows     int
	cols     int
	rowBytes int
}

type matrixKey struct {
	addr     uintptr
	offset   uintptr
	rows     int
	cols     int
	rowBytes int
}

type mpsKernelKey struct {
	transA    bool
	transB    bool
	m, n, k   int
	alphaBits uint32
	betaBits  uint32
}

type MathEngine struct {
	// 64-bit pointers, interfaces, handles, and maps aligned first
	driver        *metal.Driver
	loader        *metal.MSLKernelLoader
	KVCachePool   backend.DevicePtr
	defaultStream backend.Stream
	library       uintptr // MTLLibrary
	trainLibrary  uintptr // MTLLibrary of the trainer kernels, compiled on first use (trainingLibrary.go)
	trainMu       sync.Mutex
	kernels       map[string]uintptr
	descriptors   map[descriptorKey]uintptr
	matrices      map[matrixKey]uintptr
	kernelsMPS    map[mpsKernelKey]uintptr
	blockTableBuf backend.DevicePtr
	zeroBiasCache map[int]backend.DevicePtr
	cacheMu       sync.Mutex

	// Stage-1 partial buffers for the two-stage top-K (see GPUTopKBatch).
	// Allocated on first use and reused: the decode loop calls top-K once per
	// token and must not allocate on that path.
	topkPartV backend.DevicePtr
	topkPartI backend.DevicePtr
	// topkRetired holds scratch buffers replaced by larger ones (freed at Close, never earlier: captured programs address them).
	topkRetired []backend.DevicePtr

	// Integer/state fields at end
	topkScratchN  int
	blockTableCap int64
}

func (e *MathEngine) getZeroBias(channels int) backend.DevicePtr {
	e.cacheMu.Lock()
	defer e.cacheMu.Unlock()
	if e.zeroBiasCache == nil {
		e.zeroBiasCache = make(map[int]backend.DevicePtr)
	}
	if ptr, ok := e.zeroBiasCache[channels]; ok && ptr != nil {
		return ptr
	}
	zeroBias := make([]float32, channels)
	dummy, errAlloc := e.driver.Alloc(int64(channels * 4))
	if errAlloc == nil && dummy != nil {
		_ = e.driver.MemcpyH2D(dummy, unsafe.Slice((*byte)(unsafe.Pointer(&zeroBias[0])), channels*4))
		e.zeroBiasCache[channels] = dummy
		return dummy
	}
	return nil
}

func NewMathEngine(driver *metal.Driver) (*MathEngine, error) {
	eng := &MathEngine{
		driver:      driver,
		descriptors: make(map[descriptorKey]uintptr),
		matrices:    make(map[matrixKey]uintptr),
		kernelsMPS:  make(map[mpsKernelKey]uintptr),
	}
	if err := eng.initLoader(); err != nil {
		return nil, err
	}
	driver.SetEngine(eng)
	return eng, nil
}

func (e *MathEngine) initLoader() error {
	if e.loader != nil {
		return nil
	}
	e.loader = metal.NewMSLKernelLoader()
	if err := e.loader.Init(); err != nil {
		return err
	}

	mslSource, err := librarySource()
	if err != nil {
		return err
	}

	library, err := e.loader.CompileLibrary(e.driver.DeviceHandle(), mslSource)
	if err != nil {
		return fmt.Errorf("failed to compile MSL shader library: %w", err)
	}

	e.library = library
	e.kernels = make(map[string]uintptr)

	kernelNames := []string{
		backend.KERNEL_RMSNORM,
		backend.KERNEL_QKNORM,
		backend.KERNEL_ROPE_PAIRWISE,
		backend.KERNEL_SOFTMAX,
		backend.KERNEL_SWIGLU,
		backend.KERNEL_GEGLU,
		backend.KERNEL_ADD_SCALED,
		backend.KERNEL_GELU,
		backend.KERNEL_GELU_TANH,
		backend.KERNEL_QUICK_GELU,
		backend.KERNEL_KV_STORE,
		backend.KERNEL_FLASH_DECODE_PARTIAL,
		backend.KERNEL_FLASH_DECODE_MERGE,
		backend.KERNEL_LAYERNORM,
		backend.KERNEL_ROPE2D3D,
		backend.KERNEL_CONV2D,
		backend.KERNEL_CONV_TRANSPOSE2D,
		backend.KERNEL_POOL2D,
		backend.KERNEL_TRANSPOSE_PERMUTE,
		backend.KERNEL_VISION_ROPE2D,
		backend.KERNEL_ROPE_AXIAL,
		backend.KERNEL_MROPE_ROTATE,
		backend.KERNEL_IDEFICS3_MERGE,
		backend.KERNEL_STFT,
		backend.KERNEL_DEQUANTIZE,
		backend.KERNEL_MUL,
		backend.KERNEL_ADD,
		backend.KERNEL_SCALE,
		backend.KERNEL_BIAS_ADD,
		backend.KERNEL_RELU,
		backend.KERNEL_SILU,
		backend.KERNEL_SIGMOID,
		backend.KERNEL_SOFTCAP,
		backend.KERNEL_GEMM_F32,
		backend.KERNEL_GEMV_F32,
		backend.KERNEL_GEMV_BATCHED_Q8_0,
		backend.KERNEL_GEMV_BATCHED_Q4_0,
		backend.KERNEL_TOPK_STAGE1,
		backend.KERNEL_TOPK_STAGE2,
		backend.KERNEL_GEMV_Q4_0,
		backend.KERNEL_GEMV_PQ2_0,
		backend.KERNEL_GEMV_BATCHED_PQ2_0,
		backend.KERNEL_HADAMARD_TRANSFORM,
		backend.KERNEL_GEMV_BATCHED_Q4_0,
		backend.KERNEL_GEMV_BATCHED_Q8_0,
		backend.KERNEL_GEMV_BATCHED_Q4_K,
		backend.KERNEL_GEMV_BATCHED_Q5_K,
		backend.KERNEL_GEMV_BATCHED_Q6_K,
		backend.KERNEL_GEMV_Q8_0,
		backend.KERNEL_GEMV_Q4_K,
		backend.KERNEL_GEMV_Q5_K,
		backend.KERNEL_GEMV_Q6_K,
		backend.KERNEL_GEMV_BATCHED_Q5_K,
		backend.KERNEL_GEMV_BF16,
		backend.KERNEL_GEMV_BATCHED_BF16,
		backend.KERNEL_GEMV_F16,
		backend.KERNEL_GEMV_BATCHED_F16,
		backend.KERNEL_TOPK_BATCH,
		backend.KERNEL_TRANSPOSE_PLE,
		backend.KERNEL_EMBEDDING_LOOKUP,
		backend.KERNEL_EMBEDDING_LOOKUP_BATCHED,
		backend.KERNEL_GROUPNORM,
		backend.KERNEL_BATCHNORM1D,
		backend.KERNEL_CONCAT,
		backend.KERNEL_SLICE,
		backend.KERNEL_SQRT,
		backend.KERNEL_EXP,
		backend.KERNEL_LOG_EPSILON,
		backend.KERNEL_CLAMP,
		backend.KERNEL_NEAREST_UPSAMPLE2D,
		backend.KERNEL_CROSS_ATTENTION,
		backend.KERNEL_CFG_GUIDANCE,
		backend.KERNEL_EULER_STEP,
		backend.KERNEL_EULER_SCHEDULE,
		backend.KERNEL_CONCAT_DUAL_EMB,
		backend.KERNEL_BIAS_ADD_NCHW,
		backend.KERNEL_ADD_AND_SCALE,
		backend.KERNEL_TRANSPOSE_PLE,
	}

	for _, name := range kernelNames {
		pipelineState, err := e.loader.CreatePipelineState(e.driver.DeviceHandle(), library, name)
		if err != nil {
			return fmt.Errorf("failed to create pipeline state for %s: %w", name, err)
		}
		e.kernels[name] = pipelineState
	}
	return nil
}

func (e *MathEngine) getKernelPS(name string) uintptr {
	if e == nil || e.kernels == nil {
		return 0
	}
	if ps, ok := e.kernels[name]; ok && ps != 0 {
		return ps
	}
	if e.library != 0 && e.driver != nil && e.loader != nil {
		ps, err := e.loader.CreatePipelineState(e.driver.DeviceHandle(), e.library, name)
		if err == nil && ps != 0 {
			e.kernels[name] = ps
			return ps
		}
	}
	return 0
}

func (e *MathEngine) Close() error {
	e.cacheMu.Lock()
	defer e.cacheMu.Unlock()

	if e.topkPartV != nil {
		_ = e.driver.Free(e.topkPartV)
		e.topkPartV = nil
	}
	if e.topkPartI != nil {
		_ = e.driver.Free(e.topkPartI)
		e.topkPartI = nil
	}
	for _, p := range e.topkRetired {
		_ = e.driver.Free(p)
	}
	e.topkRetired = nil
	e.topkScratchN = 0

	rel := metal.GetSel("release")
	for _, ptr := range e.descriptors {
		if ptr != 0 {
			e.loader.Release(ptr, rel)
		}
	}
	for _, ptr := range e.matrices {
		if ptr != 0 {
			e.loader.Release(ptr, rel)
		}
	}
	for _, ptr := range e.kernelsMPS {
		if ptr != 0 {
			e.loader.Release(ptr, rel)
		}
	}
	e.descriptors = nil
	e.matrices = nil
	e.kernelsMPS = nil

	if e.kernels != nil {
		released := make(map[uintptr]bool)
		for _, ps := range e.kernels {
			if ps != 0 && !released[ps] {
				released[ps] = true
				e.loader.Release(ps, rel)
			}
		}
		e.kernels = nil
	}
	if e.trainLibrary != 0 {
		e.loader.Release(e.trainLibrary, rel)
		e.trainLibrary = 0
	}
	if e.library != 0 {
		e.loader.Release(e.library, rel)
		e.library = 0
	}
	for _, ptr := range e.zeroBiasCache {
		if ptr != nil {
			_ = e.driver.Free(ptr)
		}
	}
	e.zeroBiasCache = nil
	if e.blockTableBuf != nil {
		_ = e.driver.Free(e.blockTableBuf)
		e.blockTableBuf = nil
	}
	if e.defaultStream != nil {
		_ = e.driver.DestroyStream(e.defaultStream)
		e.defaultStream = nil
	}
	return nil
}

func (e *MathEngine) getQueue(ctx backend.DriverContext) backend.Stream {
	if ctx.Stream != nil {
		if ms, ok := ctx.Stream.(*metal.MetalStream); ok && ms != nil && ms.Handle() != 0 {
			return ctx.Stream
		}
	}
	if e.defaultStream == nil {
		s, err := e.driver.CreateStream()
		if err != nil {
			panic(fmt.Sprintf("failed to create default stream: %v", err))
		}
		if ms, ok := s.(*metal.MetalStream); ok {
			ms.MarkDefault()
		}
		e.defaultStream = s
	}
	return e.defaultStream
}

// fallbackGemm is Gemm without MPS: gemm_f32_kernel writes A·B
// straight into C when alpha is 1 and beta 0, otherwise into a scratch buffer
// that gemm_axpby_kernel then scales into C.
func (e *MathEngine) fallbackGemm(transA, transB bool, m, n, k int, alpha float32, A backend.DevicePtr, lda int, B backend.DevicePtr, ldb int, beta float32, C backend.DevicePtr, ldc int, stream backend.Stream) error {
	if alpha == 1.0 && beta == 0.0 {
		return e.gemmF32(transA, transB, m, n, k, A, lda, B, ldb, C, ldc, stream)
	}
	tmp, err := e.driver.Alloc(int64(m) * int64(n) * 4)
	if err != nil {
		return fmt.Errorf("gemm scratch: %w", err)
	}
	defer func() { _ = e.driver.Free(tmp) }()
	if err := e.gemmF32(transA, transB, m, n, k, A, lda, B, ldb, tmp, n, stream); err != nil {
		return err
	}
	grid := [3]uint32{uint32((m + 15) / 16), uint32((n + 15) / 16), 1}
	args := []any{int32(m), int32(n), int32(ldc), alpha, beta}
	queue := e.getQueue(backend.DriverContext{Stream: stream})
	if err := e.loader.DispatchCompute(e.getKernelPS(backend.KERNEL_GEMM_AXPBY), grid, [3]uint32{16, 16, 1}, []backend.DevicePtr{tmp, C}, args, queue); err != nil {
		return err
	}
	// tmp is freed on return: the epilogue must have read it by then.
	return e.driver.SynchronizeDevice()
}

// gemmF32 dispatches gemm_f32_kernel, the threadgroup-tiled GEMM: C = op(A)·op(B)
// with the transposes and row strides given.
func (e *MathEngine) gemmF32(transA, transB bool, m, n, k int, A backend.DevicePtr, lda int, B backend.DevicePtr, ldb int, C backend.DevicePtr, ldc int, stream backend.Stream) error {
	ps := e.getKernelPS(backend.KERNEL_GEMM_F32)
	const tile = 16
	grid := [3]uint32{uint32((m + tile - 1) / tile), uint32((n + tile - 1) / tile), 1}
	if grid[0] == 0 {
		grid[0] = 1
	}
	if grid[1] == 0 {
		grid[1] = 1
	}
	threadgroup := [3]uint32{tile, tile, 1}
	buffers := []backend.DevicePtr{A, B, C}
	tA, tB := int32(0), int32(0)
	if transA {
		tA = 1
	}
	if transB {
		tB = 1
	}
	args := []any{int32(m), int32(n), int32(k), tA, tB, int32(lda), int32(ldb), int32(ldc)}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(backend.DriverContext{Stream: stream}))
}

// MatMulCustom performs C = A @ B (or A @ B^T etc, per transpose flags)
// entirely without MPSMatrixMultiplication. Round 108: MPSMatrixMultiplication
// was found to silently leave part of its result matrix unwritten
// (NaN/uninitialized) for large (>=512-row) diffusion attention-score
// matmuls at native (512x512+) resolution — the corrupted-row boundary
// shifted non-linearly between different M sizes (50% of 1024 rows vs 75% of
// 512 rows), which doesn't match any known alignment/threshold rule in this
// codebase, pointing to an MPS-internal tiling issue for this hardware/shape
// rather than a bug in how this driver calls it. Use this for any dense
// float32 matmul where MPS's opaque behavior needs to be ruled out or
// avoided; MatMul/Gemm's MPS fast path remains the default elsewhere since
// only large-row attention-score shapes were confirmed affected.
//
// Dispatches to gemmF32 (the threadgroup-tiled GEMM) for every shape.
// DenseGemm (vectorized float4 + simd_sum reduction) was tried here for the
// tightly-packed transposeA=false,transposeB=true case that covers the
// diffusion pipeline's dense projections and passed its own isolated
// correctness tests (1e-3 tolerance on small synthetic shapes) — but an
// end-to-end A/B image comparison at real pipeline scale (identical seed,
// 30 denoising steps) showed a real, visible quality regression against
// both the then naive kernel and the tiled one, which don't use vectorized/
// simdgroup-reduced accumulation. Likely `dot()`'s reduced-precision fast
// path on this hardware — diffusion sampling is sensitive enough to
// per-matmul rounding that this class of speed/precision trade-off isn't
// safe to make silently. The tiled kernel alone matched the naive kernel's image
// quality AND was faster end-to-end than DenseGemm+tiled combined, so it's
// simply the answer for both concerns. DenseGemm and dense_gemm_kernel were deleted in W35
// (Metal-only, not part of backend.MathEngine, unused).

func (e *MathEngine) Q4KGEMVLlamaShapeExperiment(ctx backend.DriverContext, A, B, C backend.DevicePtr, inDim, outDim int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_GEMV_Q4_K)
	grid := [3]uint32{uint32((outDim + 3) / 4), 1, 1}
	threadgroup := [3]uint32{64, 1, 1}
	args := []any{uint32(inDim), uint32(outDim)}
	buffers := []backend.DevicePtr{A, B, C}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

// Q4KGEMVResidualExperiment runs the Q4_K GEMV kernel and adds residual into the result, writing inDim x outDim output to C.
func (e *MathEngine) Q4KGEMVResidualExperiment(ctx backend.DriverContext, A, B, C, residual backend.DevicePtr, inDim, outDim int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_GEMV_RESIDUAL_Q4_K)
	grid := [3]uint32{uint32((outDim + 3) / 4), 1, 1}
	threadgroup := [3]uint32{64, 1, 1}
	args := []any{uint32(inDim), uint32(outDim)}
	buffers := []backend.DevicePtr{A, B, C, residual}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func float32ToBytes(slice []float32) []byte {
	if len(slice) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&slice[0])), len(slice)*4)
}

// mgConvOCTile mirrors MG_CONV_OC_TILE of nn.metal: the output channels of one of the 4 slots a conv2d_kernel
// threadgroup owns.
const mgConvOCTile = 8

func (e *MathEngine) dispatch1D(ctx backend.DriverContext, ps uintptr, threadsCount int, buffers []backend.DevicePtr, args []any) error {
	threadgroup := [3]uint32{256, 1, 1}
	totalGroups := uint32((threadsCount + 255) / 256)
	if totalGroups == 0 {
		totalGroups = 1
	}
	grid := [3]uint32{totalGroups, 1, 1}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) dispatch2D(ctx backend.DriverContext, ps uintptr, xCount, yCount int, buffers []backend.DevicePtr, args []any) error {
	threadgroup := [3]uint32{16, 16, 1}
	grid := [3]uint32{uint32((xCount + 15) / 16), uint32((yCount + 15) / 16), 1}
	if grid[0] == 0 {
		grid[0] = 1
	}
	if grid[1] == 0 {
		grid[1] = 1
	}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) dispatch3D(ctx backend.DriverContext, ps uintptr, xCount, yCount, zCount int, buffers []backend.DevicePtr, args []any) error {
	threadgroup := [3]uint32{8, 8, 4}
	grid := [3]uint32{uint32((xCount + 7) / 8), uint32((yCount + 7) / 8), uint32((zCount + 3) / 4)}
	if grid[0] == 0 {
		grid[0] = 1
	}
	if grid[1] == 0 {
		grid[1] = 1
	}
	if grid[2] == 0 {
		grid[2] = 1
	}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) SetManagedDispatch(ctx backend.DriverContext, on bool) {
	if ms := metal.LookupMetalStream(e.getQueue(ctx)); ms != nil {
		ms.SetManagedDispatch(on)
	}
}

// EncoderMemoryBarrier appends one buffer-scope memory barrier to the active
// deferred encoder on ctx's stream (used between hazardous stages in managed
// mode).

func (e *MathEngine) EncoderMemoryBarrier(ctx backend.DriverContext) {
	if err := e.initLoader(); err != nil {
		return
	}
	e.loader.EncoderMemoryBarrier(e.getQueue(ctx))
}

// SetGPUProfiling implements backend.GPUProfiler, toggling per-dispatch GPU timing on ctx's
// deferred stream. While on, each dispatch is committed + waited in its own command buffer and
// its GPUStartTime/GPUEndTime window recorded (see metal.MetalStream.SetGPUProfiling).
func (e *MathEngine) SetGPUProfiling(ctx backend.DriverContext, on bool) {
	if ms := metal.LookupMetalStream(e.getQueue(ctx)); ms != nil {
		ms.SetGPUProfiling(on)
	}
}

// SetProfileLabel names the next dispatch's timing entry on ctx's stream.

func (e *MathEngine) SetProfileLabel(ctx backend.DriverContext, label string) {
	if ms := metal.LookupMetalStream(e.getQueue(ctx)); ms != nil {
		ms.SetProfileLabel(label)
	}
}

// DrainGPUTimings returns and clears the GPU timings recorded on ctx's stream.

func (e *MathEngine) DrainGPUTimings(ctx backend.DriverContext) []backend.GPUKernelTiming {
	ms := metal.LookupMetalStream(e.getQueue(ctx))
	if ms == nil {
		return nil
	}
	raw := ms.DrainGPUTimings()
	if len(raw) == 0 {
		return nil
	}
	out := make([]backend.GPUKernelTiming, len(raw))
	for i, t := range raw {
		out[i] = backend.GPUKernelTiming{Label: t.Label, GPUSeconds: t.GPUSecs}
	}
	return out
}

// DispatchRaw dispatches an arbitrary library kernel by name. grid is the
// threadgroup count (x,y,z); tg is threads-per-threadgroup. buffers bind at
// indices 0.., then argsValues bind as setBytes at the following indices
// (float32/int32/uint32/… supported). tgMemBytes, when > 0, sets the dynamic
// [[threadgroup(0)]] length. This is the generic dispatch entrypoint the
// fused-codegen executor uses; also handy for benchmarks / one-off kernels.

func (e *MathEngine) DispatchRaw(ctx backend.DriverContext, kernelName string,
	grid, tg [3]uint32, buffers []backend.DevicePtr, argsValues []any, tgMemBytes ...int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(kernelName)
	if ps == 0 {
		return fmt.Errorf("DispatchRaw: kernel %q not found in Metal library", kernelName)
	}
	return e.loader.DispatchCompute(ps, grid, tg, buffers, argsValues, e.getQueue(ctx), tgMemBytes...)
}

// MaxThreadsPerThreadgroup compiles (or reuses) the pipeline state for kernelName
// and returns its maxTotalThreadsPerThreadgroup. Returns 0 if the kernel cannot
// be resolved or the limit cannot be read.

func (e *MathEngine) PipelineInfo(kernelName string) (maxThreads int, tgMemBytes int) {
	if err := e.initLoader(); err != nil {
		return 0, 0
	}
	ps, ok := e.kernels[kernelName]
	if !ok || ps == 0 {
		pipelineState, err := e.loader.CreatePipelineState(e.driver.DeviceHandle(), e.library, kernelName)
		if err != nil {
			return 0, 0
		}
		e.kernels[kernelName] = pipelineState
		ps = pipelineState
	}
	return e.loader.MaxTotalThreadsPerThreadgroup(ps), e.loader.StaticThreadgroupMemoryLength(ps)
}

func (m *MathEngine) Module() backend.Module { return metal.NewMetalModule(m.library, m) }
