package rocm

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/siherrmann/gpuer/platform/gpubase"
)

var (
	LoadOnce  sync.Once
	LoadErr   error
	HipLoaded bool
	libHip    uintptr
)

// HIP Function Pointers
var (
	HipInit                         func(flags uint32) int
	HipGetDeviceCount               func(count *int32) int
	HipDeviceGet                    func(device *int32, ordinal int32) int
	HipSetDevice                    func(deviceID int32) int
	HipCtxCreate                    func(ctx *uintptr, flags uint32, device int32) int
	HipCtxDestroy                   func(ctx uintptr) int
	HipMalloc                       func(dptr *uintptr, size uintptr) int
	HipFree                         func(dptr uintptr) int
	HipMemcpyH2D                    func(dst uintptr, src unsafe.Pointer, size uintptr) int
	HipMemcpyD2H                    func(dst unsafe.Pointer, src uintptr, size uintptr) int
	HipMemcpyDtoD                   func(dst uintptr, src uintptr, size uintptr) int
	HipMemcpyH2DAsync               func(dst uintptr, src unsafe.Pointer, size uintptr, stream uintptr) int
	HipMemcpyD2HAsync               func(dst unsafe.Pointer, src uintptr, size uintptr, stream uintptr) int
	HipMemcpyDtoDAsync              func(dst uintptr, src uintptr, size uintptr, stream uintptr) int
	HipStreamCreate                 func(stream *uintptr) int
	HipStreamCreateWithPriority     func(stream *uintptr, flags uint32, priority int32) int
	HipDeviceGetStreamPriorityRange func(leastPriority *int32, greatestPriority *int32) int
	HipStreamDestroy                func(stream uintptr) int
	HipStreamSynchronize            func(stream uintptr) int
	HipEventCreate                  func(ev *uintptr) int
	HipEventRecord                  func(ev, stream uintptr) int
	HipEventElapsedTime             func(ms *float32, start, stop uintptr) int
	HipEventDestroy                 func(ev uintptr) int
	HipEventSynchronize             func(ev uintptr) int
	HipMemGetInfo                   func(free, total *uintptr) int
	HipStreamWaitEvent              func(stream, ev uintptr, flags uint32) int
	HipHostRegister                 func(ptr unsafe.Pointer, size uintptr, flags uint32) int
	HipHostUnregister               func(ptr unsafe.Pointer) int
	HipHostGetDevicePointer         func(dev *uintptr, host unsafe.Pointer, flags uint32) int
	HipHostMalloc                   func(ptr *unsafe.Pointer, size uintptr, flags uint32) int
	HipHostFree                     func(ptr unsafe.Pointer) int
	HipDeviceSynchronize            func() int
	HipModuleLoadData               func(mod *uintptr, image unsafe.Pointer) int
	HipModuleUnload                 func(mod uintptr) int
	HipModuleLoad                   func(mod *uintptr, fname string) int
	HipDriverGetVersion             func(v *int32) int
	HipGetLastError                 func() int
	HipModuleGetFunction            func(fn *uintptr, mod uintptr, name string) int
	HipModuleLaunchKernel           func(fn uintptr, gX, gY, gZ int, bX, bY, bZ int, sharedMem int, stream uintptr, args unsafe.Pointer, extra unsafe.Pointer) int
	HipDeviceGetAttribute           func(pi *int32, attr int32, deviceID int32) int
)

// HIP Graph Function Pointers — the "no CPU interruption between dispatches"
// replay primitive (backend.PlannedCommandBuffer's ROCm backing; see
// plannedCommandBuffer.go). Captured via stream capture around ordinary
// HipModuleLaunchKernel calls rather than built from hipKernelNodeParams node
// by node: hipKernelNodeParams.func is documented (hip_runtime_api.h) as a
// void* kernel symbol for the runtime API, with no confirmation it accepts a
// driver-API hipFunction_t from HipModuleGetFunction — stream capture avoids
// that undocumented-ABI risk entirely by capturing the exact call already
// verified working against real hardware.
var (
	HipStreamBeginCapture func(stream uintptr, mode int32) int
	HipStreamEndCapture   func(stream uintptr, graph *uintptr) int
	HipGraphInstantiate   func(graphExec *uintptr, graph uintptr, errNode *uintptr, logBuf *byte, bufSize uintptr) int
	HipGraphLaunch        func(graphExec uintptr, stream uintptr) int
	HipGraphDestroy       func(graph uintptr) int
	HipGraphExecDestroy   func(graphExec uintptr) int
	// HipStreamGetCaptureInfo is hipStreamGetCaptureInfo_v2: it reports the graph a stream is capturing into (id,
	// dependencies and their count may be nil, status may not).
	HipStreamGetCaptureInfo func(stream uintptr, status *int32, id *uint64, graph *uintptr, deps *uintptr, numDeps *uintptr) int
	// HipGraphGetNodes reports a graph's node count in numNodes when nodes is nil.
	HipGraphGetNodes func(graph uintptr, nodes *uintptr, numNodes *uintptr) int
)

// hipBLAS Function Pointers
var (
	HipblasCreate    func(handle *uintptr) int
	HipblasDestroy   func(handle uintptr) int
	HipblasSetStream func(handle uintptr, stream uintptr) int
	// HipblasGemmExAddr is the address of hipblasGemmEx (19 arguments: called through gpubase.CallC).
	HipblasGemmExAddr uintptr
	HipblasSgemm      func(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int
)

func loadLibrary(names []string) (uintptr, error) {
	var lastErr error
	for _, name := range names {
		handle, err := gpubase.OpenLibrary(name)
		if err == nil {
			return handle, nil
		}
		lastErr = err
	}
	return 0, fmt.Errorf("failed to load library: %w", lastErr)
}

// rocmSDKInstallCandidates globs for name under each ROCm SDK install found in
// %ProgramFiles%/%ProgramW6432% (falling back to C:\Program Files), newest
// version first.
func rocmSDKInstallCandidates(name string) []string {
	roots := []string{}
	for _, envVar := range []string{"ProgramFiles", "ProgramW6432"} {
		if v := os.Getenv(envVar); v != "" {
			roots = append(roots, v)
		}
	}
	if len(roots) == 0 {
		roots = []string{`C:\Program Files`}
	}

	var matches []string
	for _, root := range roots {
		found, err := filepath.Glob(filepath.Join(root, "AMD", "ROCm", "*", "bin", name))
		if err != nil {
			continue
		}
		matches = append(matches, found...)
	}
	sort.SliceStable(matches, func(i, j int) bool { return rocmVersionLess(sdkVersionOf(matches[j]), sdkVersionOf(matches[i])) })
	return matches
}

var mockGOOS = runtime.GOOS

// LoadSymbols loads libamdhip64/libhipblas for the current OS and binds every
// Hip*/Hipblas* function pointer above via purego, recovering from panics on
// optional symbol groups (graph capture, pinned host alloc); runs at most once
// (LoadOnce).
func LoadSymbols() error {
	LoadOnce.Do(func() {
		defer func() {
			if r := recover(); r != nil {
				LoadErr = fmt.Errorf("ROCm symbol registration failed: %v", r)
				HipLoaded = false
			}
		}()

		var hipLibs, hipblasLibs []string
		goos := mockGOOS
		switch goos {
		case "windows":
			hipLibs = []string{"amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll", "hip.dll"}
			hipblasLibs = append([]string{"hipblas.dll"}, rocmSDKInstallCandidates("hipblas.dll")...)
		case "linux":
			hipLibs = []string{"libamdhip64.so", "libhipamd.so"}
			hipblasLibs = []string{"libhipblas.so"}
		default:
			LoadErr = fmt.Errorf("unsupported OS: %s", goos)
			return
		}

		var err error
		libHip, err = loadLibrary(hipLibs)
		if err != nil {
			LoadErr = err
			return
		}
		HipLoaded = true

		libHipblas, err := loadLibrary(hipblasLibs)
		if err == nil && libHipblas != 0 {
			purego.RegisterLibFunc(&HipblasCreate, libHipblas, "hipblasCreate")
			purego.RegisterLibFunc(&HipblasDestroy, libHipblas, "hipblasDestroy")
			purego.RegisterLibFunc(&HipblasSetStream, libHipblas, "hipblasSetStream")
			purego.RegisterLibFunc(&HipblasSgemm, libHipblas, "hipblasSgemm")
			HipblasGemmExAddr, _ = gpubase.Symbol(libHipblas, "hipblasGemmEx")
		}

		purego.RegisterLibFunc(&HipInit, libHip, "hipInit")
		purego.RegisterLibFunc(&HipGetDeviceCount, libHip, "hipGetDeviceCount")
		purego.RegisterLibFunc(&HipDeviceGet, libHip, "hipDeviceGet")
		purego.RegisterLibFunc(&HipSetDevice, libHip, "hipSetDevice")
		purego.RegisterLibFunc(&HipCtxCreate, libHip, "hipCtxCreate")
		purego.RegisterLibFunc(&HipCtxDestroy, libHip, "hipCtxDestroy")
		purego.RegisterLibFunc(&HipMalloc, libHip, "hipMalloc")
		purego.RegisterLibFunc(&HipFree, libHip, "hipFree")
		purego.RegisterLibFunc(&HipMemcpyH2D, libHip, "hipMemcpyHtoD")
		purego.RegisterLibFunc(&HipMemcpyD2H, libHip, "hipMemcpyDtoH")
		purego.RegisterLibFunc(&HipMemcpyDtoD, libHip, "hipMemcpyDtoD")
		purego.RegisterLibFunc(&HipMemcpyH2DAsync, libHip, "hipMemcpyHtoDAsync")
		purego.RegisterLibFunc(&HipMemcpyD2HAsync, libHip, "hipMemcpyDtoHAsync")
		purego.RegisterLibFunc(&HipMemcpyDtoDAsync, libHip, "hipMemcpyDtoDAsync")
		purego.RegisterLibFunc(&HipStreamCreate, libHip, "hipStreamCreate")
		purego.RegisterLibFunc(&HipStreamCreateWithPriority, libHip, "hipStreamCreateWithPriority")
		purego.RegisterLibFunc(&HipDeviceGetStreamPriorityRange, libHip, "hipDeviceGetStreamPriorityRange")
		purego.RegisterLibFunc(&HipStreamDestroy, libHip, "hipStreamDestroy")
		purego.RegisterLibFunc(&HipStreamSynchronize, libHip, "hipStreamSynchronize")
		purego.RegisterLibFunc(&HipEventCreate, libHip, "hipEventCreate")
		purego.RegisterLibFunc(&HipEventRecord, libHip, "hipEventRecord")
		purego.RegisterLibFunc(&HipEventElapsedTime, libHip, "hipEventElapsedTime")
		purego.RegisterLibFunc(&HipEventDestroy, libHip, "hipEventDestroy")
		purego.RegisterLibFunc(&HipEventSynchronize, libHip, "hipEventSynchronize")
		purego.RegisterLibFunc(&HipMemGetInfo, libHip, "hipMemGetInfo")
		purego.RegisterLibFunc(&HipStreamWaitEvent, libHip, "hipStreamWaitEvent")
		purego.RegisterLibFunc(&HipHostRegister, libHip, "hipHostRegister")
		purego.RegisterLibFunc(&HipHostUnregister, libHip, "hipHostUnregister")
		purego.RegisterLibFunc(&HipHostGetDevicePointer, libHip, "hipHostGetDevicePointer")
		purego.RegisterLibFunc(&HipDeviceSynchronize, libHip, "hipDeviceSynchronize")
		purego.RegisterLibFunc(&HipModuleLoadData, libHip, "hipModuleLoadData")
		purego.RegisterLibFunc(&HipModuleUnload, libHip, "hipModuleUnload")
		purego.RegisterLibFunc(&HipModuleLoad, libHip, "hipModuleLoad")
		purego.RegisterLibFunc(&HipDriverGetVersion, libHip, "hipDriverGetVersion")
		purego.RegisterLibFunc(&HipGetLastError, libHip, "hipGetLastError")
		purego.RegisterLibFunc(&HipModuleGetFunction, libHip, "hipModuleGetFunction")
		purego.RegisterLibFunc(&HipModuleLaunchKernel, libHip, "hipModuleLaunchKernel")
		purego.RegisterLibFunc(&HipDeviceGetAttribute, libHip, "hipDeviceGetAttribute")

		func() {
			defer func() { _ = recover() }()
			purego.RegisterLibFunc(&HipStreamBeginCapture, libHip, "hipStreamBeginCapture")
			purego.RegisterLibFunc(&HipStreamEndCapture, libHip, "hipStreamEndCapture")
			purego.RegisterLibFunc(&HipGraphInstantiate, libHip, "hipGraphInstantiate")
			purego.RegisterLibFunc(&HipGraphLaunch, libHip, "hipGraphLaunch")
			purego.RegisterLibFunc(&HipGraphDestroy, libHip, "hipGraphDestroy")
			purego.RegisterLibFunc(&HipGraphExecDestroy, libHip, "hipGraphExecDestroy")
			purego.RegisterLibFunc(&HipStreamGetCaptureInfo, libHip, "hipStreamGetCaptureInfo_v2")
			purego.RegisterLibFunc(&HipGraphGetNodes, libHip, "hipGraphGetNodes")
		}()
		func() {
			defer func() { _ = recover() }()
			purego.RegisterLibFunc(&HipHostMalloc, libHip, "hipHostMalloc")
			purego.RegisterLibFunc(&HipHostFree, libHip, "hipHostFree")
		}()
	})
	if LoadErr != nil {
		return LoadErr
	}
	if !HipLoaded {
		return errors.New("HIP not loaded")
	}
	return nil
}

// sdkVersionOf returns the version directory of an AMD/ROCm/<version>/bin/<file> path.
func sdkVersionOf(path string) string {
	return filepath.Base(filepath.Dir(filepath.Dir(path)))
}

// rocmVersionLess compares dotted versions numerically per component, so 10.0 > 7.2.
func rocmVersionLess(a, b string) bool {
	as, bs := strings.Split(a, "."), strings.Split(b, ".")
	for i := 0; i < len(as) && i < len(bs); i++ {
		x, ex := strconv.Atoi(as[i])
		y, ey := strconv.Atoi(bs[i])
		if ex != nil || ey != nil {
			if as[i] != bs[i] {
				return as[i] < bs[i]
			}
			continue
		}
		if x != y {
			return x < y
		}
	}
	return len(as) < len(bs)
}
