package cuda

import (
	"errors"
	"fmt"
	"sync"

	"github.com/ebitengine/purego"

	"github.com/siherrmann/gpuer/backend"
)

// Stream capture into CUDA graphs (backend.StreamGraphCapturer) for modelrunner/modalities/embed's batched path.
//
// UNTESTED: written without an NVIDIA GPU or CUDA toolchain, from the driver API documentation
// (cuStreamBeginCapture_v2, cuStreamEndCapture, cuGraphInstantiateWithFlags (CUDA >= 11.4), cuGraphLaunch,
// cuGraphExecDestroy, cuGraphDestroy). The symbols are bound lazily so the rest of the driver is unaffected on
// drivers that lack them.

var (
	capOnce sync.Once
	capErr  error

	cuStreamBeginCapture        func(stream uintptr, mode int32) int32
	cuStreamEndCapture          func(stream uintptr, graph *uintptr) int32
	cuGraphInstantiateWithFlags func(exec *uintptr, graph uintptr, flags uint64) int32
	cuGraphLaunch               func(exec uintptr, stream uintptr) int32
	cuGraphExecDestroy          func(exec uintptr) int32
	cuGraphDestroy              func(graph uintptr) int32
)

func loadCaptureSymbols() error {
	capOnce.Do(func() {
		if !CudaLoaded || libCuda == 0 {
			capErr = errors.New("cuda stream capture: the CUDA driver library is not loaded")
			return
		}
		defer func() {
			if r := recover(); r != nil {
				capErr = fmt.Errorf("cuda stream capture: graph API symbols missing: %v", r)
			}
		}()
		purego.RegisterLibFunc(&cuStreamBeginCapture, libCuda, "cuStreamBeginCapture_v2")
		purego.RegisterLibFunc(&cuStreamEndCapture, libCuda, "cuStreamEndCapture")
		purego.RegisterLibFunc(&cuGraphInstantiateWithFlags, libCuda, "cuGraphInstantiateWithFlags")
		purego.RegisterLibFunc(&cuGraphLaunch, libCuda, "cuGraphLaunch")
		purego.RegisterLibFunc(&cuGraphExecDestroy, libCuda, "cuGraphExecDestroy")
		purego.RegisterLibFunc(&cuGraphDestroy, libCuda, "cuGraphDestroy")
	})
	return capErr
}

type capturedGraph struct {
	d    *Driver
	exec uintptr
}

// CaptureStream records record() on stream into an instantiated CUgraphExec (relaxed capture mode, so cuBLAS may
// allocate its workspace on first use). See backend.StreamGraphCapturer.
func (d *Driver) CaptureStream(stream backend.Stream, record func() error) (backend.CapturedGraph, error) {
	if err := loadCaptureSymbols(); err != nil {
		return nil, err
	}
	if stream == nil || stream.Handle() == 0 {
		return nil, errors.New("cuda CaptureStream: the null stream cannot be captured")
	}
	defer d.ensureCurrent()()
	sh := stream.Handle()
	const cuStreamCaptureModeRelaxed = 2
	if res := cuStreamBeginCapture(sh, cuStreamCaptureModeRelaxed); res != 0 {
		return nil, fmt.Errorf("cuStreamBeginCapture failed: code %d", res)
	}
	recErr := record()
	var graph uintptr
	endRes := cuStreamEndCapture(sh, &graph)
	if recErr != nil {
		if graph != 0 {
			cuGraphDestroy(graph)
		}
		return nil, recErr
	}
	if endRes != 0 {
		return nil, fmt.Errorf("cuStreamEndCapture failed: code %d", endRes)
	}
	var exec uintptr
	inst := cuGraphInstantiateWithFlags(&exec, graph, 0)
	cuGraphDestroy(graph)
	if inst != 0 {
		return nil, fmt.Errorf("cuGraphInstantiateWithFlags failed: code %d", inst)
	}
	return &capturedGraph{d: d, exec: exec}, nil
}

func (g *capturedGraph) Launch(stream backend.Stream) error {
	defer g.d.ensureCurrent()()
	var sh uintptr
	if stream != nil {
		sh = stream.Handle()
	}
	if res := cuGraphLaunch(g.exec, sh); res != 0 {
		return fmt.Errorf("cuGraphLaunch failed: code %d", res)
	}
	return nil
}

func (g *capturedGraph) Release() {
	if g.exec != 0 && cuGraphExecDestroy != nil {
		defer g.d.ensureCurrent()()
		cuGraphExecDestroy(g.exec)
	}
	g.exec = 0
}

var _ backend.StreamGraphCapturer = (*Driver)(nil)
