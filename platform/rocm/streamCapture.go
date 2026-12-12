package rocm

import (
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// Stream capture for callers that enqueue ordinary kernel launches AND vendor-library calls (hipBLAS) and want one
// replayable HIP graph (backend.StreamGraphCapturer). plannedCommandBuffer.go does the same for the
// core/engine/compile ICB programs, which can only hold kernel dispatches; this is the general form. Used by
// modelrunner/modalities/embed (the batched EmbeddingGemma 2 path).

// capturedGraph is backend.CapturedGraph for HIP.
type capturedGraph struct {
	d    *Driver
	exec uintptr
}

// CaptureStream records record() on stream into an instantiated hipGraphExec_t. See backend.StreamGraphCapturer.
func (d *Driver) CaptureStream(stream backend.Stream, record func() error) (backend.CapturedGraph, error) {
	if HipStreamBeginCapture == nil || HipStreamEndCapture == nil || HipGraphInstantiate == nil || HipGraphLaunch == nil ||
		HipStreamGetCaptureInfo == nil || HipGraphGetNodes == nil {
		return nil, fmt.Errorf("%w: HIP graph symbols unavailable", backend.ErrBatchUnsupported)
	}
	if stream == nil || stream.Handle() == 0 {
		return nil, errors.New("rocm CaptureStream: the null stream cannot be captured")
	}
	defer d.ensureCurrent()()
	sh := stream.Handle()

	const hipStreamCaptureModeThreadLocal = 1
	captureMu.Lock() // blocking calls of other goroutines wait for the (short) recording; see driver.go
	defer captureMu.Unlock()
	if res := HipStreamBeginCapture(sh, hipStreamCaptureModeThreadLocal); res != 0 {
		return nil, fmt.Errorf("hipStreamBeginCapture failed: code %d", res)
	}
	d.capStream = sh
	recErr := record()
	d.capStream = 0
	var graph uintptr
	endRes := HipStreamEndCapture(sh, &graph)
	if recErr != nil {
		if graph != 0 && HipGraphDestroy != nil {
			HipGraphDestroy(graph)
		}
		return nil, recErr
	}
	if endRes != 0 {
		return nil, fmt.Errorf("hipStreamEndCapture failed: code %d", endRes)
	}
	var exec uintptr
	instRes := HipGraphInstantiate(&exec, graph, nil, nil, 0)
	if HipGraphDestroy != nil {
		HipGraphDestroy(graph)
	}
	if instRes != 0 {
		return nil, fmt.Errorf("hipGraphInstantiate failed: code %d", instRes)
	}
	return &capturedGraph{d: d, exec: exec}, nil
}

func (g *capturedGraph) Launch(stream backend.Stream) error {
	defer g.d.ensureCurrent()()
	var sh uintptr
	if stream != nil {
		sh = stream.Handle()
	}
	if res := HipGraphLaunch(g.exec, sh); res != 0 {
		return fmt.Errorf("hipGraphLaunch failed: code %d", res)
	}
	return nil
}

func (g *capturedGraph) Release() {
	if g.exec != 0 && HipGraphExecDestroy != nil {
		defer g.d.ensureCurrent()()
		HipGraphExecDestroy(g.exec)
	}
	g.exec = 0
}

// CapturedDispatches implements backend.CaptureDispatchCounter: the number of nodes the graph CaptureStream is
// recording holds so far, 0 outside a capture. A node is whatever reached the captured stream (a kernel launch, a
// hipBLAS call, an async copy); work that bypasses the stream adds none, which is how Build names the op that did.
func (d *Driver) CapturedDispatches() int {
	if d.capStream == 0 {
		return 0
	}
	var status int32 // HIP refuses a nil status pointer
	var graph uintptr
	if HipStreamGetCaptureInfo(d.capStream, &status, nil, &graph, nil, nil) != 0 || graph == 0 {
		return 0
	}
	var n uintptr
	if HipGraphGetNodes(graph, nil, &n) != 0 {
		return 0
	}
	return int(n)
}

var (
	_ backend.StreamGraphCapturer    = (*Driver)(nil)
	_ backend.CaptureDispatchCounter = (*Driver)(nil)
)
