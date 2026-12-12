//go:build metal || darwin

package metal

import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
)

// The Metal half of the generic recorder. backend.Rec.Build calls Driver.CaptureICB while the engine's ops run; every
// MSLKernelLoader.DispatchCompute is diverted into the active icbSink instead of being encoded, and the recorded dispatches become
// one MTLIndirectCommandBuffer (backend.PlannedCommandBuffer) replayed with ExecutePlannedBulk -- the same shape as core/engine/compile's
// own ICB compiler. tests/shaders/program_test.go records a six-layer encoder forward through it and checks the replay against the
// eager op sequence on the GPU of the machine it runs on.
//
// A dispatch asking for threadgroup memory keeps it: the command carries the length through setThreadgroupMemoryLength:atIndex:,
// exactly as the eager encoder does. What an ICB cannot express is refused rather than dropped: an op that reaches the device
// without a kernel launch at all -- an MPS GEMM encoding on its own command buffer -- is caught by backend.Program.captureOps through
// CapturedDispatches. Scalars live in one constants buffer (256 B aligned slots, the core/engine/compile convention), so a scalar
// that must change between replays needs the state block of backend/mathState.go.

type icbCmd struct {
	pipeline uintptr
	grid, tg [3]uint32
	buffers  []backend.DevicePtr
	args     []any
	tgMem    int // bytes of [[threadgroup(0)]] scratch the dispatch sizes per launch, 0 for none
}

type icbSink struct {
	mu   sync.Mutex
	cmds []icbCmd
}

var (
	icbSinkMu sync.Mutex
	icbActive *icbSink
)

func currentICBSink() *icbSink {
	icbSinkMu.Lock()
	defer icbSinkMu.Unlock()
	return icbActive
}

// record stores a private copy of one dispatch, its per-launch threadgroup memory included.
func (s *icbSink) record(pipeline uintptr, gridThreadgroups, tg [3]uint32, buffers []backend.DevicePtr, args []any, tgMemBytes int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cmds = append(s.cmds, icbCmd{pipeline: pipeline, grid: gridThreadgroups, tg: tg, buffers: append([]backend.DevicePtr(nil), buffers...), args: append([]any(nil), args...), tgMem: tgMemBytes})
}

func (s *icbSink) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.cmds)
}

type icbFn struct{ h uintptr }

func (f icbFn) Handle() uintptr { return f.h }

type icbGraph struct {
	d         *Driver
	icb       backend.PlannedCommandBuffer
	n         int
	consts    backend.DevicePtr
	resources []backend.DevicePtr
}

func (g *icbGraph) Launch(stream backend.Stream) error {
	return g.d.ExecutePlannedBulk(g.icb, g.n, stream, g.resources)
}

func (g *icbGraph) Release() {
	if r, ok := g.icb.(interface{ Release() }); ok {
		r.Release()
	}
	if g.consts != nil {
		_ = g.d.Free(g.consts)
		g.consts = nil
	}
}

// CaptureICB implements backend.ICBCapturer.
func (d *Driver) CaptureICB(stream backend.Stream, resources []backend.DevicePtr, record func() error) (backend.CapturedGraph, error) {
	sink := &icbSink{}
	icbSinkMu.Lock()
	icbActive = sink
	icbSinkMu.Unlock()
	err := record()
	icbSinkMu.Lock()
	icbActive = nil
	icbSinkMu.Unlock()
	if err != nil {
		return nil, err
	}
	if len(sink.cmds) == 0 {
		return nil, fmt.Errorf("metal CaptureICB: the program recorded no dispatch")
	}
	// constants pool: every scalar gets a 256-byte aligned slot
	var pool []byte
	type ref struct {
		cmd, arg int
		off      int64
	}
	var refs []ref
	put := func(p unsafe.Pointer, n int) int64 {
		off := (int64(len(pool)) + 255) &^ 255
		pool = append(pool, make([]byte, off-int64(len(pool)))...)
		pool = append(pool, unsafe.Slice((*byte)(p), n)...)
		return off
	}
	for ci, c := range sink.cmds {
		for ai, a := range c.args {
			var off int64
			switch v := a.(type) {
			case int32:
				off = put(unsafe.Pointer(&v), 4)
			case uint32:
				off = put(unsafe.Pointer(&v), 4)
			case float32:
				off = put(unsafe.Pointer(&v), 4)
			case uint64:
				off = put(unsafe.Pointer(&v), 8)
			case int64:
				off = put(unsafe.Pointer(&v), 8)
			case [4]int32:
				off = put(unsafe.Pointer(&v[0]), 16)
			case [4]float32:
				off = put(unsafe.Pointer(&v[0]), 16)
			case int:
				v32 := int32(v)
				off = put(unsafe.Pointer(&v32), 4)
			default:
				return nil, fmt.Errorf("metal CaptureICB: unsupported scalar argument %T", a)
			}
			refs = append(refs, ref{ci, ai, off})
		}
	}
	consts, err := d.Alloc(int64(max(len(pool), 256)))
	if err != nil {
		return nil, err
	}
	if len(pool) > 0 {
		if err := d.MemcpyH2D(consts, pool); err != nil {
			_ = d.Free(consts)
			return nil, err
		}
	}
	icb, err := d.NewPlannedCommandBuffer(len(sink.cmds))
	if err != nil {
		_ = d.Free(consts)
		return nil, err
	}
	next := 0
	for ci, c := range sink.cmds {
		cmd := icb.CommandAtIndex(ci)
		cmd.SetComputePipelineState(icbFn{c.pipeline})
		if c.tgMem > 0 {
			cmd.(MetalIndirectComputeCommand).SetThreadgroupMemoryLength(c.tgMem, 0)
		}
		for bi, b := range c.buffers {
			cmd.SetKernelBuffer(b, 0, bi) // nil: unbound, the kernel tests for a null pointer
		}
		for ai := range c.args {
			r := refs[next]
			next++
			cmd.SetKernelBuffer(consts.Offset(r.off, 8), 0, len(c.buffers)+ai)
		}
		cmd.ConcurrentDispatchThreadgroups(c.grid, c.tg)
		if ci > 0 {
			cmd.SetBarrier() // conservative: every command waits for its predecessors
		}
	}
	// The replay makes resident every buffer a recorded command binds, not only the program's own slots: an engine op may bind
	// scratch it owns (the two-stage top-K's stage-1 partials), and a buffer an indirect command reaches without a useResource
	// on the replaying encoder is not resident -- its reads return zeros and its writes are lost. Whether such a buffer was
	// resident anyway depended on what else the encoder held, so it failed only sometimes: a replay cut across command buffers
	// (icbSubmitBound.go) read the top-K partials as zeros, and greedy decoding sampled token 0, a stop token.
	res := append([]backend.DevicePtr{consts}, resources...)
	held := map[uintptr]bool{}
	for _, r := range res {
		if mp, ok := r.(MetalDevicePtr); ok {
			held[mp.buffer] = true
		}
	}
	for _, c := range sink.cmds {
		for _, b := range c.buffers {
			if mp, ok := b.(MetalDevicePtr); ok && mp.buffer != 0 && !held[mp.buffer] {
				held[mp.buffer] = true
				res = append(res, mp)
			}
		}
	}
	return &icbGraph{d: d, icb: icb, n: len(sink.cmds), consts: consts, resources: res}, nil
}

// CapturedDispatches implements backend.CaptureDispatchCounter: the number of dispatches the capture in progress has
// recorded, 0 when none is in progress.
func (d *Driver) CapturedDispatches() int {
	sink := currentICBSink()
	if sink == nil {
		return 0
	}
	return sink.count()
}

var (
	_ backend.ICBCapturer            = (*Driver)(nil)
	_ backend.CaptureDispatchCounter = (*Driver)(nil)
)
