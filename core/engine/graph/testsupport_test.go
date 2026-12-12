package graph

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/compile"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// fakeExec records what Graph asked of it and can be told to fail at a chosen
// stage, so the error contract can be tested without a GPU. Executor is a
// three-method interface, so a tiny in-memory fake is the right tool.
type fakeExec struct {
	compiled, replays, direct int
	replayTimes               []int
	policies                  []ReplayPolicy
	exes                      []*fakeExe
	compileErr, replayErr     error
	directErr                 error
}

type fakeExe struct{ released int }

func (f *fakeExe) Release() { f.released++ }

func (f *fakeExec) Compile(*program.KernelProgram, compile.PlannedBuffers) (Executable, error) {
	if f.compileErr != nil {
		return nil, f.compileErr
	}
	f.compiled++
	e := &fakeExe{}
	f.exes = append(f.exes, e)
	return e, nil
}

func (f *fakeExec) Replay(exe Executable, _ backend.Stream, times int, before func(int, Executable) error, policy ReplayPolicy) error {
	f.replays++
	f.replayTimes = append(f.replayTimes, times)
	f.policies = append(f.policies, policy)
	for i := 0; i < times; i++ {
		if before != nil {
			if err := before(i, exe); err != nil {
				return err
			}
		}
	}
	return f.replayErr
}

func (f *fakeExec) RunProgram(*program.KernelProgram, compile.PlannedBuffers, backend.Stream) error {
	f.direct++
	return f.directErr
}

func rms(dim int) program.VMMicroOp {
	return program.VMMicroOp{OpCode: uint32(program.OP_RMS_NORM), DimM: int32(dim), DimK: 1, ScalarParam1: 1e-5}
}

// buildProg builds a one-op RMSNorm program whose dim makes it distinct.
func buildProg(t testing.TB, dim int) *program.KernelProgram {
	t.Helper()
	p, err := program.NewProgramBuilder().RMSNorm(0, 1024, 2048, dim, 1e-5, 0).Halt().Build()
	require.NoError(t, err)
	return p
}

// fakeBuf is a distinct DevicePtr identity for binding tests. The id field is
// load-bearing: two zero-sized allocations share one address in Go, so
// `&fakeBuf{}` twice would compare EQUAL and the test would pass vacuously.
type fakeBuf struct{ id int }

func (f *fakeBuf) Uintptr() uintptr                            { return 0 }
func (f *fakeBuf) Size() int64                                 { return 0 }
func (f *fakeBuf) Offset(offset, size int64) backend.DevicePtr { return f }
func (f *fakeBuf) RawPointer() uintptr                         { return 0 }

// fakePtr is a stand-in device pointer with a distinct address and size, so the
// packer's layout and dedup logic can be exercised without a GPU.
type fakePtr struct {
	addr uintptr
	size int64
}

func (f *fakePtr) Uintptr() uintptr    { return f.addr }
func (f *fakePtr) Size() int64         { return f.size }
func (f *fakePtr) RawPointer() uintptr { return f.addr }
func (f *fakePtr) Offset(off, size int64) backend.DevicePtr {
	return &fakePtr{addr: f.addr + uintptr(off), size: size}
}

// allocFailDriver and memcpyFailDriver each embed a real driver and override
// exactly one method -- thin fault-injection wrappers, not a rebuilt mock of
// backend.GPUDriver (mirrors core/engine/compile's own versions of these).
type allocFailDriver struct{ backend.GPUDriver }

func (allocFailDriver) Alloc(int64) (backend.DevicePtr, error) {
	return nil, errors.New("alloc failed")
}

type memcpyFailDriver struct{ backend.GPUDriver }

func (memcpyFailDriver) MemcpyH2D(backend.DevicePtr, []byte) error {
	return errors.New("memcpy failed")
}

// flakyDriver wraps a real driver and fails the Nth (1-based) Alloc / MemcpyH2D
// call, counting every Alloc, MemcpyH2D and Free so tests can assert that a
// failure path released what it had acquired. Zero failAt means never fail.
type flakyDriver struct {
	backend.GPUDriver
	failAlloc, failCopy   int
	allocs, copies, frees int
}

func (f *flakyDriver) Alloc(n int64) (backend.DevicePtr, error) {
	f.allocs++
	if f.failAlloc != 0 && f.allocs == f.failAlloc {
		return nil, errors.New("alloc failed")
	}
	return f.GPUDriver.Alloc(n)
}

func (f *flakyDriver) MemcpyH2D(dst backend.DevicePtr, src []byte) error {
	f.copies++
	if f.failCopy != 0 && f.copies == f.failCopy {
		return errors.New("memcpy failed")
	}
	return f.GPUDriver.MemcpyH2D(dst, src)
}

func (f *flakyDriver) Free(p backend.DevicePtr) error {
	f.frees++
	return f.GPUDriver.Free(p)
}

// newCPUDriver returns an initialised CPU reference driver closed on cleanup.
func newCPUDriver(t testing.TB) backend.GPUDriver {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	t.Cleanup(func() { _ = d.Close() })
	return d
}

// newMaterializedGraph returns a graph with one 4-float tensor and one weight,
// already materialized on a CPU driver.
func newMaterializedGraph(t testing.TB) (*Graph, backend.GPUDriver, TensorID) {
	t.Helper()
	d := newCPUDriver(t)
	w, err := d.Alloc(64)
	require.NoError(t, err)
	g := NewGraph(&fakeExec{}, nil)
	id := g.Plan.Tensor("t", 4)
	g.Plan.Touch(id)
	_, err = g.Weights.Add("w", w)
	require.NoError(t, err)
	require.NoError(t, g.Materialize(d, compile.PlannedBuffers{}))
	return g, d, id
}

// assertNoAliasing fails if any two simultaneously live, unrelated tensors of
// the planner overlap in the pool.
func assertNoAliasing(t *testing.T, p *TensorPlanner) {
	t.Helper()
	ancestor := func(a, b TensorID) bool {
		for x := a; x != INVALID_TENSOR; x = p.tensors[x].parent {
			if x == b {
				return true
			}
		}
		for x := b; x != INVALID_TENSOR; x = p.tensors[x].parent {
			if x == a {
				return true
			}
		}
		return false
	}
	for i := range p.tensors {
		for j := i + 1; j < len(p.tensors); j++ {
			a, b := p.tensors[i], p.tensors[j]
			if a.last < b.first || b.last < a.first {
				continue
			}
			if ancestor(TensorID(i), TensorID(j)) {
				continue
			}
			aEnd, bEnd := a.offset+a.floats, b.offset+b.floats
			require.Falsef(t, a.offset < bEnd && b.offset < aEnd,
				"tensors %q[%d,%d]@%d+%d and %q[%d,%d]@%d+%d are live together but overlap",
				a.name, a.first, a.last, a.offset, a.floats,
				b.name, b.first, b.last, b.offset, b.floats)
		}
	}
}

// lazyPtr is a weight without device memory: Materialize asks it to upload its
// payload (or fail) into its slot of the pool.
type lazyPtr struct {
	fakePtr
	payload []byte
	err     error
}

func (l *lazyPtr) UploadTo(drv backend.GPUDriver, dst backend.DevicePtr) error {
	if l.err != nil {
		return l.err
	}
	return drv.MemcpyH2D(dst, l.payload)
}
