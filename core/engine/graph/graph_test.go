package graph

import (
	"errors"
	"hash/fnv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/core/engine/compile"
	"github.com/siherrmann/gpuer/core/engine/program"
)

func TestOpError_Error(t *testing.T) {
	t.Run("named op", func(t *testing.T) {
		e := &OpError{Index: 3, Name: "conv", Stage: STAGE_COMPILE, Err: errors.New("boom")}
		assert.Equal(t, "graph: op 3 (conv): compile: boom", e.Error())
	})
	t.Run("unnamed op omits the parentheses", func(t *testing.T) {
		e := &OpError{Index: 0, Stage: STAGE_VALIDATE, Err: errors.New("bad")}
		assert.Equal(t, "graph: op 0: validate: bad", e.Error())
	})
}

func TestOpError_Unwrap(t *testing.T) {
	t.Run("hands back the error it wraps", func(t *testing.T) {
		inner := errors.New("inner")
		e := &OpError{Stage: STAGE_EXECUTE, Err: inner}
		assert.Equal(t, inner, e.Unwrap())
		assert.ErrorIs(t, e, inner)
		assert.Nil(t, (&OpError{}).Unwrap())
	})
}

func TestChainedPolicy(t *testing.T) {
	tests := []struct {
		name string
		n    int
	}{
		{"typical interval", 16},
		{"zero means never flush", 0},
		{"value is passed through unchanged", -3},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p := ChainedPolicy(tc.n)
			assert.Equal(t, ReplayPolicy{CommitEvery: tc.n}, p)
			assert.False(t, p.SyncAtEnd, "a chained region must not block the caller")
			assert.False(t, p.CommitAtEnd)
			assert.False(t, p.SyncEach)
		})
	}
}

func TestNewGraph(t *testing.T) {
	t.Run("wires the executor, the stream, the plan, the weights and the cache", func(t *testing.T) {
		f := &fakeExec{}
		st := mocks.NewMockStream(t)
		g := NewGraph(f, st)
		require.NotNil(t, g)
		assert.Same(t, f, g.exec)
		assert.Equal(t, st, g.stream)
		assert.NotNil(t, g.Plan)
		assert.NotNil(t, g.Weights)
		assert.NotNil(t, g.cache)
		assert.Equal(t, FinishedPolicy, g.Policy)
		assert.NoError(t, g.Err())
		assert.Equal(t, 0, g.CacheLen())
	})
}

func TestGraph_Bind(t *testing.T) {
	t.Run("binds the buffers and stays chainable", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		bufs := compile.PlannedBuffers{ActPool: &fakeBuf{id: 1}}
		assert.Same(t, g, g.Bind(bufs), "Bind must be chainable")
		assert.True(t, g.bufs.SameBuffers(bufs))
	})
}

func TestGraph_SetStream(t *testing.T) {
	t.Run("takes the stream and stays chainable", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		st := mocks.NewMockStream(t)
		assert.Same(t, g, g.SetStream(st))
		assert.Equal(t, st, g.stream)
		g.SetStream(nil)
		assert.Nil(t, g.stream)
	})
}

func TestGraph_CacheLen(t *testing.T) {
	t.Run("counts the distinct compiled regions", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		assert.Equal(t, 0, g.CacheLen())
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecutePlanned())
		assert.Equal(t, 1, g.CacheLen())
		require.NoError(t, g.StartPlanned().add("a", rms(128)).ExecutePlanned())
		assert.Equal(t, 2, g.CacheLen())
		require.NoError(t, g.StartPlanned().add("a", rms(128)).ExecutePlanned())
		assert.Equal(t, 2, g.CacheLen(), "an identical region is a cache hit")
	})
}

func TestGraph_CacheHealthy(t *testing.T) {
	t.Run("is unhealthy once an entry lost its executable", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		assert.True(t, g.CacheHealthy(), "an empty cache is healthy")
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecutePlanned())
		assert.True(t, g.CacheHealthy())
		for _, e := range g.cache {
			e.exe = nil
		}
		assert.False(t, g.CacheHealthy(), "an entry whose executable was lost is unhealthy")
	})
}

func TestGraph_Clear(t *testing.T) {
	t.Run("releases every executable and forces a recompile", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		for i := 1; i <= 3; i++ {
			require.NoError(t, g.StartPlanned().add("a", rms(64*i)).ExecutePlanned())
		}
		require.Equal(t, 3, g.CacheLen())

		g.Clear()
		assert.Equal(t, 0, g.CacheLen())
		assert.Empty(t, g.cacheOrder)
		require.Len(t, f.exes, 3)
		for i, e := range f.exes {
			assert.Equalf(t, 1, e.released, "executable %d must be released exactly once", i)
		}

		assert.NotPanics(t, g.Clear, "clearing an empty cache is fine")
		require.NoError(t, g.Rewind().ExecutePlanned())
		assert.Equal(t, 4, f.compiled, "after Clear the region must be recompiled")
	})
}

func TestGraph_Err(t *testing.T) {
	t.Run("poison takes priority over a latched error", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		assert.NoError(t, g.Err())

		g.fail(STAGE_VALIDATE, "a", errors.New("plain error"))
		assert.Error(t, g.Err())

		g.poison = ErrGraphPoisoned
		assert.ErrorIs(t, g.Err(), ErrGraphPoisoned, "poison must take priority over a latched error")
	})
}

func TestGraph_Reset(t *testing.T) {
	t.Run("drops the error, the pending ops and the history", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecutePlanned())
		g.add("pending", rms(64))
		g.fail(STAGE_VALIDATE, "x", errors.New("e"))
		g.poison = ErrGraphPoisoned

		g.Reset()
		assert.NoError(t, g.Err())
		assert.Empty(t, g.cur.ops)
		assert.False(t, g.hasLast)
		assert.Empty(t, g.last.ops)
		assert.Error(t, g.Rewind().ExecutePlanned(), "history is gone after Reset")
	})
}

func TestGraph_fail(t *testing.T) {
	t.Run("records stage name and index", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.add("one", rms(1)).add("two", rms(2))
		g.fail(STAGE_PLAN, "bad", errors.New("x"))
		var oe *OpError
		require.True(t, errors.As(g.Err(), &oe))
		assert.Equal(t, 2, oe.Index)
		assert.Equal(t, "bad", oe.Name)
		assert.Equal(t, STAGE_PLAN, oe.Stage)
	})
	t.Run("first error wins", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.fail(STAGE_VALIDATE, "first", errors.New("1"))
		g.fail(STAGE_VALIDATE, "second", errors.New("2"))
		assert.ErrorContains(t, g.Err(), "first")
		assert.NotContains(t, g.Err().Error(), "second")
	})
	t.Run("nil error is ignored", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		assert.Same(t, g, g.fail(STAGE_VALIDATE, "n", nil))
		assert.NoError(t, g.Err())
	})
	t.Run("a poisoned graph keeps the poison", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.poison = ErrGraphPoisoned
		g.fail(STAGE_VALIDATE, "n", errors.New("late"))
		assert.Nil(t, g.err)
	})
}

func TestGraph_StartPlanned(t *testing.T) {
	t.Run("opens a planned region", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		assert.Same(t, g, g.StartPlanned())
		assert.True(t, g.cur.planned)
	})
	t.Run("discards ops that were pending", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.add("old", rms(1))
		g.StartPlanned()
		assert.Empty(t, g.cur.ops)
	})
	t.Run("poisoned graph does not open a region", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.poison = ErrGraphPoisoned
		g.StartPlanned()
		assert.False(t, g.cur.planned)
	})
	t.Run("latched error leaves the region alone", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.add("keep", rms(1))
		g.fail(STAGE_VALIDATE, "x", errors.New("e"))
		g.StartPlanned()
		assert.False(t, g.cur.planned)
		assert.Len(t, g.cur.ops, 1)
	})
}

func TestGraph_Rewind(t *testing.T) {
	t.Run("replays the same region from the cache", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		g.StartPlanned().add("a", rms(256)).add("b", rms(512))
		for i := 0; i < 4; i++ {
			require.NoError(t, g.Rewind().ExecutePlanned(), "iteration %d", i)
		}
		assert.Equal(t, 1, f.compiled, "compiled more than once")
		assert.Equal(t, 4, f.replays)
		assert.Equal(t, 0, f.direct)
	})
	t.Run("is a no-op while ops are pending", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		g.StartPlanned().add("a", rms(64))
		require.NoError(t, g.Rewind().ExecutePlanned())
		assert.Equal(t, 1, f.replays)
	})
	t.Run("without history latches an error", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		err := g.Rewind().ExecutePlanned()
		require.Error(t, err)
		assert.ErrorContains(t, err, "no region to rewind")
	})
	t.Run("poisoned graph is untouched", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.poison = ErrGraphPoisoned
		assert.Same(t, g, g.Rewind())
		assert.Empty(t, g.cur.ops)
	})
	t.Run("restores the planned flag of the last region", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecutePlanned())
		g.Rewind()
		assert.True(t, g.cur.planned)
		assert.Len(t, g.cur.ops, 1)
	})
}

func TestGraph_ExecutePlanned(t *testing.T) {
	t.Run("replays once", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecutePlanned())
		assert.Equal(t, []int{1}, f.replayTimes)
	})
	t.Run("default policy finishes the work", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecutePlanned())
		require.Len(t, f.policies, 1)
		assert.Equal(t, FinishedPolicy, f.policies[0])
	})
	t.Run("re-executing a consumed region is an error until rewound", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecutePlanned())

		err := g.ExecutePlanned()
		require.Error(t, err, "re-executing a consumed region must not report success")
		var oe *OpError
		require.True(t, errors.As(err, &oe))
		assert.Equal(t, STAGE_VALIDATE, oe.Stage)
		assert.Equal(t, 1, f.replays, "nothing more should have been dispatched")

		require.NoError(t, g.Rewind().ExecutePlanned())
		assert.Equal(t, 2, f.replays)
	})
}

func TestGraph_ExecuteFor(t *testing.T) {
	t.Run("planned region compiles once and replays", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		require.NoError(t, g.StartPlanned().add("a", rms(256)).add("b", rms(256)).ExecuteFor(8))
		assert.Equal(t, 1, f.compiled)
		assert.Equal(t, []int{8}, f.replayTimes)

		require.NoError(t, g.StartPlanned().add("a", rms(256)).add("b", rms(256)).ExecuteFor(2))
		assert.Equal(t, 1, f.compiled, "identical region should reuse the compiled executable")

		require.NoError(t, g.StartPlanned().add("a", rms(512)).ExecutePlanned())
		assert.Equal(t, 2, f.compiled, "a different shape must recompile")
	})
	t.Run("non-positive count is rejected", func(t *testing.T) {
		for _, n := range []int{0, -1} {
			g := NewGraph(&fakeExec{}, nil)
			err := g.StartPlanned().add("a", rms(64)).ExecuteFor(n)
			require.Error(t, err)
			assert.ErrorContains(t, err, "times must be >= 1")
		}
	})
	t.Run("a chained policy reaches the executor", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		g.Policy = ChainedPolicy(16)
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecuteFor(3))
		require.Len(t, f.policies, 1)
		assert.Equal(t, ReplayPolicy{CommitEvery: 16}, f.policies[0])
	})
}

func TestGraph_ExecuteForEach(t *testing.T) {
	t.Run("runs the hook once per iteration", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		var seen []int
		require.NoError(t, g.StartPlanned().add("a", rms(32)).
			ExecuteForEach(4, func(i int, _ Executable) error { seen = append(seen, i); return nil }))
		assert.Equal(t, []int{0, 1, 2, 3}, seen)
	})
	t.Run("hook receives the compiled executable", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		var got Executable
		require.NoError(t, g.StartPlanned().add("a", rms(32)).
			ExecuteForEach(1, func(_ int, e Executable) error { got = e; return nil }))
		assert.NotNil(t, got)
	})
	t.Run("hook error poisons the graph", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		boom := errors.New("hook failed")
		err := g.StartPlanned().add("a", rms(32)).
			ExecuteForEach(3, func(int, Executable) error { return boom })
		assert.ErrorIs(t, err, boom)
		assert.ErrorIs(t, g.Err(), ErrGraphPoisoned)
	})
	t.Run("fallback path passes a nil executable to the hook", func(t *testing.T) {
		f := &fakeExec{compileErr: ErrBatchUnsupported}
		g := NewGraph(f, nil)
		var execs []Executable
		require.NoError(t, g.StartPlanned().add("a", rms(32)).
			ExecuteForEach(2, func(_ int, e Executable) error { execs = append(execs, e); return nil }))
		assert.Equal(t, []Executable{nil, nil}, execs)
	})
}

func TestGraph_ExecuteSingle(t *testing.T) {
	t.Run("runs directly without compiling", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		require.NoError(t, g.add("one", rms(64)).ExecuteSingle())
		assert.Equal(t, 0, f.compiled)
		assert.Equal(t, 1, f.direct)
		assert.Equal(t, 0, f.replays)
	})
	t.Run("ignores the planned flag of the region", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		require.NoError(t, g.StartPlanned().add("one", rms(64)).ExecuteSingle())
		assert.Equal(t, 0, f.compiled)
		assert.Equal(t, 1, f.direct)
	})
	t.Run("empty region is a validation error", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		err := g.ExecuteSingle()
		var oe *OpError
		require.True(t, errors.As(err, &oe))
		assert.Equal(t, STAGE_VALIDATE, oe.Stage)
		assert.ErrorContains(t, err, "region is empty")
	})
	t.Run("execution failure poisons until Reset", func(t *testing.T) {
		f := &fakeExec{directErr: errors.New("dispatch blew up")}
		g := NewGraph(f, nil)
		require.Error(t, g.add("a", rms(64)).ExecuteSingle())

		err := g.add("b", rms(64)).ExecuteSingle()
		require.ErrorIs(t, err, ErrGraphPoisoned, "a poisoned graph must refuse further work")

		g.Reset()
		f.directErr = nil
		assert.NoError(t, g.add("c", rms(64)).ExecuteSingle())
	})
}

func TestGraph_run(t *testing.T) {
	t.Run("a latched error surfaces once, first error wins, and does not reach the backend", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		g.fail(STAGE_VALIDATE, "bad", errors.New("first"))
		g.fail(STAGE_VALIDATE, "worse", errors.New("second"))
		g.add("after", rms(64))

		err := g.ExecutePlanned()
		require.Error(t, err)
		var oe *OpError
		require.True(t, errors.As(err, &oe), "must be an *OpError")
		assert.Equal(t, "bad", oe.Name, "the FIRST error must win")
		assert.Contains(t, err.Error(), "first")
		assert.Equal(t, 0, f.compiled, "a failed chain must not reach the backend")

		assert.NoError(t, g.Err(), "the latch is cleared by the terminal call")
		assert.NoError(t, g.add("ok", rms(64)).ExecuteSingle())
	})
	t.Run("falls back to direct execution when batching is unsupported", func(t *testing.T) {
		f := &fakeExec{compileErr: ErrBatchUnsupported}
		g := NewGraph(f, nil)
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecuteFor(3))
		assert.Equal(t, 0, f.replays, "must not replay when compilation is unsupported")
		assert.Equal(t, 3, f.direct, "must run the region directly, once per iteration")
	})
	t.Run("fallback execution failure poisons", func(t *testing.T) {
		f := &fakeExec{compileErr: ErrBatchUnsupported, directErr: errors.New("nope")}
		g := NewGraph(f, nil)
		err := g.StartPlanned().add("a", rms(64)).ExecutePlanned()
		var oe *OpError
		require.True(t, errors.As(err, &oe))
		assert.Equal(t, STAGE_EXECUTE, oe.Stage)
		assert.ErrorIs(t, g.Err(), ErrGraphPoisoned)
	})
	t.Run("other compile errors fail the call but do not poison", func(t *testing.T) {
		f := &fakeExec{compileErr: errors.New("shader exploded")}
		g := NewGraph(f, nil)
		err := g.StartPlanned().add("a", rms(64)).ExecutePlanned()
		var oe *OpError
		require.True(t, errors.As(err, &oe))
		assert.Equal(t, STAGE_COMPILE, oe.Stage)
		assert.NoError(t, g.Err())
		assert.Empty(t, g.cur.ops, "the failed region is dropped")
	})
	t.Run("replay failure poisons with an execute-stage error", func(t *testing.T) {
		boom := errors.New("gpu hung")
		f := &fakeExec{replayErr: boom}
		g := NewGraph(f, nil)
		err := g.StartPlanned().add("a", rms(64)).ExecutePlanned()
		var oe *OpError
		require.True(t, errors.As(err, &oe))
		assert.Equal(t, STAGE_EXECUTE, oe.Stage)
		assert.ErrorIs(t, err, boom)

		err = g.StartPlanned().add("b", rms(64)).ExecutePlanned()
		assert.ErrorIs(t, err, ErrGraphPoisoned)
		assert.Equal(t, 1, f.replays, "a poisoned graph must not dispatch")
	})
	t.Run("a backend that reports batching unsupported at replay is not poisoned", func(t *testing.T) {
		f := &fakeExec{replayErr: ErrBatchUnsupported}
		g := NewGraph(f, nil)
		err := g.StartPlanned().add("a", rms(64)).ExecutePlanned()
		assert.ErrorIs(t, err, ErrBatchUnsupported)
		assert.NoError(t, g.Err())
	})
	t.Run("an empty region is rejected", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		err := g.StartPlanned().ExecutePlanned()
		assert.ErrorContains(t, err, "region is empty")
	})
	t.Run("a successful run consumes the region", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecutePlanned())
		assert.Empty(t, g.cur.ops)
	})
}

func TestGraph_done(t *testing.T) {
	t.Run("closes the region and keeps the execution mode for the next", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.StartPlanned().add("a", rms(1)).add("b", rms(2))
		g.done()
		assert.True(t, g.hasLast)
		assert.Len(t, g.last.ops, 2)
		assert.True(t, g.last.planned)
		assert.Empty(t, g.cur.ops)
		assert.True(t, g.cur.planned, "the next region keeps the execution mode")

		g2 := NewGraph(&fakeExec{}, nil)
		g2.add("x", rms(1))
		g2.done()
		assert.False(t, g2.cur.planned)
	})
}

func TestGraph_program(t *testing.T) {
	g := NewGraph(&fakeExec{}, nil)
	t.Run("a single prebuilt program is returned as is", func(t *testing.T) {
		p := buildProg(t, 256)
		got, err := g.program([]graphOp{{name: "p", prog: p}})
		require.NoError(t, err)
		assert.Same(t, p, got)
	})
	t.Run("raw ops are concatenated in order", func(t *testing.T) {
		got, err := g.program([]graphOp{{name: "a", op: rms(1)}, {name: "b", op: rms(2)}})
		require.NoError(t, err)
		require.Equal(t, 2, got.Len())
		assert.Equal(t, int32(1), got.Ops()[0].DimM)
		assert.Equal(t, int32(2), got.Ops()[1].DimM)
	})
	t.Run("programs and raw ops can be mixed", func(t *testing.T) {
		p := buildProg(t, 256)
		got, err := g.program([]graphOp{{name: "a", op: rms(7)}, {name: "p", prog: p}})
		require.NoError(t, err)
		assert.Equal(t, 1+p.Len(), got.Len())
		assert.Equal(t, int32(7), got.Ops()[0].DimM)
	})
}

func TestGraph_compiled(t *testing.T) {
	ops := func(dim int) []graphOp { return []graphOp{{name: "a", op: rms(dim)}} }
	prog := buildProg(t, 64)

	t.Run("a second call with the same key hits the cache", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		e1, err := g.compiled(ops(64), prog)
		require.NoError(t, err)
		e2, err := g.compiled(ops(64), prog)
		require.NoError(t, err)
		assert.Same(t, e1, e2)
		assert.Equal(t, 1, f.compiled)
		assert.Len(t, g.cacheOrder, 1)
	})
	t.Run("rebinding invalidates and releases the stale executable", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		g.Bind(compile.PlannedBuffers{ActPool: &fakeBuf{id: 1}})
		_, err := g.compiled(ops(64), prog)
		require.NoError(t, err)

		g.Bind(compile.PlannedBuffers{ActPool: &fakeBuf{id: 2}})
		_, err = g.compiled(ops(64), prog)
		require.NoError(t, err)
		assert.Equal(t, 2, f.compiled, "a rebind must not reuse a region compiled against the old buffers")
		assert.Equal(t, 1, f.exes[0].released, "the stale executable must be released")
		assert.Equal(t, 0, f.exes[1].released)
		assert.Len(t, g.cacheOrder, 1, "the key must not be listed twice")
	})
	t.Run("batch unsupported is returned unwrapped and not cached", func(t *testing.T) {
		g := NewGraph(&fakeExec{compileErr: ErrBatchUnsupported}, nil)
		_, err := g.compiled(ops(64), prog)
		assert.Equal(t, ErrBatchUnsupported, err)
		assert.Equal(t, 0, g.CacheLen())
	})
	t.Run("other errors are wrapped as compile-stage OpErrors", func(t *testing.T) {
		boom := errors.New("bad shader")
		g := NewGraph(&fakeExec{compileErr: boom}, nil)
		_, err := g.compiled(ops(64), prog)
		var oe *OpError
		require.True(t, errors.As(err, &oe))
		assert.Equal(t, STAGE_COMPILE, oe.Stage)
		assert.ErrorIs(t, err, boom)
		assert.Equal(t, 0, g.CacheLen())
	})
	t.Run("the cache is bounded by CacheLimit", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		g.CacheLimit = 4
		for i := 0; i < 40; i++ {
			p := buildProg(t, 256+i)
			require.NoError(t, g.StartPlanned().AddProgram("p", p).ExecutePlanned())
		}
		assert.LessOrEqual(t, g.CacheLen(), 4)
		assert.LessOrEqual(t, len(g.cacheOrder), 4)
		assert.Empty(t, g.cur.ops, "executed regions must not stay pending")
		released := 0
		for _, e := range f.exes {
			released += e.released
		}
		assert.Equal(t, 36, released, "every evicted executable is released exactly once")
	})
	t.Run("cached entries anchor their programs", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		p := buildProg(t, 64)
		in := []graphOp{{name: "p", prog: p}}
		_, err := g.compiled(in, p)
		require.NoError(t, err)
		for _, e := range g.cache {
			require.Len(t, e.ops, 1)
			assert.Same(t, p, e.ops[0].prog)
		}
	})
}

func TestGraph_retire(t *testing.T) {
	g := NewGraph(&fakeExec{}, nil)
	t.Run("nil entry", func(t *testing.T) {
		assert.NotPanics(t, func() { g.retire(nil) })
	})
	t.Run("entry without executable", func(t *testing.T) {
		assert.NotPanics(t, func() { g.retire(&cachedRegion{}) })
	})
	t.Run("releases exactly once and drops the handle", func(t *testing.T) {
		exe := &fakeExe{}
		e := &cachedRegion{exe: exe}
		g.retire(e)
		g.retire(e)
		assert.Equal(t, 1, exe.released)
		assert.Nil(t, e.exe)
	})
}

func TestGraph_forget(t *testing.T) {
	t.Run("removes the key and keeps the order of the rest", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.cacheOrder = []string{"a", "b", "c"}
		g.forget("b")
		assert.Equal(t, []string{"a", "c"}, g.cacheOrder)
	})
	t.Run("removes the first and the last key", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.cacheOrder = []string{"a", "b", "c"}
		g.forget("a")
		g.forget("c")
		assert.Equal(t, []string{"b"}, g.cacheOrder)
	})
	t.Run("unknown key is a no-op", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.cacheOrder = []string{"a"}
		g.forget("zzz")
		assert.Equal(t, []string{"a"}, g.cacheOrder)
	})
}

func TestGraph_evict(t *testing.T) {
	fill := func(g *Graph, keys ...string) map[string]*fakeExe {
		exes := map[string]*fakeExe{}
		for _, k := range keys {
			e := &fakeExe{}
			exes[k] = e
			g.cache[k] = &cachedRegion{exe: e}
			g.cacheOrder = append(g.cacheOrder, k)
		}
		return exes
	}
	t.Run("drops the oldest entries beyond the limit", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.CacheLimit = 2
		exes := fill(g, "a", "b", "c", "d")
		g.evict("d")
		assert.Equal(t, []string{"c", "d"}, g.cacheOrder)
		assert.Len(t, g.cache, 2)
		assert.Equal(t, 1, exes["a"].released)
		assert.Equal(t, 1, exes["b"].released)
		assert.Equal(t, 0, exes["c"].released)
		assert.Equal(t, 0, exes["d"].released)
	})
	t.Run("never evicts the entry just inserted", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.CacheLimit = 2
		exes := fill(g, "a", "b", "c")
		g.evict("a")
		assert.Contains(t, g.cache, "a")
		assert.Equal(t, 0, exes["a"].released)
		assert.Equal(t, 1, exes["b"].released)
		assert.Len(t, g.cacheOrder, 2)
	})
	t.Run("zero and negative limits use the default", func(t *testing.T) {
		for _, limit := range []int{0, -5} {
			g := NewGraph(&fakeExec{}, nil)
			g.CacheLimit = limit
			var keys []string
			for i := 0; i < DEFAULT_CACHE_LIMIT+3; i++ {
				keys = append(keys, strings.Repeat("k", i+1))
			}
			fill(g, keys...)
			g.evict(keys[len(keys)-1])
			assert.Len(t, g.cache, DEFAULT_CACHE_LIMIT)
			assert.Len(t, g.cacheOrder, DEFAULT_CACHE_LIMIT)
		}
	})
	t.Run("under the limit nothing is evicted", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		exes := fill(g, "a", "b")
		g.evict("b")
		assert.Len(t, g.cache, 2)
		assert.Equal(t, 0, exes["a"].released)
	})
}

func TestRegionKey(t *testing.T) {
	base := func() []graphOp { return []graphOp{{name: "a", op: rms(64)}} }

	t.Run("identical ops give identical keys, names are irrelevant", func(t *testing.T) {
		a := base()
		b := []graphOp{{name: "renamed", op: rms(64)}}
		assert.Equal(t, regionKey(a), regionKey(b))
	})
	t.Run("key encodes the op count", func(t *testing.T) {
		two := append(base(), base()...)
		assert.True(t, strings.HasSuffix(regionKey(two), "/2"))
		assert.NotEqual(t, regionKey(base()), regionKey(two))
	})
	t.Run("every addressed field changes the key", func(t *testing.T) {
		mutations := map[string]func(*program.VMMicroOp){
			"OpCode":      func(o *program.VMMicroOp) { o.OpCode++ },
			"InAOffset":   func(o *program.VMMicroOp) { o.InAOffset++ },
			"InBOffset":   func(o *program.VMMicroOp) { o.InBOffset++ },
			"OutOffset":   func(o *program.VMMicroOp) { o.OutOffset++ },
			"AuxOffset":   func(o *program.VMMicroOp) { o.AuxOffset++ },
			"IndexOffset": func(o *program.VMMicroOp) { o.IndexOffset++ },
			"DimM":        func(o *program.VMMicroOp) { o.DimM++ },
			"DimN":        func(o *program.VMMicroOp) { o.DimN++ },
			"DimK":        func(o *program.VMMicroOp) { o.DimK++ },
			"Flags":       func(o *program.VMMicroOp) { o.Flags++ },
			"Pad0":        func(o *program.VMMicroOp) { o.Pad[0]++ },
		}
		want := regionKey(base())
		for name, mutate := range mutations {
			ops := base()
			mutate(&ops[0].op)
			assert.NotEqualf(t, want, regionKey(ops), "changing %s must change the key", name)
		}
	})
	t.Run("scalar parameters change the key", func(t *testing.T) {
		// Ops differing only in a baked-in constant must not share a cache key.
		ops := base()
		ops[0].op.ScalarParam1 *= 2
		assert.NotEqual(t, regionKey(base()), regionKey(ops))
	})
	t.Run("a single prebuilt program is keyed by identity", func(t *testing.T) {
		p1, p2 := buildProg(t, 64), buildProg(t, 64)
		k1 := regionKey([]graphOp{{prog: p1}})
		assert.True(t, strings.HasPrefix(k1, "prog:"))
		assert.Equal(t, k1, regionKey([]graphOp{{prog: p1}}))
		assert.NotEqual(t, k1, regionKey([]graphOp{{prog: p2}}), "distinct programs must not collide")
	})
	t.Run("multiple programs hash by identity and length", func(t *testing.T) {
		p1, p2 := buildProg(t, 64), buildProg(t, 64)
		k := regionKey([]graphOp{{prog: p1}, {prog: p2}})
		assert.Equal(t, k, regionKey([]graphOp{{prog: p1}, {prog: p2}}))
		assert.NotEqual(t, k, regionKey([]graphOp{{prog: p2}, {prog: p1}}), "order matters")
		assert.NotEqual(t, k, regionKey([]graphOp{{prog: p1}}))
	})
	t.Run("a program differs from raw ops", func(t *testing.T) {
		p := buildProg(t, 64)
		assert.NotEqual(t, regionKey([]graphOp{{prog: p}}), regionKey(base()))
	})
}

func TestFnv1a_addU64(t *testing.T) {
	const basis = 14695981039346656037
	t.Run("matches the standard library over the eight little-endian bytes", func(t *testing.T) {
		for _, v := range []uint64{0, 1, 0x61, 0xdeadbeefcafebabe, ^uint64(0)} {
			ref := fnv.New64a()
			_, _ = ref.Write([]byte{byte(v), byte(v >> 8), byte(v >> 16), byte(v >> 24),
				byte(v >> 32), byte(v >> 40), byte(v >> 48), byte(v >> 56)})
			assert.Equalf(t, ref.Sum64(), uint64(fnv1a(basis).addU64(v)), "value %#x", v)
		}
	})
	t.Run("is order sensitive", func(t *testing.T) {
		h := fnv1a(basis)
		assert.NotEqual(t, h.addU64(1).addU64(2), h.addU64(2).addU64(1))
	})
}

func TestFnv1a_addU32(t *testing.T) {
	t.Run("hashes a word as its zero-extended 64-bit form", func(t *testing.T) {
		const basis = 14695981039346656037
		h := fnv1a(basis)
		assert.Equal(t, h.addU64(7), h.addU32(7), "a 32-bit value hashes as its zero-extended 64-bit form")
		assert.Equal(t, h.addU64(0xffffffff), h.addU32(0xffffffff))
		assert.NotEqual(t, h.addU32(1), h.addU32(2))
	})
}

func TestGraph_Close(t *testing.T) {
	t.Run("releases every cached executable and empties the cache", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		for i := 1; i <= 3; i++ {
			require.NoError(t, g.StartPlanned().add("a", rms(64*i)).ExecutePlanned())
		}
		require.NoError(t, g.Close())
		assert.Equal(t, 0, g.CacheLen())
		assert.Empty(t, g.cacheOrder)
		for _, e := range f.exes {
			assert.Equal(t, 1, e.released)
		}
	})
	t.Run("reports ops that were never executed", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.add("forgotten", rms(64))
		err := g.Close()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "never executed")
		assert.Contains(t, err.Error(), "1 op")
	})
	t.Run("closing twice is fine", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		require.NoError(t, g.Close())
		assert.NoError(t, g.Close())
	})
}

func TestGraph_finish(t *testing.T) {
	t.Run("returns the error it is given and clears the region", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.add("a", rms(1))
		g.fail(STAGE_VALIDATE, "x", errors.New("e"))
		boom := errors.New("boom")
		assert.Equal(t, boom, g.finish(boom))
		assert.NoError(t, g.Err())
		assert.Empty(t, g.cur.ops)
		assert.Nil(t, g.finish(nil))
	})
}

func TestGraph_poisonWith(t *testing.T) {
	t.Run("an ordinary error poisons and is returned as is", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		boom := errors.New("boom")
		assert.Equal(t, boom, g.poisonWith(boom))
		require.ErrorIs(t, g.Err(), ErrGraphPoisoned)
		assert.ErrorContains(t, g.Err(), "boom")
	})
	t.Run("capability errors do not poison", func(t *testing.T) {
		for _, e := range []error{ErrBatchUnsupported, ErrOpUnsupported} {
			g := NewGraph(&fakeExec{}, nil)
			assert.ErrorIs(t, g.poisonWith(e), e)
			assert.NoError(t, g.Err())
		}
	})
	t.Run("wrapped capability errors do not poison", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		w := &OpError{Stage: STAGE_EXECUTE, Err: ErrOpUnsupported}
		assert.Error(t, g.poisonWith(w))
		assert.NoError(t, g.Err())
	})
}

func TestGraph_AddProgram(t *testing.T) {
	t.Run("nil program errors", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		err := g.AddProgram("p", nil).Err()
		require.Error(t, err)
		assert.ErrorContains(t, err, "nil program")
	})
	t.Run("empty program errors", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		empty, err := program.NewProgramBuilder().Build()
		require.NoError(t, err)
		err = g.AddProgram("p", empty).Err()
		require.Error(t, err)
		assert.ErrorContains(t, err, "empty program")
	})
	t.Run("a poisoned graph does not add", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.poison = ErrGraphPoisoned
		g.AddProgram("p", buildProg(t, 256))
		assert.Empty(t, g.cur.ops)
	})
	t.Run("a latched error stops further adds", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		g.fail(STAGE_VALIDATE, "x", errors.New("e"))
		g.AddProgram("p", buildProg(t, 256))
		assert.Empty(t, g.cur.ops)
	})
	t.Run("a program occupies one region entry and is not copied", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		prog, err := program.NewProgramBuilder().RMSNorm(0, 1024, 2048, 256, 1e-5, 0).
			SiLU(0, 512, 256).Halt().Build()
		require.NoError(t, err)
		require.Greater(t, prog.Len(), 1)

		g.StartPlanned().AddProgram("layer", prog)
		require.Len(t, g.cur.ops, 1, "a program must occupy one region entry, not one per op")
		assert.Same(t, prog, g.cur.ops[0].prog)
		require.NoError(t, g.ExecutePlanned())

		require.NoError(t, g.StartPlanned().AddProgram("layer", prog).ExecutePlanned())
		assert.Equal(t, 1, f.compiled, "the same program must hit the cache")
	})
	t.Run("several programs in one region compile once", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		p1, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
		require.NoError(t, err)
		p2, err := program.NewProgramBuilder().SiLU(0, 512, 256).Build()
		require.NoError(t, err)

		require.NoError(t, g.StartPlanned().AddProgram("a", p1).AddProgram("b", p2).ExecutePlanned())
		assert.Equal(t, 1, f.compiled)
	})
}

func TestGraph_Materialize(t *testing.T) {
	t.Run("succeeds, binds the pools into the given buffers", func(t *testing.T) {
		g, _, _ := newMaterializedGraph(t)
		require.NotNil(t, g.pool)
		require.NotNil(t, g.packed)
		assert.Equal(t, g.pool, g.bufs.ActPool)
		assert.Equal(t, g.packed, g.bufs.Weights)
		assert.GreaterOrEqual(t, g.pool.Size(), int64(g.Plan.TotalFloats())*4)
	})
	t.Run("other buffers in extra are kept", func(t *testing.T) {
		d := newCPUDriver(t)
		w, err := d.Alloc(64)
		require.NoError(t, err)
		kv, err := d.Alloc(64)
		require.NoError(t, err)
		g := NewGraph(&fakeExec{}, nil)
		g.Plan.Touch(g.Plan.Tensor("t", 4))
		_, err = g.Weights.Add("w", w)
		require.NoError(t, err)
		require.NoError(t, g.Materialize(d, compile.PlannedBuffers{KV: kv}))
		assert.Equal(t, kv, g.bufs.KV)
	})
	t.Run("planning failure is a plan-stage error", func(t *testing.T) {
		d := newCPUDriver(t)
		g := NewGraph(&fakeExec{}, nil)
		parent := g.Plan.Tensor("p", 64)
		g.Plan.SubView("v", parent, 32, 64)
		err := g.Materialize(d, compile.PlannedBuffers{})
		var oe *OpError
		require.True(t, errors.As(err, &oe))
		assert.Equal(t, STAGE_PLAN, oe.Stage)
		assert.Nil(t, g.pool)
	})
	t.Run("weight packing failure surfaces", func(t *testing.T) {
		d := newCPUDriver(t)
		g := NewGraph(&fakeExec{}, nil)
		g.Weights = &WeightPacker{}
		err := g.Materialize(d, compile.PlannedBuffers{})
		var oe *OpError
		require.True(t, errors.As(err, &oe))
		assert.Equal(t, STAGE_PLAN, oe.Stage)
	})
	t.Run("activation pool allocation failure frees the weights", func(t *testing.T) {
		d := &flakyDriver{GPUDriver: newCPUDriver(t), failAlloc: 2}
		w, err := d.GPUDriver.Alloc(64)
		require.NoError(t, err)
		g := NewGraph(&fakeExec{}, nil)
		g.Plan.Touch(g.Plan.Tensor("t", 4))
		_, err = g.Weights.Add("w", w)
		require.NoError(t, err)

		err = g.Materialize(d, compile.PlannedBuffers{})
		require.Error(t, err)
		assert.ErrorContains(t, err, "activation pool")
		assert.Equal(t, 1, d.frees, "the packed weights must be released")
		assert.Nil(t, g.pool)
	})
	t.Run("zeroing the activation pool failure frees both pools", func(t *testing.T) {
		d := &flakyDriver{GPUDriver: newCPUDriver(t), failCopy: 2}
		w, err := d.GPUDriver.Alloc(64)
		require.NoError(t, err)
		g := NewGraph(&fakeExec{}, nil)
		g.Plan.Touch(g.Plan.Tensor("t", 4))
		_, err = g.Weights.Add("w", w)
		require.NoError(t, err)

		err = g.Materialize(d, compile.PlannedBuffers{})
		require.Error(t, err)
		assert.ErrorContains(t, err, "zero activation pool")
		assert.Equal(t, 2, d.frees)
		assert.Nil(t, g.pool)
		assert.Nil(t, g.packed)
	})
}

func TestGraph_Stage(t *testing.T) {
	t.Run("before Materialize errors", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		assert.ErrorContains(t, g.Stage(newCPUDriver(t), 0, []float32{1}), "before Materialize")
	})
	t.Run("empty data is a no-op", func(t *testing.T) {
		g, d, id := newMaterializedGraph(t)
		assert.NoError(t, g.Stage(d, id, nil))
	})
	t.Run("uploads into the planned offset", func(t *testing.T) {
		g, d, id := newMaterializedGraph(t)
		want := []float32{1, 2, 3, 4}
		require.NoError(t, g.Stage(d, id, want))
		got := make([]byte, 16)
		require.NoError(t, d.MemcpyD2H(got, g.View(id, 4)))
		assert.Equal(t, float32Bytes(want), got)
	})
	t.Run("a driver failure surfaces", func(t *testing.T) {
		g, d, id := newMaterializedGraph(t)
		assert.Error(t, g.Stage(memcpyFailDriver{d}, id, []float32{1}))
	})
}

func TestGraph_StageDevice(t *testing.T) {
	t.Run("before Materialize errors", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		assert.ErrorContains(t, g.StageDevice(newCPUDriver(t), 0, nil, 4), "before Materialize")
	})
	t.Run("copies device to device", func(t *testing.T) {
		g, d, id := newMaterializedGraph(t)
		src, err := d.Alloc(16)
		require.NoError(t, err)
		require.NoError(t, d.MemcpyH2D(src, float32Bytes([]float32{5, 6, 7, 8})))

		require.NoError(t, g.StageDevice(d, id, src, 4))
		got := make([]byte, 16)
		require.NoError(t, d.MemcpyD2H(got, g.View(id, 4)))
		assert.Equal(t, float32Bytes([]float32{5, 6, 7, 8}), got)
	})
	t.Run("a foreign source pointer errors", func(t *testing.T) {
		g, d, id := newMaterializedGraph(t)
		assert.Error(t, g.StageDevice(d, id, &fakePtr{addr: 0x1, size: 16}, 4))
	})
}

func TestGraph_View(t *testing.T) {
	t.Run("before Materialize returns nil", func(t *testing.T) {
		g := NewGraph(&fakeExec{}, nil)
		assert.Nil(t, g.View(0, 4))
	})
	t.Run("after Materialize returns a sized view into the pool", func(t *testing.T) {
		g, _, id := newMaterializedGraph(t)
		v := g.View(id, 4)
		require.NotNil(t, v)
		assert.EqualValues(t, 16, v.Size())
	})
}

func TestGraph_ReleasePools(t *testing.T) {
	t.Run("frees both pools once and clears them", func(t *testing.T) {
		g, d, id := newMaterializedGraph(t)
		fd := &flakyDriver{GPUDriver: d}
		g.ReleasePools(fd)
		assert.Nil(t, g.pool)
		assert.Nil(t, g.packed)
		assert.Equal(t, 2, fd.frees)
		assert.Nil(t, g.View(id, 4))
		assert.NotPanics(t, func() { g.ReleasePools(fd) }, "releasing twice must not panic")
		assert.Equal(t, 2, fd.frees, "the second release frees nothing")
	})
	t.Run("a never-materialized graph frees nothing", func(t *testing.T) {
		fd := &flakyDriver{GPUDriver: newCPUDriver(t)}
		NewGraph(&fakeExec{}, nil).ReleasePools(fd)
		assert.Equal(t, 0, fd.frees)
	})
	t.Run("also closes the compiled cache", func(t *testing.T) {
		f := &fakeExec{}
		g := NewGraph(f, nil)
		require.NoError(t, g.StartPlanned().add("a", rms(64)).ExecutePlanned())
		g.ReleasePools(&flakyDriver{GPUDriver: newCPUDriver(t)})
		assert.Equal(t, 0, g.CacheLen())
		assert.Equal(t, 1, f.exes[0].released)
	})
}

func TestFloat32Bytes(t *testing.T) {
	t.Run("nil and empty give nil", func(t *testing.T) {
		assert.Nil(t, float32Bytes(nil))
		assert.Nil(t, float32Bytes([]float32{}))
	})
	t.Run("four bytes per float, little-endian IEEE", func(t *testing.T) {
		got := float32Bytes([]float32{1, 2})
		assert.Equal(t, []byte{0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40}, got)
	})
	t.Run("aliases the source memory", func(t *testing.T) {
		src := []float32{1}
		b := float32Bytes(src)
		b[2], b[3] = 0, 0x40
		assert.Equal(t, float32(2), src[0])
	})
}

// add appends one micro-op to the region being assembled, unless the build has
// already failed.
func (g *Graph) add(name string, op program.VMMicroOp) *Graph {
	if g.err != nil || g.poison != nil {
		return g
	}
	g.cur.ops = append(g.cur.ops, graphOp{name: name, op: op})
	return g
}
