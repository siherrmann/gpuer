package graph

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/compile"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

const (
	STAGE_VALIDATE      ErrStage = "validate" // the op itself was rejected
	STAGE_PLAN          ErrStage = "plan"     // the tensor plan or the pools could not be built
	STAGE_COMPILE       ErrStage = "compile"  // the region could not be compiled into a command buffer
	STAGE_EXECUTE       ErrStage = "execute"  // the compiled region failed while running
	DEFAULT_CACHE_LIMIT          = 8          // compiled regions a graph keeps when CacheLimit is unset
)

// Graph is the single source of truth for both building and running work.
//
// Ops are appended fluently and grouped into REGIONS. A region opened with
// StartPlanned is compiled once and replayed; ops added outside one execute
// immediately. Either way the ops, the memory plan and the weights are the same
// objects, so there is no second code path that can drift from this one — which
// is what previously produced the same operation being lowered two different
// ways (an eager MathEngine method and an ICB compiler case disagreeing about a
// bias buffer or a dispatch grid).
//
//	err := g.StartPlanned().
//	    Conv2D(...).
//	    GroupNorm(...).
//	    ExecuteFor(steps)
//
// ERRORS. Op methods never return an error; they latch the FIRST one and become
// no-ops afterwards, so a chain cannot compound a failure into nonsense. The
// latched error surfaces from the terminal Execute* call and is cleared there.
// Later errors are almost always consequences of the first, which is why the
// first is the one reported.
//
// Graph is not safe for concurrent use; use one per stream.

// Stage says where in the pipeline an error happened, which is most of the
// information needed to act on it.
type ErrStage string

// OpError locates a failure precisely. With programs of a thousand ops, the op
// NAME is what makes a failure actionable rather than a hunt.
type OpError struct {
	Index int
	Name  string
	Stage ErrStage
	Err   error
}

func (e *OpError) Error() string {
	if e.Name == "" {
		return fmt.Sprintf("graph: op %d: %s: %v", e.Index, e.Stage, e.Err)
	}
	return fmt.Sprintf("graph: op %d (%s): %s: %v", e.Index, e.Name, e.Stage, e.Err)
}
func (e *OpError) Unwrap() error { return e.Err }

// Capability sentinels. Backends signal what they cannot do with these rather
// than by returning nil, so callers can fall back with errors.Is instead of
// knowing which backend they are on.
var (
	// ErrBatchUnsupported: the backend has no pre-encoded replay primitive, so
	// a planned region must be executed one dispatch at a time. It is the
	// backend package's sentinel, re-exported here, so a driver reporting it
	// and a Graph testing for it agree on one identity.
	ErrBatchUnsupported = backend.ErrBatchUnsupported
	// ErrOpUnsupported: the backend has no implementation for this op.
	ErrOpUnsupported = errors.New("graph: backend does not implement this op")
	// ErrGraphPoisoned: a region failed part-way, so buffers hold partially
	// written state. Reset() is required before the graph can be used again --
	// continuing on half-computed data is how a wrong result looks plausible.
	ErrGraphPoisoned = errors.New("graph: poisoned by an earlier failure; call Reset")
)

// Executor is what a platform implements. It is deliberately small: the op
// vocabulary, the memory plan and the region logic are platform-neutral and
// live in Graph, so a new backend implements three methods rather than eighty.
type Executor interface {
	// Compile pre-encodes a program for repeated replay. It must return an
	// error wrapping ErrBatchUnsupported if the backend has no such primitive,
	// so Graph can fall back rather than the caller branching on backend.
	Compile(prog *program.KernelProgram, bufs compile.PlannedBuffers) (Executable, error)
	// Replay runs a compiled region; times > 1 replays it in place. before, when
	// non-nil, runs ahead of each iteration -- that is where per-step state (a
	// token position, a timestep) is patched without recompiling. It receives
	// the compiled region so a hook can patch constants baked INTO it; that
	// argument is nil on the fallback path, where there is no compiled form.
	Replay(exe Executable, stream backend.Stream, times int, before func(int, Executable) error, policy ReplayPolicy) error
	// RunProgram executes a program immediately without pre-encoding. Every
	// backend must implement this; it is the correctness reference Compile is
	// checked against, and the only path on backends with no batch primitive.
	RunProgram(prog *program.KernelProgram, bufs compile.PlannedBuffers, stream backend.Stream) error
}

// Executable is a backend's compiled region handle.
type Executable interface{ Release() }

// region is a run of ops with one execution mode. It OWNS its ops rather than
// indexing a shared slice: a graph that is re-fed a program per call (a model
// layer, once per token) would otherwise accumulate every region it has ever
// run for the life of the process.
type region struct {
	ops     []graphOp
	planned bool
}

// Graph accumulates ops and owns the memory plan, the packed weights and the
// compiled-region cache.
type Graph struct {
	exec   Executor
	stream backend.Stream
	bufs   compile.PlannedBuffers

	Plan    *TensorPlanner
	Weights *WeightPacker

	cur     region // the open region: ops added but not yet executed
	last    region // most recently executed region, for Rewind
	hasLast bool
	err     error
	poison  error

	mu         sync.Mutex
	cache      map[string]*cachedRegion
	cacheOrder []string
	// CacheLimit bounds the compiled-region cache. A caller that rebuilds its
	// programs per request mints a new key every time, and an unbounded cache
	// then pins one command buffer plus its constants per request for the life
	// of the process. Zero means the default.
	CacheLimit int
	// Policy says how a replayed region is submitted. The zero value is the
	// safe one (finish the work before returning); paths that chain regions
	// themselves override it -- see ReplayPolicy.
	Policy ReplayPolicy

	pool   backend.DevicePtr
	packed backend.DevicePtr
}

// DefaultCacheLimit covers every program one request has in flight at once
// (prefill, decode, and any verify or speculative variant) with room for shape
// variants.

// cachedRegion is one compiled region plus the bindings it was compiled
// against. A compiled program bakes its buffers in, so a rebind invalidates it.
type cachedRegion struct {
	exe  Executable
	bufs compile.PlannedBuffers
	// ops pins every *program.KernelProgram this region's key was derived
	// from alive for as long as the cache entry exists. regionKey keys a
	// pre-built program on its raw pointer VALUE (see regionKey's doc
	// comment, both the single-op fast path and the hashed multi-op path) --
	// if nothing else keeps that program reachable (a caller that built it
	// once and, like a streaming per-layer program, never reads the Go slice
	// again after its last dispatch), Go's GC is free to reclaim it and hand
	// the same address to a LATER, unrelated program. A stale long-lived
	// cache entry (a large CacheLimit keeping many streamed per-layer
	// regions alive well past their last real use) would then silently
	// match the new program's key and hand back someone else's compiled ICB
	// -- the wrong layer's computation, byte-identical key, worse than a
	// cache miss. This field is a pure GC anchor, never read.
	ops []graphOp
}

// ReplayPolicy says how a replayed region reaches the GPU. The defaults are the
// conservative ones; a caller that manages its own submission boundaries opts
// out explicitly, because each of these knobs exists for a failure that was
// observed rather than imagined.
type ReplayPolicy struct {
	// SyncEach commits and BLOCKS after every iteration. Required only when an
	// iteration patches host-side state that the previous iteration's dispatch
	// may still be reading -- unified memory means a host write lands
	// immediately, not through the queue, so without this the patch for step
	// i+1 can be read by step i's in-flight dispatch.
	SyncEach bool
	// CommitEvery flushes the deferred command buffer every N iterations
	// (0 = never). One command buffer for a whole multi-token decode is a
	// single uninterrupted GPU dispatch: it starves the compositor and trips
	// the watchdog on long generations, and it keeps the GPU idle for the whole
	// encode. Flushing periodically bounds that and overlaps encode with
	// execution.
	CommitEvery int
	// CommitAtEnd / SyncAtEnd finish the region before returning. Callers that
	// immediately read the output need both. Callers that chain regions and
	// commit once themselves want neither -- paying a sync per region would
	// serialise every layer of a model against the CPU.
	CommitAtEnd bool
	SyncAtEnd   bool
}

// FinishedPolicy is for callers that read the region's output as soon as it
// returns: the work is committed and awaited.
var FinishedPolicy = ReplayPolicy{CommitAtEnd: true, SyncAtEnd: true}

// ChainedPolicy replays without waiting for the GPU, committing the command
// buffer every commitEvery launches.
func ChainedPolicy(commitEvery int) ReplayPolicy {
	return ReplayPolicy{CommitEvery: commitEvery}
}

type graphOp struct {
	name string
	op   program.VMMicroOp
	// prog, when non-nil, means this entry IS an already-built program rather
	// than a single op. A model's per-layer program is a thousand ops that the
	// caller has already assembled; copying them into the graph one at a time
	// (and naming each) on every call costs more than the dispatch it prepares.
	// The region keeps the reference and the cache keys on its identity.
	prog *program.KernelProgram
}

// NewGraph starts an empty graph on an executor and a stream, with a fresh
// tensor plan, weight packer and region cache.
func NewGraph(exec Executor, stream backend.Stream) *Graph {
	return &Graph{
		exec: exec, stream: stream,
		Plan: NewTensorPlanner(), Weights: NewWeightPacker(),
		cache: map[string]*cachedRegion{}, Policy: FinishedPolicy,
	}
}

// Bind sets the buffers the compiled regions address, and is chainable.
func (g *Graph) Bind(bufs compile.PlannedBuffers) *Graph {
	g.bufs = bufs
	return g
}

// SetStream sets the stream the next run uses, and is chainable.
func (g *Graph) SetStream(stream backend.Stream) *Graph {
	g.stream = stream
	return g
}

// CacheLen is the number of compiled regions the graph holds.
func (g *Graph) CacheLen() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return len(g.cache)
}

// CacheHealthy reports whether every cached region still has its executable.
func (g *Graph) CacheHealthy() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, e := range g.cache {
		if e.exe == nil {
			return false
		}
	}
	return true
}

// Clear retires and drops every cached compiled region. Rebinding to a
// different buffer at the same logical slot already invalidates the one
// region that slot's key maps to (see cachedRegion's doc comment and
// TestGraph_RebindInvalidatesCompiledRegion) -- but a caller that instead
// FREES a buffer a cached region still references (no replacement bound at
// that slot at all, e.g. a layer moving from resident back to streamed, see
// gpuer-side ModelRunner.EvictLayer/PromoteLayer in modelrunner) has no
// per-slot key to invalidate against, since nothing rebinds there. Clear is
// the blunt, always-correct answer for exactly that case: it costs the next
// few calls a recompile, which is a one-time cost, not a per-token one.
func (g *Graph) Clear() {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, e := range g.cache {
		g.retire(e)
	}
	g.cache = make(map[string]*cachedRegion)
	g.cacheOrder = nil
}

// Err is the error that stopped the build: the poison of a failed run first,
// then the first error latched while the region was assembled.
func (g *Graph) Err() error {
	if g.poison != nil {
		return g.poison
	}
	return g.err
}

// Reset drops the latched error, the pending region and the history, so the
// next build starts from scratch.
func (g *Graph) Reset() {
	g.err, g.poison = nil, nil
	g.cur = region{}
	g.last, g.hasLast = region{}, false
}

// fail latches the first error of the build, naming the op and the stage it
// happened in.
func (g *Graph) fail(stage ErrStage, name string, err error) *Graph {
	if g.err == nil && g.poison == nil && err != nil {
		g.err = &OpError{Index: len(g.cur.ops), Name: name, Stage: stage, Err: err}
	}
	return g
}

// StartPlanned begins a region that is compiled into one command buffer and
// replayed, instead of dispatched op by op.
func (g *Graph) StartPlanned() *Graph {
	if g.err != nil || g.poison != nil {
		return g
	}
	g.cur = region{planned: true}
	return g
}

// Rewind makes the last executed region the pending one again, so it can be
// replayed without being assembled a second time.
func (g *Graph) Rewind() *Graph {
	if g.err != nil || g.poison != nil {
		return g
	}
	if len(g.cur.ops) > 0 {
		return g
	}
	if !g.hasLast {
		return g.fail(STAGE_VALIDATE, "Rewind", errors.New("no region to rewind to: none has been executed"))
	}
	g.cur = g.last
	return g
}

// ExecutePlanned compiles the pending region and replays it once.
func (g *Graph) ExecutePlanned() error { return g.ExecuteFor(1) }

// ExecuteFor compiles the pending region and replays it times times.
func (g *Graph) ExecuteFor(times int) error { return g.ExecuteForEach(times, nil) }

// ExecuteForEach replays the pending region times times, calling before with
// the iteration and the executable ahead of each launch.
func (g *Graph) ExecuteForEach(times int, before func(int, Executable) error) error {
	return g.run(true, times, before)
}

// ExecuteSingle dispatches the pending region op by op instead of compiling it.
func (g *Graph) ExecuteSingle() error { return g.run(false, 1, nil) }

func (g *Graph) run(planned bool, times int, before func(int, Executable) error) error {
	if g.poison != nil {
		return g.poison
	}
	if g.err != nil {
		return g.finish(g.err)
	}
	if times < 1 {
		return g.finish(&OpError{Stage: STAGE_VALIDATE,
			Err: fmt.Errorf("times must be >= 1, got %d", times)})
	}
	pending := g.cur.ops
	if len(pending) == 0 {
		return g.finish(&OpError{Stage: STAGE_VALIDATE,
			Err: errors.New("region is empty: add ops, or Rewind to re-execute the previous region")})
	}

	prog, err := g.program(pending)
	if err != nil {
		return g.finish(err)
	}

	runDirect := func() error {
		for i := 0; i < times; i++ {
			if before != nil {
				if berr := before(i, nil); berr != nil {
					return berr
				}
			}
			if rerr := g.exec.RunProgram(prog, g.bufs, g.stream); rerr != nil {
				return rerr
			}
		}
		return nil
	}

	if !planned {
		if rerr := runDirect(); rerr != nil {
			return g.poisonWith(&OpError{Stage: STAGE_EXECUTE, Err: rerr})
		}
		g.done()
		return nil
	}

	exe, cerr := g.compiled(pending, prog)
	if cerr != nil {
		if !errors.Is(cerr, ErrBatchUnsupported) {
			return g.finish(cerr)
		}
		if rerr := runDirect(); rerr != nil {
			return g.poisonWith(&OpError{Stage: STAGE_EXECUTE, Err: rerr})
		}
		g.done()
		return nil
	}
	if rerr := g.exec.Replay(exe, g.stream, times, before, g.Policy); rerr != nil {
		return g.poisonWith(&OpError{Stage: STAGE_EXECUTE, Err: rerr})
	}
	g.done()
	return nil
}

// done closes the pending region, keeps it as the last one and starts the next
// in the same execution mode.
func (g *Graph) done() {
	g.last, g.hasLast = g.cur, true
	g.cur = region{planned: g.cur.planned}
}

// program is the micro-op program of a region: the one program it was given, or
// the ops of every entry appended in order.
func (g *Graph) program(ops []graphOp) (*program.KernelProgram, error) {
	if len(ops) == 1 && ops[0].prog != nil {
		return ops[0].prog, nil
	}
	b := program.NewProgramBuilder()
	for _, o := range ops {
		if o.prog != nil {
			b.AppendRaw(o.prog.Ops()...)
			continue
		}
		b.AppendRaw(o.op)
	}
	prog, err := b.Build()
	if err != nil {
		return nil, &OpError{Stage: STAGE_COMPILE, Err: err}
	}
	return prog, nil
}

// compiled returns the executable of a region, compiling and caching it on the
// first sight of that op sequence.
func (g *Graph) compiled(ops []graphOp, prog *program.KernelProgram) (Executable, error) {
	key := regionKey(ops)
	g.mu.Lock()
	defer g.mu.Unlock()
	if e, ok := g.cache[key]; ok {
		if e.bufs.SameBuffers(g.bufs) {
			return e.exe, nil
		}
		g.retire(e)
		delete(g.cache, key)
		g.forget(key)
	}
	exe, err := g.exec.Compile(prog, g.bufs)
	if err != nil {
		if errors.Is(err, ErrBatchUnsupported) {
			return nil, err
		}
		return nil, &OpError{Stage: STAGE_COMPILE, Err: err}
	}
	g.cache[key] = &cachedRegion{exe: exe, bufs: g.bufs, ops: ops}
	g.cacheOrder = append(g.cacheOrder, key)
	g.evict(key)
	return exe, nil
}

// retire releases the executable of a cached region.
func (g *Graph) retire(e *cachedRegion) {
	if e == nil || e.exe == nil {
		return
	}
	e.exe.Release()
	e.exe = nil
}

// forget drops a region from the cache order.
func (g *Graph) forget(key string) {
	for i, k := range g.cacheOrder {
		if k == key {
			g.cacheOrder = append(g.cacheOrder[:i], g.cacheOrder[i+1:]...)
			return
		}
	}
}

// evict releases the oldest regions until the cache is back within its limit,
// never the one named keep.
func (g *Graph) evict(keep string) {
	limit := g.CacheLimit
	if limit <= 0 {
		limit = DEFAULT_CACHE_LIMIT
	}
	for len(g.cacheOrder) > limit {
		oldest := g.cacheOrder[0]
		g.cacheOrder = g.cacheOrder[1:]
		if oldest == keep {
			g.cacheOrder = append(g.cacheOrder, oldest)
			continue
		}
		if e, ok := g.cache[oldest]; ok {
			delete(g.cache, oldest)
			g.retire(e)
		}
	}
}

func regionKey(ops []graphOp) string {
	if len(ops) == 1 && ops[0].prog != nil {
		return fmt.Sprintf("prog:%p/%d", ops[0].prog, ops[0].prog.Len())
	}
	h := fnv1a(14695981039346656037)
	for _, o := range ops {
		if o.prog != nil {
			h = h.addU64(uint64(uintptr(unsafe.Pointer(o.prog)))).addU32(intconv.To[uint32](o.prog.Len())) // #nosec G103 -- the address only identifies the program
			continue
		}
		h = h.addU32(o.op.OpCode).addU64(o.op.InAOffset).addU64(o.op.InBOffset).
			addU64(o.op.OutOffset).addU64(o.op.AuxOffset).addU64(o.op.IndexOffset).
			addU32(intconv.Wrap[uint32](o.op.DimM)).addU32(intconv.Wrap[uint32](o.op.DimN)).addU32(intconv.Wrap[uint32](o.op.DimK)).
			addU32(o.op.Flags).
			addU32(math.Float32bits(o.op.ScalarParam1)).addU32(math.Float32bits(o.op.ScalarParam2)).
			addU32(math.Float32bits(o.op.ScalarParam3)).addU32(math.Float32bits(o.op.ScalarParam4))
		for _, pv := range o.op.Pad {
			h = h.addU32(pv)
		}
	}
	return fmt.Sprintf("%016x/%d", uint64(h), len(ops))
}

type fnv1a uint64

func (h fnv1a) addU64(v uint64) fnv1a {
	for i := 0; i < 8; i++ {
		h = (h ^ fnv1a(v&0xff)) * 1099511628211
		v >>= 8
	}
	return h
}
func (h fnv1a) addU32(v uint32) fnv1a { return h.addU64(uint64(v)) }

// Close releases every compiled region. The graph can be built on again.
func (g *Graph) Close() error {
	g.mu.Lock()
	for k, e := range g.cache {
		g.retire(e)
		delete(g.cache, k)
	}
	g.cacheOrder = g.cacheOrder[:0]
	g.mu.Unlock()
	if n := len(g.cur.ops); n > 0 {
		return fmt.Errorf("graph: %d op(s)/program(s) were added but never executed", n)
	}
	return nil
}

// finish clears the pending region and hands the error of the run back.
func (g *Graph) finish(err error) error {
	g.err = nil
	g.cur.ops = nil
	return err
}

// poisonWith marks the graph unusable after a failed run, except for the two
// errors that only say the backend cannot take that op or batch.
func (g *Graph) poisonWith(err error) error {
	if errors.Is(err, ErrBatchUnsupported) || errors.Is(err, ErrOpUnsupported) {
		g.err = nil
		return err
	}
	g.poison = fmt.Errorf("%w: %v", ErrGraphPoisoned, err)
	return err
}

// AddProgram appends a program the caller has already built as one region entry.
func (g *Graph) AddProgram(name string, prog *program.KernelProgram) *Graph {
	if g.err != nil || g.poison != nil {
		return g
	}
	if prog == nil {
		return g.fail(STAGE_VALIDATE, name, fmt.Errorf("nil program"))
	}
	if prog.Len() == 0 {
		return g.fail(STAGE_VALIDATE, name, fmt.Errorf("empty program"))
	}
	g.cur.ops = append(g.cur.ops, graphOp{name: name, prog: prog})
	return g
}

// Materialize plans the tensors, allocates the pools on the device and binds
// them together with the extra buffers the caller brings.
func (g *Graph) Materialize(drv backend.GPUDriver, extra compile.PlannedBuffers) error {
	if err := g.Plan.Plan(); err != nil {
		return &OpError{Stage: STAGE_PLAN, Err: err}
	}
	weights, err := g.Weights.Materialize(drv)
	if err != nil {
		return &OpError{Stage: STAGE_PLAN, Err: err}
	}
	bytes := int64(g.Plan.TotalFloats()) * 4
	pool, err := drv.Alloc(bytes)
	if err != nil {
		_ = drv.Free(weights)
		return &OpError{Stage: STAGE_PLAN, Err: fmt.Errorf("activation pool (%d bytes): %w", bytes, err)}
	}
	if err := drv.MemcpyH2D(pool, make([]byte, bytes)); err != nil {
		_ = drv.Free(pool)
		_ = drv.Free(weights)
		return &OpError{Stage: STAGE_PLAN, Err: fmt.Errorf("zero activation pool: %w", err)}
	}
	g.pool, g.packed = pool, weights
	extra.ActPool, extra.Weights = pool, weights
	g.Bind(extra)
	return nil
}

// Stage uploads host data into a planned tensor. Materialize runs first.
func (g *Graph) Stage(drv backend.GPUDriver, h TensorID, data []float32) error {
	if g.pool == nil {
		return fmt.Errorf("graph: Stage before Materialize")
	}
	if len(data) == 0 {
		return nil
	}
	dst := g.pool.Offset(intconv.To[int64](g.Plan.Offset(h))*4, int64(len(data))*4)
	return drv.MemcpyH2D(dst, float32Bytes(data))
}

// StageDevice copies device data into a planned tensor. Materialize runs first.
func (g *Graph) StageDevice(drv backend.GPUDriver, h TensorID, src backend.DevicePtr, floats int) error {
	if g.pool == nil {
		return fmt.Errorf("graph: StageDevice before Materialize")
	}
	return drv.MemcpyD2D(g.pool, intconv.To[int64](g.Plan.Offset(h))*4, src, 0, int64(floats)*4)
}

// View is the device pointer of a planned tensor, nil before Materialize.
func (g *Graph) View(h TensorID, floats int) backend.DevicePtr {
	if g.pool == nil {
		return nil
	}
	return g.pool.Offset(intconv.To[int64](g.Plan.Offset(h))*4, int64(floats)*4)
}

// ReleasePools closes the graph and frees the pools Materialize allocated.
func (g *Graph) ReleasePools(drv backend.GPUDriver) {
	_ = g.Close()
	if g.pool != nil {
		_ = drv.Free(g.pool)
		g.pool = nil
	}
	if g.packed != nil {
		_ = drv.Free(g.packed)
		g.packed = nil
	}
}

func float32Bytes(v []float32) []byte {
	if len(v) == 0 {
		return nil
	}
	return membytes.Of(v)
}
