package backend

import (
	"errors"
	"fmt"
	"reflect"
	"sort"
	"sync"

	"github.com/siherrmann/gpuer/core/intconv"
)

// The generic recorder: MathEngine calls are recorded once into a Program (an op list over buffer SLOTS), the slots are
// bound to device memory, and the program is compiled by the platform into its replayable form (HIP / CUDA graph, Metal
// indirect command buffer, CPU replay) -- the same "compiled execution path" the LLM and EmbeddingGemma 2 use. A model
// describes its forward pass ONCE per shape through Rec; it never launches a kernel by itself while it runs.
//
//	r := NewRec(eng, ctx)
//	x, w := r.Ext(xPtr), r.Ext(wPtr)           // buffers that outlive the program (weights, inputs, KV cache)
//	h := r.Scratch(n * 4)                       // intermediate, lifetime-packed into the Arena
//	r.Call("RMSNorm", x, w, h, rows, dim, eps)  // DriverContext is injected, Slots become DevicePtrs
//	prog, err := r.Build(arena)                 // allocate, capture, instantiate
//	prog.Launch()                               // one host call per replay
//
// Rules for recorded ops (the capture contract): no device allocation, no host synchronisation, no host reads while the
// program is captured. Everything an op needs must exist before Build (Ext buffers, the arena, vendor-library workspaces:
// run the program once eagerly via RunEager, or warm the library, before Build when the platform needs it). Every op must
// reach the device through a kernel launch, because that is what the compiled form holds: an op that encodes on a command
// buffer of its own fails the build rather than going missing from the replay (Program.captureOps), which on Metal is what
// makes a recorded GEMM MatMulCustom and not MatMul. A buffer an op reaches without it being a slot -- one inside a
// struct argument -- is declared with Use, or the platform is never told the program touches it.

// Slot names a buffer of a program. The zero Slot is invalid.
type Slot int32

type slotKind uint8

const (
	slotExt     slotKind = iota + 1 // caller-owned device memory, address fixed at record time
	slotScratch                     // arena memory, lifetime derived from the ops, may alias other scratch slots
	slotBuf                         // program-owned memory that lives as long as the program (inputs, outputs, params)
	slotView                        // byte range of another slot
)

type slotInfo struct {
	kind   slotKind
	ptr    DevicePtr // ext
	size   int64
	parent Slot  // view
	off    int64 // view offset
	// scratch lifetime in op indices (first/last op that touches the slot or a view of it); -1 = not touched
	first, last int
	arenaOff    int64
}

// Env is what a recorded closure op (Do) receives at replay time.
type Env struct {
	Eng MathEngine
	Ctx DriverContext
	ptr func(Slot) DevicePtr
}

// Ptr resolves a slot to its device pointer.
func (e *Env) Ptr(s Slot) DevicePtr { return e.ptr(s) }

type recOp struct {
	label  string
	method reflect.Value // zero for closure ops
	args   []any
	fn     func(*Env) error
	uses   []Slot
	inject bool // method's first parameter is DriverContext
}

// Rec records one program.
type Rec struct {
	eng   MathEngine
	ctx   DriverContext
	slots []slotInfo // index = Slot-1
	ops   []recOp
	used  []DevicePtr // declared with Use: reached by an op without being a slot
	err   error
}

// NewRec starts a recording for ops of eng, replayed with ctx (ctx.Stream is the stream the program is captured on and
// replayed on; Driver is required).
func NewRec(eng MathEngine, ctx DriverContext) *Rec {
	return &Rec{eng: eng, ctx: ctx}
}

func (r *Rec) newSlot(si slotInfo) Slot {
	si.first, si.last = -1, -1
	r.slots = append(r.slots, si)
	return intconv.To[Slot](len(r.slots))
}

// Ext registers caller-owned device memory (weights, caches, host-filled input buffers that outlive the program).
func (r *Rec) Ext(p DevicePtr) Slot {
	if p == nil {
		r.fail(errors.New("Rec.Ext: nil device pointer"))
		return 0
	}
	return r.newSlot(slotInfo{kind: slotExt, ptr: p, size: p.Size()})
}

// Scratch registers an intermediate of `bytes` bytes. Its lifetime is the span of ops that touch it; scratch slots with
// disjoint lifetimes share arena memory. Its contents are undefined before the first op that writes it.
func (r *Rec) Scratch(bytes int64) Slot {
	return r.newSlot(slotInfo{kind: slotScratch, size: bytes})
}

// Buf registers program-owned memory that lives as long as the program (inputs the host refills before each Launch,
// outputs it reads after, the parameter block). Allocated by Build, freed by Release.
func (r *Rec) Buf(bytes int64) Slot {
	return r.newSlot(slotInfo{kind: slotBuf, size: bytes})
}

// Use declares device memory an op reaches WITHOUT it being a slot -- a buffer inside a struct argument, as
// backend.SampleRoundArgs carries the sampler's. The compiled form must know every buffer it touches: a platform whose
// programs are indirect command buffers has to make them resident and order one program's writes against the next
// program's reads, and a buffer it was never told about is ordered against nothing. Slots need no Use.
func (r *Rec) Use(ptrs ...DevicePtr) *Rec {
	for _, p := range ptrs {
		if p != nil {
			r.used = append(r.used, p)
		}
	}
	return r
}

// View is the byte range [off, off+size) of a slot.
func (r *Rec) View(s Slot, off, size int64) Slot {
	if !r.valid(s) {
		return 0
	}
	if off < 0 || size < 0 || off+size > r.slots[s-1].size {
		r.fail(fmt.Errorf("Rec.View: range [%d,%d) outside slot of %d bytes", off, off+size, r.slots[s-1].size))
		return 0
	}
	return r.newSlot(slotInfo{kind: slotView, parent: s, off: off, size: size})
}

func (r *Rec) valid(s Slot) bool {
	if s <= 0 || int(s) > len(r.slots) {
		r.fail(fmt.Errorf("Rec: invalid slot %d", s))
		return false
	}
	return true
}

func (r *Rec) fail(err error) {
	if r.err == nil {
		r.err = err
	}
}

// Err returns the first recording error (also returned by Build).
func (r *Rec) Err() error { return r.err }

// Len is the number of recorded ops.
func (r *Rec) Len() int { return len(r.ops) }

var (
	slotType      = reflect.TypeOf(Slot(0))
	slotsType     = reflect.TypeOf([]Slot(nil))
	devicePtrType = reflect.TypeOf((*DevicePtr)(nil)).Elem()
	devPtrsType   = reflect.TypeOf([]DevicePtr(nil))
	ctxType       = reflect.TypeOf(DriverContext{})
)

// Call records eng.<method>(ctx, args...). A leading DriverContext parameter is injected; arguments of type Slot (or
// []Slot) stand for DevicePtr (or []DevicePtr) parameters; numeric arguments are converted to the parameter's kind
// (int -> int32, float64 -> float32, ...). Wrong method names and argument mismatches are recorded as errors at once, so
// a model's program builder fails at record time, not inside a graph capture.
func (r *Rec) Call(method string, args ...any) {
	if r.err != nil {
		return
	}
	if r.eng == nil {
		r.fail(errors.New("Rec.Call: no engine"))
		return
	}
	m := reflect.ValueOf(r.eng).MethodByName(method)
	if !m.IsValid() {
		r.fail(fmt.Errorf("Rec.Call: MathEngine has no method %q", method))
		return
	}
	mt := m.Type()
	op := recOp{label: method, method: m}
	pi := 0
	if mt.NumIn() > 0 && mt.In(0) == ctxType {
		op.inject = true
		pi = 1
	}
	fixed := mt.NumIn() - pi
	if mt.IsVariadic() {
		fixed--
		if len(args) < fixed {
			r.fail(fmt.Errorf("Rec.Call %s: %d arguments, method takes at least %d", method, len(args), fixed))
			return
		}
	} else if fixed != len(args) {
		r.fail(fmt.Errorf("Rec.Call %s: %d arguments, method takes %d", method, len(args), fixed))
		return
	}
	for i, a := range args {
		pt := mt.In(min(pi+i, mt.NumIn()-1))
		if mt.IsVariadic() && pi+i >= mt.NumIn()-1 {
			pt = mt.In(mt.NumIn() - 1).Elem()
		}
		conv, uses, err := convertArg(a, pt)
		if err != nil {
			r.fail(fmt.Errorf("Rec.Call %s arg %d: %w", method, i, err))
			return
		}
		for _, u := range uses {
			if !r.valid(u) {
				return
			}
		}
		op.uses = append(op.uses, uses...)
		op.args = append(op.args, conv)
	}
	if cp, ok := r.eng.(CallPreparer); ok {
		pa := make([]any, len(op.args))
		for i, a := range op.args {
			switch a.(type) {
			case Slot, []Slot:
				pa[i] = nil
			default:
				pa[i] = a
			}
		}
		if err := cp.PrepareCall(method, pa); err != nil {
			r.fail(fmt.Errorf("Rec.Call %s: prepare: %w", method, err))
			return
		}
	}
	r.ops = append(r.ops, op)
}

// CallPreparer is implemented by engines whose ops allocate device memory lazily (scratch of a multi-stage kernel): Rec.Call hands
// each recorded call to PrepareCall (buffer arguments as nil, scalars converted to the parameter types) so the allocation happens at
// record time, before the program is captured, and the scratch address is then stable for the life of the engine.
type CallPreparer interface {
	PrepareCall(method string, args []any) error
}

// convertArg validates a against the parameter type and returns the stored form (Slot / []Slot stay symbolic).
func convertArg(a any, pt reflect.Type) (any, []Slot, error) {
	switch v := a.(type) {
	case Slot:
		if pt != devicePtrType {
			return nil, nil, fmt.Errorf("a Slot passed for %s", pt)
		}
		return v, []Slot{v}, nil
	case []Slot:
		if pt != devPtrsType {
			return nil, nil, fmt.Errorf("a []Slot passed for %s", pt)
		}
		return v, v, nil
	}
	if pt == devicePtrType {
		if a == nil {
			return nil, nil, nil // an explicit nil DevicePtr (optional buffer)
		}
		return nil, nil, errors.New("a DevicePtr must be registered with Ext first (use a Slot)")
	}
	av := reflect.ValueOf(a)
	if !av.IsValid() {
		return reflect.Zero(pt).Interface(), nil, nil
	}
	if av.Type().AssignableTo(pt) {
		return a, nil, nil
	}
	if isNumeric(av.Kind()) && isNumeric(pt.Kind()) {
		return av.Convert(pt).Interface(), nil, nil
	}
	if av.Type().ConvertibleTo(pt) && av.Kind() == pt.Kind() {
		return av.Convert(pt).Interface(), nil, nil
	}
	if pt.Kind() == reflect.Slice && av.Kind() == reflect.Slice && av.Type().Elem().ConvertibleTo(pt.Elem()) {
		out := reflect.MakeSlice(pt, av.Len(), av.Len())
		for i := 0; i < av.Len(); i++ {
			out.Index(i).Set(av.Index(i).Convert(pt.Elem()))
		}
		return out.Interface(), nil, nil
	}
	return nil, nil, fmt.Errorf("%s is not usable as %s", av.Type(), pt)
}

func isNumeric(k reflect.Kind) bool {
	switch k {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64,
		reflect.Float32, reflect.Float64:
		return true
	}
	return false
}

// Do records a closure op for things MathEngine does not express (a vendor-library GEMM, an async copy, a driver
// kernel launch). uses lists every slot the closure reads or writes (needed for scratch lifetimes). The closure must obey
// the capture contract.
func (r *Rec) Do(label string, uses []Slot, fn func(*Env) error) {
	if r.err != nil {
		return
	}
	for _, u := range uses {
		if !r.valid(u) {
			return
		}
	}
	r.ops = append(r.ops, recOp{label: label, fn: fn, uses: uses})
}

// root resolves views to their base slot.
func (r *Rec) root(s Slot) Slot {
	for r.slots[s-1].kind == slotView {
		s = r.slots[s-1].parent
	}
	return s
}

// ScratchBytes lays out the scratch slots (lifetime packing) and returns the arena size the program needs.
func (r *Rec) ScratchBytes() (int64, error) {
	if r.err != nil {
		return 0, r.err
	}
	for i := range r.slots {
		r.slots[i].first, r.slots[i].last = -1, -1
	}
	for oi, op := range r.ops {
		for _, u := range op.uses {
			rt := r.root(u)
			si := &r.slots[rt-1]
			if si.first < 0 {
				si.first = oi
			}
			si.last = oi
		}
	}
	var sc []int
	for i := range r.slots {
		if r.slots[i].kind == slotScratch && r.slots[i].first >= 0 {
			sc = append(sc, i)
		}
	}
	sort.SliceStable(sc, func(a, b int) bool { return r.slots[sc[a]].first < r.slots[sc[b]].first })
	const align = 256
	var placed []int
	var total int64
	for _, i := range sc {
		si := &r.slots[i]
		sz := (si.size + align - 1) &^ (align - 1)
		// first fit: lowest offset not overlapping (in address) any already placed slot whose lifetime intersects
		var busy [][2]int64
		for _, j := range placed {
			sj := &r.slots[j]
			if sj.last >= si.first && si.last >= sj.first {
				busy = append(busy, [2]int64{sj.arenaOff, sj.arenaOff + (sj.size+align-1)&^(align-1)})
			}
		}
		sort.Slice(busy, func(a, b int) bool { return busy[a][0] < busy[b][0] })
		off := int64(0)
		for _, b := range busy {
			if off+sz <= b[0] {
				break
			}
			if b[1] > off {
				off = b[1]
			}
		}
		si.arenaOff = off
		placed = append(placed, i)
		if off+sz > total {
			total = off + sz
		}
	}
	return total, nil
}

// Arena is the device memory scratch slots live in. Programs that run one after another on the same stream share one
// arena (their scratch contents never need to survive a Launch), so memory is sized for the largest program only.
type Arena struct {
	drv  GPUDriver
	base DevicePtr
	size int64
}

// NewArena allocates an arena of `bytes` bytes (0 -> no scratch allowed).
func NewArena(drv GPUDriver, bytes int64) (*Arena, error) {
	a := &Arena{drv: drv, size: bytes}
	if bytes > 0 {
		p, err := drv.Alloc(bytes)
		if err != nil {
			return nil, fmt.Errorf("arena alloc %d bytes: %w", bytes, err)
		}
		a.base = p
	}
	return a, nil
}

// Size is the capacity in bytes.
func (a *Arena) Size() int64 { return a.size }

// Free releases the arena; programs using it must be released first.
func (a *Arena) Free() {
	if a != nil && a.base != nil {
		_ = a.drv.Free(a.base)
		a.base = nil
	}
}

// Program is a compiled, replayable op list.
type Program struct {
	name   string
	eng    MathEngine
	ctx    DriverContext
	ops    []recOp
	ptrs   []DevicePtr // per slot
	used   []DevicePtr // declared with Rec.Use: resident, not a slot
	own    []DevicePtr // program-owned buffers to free
	graph  CapturedGraph
	nOps   int
	mu     sync.Mutex
	params Slot
}

// Build allocates the program's own buffers, binds every slot, and compiles the op list with the platform: a captured
// stream graph (ROCm HIP graph, CUDA graph, CPU replay) or an indirect command buffer (Metal). There is no other path:
// a driver that offers neither returns an error, never a per-op fallback.
func (r *Rec) Build(arena *Arena) (*Program, error) {
	need, err := r.ScratchBytes()
	if err != nil {
		return nil, err
	}
	if need > 0 && (arena == nil || arena.size < need) {
		have := int64(0)
		if arena != nil {
			have = arena.size
		}
		return nil, fmt.Errorf("program needs a %d byte scratch arena, have %d", need, have)
	}
	drv := r.ctx.Driver
	if drv == nil {
		return nil, errors.New("Rec.Build: ctx.Driver is nil")
	}
	p := &Program{eng: r.eng, ctx: r.ctx, ops: r.ops, ptrs: make([]DevicePtr, len(r.slots)), used: r.used, nOps: len(r.ops)}
	fail := func(err error) (*Program, error) { p.Release(); return nil, err }
	for i := range r.slots {
		si := &r.slots[i]
		switch si.kind {
		case slotExt:
			p.ptrs[i] = si.ptr
		case slotBuf:
			ptr, err := drv.Alloc(max(si.size, 4))
			if err != nil {
				return fail(fmt.Errorf("program buffer %d bytes: %w", si.size, err))
			}
			p.own = append(p.own, ptr)
			p.ptrs[i] = ptr
		case slotScratch:
			if si.first >= 0 {
				p.ptrs[i] = arena.base.Offset(si.arenaOff, si.size)
			}
		}
	}
	for i := range r.slots { // views last (parents are bound now)
		si := &r.slots[i]
		if si.kind == slotView {
			base := p.ptrs[si.parent-1]
			if base == nil {
				return fail(fmt.Errorf("view of an unbound slot %d", si.parent))
			}
			p.ptrs[i] = base.Offset(si.off, si.size)
		}
	}
	cp, ok := drv.(StreamGraphCapturer)
	if ok {
		g, err := cp.CaptureStream(r.ctx.Stream, func() error { return p.captureOps(drv) })
		if err != nil {
			return fail(fmt.Errorf("program capture: %w", err))
		}
		p.graph = g
		return p, nil
	}
	if ic, ok := drv.(ICBCapturer); ok {
		g, err := ic.CaptureICB(r.ctx.Stream, p.residents(arena), func() error { return p.captureOps(drv) })
		if err != nil {
			return fail(fmt.Errorf("program ICB capture: %w", err))
		}
		p.graph = g
		return p, nil
	}
	return fail(fmt.Errorf("driver %s has no compiled execution path (StreamGraphCapturer / ICBCapturer)", drv.Name()))
}

// captureOps runs the op list for a capture: like RunEager, but it refuses an op that recorded no dispatch. A compiled
// program holds exactly what the capture saw -- the dispatches of an indirect command buffer, the nodes of a stream
// graph -- so an op that reaches the device by any other route (a vendor library encoding on its own command buffer,
// as Metal's MPS GEMM does, a blit outside the ICB, host work in a Do closure) would be missing from the replay while
// the capture itself succeeded, and the program would silently compute something else than its op list says. A driver
// that cannot count what it captured (CaptureDispatchCounter) gets no such check.
func (p *Program) captureOps(drv GPUDriver) error {
	cnt, _ := drv.(CaptureDispatchCounter)
	for i := range p.ops {
		before := 0
		if cnt != nil {
			before = cnt.CapturedDispatches()
		}
		if err := p.runOp(i); err != nil {
			return err
		}
		if cnt != nil && cnt.CapturedDispatches() == before {
			return fmt.Errorf("op %d (%s) recorded no dispatch: it does not reach the device through a kernel launch and cannot be replayed from a compiled program", i, p.ops[i].label)
		}
	}
	return nil
}

// Ptr returns the device pointer a slot is bound to (valid after Build) -- how the host reaches the program's Buf slots
// (fill inputs, read outputs).
func (p *Program) Ptr(s Slot) DevicePtr {
	if s <= 0 || int(s) > len(p.ptrs) {
		return nil
	}
	return p.ptrs[s-1]
}

// RunEager executes the op list one op at a time on the program's stream. It is the reference ("eager") execution used
// to capture the program and as a test tool; production code calls Launch.
func (p *Program) RunEager() error {
	for i := range p.ops {
		if err := p.runOp(i); err != nil {
			return err
		}
	}
	return nil
}

// runOp executes op i, the unit RunEager and the ICB capture step through.
func (p *Program) runOp(i int) error {
	op := &p.ops[i]
	if op.fn != nil {
		env := &Env{Eng: p.eng, Ctx: p.ctx, ptr: func(s Slot) DevicePtr { return p.ptrs[s-1] }}
		if err := op.fn(env); err != nil {
			return fmt.Errorf("op %d (%s): %w", i, op.label, err)
		}
		return nil
	}
	in := make([]reflect.Value, 0, len(op.args)+1)
	if op.inject {
		in = append(in, reflect.ValueOf(p.ctx))
	}
	for ai, a := range op.args {
		switch v := a.(type) {
		case Slot:
			in = append(in, reflect.ValueOf(&p.ptrs[v-1]).Elem())
		case []Slot:
			ps := make([]DevicePtr, len(v))
			for k, s := range v {
				ps[k] = p.ptrs[s-1]
			}
			in = append(in, reflect.ValueOf(ps))
		case nil:
			in = append(in, reflect.Zero(op.method.Type().In(min(ai+boolInt(op.inject), op.method.Type().NumIn()-1))))
		default:
			in = append(in, reflect.ValueOf(a))
		}
	}
	out := op.method.Call(in)
	if n := len(out); n > 0 {
		if err, _ := out[n-1].Interface().(error); err != nil {
			return fmt.Errorf("op %d (%s): %w", i, op.label, err)
		}
	}
	return nil
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// Launch replays the compiled program on its stream with one host call (asynchronous on the GPUs).
func (p *Program) Launch() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.graph == nil {
		return errors.New("program released")
	}
	return p.graph.Launch(p.ctx.Stream)
}

// Ops is the number of recorded ops.
func (p *Program) Ops() int { return p.nOps }

// Release frees the compiled graph and the program-owned buffers.
func (p *Program) Release() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.graph != nil {
		p.graph.Release()
		p.graph = nil
	}
	for _, b := range p.own {
		_ = p.ctx.Driver.Free(b)
	}
	p.own = nil
}

// ICBCapturer is implemented by drivers whose compiled form is an indirect command buffer (Metal): CaptureICB runs
// record with the engine's dispatches diverted into a PlannedCommandBuffer instead of the stream, and returns a graph
// whose Launch executes it (backend.CapturedGraph keeps one replay interface for every platform).
type ICBCapturer interface {
	CaptureICB(stream Stream, resources []DevicePtr, record func() error) (CapturedGraph, error)
}

// CaptureDispatchCounter is implemented by an ICBCapturer or StreamGraphCapturer that can say how many dispatches (ICB
// commands, graph nodes) the capture in progress has recorded, which is what lets Build name the op that recorded none
// (see Program.captureOps). Outside a capture it returns 0.
type CaptureDispatchCounter interface {
	CapturedDispatches() int
}

// ProgramCache holds the programs of one model by shape key (token bucket, sequence bucket, ...). Get builds a missing
// program once; every later batch of that shape replays it.
type ProgramCache[K comparable] struct {
	mu    sync.Mutex
	build func(K) (*Program, error)
	m     map[K]*Program
	// Builds counts compilations (for tests and profiling).
	Builds int
}

// NewProgramCache returns a cache that builds missing shapes with build.
func NewProgramCache[K comparable](build func(K) (*Program, error)) *ProgramCache[K] {
	return &ProgramCache[K]{build: build, m: map[K]*Program{}}
}

// Get returns the program of shape k, compiling it on first use.
func (c *ProgramCache[K]) Get(k K) (*Program, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if p, ok := c.m[k]; ok {
		return p, nil
	}
	p, err := c.build(k)
	if err != nil {
		return nil, err
	}
	c.Builds++
	c.m[k] = p
	return p, nil
}

// Len is the number of cached programs.
func (c *ProgramCache[K]) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.m)
}

// Release frees every cached program.
func (c *ProgramCache[K]) Release() {
	c.mu.Lock()
	defer c.mu.Unlock()
	for k, p := range c.m {
		p.Release()
		delete(c.m, k)
	}
}

// residents lists every device buffer the program touches (for drivers that must make buffers resident explicitly before an
// indirect command buffer runs).
func (p *Program) residents(arena *Arena) []DevicePtr {
	seen := map[uintptr]bool{}
	var out []DevicePtr
	add := func(d DevicePtr) {
		if d != nil && !seen[d.Uintptr()] {
			seen[d.Uintptr()] = true
			out = append(out, d)
		}
	}
	for _, d := range p.ptrs {
		add(d)
	}
	for _, d := range p.used {
		add(d)
	}
	if arena != nil {
		add(arena.base)
	}
	return out
}

// GetOr returns the program of shape k, compiling it with build on first use. It is Get for callers whose recording needs
// per-call state (an engine, a stream, device buffers) that a cache-wide build function cannot capture.
func (c *ProgramCache[K]) GetOr(k K, build func() (*Program, error)) (*Program, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if p, ok := c.m[k]; ok {
		return p, nil
	}
	p, err := build()
	if err != nil {
		return nil, err
	}
	c.Builds++
	c.m[k] = p
	return p, nil
}

// RunOnce compiles the recording, replays it once, waits for it and frees it: for set-up work that runs a single time
// (weight conversion at load) and still goes through the one compiled path. Programs that run again belong in a ProgramCache.
func (r *Rec) RunOnce(arena *Arena) error {
	p, err := r.Build(arena)
	if err != nil {
		return err
	}
	defer p.Release()
	if err := p.Launch(); err != nil {
		return err
	}
	if err := r.ctx.Driver.CommitDeferred(r.ctx.Stream); err != nil {
		return err
	}
	return r.ctx.Driver.SynchronizeDevice()
}
