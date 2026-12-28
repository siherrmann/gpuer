package graph

import (
	"fmt"
	"sort"

	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	POOL_ALIGN_FLOATS          = 64 // every tensor of the activation pool starts on this float boundary
	INVALID_TENSOR    TensorID = -1 // no tensor; the parent of one that is not a sub-view
)

// Activation-pool planning for the ICB U-Net graph.
//
// The eager U-Net allocates and frees a scratch buffer per intermediate. A
// compiled graph cannot do that — every op addresses one activation pool by
// offset — so the pool has to be laid out up front. Done naively (one region
// per intermediate) an SD1.5 U-Net at 512x512 wants hundreds of megabytes:
// ~100 live tensors, the widest of them [1,1280,64,64] at 20 MB.
//
// Three things keep it small and fast, in decreasing order of payoff:
//
//  1. LIVENESS REUSE. Most intermediates are consumed by the very next op, so
//     their live ranges are disjoint and they can share storage. This is the
//     classic linear-scan register allocation problem with variable-sized
//     "registers"; planTensors below solves it greedily over live intervals.
//     On the U-Net trunk this collapses the long chain into a handful of slabs.
//
//  2. FREE CONCATENATION. Every up-block consumes concat(upsampled, skip) along
//     the channel dimension. At batch 1 an NCHW channel-concat is nothing but
//     ADJACENCY: out[0:C1*H*W] is the first tensor and out[C1*H*W:] the second.
//     So instead of emitting a copy, the planner places the skip tensor
//     directly at its consumption site's second half (SubView below). The skip
//     is produced in the down pass and simply sits there until the up pass
//     reads it — the concat never runs. This is why skip tensors are pinned:
//     their storage must survive the whole trunk.
//
//  3. ALIGNMENT. Every tensor starts on a 64-float (256-byte) boundary so the
//     vector loads in conv/GEMM kernels stay aligned, matching what the ICB
//     constant pool already does for its own scalars.
//
// The planner runs in two passes over the SAME build function: a measure pass
// that records sizes and live ranges, then Plan(), then an emit pass where
// Offset() returns real offsets. The build function must be deterministic —
// it walks a topology discovered once at load, so it is.

// PoolAlignFloats is the alignment (in floats) every tensor starts on.
// 64 floats = 256 bytes.

func alignUpFloats(n int) int {
	if r := n % POOL_ALIGN_FLOATS; r != 0 {
		n += POOL_ALIGN_FLOATS - r
	}
	return n
}

// TensorID identifies a logical tensor within one planned graph.
type TensorID int

// tensorInfo is one logical tensor's size, lifetime and placement.
type tensorInfo struct {
	name   string
	floats int
	// first/last op index the tensor is live across. -1 means never used,
	// which Plan treats as a defect rather than silently allocating dead space.
	first, last int
	// pinned tensors are never given away to a later tensor even when their
	// live range ends — used for anything whose storage is addressed by
	// something other than its own live range (skip destinations).
	pinned bool
	// parent/parentOff make this tensor a VIEW into another tensor rather than
	// an allocation of its own. This is what makes concatenation free.
	parent    TensorID
	parentOff int
	offset    int // resolved, in floats
	// resolved marks a placed view; offset 0 is a legal placement so it cannot
	// double as the "unresolved" sentinel.
	resolved bool
}

// TensorPlanner assigns activation-pool offsets. Construct with NewTensorPlanner,
// run the graph build once to measure, call Plan, then run it again to emit.
type TensorPlanner struct {
	tensors []tensorInfo
	// emit is false during the measuring pass and true afterwards; in emit mode
	// Tensor() hands back the already-planned tensors in the same order instead
	// of appending new ones, which is what keeps the two passes in lockstep.
	emit    bool
	nextID  int
	opIdx   int
	total   int
	planned bool
}

func NewTensorPlanner() *TensorPlanner { return &TensorPlanner{} }

// Op marks the boundary between two ops, so the planner knows over which ops
// a tensor has to stay live.
func (p *TensorPlanner) Op() { p.opIdx++ }

// Tensor declares a tensor the planner may place anywhere in the pool and
// reuse once it is dead.
func (p *TensorPlanner) Tensor(name string, floats int) TensorID {
	return p.declare(name, floats, false, INVALID_TENSOR, 0)
}

// Pinned declares a tensor that lives for the whole program, so its range is
// never reused.
func (p *TensorPlanner) Pinned(name string, floats int) TensorID {
	return p.declare(name, floats, true, INVALID_TENSOR, 0)
}

// SubView declares a window into another tensor at a float offset; it shares
// that tensor's lifetime.
func (p *TensorPlanner) SubView(name string, parent TensorID, offsetFloats, floats int) TensorID {
	return p.declare(name, floats, false, parent, offsetFloats)
}

func (p *TensorPlanner) declare(name string, floats int, pinned bool, parent TensorID, parentOff int) TensorID {
	if p.emit {
		id := TensorID(p.nextID)
		p.nextID++
		if int(id) >= len(p.tensors) {
			panic(fmt.Sprintf("TensorPlanner: emit pass declared more tensors than the measure pass (%d)", id))
		}
		if got := p.tensors[id]; got.name != name || got.floats != floats {
			panic(fmt.Sprintf("TensorPlanner: emit/measure divergence at tensor %d: measured %q(%d), emitting %q(%d)",
				id, got.name, got.floats, name, floats))
		}
		p.Touch(id)
		return id
	}
	if floats <= 0 {
		panic(fmt.Sprintf("TensorPlanner: tensor %q has %d floats", name, floats))
	}
	id := TensorID(len(p.tensors))
	p.tensors = append(p.tensors, tensorInfo{
		name: name, floats: floats, first: p.opIdx, last: p.opIdx,
		pinned: pinned, parent: parent, parentOff: parentOff,
	})
	p.nextID = len(p.tensors)
	return id
}

// Touch records that the current op reads or writes the tensor, which extends
// its live range to this op.
func (p *TensorPlanner) Touch(id TensorID) {
	if p.emit || id == INVALID_TENSOR {
		return
	}
	t := &p.tensors[id]
	if p.opIdx > t.last {
		t.last = p.opIdx
	}
	if p.opIdx < t.first {
		t.first = p.opIdx
	}
	if t.parent != INVALID_TENSOR {
		p.Touch(t.parent)
	}
}

// Offset is the float offset a tensor was placed at. It panics before Plan,
// because there is no answer yet.
func (p *TensorPlanner) Offset(id TensorID) uint64 {
	if !p.planned {
		panic("TensorPlanner: Offset before Plan")
	}
	return intconv.To[uint64](p.tensors[id].offset)
}

// TotalFloats is the size of the activation pool the plan needs.
func (p *TensorPlanner) TotalFloats() int { return p.total }

// BeginEmit switches the planner from collecting live ranges to handing out
// offsets, so the same build code can emit the ops it just planned.
func (p *TensorPlanner) BeginEmit() {
	if !p.planned {
		panic("TensorPlanner: BeginEmit before Plan")
	}
	p.emit = true
	p.nextID = 0
	p.opIdx = 0
}

// Plan places every tensor in the pool, reusing the range of a tensor that is
// already dead. It is a no-op once the plan exists.
func (p *TensorPlanner) Plan() error {
	if p.planned {
		return nil
	}
	order := make([]int, 0, len(p.tensors))
	for i := range p.tensors {
		if p.tensors[i].parent == INVALID_TENSOR {
			order = append(order, i)
		}
	}
	sort.SliceStable(order, func(a, b int) bool {
		ta, tb := p.tensors[order[a]], p.tensors[order[b]]
		if ta.first != tb.first {
			return ta.first < tb.first
		}
		return ta.floats > tb.floats
	})

	type hole struct{ off, size int }
	var holes []hole
	type liveT struct {
		id       int
		off, end int
		last     int
	}
	var live []liveT
	cursor := 0

	expire := func(upTo int) {
		kept := live[:0]
		for _, l := range live {
			if l.last < upTo && !p.tensors[l.id].pinned {
				holes = append(holes, hole{l.off, l.end - l.off})
			} else {
				kept = append(kept, l)
			}
		}
		live = kept
		if len(holes) > 1 {
			sort.Slice(holes, func(a, b int) bool { return holes[a].off < holes[b].off })
			merged := holes[:1]
			for _, h := range holes[1:] {
				last := &merged[len(merged)-1]
				if last.off+last.size == h.off {
					last.size += h.size
				} else {
					merged = append(merged, h)
				}
			}
			holes = merged
		}
	}

	for _, idx := range order {
		t := &p.tensors[idx]
		expire(t.first)
		need := alignUpFloats(t.floats)
		best := -1
		for i, h := range holes {
			if h.size >= need && (best < 0 || h.size < holes[best].size) {
				best = i
			}
		}
		if best >= 0 {
			t.offset = holes[best].off
			if holes[best].size == need {
				holes = append(holes[:best], holes[best+1:]...)
			} else {
				holes[best].off += need
				holes[best].size -= need
			}
		} else {
			t.offset = cursor
			cursor += need
		}
		live = append(live, liveT{id: idx, off: t.offset, end: t.offset + need, last: t.last})
	}
	p.total = cursor

	remaining := 0
	for i := range p.tensors {
		if p.tensors[i].parent != INVALID_TENSOR {
			remaining++
		}
	}
	for pass := 0; remaining > 0; pass++ {
		if pass > len(p.tensors) {
			return fmt.Errorf("TensorPlanner: cyclic tensor views")
		}
		for i := range p.tensors {
			t := &p.tensors[i]
			if t.parent == INVALID_TENSOR || t.resolved {
				continue
			}
			par := p.tensors[t.parent]
			if par.parent != INVALID_TENSOR && !par.resolved {
				continue
			}
			t.offset = par.offset + t.parentOff
			t.resolved = true
			if t.offset+t.floats > p.total {
				return fmt.Errorf("TensorPlanner: view %q runs past the pool (%d+%d > %d)",
					t.name, t.offset, t.floats, p.total)
			}
			remaining--
		}
	}
	p.planned = true
	return nil
}

// PeakLiveFloats is the largest number of floats live at the same time, the
// lower bound of any placement.
func (p *TensorPlanner) PeakLiveFloats() int {
	if len(p.tensors) == 0 {
		return 0
	}
	maxOp := 0
	for _, t := range p.tensors {
		if t.last > maxOp {
			maxOp = t.last
		}
	}
	peak := 0
	for op := 0; op <= maxOp; op++ {
		sum := 0
		for _, t := range p.tensors {
			if t.parent != INVALID_TENSOR {
				continue
			}
			if op >= t.first && op <= t.last {
				sum += alignUpFloats(t.floats)
			}
		}
		if sum > peak {
			peak = sum
		}
	}
	return peak
}
