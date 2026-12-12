package lsm

import (
	"bytes"
	"container/heap"
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/core/agg"
)

// MergeOptions parameterise MergeRuns.
type MergeOptions struct {
	// Value combines the values of one key present in several inputs, folded oldest to newest: v = Value(key, v, next).
	// keep=false drops the key from the output (tombstones, cancelled deltas). nil: the newest value wins.
	Value func(key, older, newer []byte) (val []byte, keep bool, err error)
	// Head merges the head blobs of the inputs in input order (acc = Head(acc, h); the first call has acc == nil). It must be
	// associative (an agg monoid is; see AggHead). If Value can drop or change entries so that the input heads no longer
	// describe the output, use Fold instead.
	Head func(acc, h []byte) ([]byte, error)
	// Fold recomputes the head from the entries of the OUTPUT in key order: acc = Fold(acc, key, val). It takes precedence
	// over Head.
	Fold func(acc, key, val []byte) ([]byte, error)
	// Map is applied to EVERY output entry after the equal keys were combined (also to keys that occur in one input only): it may rewrite the
	// value or drop the entry (keep=false), e.g. to remove entries of deleted rows. It runs before Fold.
	Map func(key, val []byte) (newVal []byte, keep bool, err error)
	// BlockBytes is the block size of the output (default 16 KiB).
	BlockBytes int
}

// ErrNoHeadMerge is returned when inputs carry heads but no Head/Fold function was given.
var ErrNoHeadMerge = errors.New("lsm: inputs have a head but MergeOptions has neither Head nor Fold")

type mergeItem struct {
	k, v []byte
	src  int
}

type mergeHeap []mergeItem

func (h mergeHeap) Len() int { return len(h) }
func (h mergeHeap) Less(i, j int) bool {
	if c := bytes.Compare(h[i].k, h[j].k); c != 0 {
		return c < 0
	}
	return h[i].src < h[j].src
}
func (h mergeHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *mergeHeap) Push(x any)   { *h = append(*h, x.(mergeItem)) }
func (h *mergeHeap) Pop() any {
	o := *h
	x := o[len(o)-1]
	*h = o[:len(o)-1]
	return x
}

// MergeRuns k-way merges the inputs (ordered OLDEST FIRST) into a new run on out. Equal keys are combined with o.Value.
// Memory is O(k blocks). out is not closed; Finish syncs it.
func MergeRuns(out File, ins []*RunReader, o MergeOptions) (RunInfo, error) {
	var head []byte
	if o.Fold == nil {
		for _, r := range ins {
			if len(r.Head()) == 0 {
				continue
			}
			if o.Head == nil {
				return RunInfo{}, ErrNoHeadMerge
			}
			var err error
			if head, err = o.Head(head, r.Head()); err != nil {
				return RunInfo{}, fmt.Errorf("lsm: merge head: %w", err)
			}
		}
	}
	its := make([]*Iter, len(ins))
	h := &mergeHeap{}
	for i, r := range ins {
		its[i] = r.Iter(nil)
		if k, v, ok := its[i].Next(); ok {
			*h = append(*h, mergeItem{append([]byte(nil), k...), append([]byte(nil), v...), i})
		} else if err := its[i].Err(); err != nil {
			return RunInfo{}, err
		}
	}
	heap.Init(h)
	w := NewRunWriter(out, o.BlockBytes)
	advance := func(src int) error {
		if k, v, ok := its[src].Next(); ok {
			heap.Push(h, mergeItem{append([]byte(nil), k...), append([]byte(nil), v...), src})
		}
		return its[src].Err()
	}
	var foldAcc []byte
	for h.Len() > 0 {
		first := heap.Pop(h).(mergeItem)
		key, val, keep := first.k, first.v, true
		if err := advance(first.src); err != nil {
			return RunInfo{}, err
		}
		for h.Len() > 0 && bytes.Equal((*h)[0].k, key) {
			nx := heap.Pop(h).(mergeItem)
			if err := advance(nx.src); err != nil {
				return RunInfo{}, err
			}
			if o.Value == nil {
				val, keep = nx.v, true
				continue
			}
			var err error
			if val, keep, err = o.Value(key, val, nx.v); err != nil {
				return RunInfo{}, err
			}
			if !keep { // dropped: later (newer) duplicates still fold against the empty state
				val = nil
			}
		}
		if !keep {
			continue
		}
		if o.Map != nil {
			nv, k, err := o.Map(key, val)
			if err != nil {
				return RunInfo{}, err
			}
			if !k {
				continue
			}
			val = nv
		}
		if o.Fold != nil {
			var err error
			if foldAcc, err = o.Fold(foldAcc, key, val); err != nil {
				return RunInfo{}, err
			}
		}
		if err := w.Add(key, val); err != nil {
			return RunInfo{}, err
		}
	}
	if o.Fold != nil {
		head = foldAcc
	}
	return w.Finish(head)
}

// AggHead adapts an agg monoid whose state is stored as its fixed-width payload (agg.Codec.Put) to a MergeOptions.Head
// function: decode both blobs, Merge, encode.
func AggHead[S any](a agg.Agg[S]) func(acc, h []byte) ([]byte, error) {
	return func(acc, h []byte) ([]byte, error) {
		if len(acc) == 0 {
			return append([]byte(nil), h...), nil
		}
		x, _, err := a.Get(acc)
		if err != nil {
			return nil, err
		}
		y, _, err := a.Get(h)
		if err != nil {
			return nil, err
		}
		a.Merge(&x, y)
		return a.Put(nil, x), nil
	}
}
