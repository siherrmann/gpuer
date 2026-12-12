package lsm

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/agg"
)

func TestMergeHeap_Len(t *testing.T) {
	t.Run("is the number of items", func(t *testing.T) {
		h := mergeHeap{{k: u64(1)}, {k: u64(2)}}
		assert.Equal(t, 2, h.Len())
		assert.Zero(t, mergeHeap{}.Len())
	})
}

func TestMergeHeap_Less(t *testing.T) {
	t.Run("orders by key", func(t *testing.T) {
		h := mergeHeap{{k: u64(1)}, {k: u64(2)}}
		assert.True(t, h.Less(0, 1))
		assert.False(t, h.Less(1, 0))
	})

	t.Run("equal keys come in input order, so the newer input wins", func(t *testing.T) {
		h := mergeHeap{{k: u64(1), src: 1}, {k: u64(1), src: 0}}
		assert.False(t, h.Less(0, 1))
		assert.True(t, h.Less(1, 0))
	})
}

func TestMergeHeap_Swap(t *testing.T) {
	t.Run("exchanges two items", func(t *testing.T) {
		h := mergeHeap{{src: 0}, {src: 1}}
		h.Swap(0, 1)
		assert.Equal(t, 1, h[0].src)
		assert.Equal(t, 0, h[1].src)
	})
}

func TestMergeHeap_Push(t *testing.T) {
	t.Run("appends the item", func(t *testing.T) {
		h := &mergeHeap{}
		h.Push(mergeItem{src: 3})
		require.Len(t, *h, 1)
		assert.Equal(t, 3, (*h)[0].src)
	})
}

func TestMergeHeap_Pop(t *testing.T) {
	t.Run("takes the last item off", func(t *testing.T) {
		h := &mergeHeap{{src: 1}, {src: 2}}
		got := h.Pop().(mergeItem)
		assert.Equal(t, 2, got.src)
		assert.Len(t, *h, 1)
	})
}

func TestMergeRuns(t *testing.T) {
	t.Run("the newest input wins when no combiner is given", func(t *testing.T) {
		fsys := NewMemFS()
		a := memRun(t, fsys, "/a", map[uint64]uint64{1: 10, 2: 20, 3: 30}, nil, 0)
		b := memRun(t, fsys, "/b", map[uint64]uint64{2: 21, 4: 40}, nil, 0)
		c := memRun(t, fsys, "/c", map[uint64]uint64{2: 22, 3: 0}, nil, 0)
		out, err := fsys.Create("/o")
		require.NoError(t, err)
		_, err = MergeRuns(out, []*RunReader{a, b, c}, MergeOptions{})
		require.NoError(t, err)
		checkRun(t, memOpen(t, fsys, "/o"), map[uint64]uint64{1: 10, 2: 22, 3: 0, 4: 40})
	})

	t.Run("the combiner folds the equal keys oldest to newest", func(t *testing.T) {
		fsys := NewMemFS()
		a := memRun(t, fsys, "/a", map[uint64]uint64{1: 1}, nil, 0)
		b := memRun(t, fsys, "/b", map[uint64]uint64{1: 2}, nil, 0)
		c := memRun(t, fsys, "/c", map[uint64]uint64{1: 4}, nil, 0)
		out, err := fsys.Create("/o")
		require.NoError(t, err)
		var order []uint64
		_, err = MergeRuns(out, []*RunReader{a, b, c}, MergeOptions{
			Value: func(key, older, newer []byte) ([]byte, bool, error) {
				order = append(order, binary.BigEndian.Uint64(newer))
				return u64(binary.BigEndian.Uint64(older) + binary.BigEndian.Uint64(newer)), true, nil
			},
		})
		require.NoError(t, err)
		assert.Equal(t, []uint64{2, 4}, order, "folded in input order")
		checkRun(t, memOpen(t, fsys, "/o"), map[uint64]uint64{1: 7})
	})

	t.Run("a combiner may drop a key", func(t *testing.T) {
		fsys := NewMemFS()
		a := memRun(t, fsys, "/a", map[uint64]uint64{1: 10, 3: 30}, nil, 0)
		b := memRun(t, fsys, "/b", map[uint64]uint64{3: 0}, nil, 0)
		out, err := fsys.Create("/o")
		require.NoError(t, err)
		_, err = MergeRuns(out, []*RunReader{a, b}, MergeOptions{
			Value: func(key, old, nw []byte) ([]byte, bool, error) {
				return nw, binary.BigEndian.Uint64(nw) != 0, nil // 0 is a tombstone
			},
		})
		require.NoError(t, err)
		checkRun(t, memOpen(t, fsys, "/o"), map[uint64]uint64{1: 10})
	})

	t.Run("Head merges the heads of the inputs in input order", func(t *testing.T) {
		fsys := NewMemFS()
		a := memRun(t, fsys, "/a", map[uint64]uint64{1: 1}, agg.Count{}.Put(nil, 3), 0)
		b := memRun(t, fsys, "/b", map[uint64]uint64{2: 2}, agg.Count{}.Put(nil, 4), 0)
		out, err := fsys.Create("/o")
		require.NoError(t, err)
		_, err = MergeRuns(out, []*RunReader{a, b}, MergeOptions{Head: AggHead[uint64](agg.Count{})})
		require.NoError(t, err)
		got, _, err := agg.Count{}.Get(memOpen(t, fsys, "/o").Head())
		require.NoError(t, err)
		assert.Equal(t, uint64(7), got)
	})

	t.Run("Fold recomputes the head from the output and wins over Head", func(t *testing.T) {
		fsys := NewMemFS()
		a := memRun(t, fsys, "/a", map[uint64]uint64{1: 10, 2: 20, 3: 30}, nil, 0)
		b := memRun(t, fsys, "/b", map[uint64]uint64{2: 21, 4: 40}, nil, 0)
		c := memRun(t, fsys, "/c", map[uint64]uint64{2: 22, 3: 0}, nil, 0)
		out, err := fsys.Create("/o")
		require.NoError(t, err)
		_, err = MergeRuns(out, []*RunReader{a, b, c}, MergeOptions{
			Value: func(key, old, nw []byte) ([]byte, bool, error) {
				return nw, binary.BigEndian.Uint64(nw) != 0, nil
			},
			Head: func([]byte, []byte) ([]byte, error) { return nil, assert.AnError },
			Fold: func(acc, k, v []byte) ([]byte, error) {
				n := uint64(0)
				if len(acc) == 8 {
					n = binary.BigEndian.Uint64(acc)
				}
				return u64(n + 1), nil
			},
		})
		require.NoError(t, err)
		r := memOpen(t, fsys, "/o")
		checkRun(t, r, map[uint64]uint64{1: 10, 2: 22, 4: 40})
		assert.Equal(t, uint64(3), binary.BigEndian.Uint64(r.Head()))
	})

	t.Run("Map sees every output entry, singletons included, and may drop it", func(t *testing.T) {
		fsys := NewMemFS()
		a := memRun(t, fsys, "/a", map[uint64]uint64{1: 10, 2: 20, 3: 30, 5: 50}, nil, 0)
		b := memRun(t, fsys, "/b", map[uint64]uint64{3: 31, 4: 40, 6: 60}, nil, 0)
		out, err := fsys.Create("/o")
		require.NoError(t, err)
		var sum uint64
		info, err := MergeRuns(out, []*RunReader{a, b}, MergeOptions{
			Map: func(k, v []byte) ([]byte, bool, error) {
				if binary.BigEndian.Uint64(k)%2 == 0 { // the even keys, singletons 2, 4, 6 included
					return nil, false, nil
				}
				return u64(binary.BigEndian.Uint64(v) + 1), true, nil
			},
			Fold: func(acc, k, v []byte) ([]byte, error) { sum += binary.BigEndian.Uint64(v); return u64(sum), nil },
		})
		require.NoError(t, err)
		assert.Equal(t, int64(3), info.Count, "keys 1, 3 and 5")
		r := memOpen(t, fsys, "/o")
		checkRun(t, r, map[uint64]uint64{1: 11, 3: 32, 5: 51})
		assert.Equal(t, uint64(11+32+51), binary.BigEndian.Uint64(r.Head()), "Fold ran after Map")
	})

	t.Run("heads without a merge function are an error, not a silent drop", func(t *testing.T) {
		fsys := NewMemFS()
		h := memRun(t, fsys, "/h", map[uint64]uint64{1: 1}, []byte("x"), 0)
		out, err := fsys.Create("/o")
		require.NoError(t, err)
		_, err = MergeRuns(out, []*RunReader{h}, MergeOptions{})
		assert.ErrorIs(t, err, ErrNoHeadMerge)
	})

	t.Run("reports an error from the combiner, the map or the fold", func(t *testing.T) {
		fsys := NewMemFS()
		a := memRun(t, fsys, "/a", map[uint64]uint64{1: 1}, nil, 0)
		b := memRun(t, fsys, "/b", map[uint64]uint64{1: 2}, nil, 0)
		for name, o := range map[string]MergeOptions{
			"value": {Value: func([]byte, []byte, []byte) ([]byte, bool, error) { return nil, false, assert.AnError }},
			"map":   {Map: func([]byte, []byte) ([]byte, bool, error) { return nil, false, assert.AnError }},
			"fold":  {Fold: func([]byte, []byte, []byte) ([]byte, error) { return nil, assert.AnError }},
		} {
			out, err := fsys.Create("/o_" + name)
			require.NoError(t, err)
			_, err = MergeRuns(out, []*RunReader{a, b}, o)
			require.ErrorIsf(t, err, assert.AnError, "option %s", name)
		}
	})

	t.Run("reports an error from the head merge", func(t *testing.T) {
		fsys := NewMemFS()
		a := memRun(t, fsys, "/a", map[uint64]uint64{1: 1}, []byte("h"), 0)
		out, err := fsys.Create("/o")
		require.NoError(t, err)
		_, err = MergeRuns(out, []*RunReader{a}, MergeOptions{
			Head: func([]byte, []byte) ([]byte, error) { return nil, assert.AnError },
		})
		assert.ErrorIs(t, err, assert.AnError)
	})

	t.Run("no input is an empty run", func(t *testing.T) {
		fsys := NewMemFS()
		out, err := fsys.Create("/o")
		require.NoError(t, err)
		info, err := MergeRuns(out, nil, MergeOptions{})
		require.NoError(t, err)
		assert.Zero(t, info.Count)
		assert.Zero(t, memOpen(t, fsys, "/o").Count())
	})

	t.Run("the output is ascending and holds the oracle's values", func(t *testing.T) {
		rnd := rand.New(rand.NewSource(7))
		for trial := 0; trial < 30; trial++ {
			fsys := NewMemFS()
			k := 1 + rnd.Intn(5)
			var ins []*RunReader
			oracle := map[uint64]uint64{}
			var headSum uint64
			for i := 0; i < k; i++ {
				kvs := map[uint64]uint64{}
				for j := rnd.Intn(300); j > 0; j-- {
					kvs[uint64(rnd.Intn(500))] = uint64(rnd.Intn(1000))
				}
				for key, v := range kvs {
					oracle[key] += v
				}
				headSum += uint64(len(kvs))
				ins = append(ins, memRun(t, fsys, fmt.Sprintf("/in%d", i), kvs, agg.Count{}.Put(nil, uint64(len(kvs))), 128))
			}
			out, err := fsys.Create("/out")
			require.NoError(t, err)
			info, err := MergeRuns(out, ins, MergeOptions{
				Value: func(key, a, b []byte) ([]byte, bool, error) {
					return u64(binary.BigEndian.Uint64(a) + binary.BigEndian.Uint64(b)), true, nil
				},
				Head:       AggHead[uint64](agg.Count{}),
				BlockBytes: 128,
			})
			require.NoErrorf(t, err, "trial %d", trial)

			r := memOpen(t, fsys, "/out")
			require.Equalf(t, int64(len(oracle)), r.Count(), "trial %d", trial)
			require.Equalf(t, info.Count, r.Count(), "trial %d", trial)
			got, _, err := agg.Count{}.Get(r.Head())
			require.NoError(t, err)
			require.Equalf(t, headSum, got, "trial %d: the head is the monoid sum of the inputs'", trial)

			it := r.Iter(nil)
			var prev []byte
			for {
				kk, vv, ok := it.Next()
				if !ok {
					break
				}
				if prev != nil {
					require.Negativef(t, bytes.Compare(prev, kk), "trial %d: not ascending", trial)
				}
				prev = append(prev[:0], kk...)
				require.Equalf(t, oracle[binary.BigEndian.Uint64(kk)], binary.BigEndian.Uint64(vv), "trial %d key %x", trial, kk)
			}
			require.NoError(t, it.Err())
		}
	})
}

func TestAggHead(t *testing.T) {
	a := agg.Count{}
	h := AggHead[uint64](a)

	t.Run("merges two encoded states", func(t *testing.T) {
		x, err := h(a.Put(nil, 3), a.Put(nil, 4))
		require.NoError(t, err)
		got, _, err := a.Get(x)
		require.NoError(t, err)
		assert.Equal(t, uint64(7), got)
	})

	t.Run("an empty accumulator takes the state as it is", func(t *testing.T) {
		x, err := h(nil, a.Put(nil, 3))
		require.NoError(t, err)
		got, _, err := a.Get(x)
		require.NoError(t, err)
		assert.Equal(t, uint64(3), got)
	})

	t.Run("folds a sequence of states", func(t *testing.T) {
		var x []byte
		var err error
		for _, n := range []uint64{1, 2, 3, 4} {
			x, err = h(x, a.Put(nil, n))
			require.NoError(t, err)
		}
		got, _, err := a.Get(x)
		require.NoError(t, err)
		assert.Equal(t, uint64(10), got)
	})

	t.Run("reports a state it cannot decode", func(t *testing.T) {
		_, err := h(a.Put(nil, 1), []byte{1})
		assert.Error(t, err)
		_, err = h([]byte{1}, a.Put(nil, 1))
		assert.Error(t, err)
	})
}
