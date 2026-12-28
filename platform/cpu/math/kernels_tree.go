package math

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// KVTreeCompact moves the accepted path of a tree-verification round to its
// contiguous KV slots (the CPU platform's counterpart of
// gpubase.MathEngineBase.KVTreeCompact, kv_tree_compact_kernel in kv_cache.hip).
//
// table holds nRegions entries of 5 int64 {float offset in the row's KV block, kv
// heads, head dim, slots per head, ring length (0 = linear)} (one region per layer and
// plane); moves holds rows x (1 + 2*maxMoves) int32: the move count, then (src slot,
// dst slot) pairs in path order. blockBytes 0 addresses an fp32 pool; otherwise a
// quantized pool whose 32-float blocks are blockBytes bytes (the table still holds
// FLOAT offsets and geometry; the copy moves 4-byte words, both block formats are
// whole words). Moves of one head run in order: dst slot j is never the source of a
// later move (the path's j-th node sits at slot >= j), so reading before overwriting
// is safe; different (region, row, head, word) elements are independent.
func (e *MathEngine) KVTreeCompact(ctx backend.DriverContext, kv, table, moves backend.DevicePtr, nRegions, rows, maxMoves int, perSeqFloats uint64, blockBytes int) error {
	if nRegions < 1 || rows < 1 {
		return nil
	}
	words := cpuWords(kv)
	tab := cpuInt64s(table)
	mv := toInt32Slice(moves)
	if len(tab) < nRegions*5 {
		return fmt.Errorf("kv_tree_compact: table holds %d entries, need %d", len(tab), nRegions*5)
	}
	mstride := 1 + 2*maxMoves
	if len(mv) < rows*mstride {
		return fmt.Errorf("kv_tree_compact: moves hold %d ints, need %d", len(mv), rows*mstride)
	}
	var wpb, rowStride uint64 // words per 32-float block (0: fp32), words per sequence
	rowStride = perSeqFloats
	if blockBytes > 0 {
		wpb = uint64(blockBytes) / 4
		rowStride = (perSeqFloats / 32) * wpb
	}
	var bad error
	var badMu sync.Mutex
	fail := func(err error) {
		badMu.Lock()
		bad = err
		badMu.Unlock()
	}
	parallelFor(nRegions*rows, 1, func(lo, hi int) {
		for w := lo; w < hi; w++ {
			reg, row := w/rows, w%rows
			ent := tab[reg*5 : reg*5+5]
			m := mv[row*mstride : (row+1)*mstride]
			nMoves := int(m[0])
			if nMoves <= 0 {
				continue
			}
			if nMoves > maxMoves {
				fail(fmt.Errorf("kv_tree_compact: row %d has %d moves, max %d", row, nMoves, maxMoves))
				return
			}
			nKV, hd, headSlots, ring := int(ent[1]), int(ent[2]), intconv.To[uint64](ent[3]), int(ent[4])
			// element geometry: an fp32 slot is hd words; a quantized slot is hd/32 blocks
			slotWords, off := intconv.To[uint64](hd), intconv.To[uint64](ent[0])
			if blockBytes > 0 {
				slotWords, off = (intconv.To[uint64](hd)/32)*wpb, (intconv.To[uint64](ent[0])/32)*wpb
			}
			base := intconv.To[uint64](row)*rowStride + off
			for h := 0; h < nKV; h++ {
				head := base + uint64(h)*headSlots*slotWords
				for j := 0; j < nMoves; j++ {
					src, dst := int(m[1+2*j]), int(m[2+2*j])
					if src == dst {
						continue
					}
					if ring > 0 {
						src, dst = src%ring, dst%ring
					}
					s0, d0 := head+intconv.To[uint64](src)*slotWords, head+intconv.To[uint64](dst)*slotWords
					if s0+slotWords > uint64(len(words)) || d0+slotWords > uint64(len(words)) {
						fail(fmt.Errorf("kv_tree_compact: region %d row %d move %d->%d is outside the KV pool", reg, row, src, dst))
						return
					}
					copy(words[d0:d0+slotWords], words[s0:s0+slotWords])
				}
			}
		}
	})
	return bad
}

func cpuWords(p backend.DevicePtr) []uint32 {
	d, ok := p.(*cpu.DevicePtr)
	if !ok || d == nil || d.Size() < 4 {
		return nil
	}
	b := d.Bytes()
	return membytes.As[uint32](b)
}

func cpuInt64s(p backend.DevicePtr) []int64 {
	d, ok := p.(*cpu.DevicePtr)
	if !ok || d == nil || d.Size() < 8 {
		return nil
	}
	b := d.Bytes()
	return membytes.As[int64](b)
}
