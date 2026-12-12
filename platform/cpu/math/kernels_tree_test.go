package math

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
)

func TestMathEngine_KVTreeCompact(t *testing.T) {
	const nReg, rows, maxMoves = 3, 2, 4
	type geo struct{ nKV, hd, slots, ring int }
	geos := []geo{{2, 64, 40, 0}, {1, 128, 24, 0}, {2, 64, 16, 16}}
	for _, blockBytes := range []int{0, 36, 24} { // fp32, q8_0 (36 B), q4_1 (24 B)
		name := map[int]string{0: "fp32", 36: "q8_0", 24: "q4_1"}[blockBytes]
		t.Run(name+" matches the oracle", func(t *testing.T) {
			// per-region geometry and FLOAT offsets within a row's block
			tab := make([]int64, nReg*5)
			var off int64
			for r, g := range geos {
				tab[r*5], tab[r*5+1], tab[r*5+2], tab[r*5+3], tab[r*5+4] = off, int64(g.nKV), int64(g.hd), int64(g.slots), int64(g.ring)
				off += int64(g.nKV * g.slots * g.hd)
			}
			perSeqFloats := uint64(off)
			wpb := uint64(blockBytes) / 4
			slotWordsOf := func(hd int) uint64 { return uint64(hd) }
			offWords := func(o int64) uint64 { return uint64(o) }
			rowStride := perSeqFloats
			if blockBytes > 0 {
				slotWordsOf = func(hd int) uint64 { return uint64(hd) / 32 * wpb }
				offWords = func(o int64) uint64 { return uint64(o) / 32 * wpb }
				rowStride = perSeqFloats / 32 * wpb
			}
			pool := make([]uint32, rowStride*rows)
			for i := range pool {
				pool[i] = uint32(i*2654435761 + 1)
			}
			moves := make([]int32, rows*(1+2*maxMoves))
			set := func(row int, mv [][2]int32) {
				base := row * (1 + 2*maxMoves)
				moves[base] = int32(len(mv))
				for j, m := range mv {
					moves[base+1+2*j], moves[base+2+2*j] = m[0], m[1]
				}
			}
			set(0, [][2]int32{{9, 5}, {12, 6}, {14, 7}}) // path nodes at scratch slots 9,12,14 -> 5,6,7
			set(1, [][2]int32{{20, 11}, {21, 12}})
			want := hostCompact(pool, tab, moves, nReg, rows, maxMoves, rowStride, slotWordsOf, offWords)

			e := NewMathEngine(cpu.NewDriver())
			tabB := cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&tab[0])), len(tab)*8))
			mvB := cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&moves[0])), len(moves)*4))
			require.NoError(t, e.KVTreeCompact(backend.DriverContext{}, wordsPtr(pool), tabB, mvB, nReg, rows, maxMoves, perSeqFloats, blockBytes))
			require.Equal(t, want, pool)
			require.NotEqual(t, want[0], uint32(0)) // sanity: the oracle did move something
		})
	}

	e := NewMathEngine(cpu.NewDriver())
	ctx := backend.DriverContext{}
	tab := []int64{0, 1, 4, 8, 0}
	i64 := func(s []int64) *cpu.DevicePtr {
		return cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*8))
	}
	t.Run("no regions or rows is a no-op", func(t *testing.T) {
		assert.NoError(t, e.KVTreeCompact(ctx, nil, nil, nil, 0, 1, 1, 0, 0))
		assert.NoError(t, e.KVTreeCompact(ctx, nil, nil, nil, 1, 0, 1, 0, 0))
	})
	t.Run("table too small", func(t *testing.T) {
		assert.Error(t, e.KVTreeCompact(ctx, wordsPtr(make([]uint32, 64)), i64(tab[:3]), devI(make([]int32, 3)), 1, 1, 1, 32, 0))
	})
	t.Run("moves too small", func(t *testing.T) {
		assert.Error(t, e.KVTreeCompact(ctx, wordsPtr(make([]uint32, 64)), i64(tab), devI(make([]int32, 2)), 1, 1, 1, 32, 0))
	})
	t.Run("move count above the maximum", func(t *testing.T) {
		assert.Error(t, e.KVTreeCompact(ctx, wordsPtr(make([]uint32, 64)), i64(tab), devI([]int32{2, 0, 1, 1, 2}), 1, 1, 1, 32, 0))
	})
	t.Run("move outside the pool", func(t *testing.T) {
		assert.Error(t, e.KVTreeCompact(ctx, wordsPtr(make([]uint32, 8)), i64(tab), devI([]int32{1, 6, 1}), 1, 1, 1, 32, 0))
	})
	t.Run("identity move leaves the pool unchanged", func(t *testing.T) {
		pool := []uint32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
		want := append([]uint32(nil), pool...)
		require.NoError(t, e.KVTreeCompact(ctx, wordsPtr(pool), i64(tab), devI([]int32{1, 1, 1}), 1, 1, 1, 32, 0))
		assert.Equal(t, want, pool)
	})
}

func TestCpuWords(t *testing.T) {
	t.Run("views the buffer as words", func(t *testing.T) {
		assert.Equal(t, []uint32{1, 2}, cpuWords(wordsPtr([]uint32{1, 2})))
	})
	t.Run("not a cpu buffer", func(t *testing.T) {
		assert.Nil(t, cpuWords(nil))
	})
	t.Run("buffer smaller than a word", func(t *testing.T) {
		assert.Nil(t, cpuWords(cpu.WrapBytes(make([]byte, 3))))
	})
}

func TestCpuInt64s(t *testing.T) {
	t.Run("views the buffer as int64", func(t *testing.T) {
		v := []int64{-1, 5}
		assert.Equal(t, v, cpuInt64s(cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), 16))))
	})
	t.Run("not a cpu buffer", func(t *testing.T) {
		assert.Nil(t, cpuInt64s(nil))
	})
	t.Run("buffer smaller than eight bytes", func(t *testing.T) {
		assert.Nil(t, cpuInt64s(cpu.WrapBytes(make([]byte, 7))))
	})
}
