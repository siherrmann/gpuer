package shaders

import (
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
	"github.com/stretchr/testify/require"
)

func TestKVTreeCompactKernel(t *testing.T) {
	t.Run("TreeAttention_KVCompact", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		requireTreeAttention(t, bh)
		comp, ok := bh.Me.(interface {
			KVTreeCompact(ctx backend.DriverContext, kv, table, moves backend.DevicePtr, nRegions, rows, maxMoves int, perSeqFloats uint64, blockBytes int) error
		})
		require.True(t, ok, "every math engine implements KVTreeCompact")
		// Two regions of different shape (one linear, one ring of 48 slots), 3 rows.
		type region struct{ off, nKV, hd, slots, ring int }
		regs := []region{{0, 2, 16, 128, 0}, {2 * 128 * 16, 1, 32, 48, 48}}
		perSeq := 2*128*16 + 48*32
		const rows, maxMoves = 3, 5
		kv := randF32(rows*perSeq, 9, 1)
		tab := []int64{}
		for _, r := range regs {
			tab = append(tab, int64(r.off), int64(r.nKV), int64(r.hd), int64(r.slots), int64(r.ring))
		}
		// (src,dst) pairs, dst increasing, src >= dst, src of later move never an earlier dst.
		moves := make([]int32, rows*(1+2*maxMoves))
		set := func(row int, pairs ...[2]int32) {
			m := moves[row*(1+2*maxMoves):]
			m[0] = int32(len(pairs))
			for i, p := range pairs {
				m[1+2*i], m[2+2*i] = p[0], p[1]
			}
		}
		set(0, [2]int32{11, 10}, [2]int32{13, 11}, [2]int32{14, 12})
		set(1, [2]int32{47, 45}, [2]int32{51, 46}, [2]int32{52, 47}) // wraps the ring
		set(2)
		dKV, _ := bh.D.Alloc(int64(len(kv)) * 4)
		defer bh.D.Free(dKV)
		require.NoError(t, bh.D.MemcpyH2D(dKV, f32Bytes(kv)))
		dTab, _ := bh.D.Alloc(int64(len(tab)) * 8)
		defer bh.D.Free(dTab)
		require.NoError(t, bh.D.MemcpyH2D(dTab, unsafe.Slice((*byte)(unsafe.Pointer(&tab[0])), len(tab)*8)))
		dMv, _ := bh.D.Alloc(int64(len(moves)) * 4)
		defer bh.D.Free(dMv)
		require.NoError(t, bh.D.MemcpyH2D(dMv, i32Bytes(moves)))
		require.NoError(t, comp.KVTreeCompact(bh.Ctx, dKV, dTab, dMv, len(regs), rows, maxMoves, uint64(perSeq), 0))
		require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(t, bh.D.SynchronizeDevice())
		got := downloadFloatsTB(t, bh.D, dKV, len(kv))

		want := append([]float32(nil), kv...)
		for row := 0; row < rows; row++ {
			m := moves[row*(1+2*maxMoves):]
			for j := 0; j < int(m[0]); j++ {
				src, dst := int(m[1+2*j]), int(m[2+2*j])
				for _, r := range regs {
					s, d := src, dst
					if r.ring > 0 {
						s, d = s%r.ring, d%r.ring
					}
					for h := 0; h < r.nKV; h++ {
						for x := 0; x < r.hd; x++ {
							base := row*perSeq + r.off + h*r.slots*r.hd
							want[base+d*r.hd+x] = want[base+s*r.hd+x]
						}
					}
				}
			}
		}
		for i := range want {
			require.Equalf(t, want[i], got[i], "elem %d", i)
		}
	})
}

func TestKVTreeCompactQKernel(t *testing.T) {
	t.Run("TreeAttention_QuantKVStoreAndCompact", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		requireTreeAttention(t, bh)
		comp, ok := bh.Me.(interface {
			KVTreeCompact(ctx backend.DriverContext, kv, table, moves backend.DevicePtr, nRegions, rows, maxMoves int, perSeqFloats uint64, blockBytes int) error
		})
		require.True(t, ok)
		for _, format := range []string{"q8_0", "q4_1"} {
			bb := map[string]int{"q8_0": 36, "q4_1": 24}[format]
			t.Run(format, func(t *testing.T) {
				const B, nKV, hd, msl = 2, 2, 64, 256
				ts := testTree
				T := ts.slots()
				BT := B * T
				bases := []int{100, 40}
				row := nKV * hd
				perSeq := nKV * msl * hd
				bph := hd / 32
				kv := randF32(2*BT*row, 5, 1)
				act, _ := bh.D.Alloc(int64(len(kv)) * 4)
				defer bh.D.Free(act)
				require.NoError(t, bh.D.MemcpyH2D(act, f32Bytes(kv)))
				planeBytes := B * perSeq / 32 * bb
				pool, _ := bh.D.Alloc(int64(2 * planeBytes))
				defer bh.D.Free(pool)
				require.NoError(t, bh.D.MemcpyH2D(pool, make([]byte, 2*planeBytes)))
				sp := treeSeqPos(ts, bases)
				dSeqPos, _ := bh.D.Alloc(int64(len(sp)) * 4)
				defer bh.D.Free(dSeqPos)
				require.NoError(t, bh.D.MemcpyH2D(dSeqPos, i32Bytes(sp)))
				st := make([]uint32, 16)
				st[0], st[1], st[3], st[12], st[13], st[14] = uint32(bases[0]+3), msl, uint32(BT), uint32(perSeq), uint32(T), 1
				dState, _ := bh.D.Alloc(64)
				defer bh.D.Free(dState)
				require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
				cN, cHD, cW, cF := fixtures.MkC(t, bh, nKV), fixtures.MkC(t, bh, hd), fixtures.MkC(t, bh, msl), fixtures.MkC(t, bh, 2)
				fn, err := bh.ICBKernel(backend.KVStoreQuantKernel(format))
				require.NoError(t, err)
				icb, _ := bh.D.NewPlannedCommandBuffer(1)
				c := icb.CommandAtIndex(0)
				c.SetComputePipelineState(fn)
				c.SetKernelBuffer(act.Offset(0, int64(BT*row)*4), 0, 0)
				c.SetKernelBuffer(act.Offset(int64(BT*row)*4, int64(BT*row)*4), 0, 1)
				c.SetKernelBuffer(pool.Offset(0, int64(planeBytes)), 0, 2)
				c.SetKernelBuffer(pool.Offset(int64(planeBytes), int64(planeBytes)), 0, 3)
				c.SetKernelBuffer(dState, 0, 4)
				c.SetKernelBuffer(cN, 0, 5)
				c.SetKernelBuffer(cHD, 0, 6)
				c.SetKernelBuffer(cW, 0, 7)
				c.SetKernelBuffer(cF, 0, 8)
				c.SetKernelBuffer(dSeqPos, 0, 9)
				c.ConcurrentDispatchThreadgroups([3]uint32{uint32(nKV * bph), 16, 1}, [3]uint32{32, 1, 1})
				res := []backend.DevicePtr{act, pool, dState, cN, cHD, cW, cF, dSeqPos}
				require.NoError(t, bh.D.ExecutePlannedBulk(icb, 1, bh.Ctx.Stream, res))
				require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, bh.D.SynchronizeDevice())
				got := make([]byte, 2*planeBytes)
				require.NoError(t, bh.D.MemcpyD2H(got, pool))
				// Host expectation: the same rows quantized into their slots.
				for b := 0; b < B; b++ {
					for r := 0; r < T; r++ {
						bt := b*T + r
						for h := 0; h < nKV; h++ {
							for plane := 0; plane < 2; plane++ {
								src := kv[plane*BT*row+bt*row+h*hd : plane*BT*row+bt*row+(h+1)*hd]
								want, _ := quantizeKV(format, src)
								blk := (b*perSeq+(h*msl+bases[b]+r)*hd)/32*bb + plane*planeBytes
								// the rounding of a value on a quantization boundary may differ by one step
								wd, gd := dequantKV(format, want), dequantKV(format, got[blk:blk+len(want)])
								for i := range wd {
									require.InDeltaf(t, wd[i], gd[i], 0.14, "b%d row%d h%d plane%d elem %d", b, r, h, plane, i)
								}
							}
						}
					}
				}

				// Compaction on that pool: two regions over the K plane.
				tab := []int64{0, nKV, hd, msl, 0, int64(nKV * msl * hd), nKV, hd, 48, 48}
				dTab, _ := bh.D.Alloc(int64(len(tab)) * 8)
				defer bh.D.Free(dTab)
				require.NoError(t, bh.D.MemcpyH2D(dTab, unsafe.Slice((*byte)(unsafe.Pointer(&tab[0])), len(tab)*8)))
				const maxMoves = 4
				moves := make([]int32, B*(1+2*maxMoves))
				moves[0], moves[1], moves[2], moves[3], moves[4] = 2, 102, 101, 104, 102
				moves[1+2*maxMoves] = 0
				dMv, _ := bh.D.Alloc(int64(len(moves)) * 4)
				defer bh.D.Free(dMv)
				require.NoError(t, bh.D.MemcpyH2D(dMv, i32Bytes(moves)))
				require.NoError(t, comp.KVTreeCompact(bh.Ctx, pool, dTab, dMv, 2, B, maxMoves, uint64(perSeq), bb))
				require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, bh.D.SynchronizeDevice())
				after := make([]byte, 2*planeBytes)
				require.NoError(t, bh.D.MemcpyD2H(after, pool))
				want := append([]byte(nil), got...)
				rowB := hd / 32 * bb
				seqBytes := perSeq / 32 * bb
				for j := 0; j < 2; j++ {
					src, dst := int(moves[1+2*j]), int(moves[2+2*j])
					for h := 0; h < nKV; h++ { // region 0, row 0 (linear)
						copy(want[(h*msl+dst)*rowB:(h*msl+dst+1)*rowB], want[(h*msl+src)*rowB:(h*msl+src+1)*rowB])
					}
					for h := 0; h < nKV; h++ { // region 1: ring of 48 slots at float offset nKV*msl*hd
						base := nKV * msl * hd / 32 * bb
						s, d := src%48, dst%48
						copy(want[base+(h*48+d)*rowB:base+(h*48+d+1)*rowB], want[base+(h*48+s)*rowB:base+(h*48+s+1)*rowB])
					}
				}
				_ = seqBytes
				require.Equal(t, want, after)
			})
		}
	})
}
