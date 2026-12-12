package shaders

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/require"
)

func TestFlashDecodeBatchedMergeSink(t *testing.T) {
	t.Run("AttentionSinkMatchesReference", func(t *testing.T) {
		type tc struct {
			name                    string
			nHeads, nKV, hd, window int
			seqs, T, base, valid    int
			tiled                   bool
		}
		cases := []tc{
			{"pair_global", 8, 2, 128, 0, 1, 1, 37, 1, false},
			{"pair_window", 8, 2, 128, 40, 2, 1, 90, 1, false},
			{"pair_batched_rows", 8, 2, 128, 0, 1, 5, 20, 5, false},
			{"tiled_global", 8, 2, 128, 0, 1, 32, 0, 32, true},
			{"tiled_window", 8, 2, 128, 24, 1, 32, 70, 32, true},
			{"tiled_two_seqs_ragged", 8, 2, 128, 0, 2, 16, 10, 11, true},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				rows := c.seqs * c.T
				maxSeq := 512
				qElems := rows * c.nHeads * c.hd
				scratch := rows * c.nHeads * 16 * (c.hd + 2)
				kvSeq := c.nKV * maxSeq * c.hd
				kFloats := c.seqs * kvSeq
				scale := float32(1.0 / math.Sqrt(float64(c.hd)))

				q := harness.GenerateRandomFloats(21, qElems, -1, 1)
				kv := harness.GenerateRandomFloats(22, 2*kFloats, -1, 1)
				sinks := harness.GenerateRandomFloats(23, c.nHeads, -2, 2)
				pos := make([]int32, rows)
				for s := 0; s < c.seqs; s++ {
					for r := 0; r < c.T; r++ {
						p := c.base + r
						if r >= c.valid {
							p = c.base + c.valid - 1
						}
						pos[s*c.T+r] = int32(p)
					}
				}

				act := make([]float32, 2*qElems+scratch)
				copy(act, q)
				dAct := bh.AllocFloats(t, act)
				defer d.Free(dAct)
				dKV := bh.AllocFloats(t, kv)
				defer d.Free(dKV)
				st := make([]uint32, 16)
				st[0], st[1], st[3], st[13] = uint32(c.base), uint32(maxSeq), uint32(rows), uint32(c.T)
				dState, err := d.Alloc(64)
				require.NoError(t, err)
				defer d.Free(dState)
				require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
				dPos, err := d.Alloc(int64(rows) * 4)
				require.NoError(t, err)
				defer d.Free(dPos)
				require.NoError(t, d.MemcpyH2D(dPos, unsafe.Slice((*byte)(unsafe.Pointer(&pos[0])), rows*4)))
				// weights pool holds the sinks at a nonzero (aligned) byte offset
				const sinkOff = 256
				wFloats := make([]float32, 1024)
				copy(wFloats[sinkOff/4:], sinks)
				dW := bh.AllocFloats(t, wFloats)
				defer d.Free(dW)

				prog, err := gprogram.NewProgramBuilder().
					FlashAttentionBatchedDecodeSplitRingSink(0, 0, uint64(kFloats), uint64(qElems), uint64(2*qElems),
						rows, c.nHeads, c.nKV, c.hd, scale, 0, c.window, 0, sinkOff).Build()
				require.NoError(t, err)
				rowsPerSeq := 0
				if c.tiled {
					rowsPerSeq = c.T
				}
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{
					ActPool: dAct, Weights: dW, KV: dKV, State: dState, SeqPos: dPos, RowsPerSeq: rowsPerSeq,
				})
				require.NoError(t, err)
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				out := make([]float32, qElems)
				require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), qElems*4), dAct.Offset(int64(qElems)*4, int64(qElems)*4)))

				// float64 reference
				var ss float64
				want := make([]float64, qElems)
				gqa := c.nHeads / c.nKV
				for row := 0; row < rows; row++ {
					s := row / c.T
					p := int(pos[row])
					lo := 0
					if c.window > 0 && p+1 > c.window {
						lo = p + 1 - c.window
					}
					for h := 0; h < c.nHeads; h++ {
						kvh := h / gqa
						qv := q[(row*c.nHeads+h)*c.hd : (row*c.nHeads+h+1)*c.hd]
						sc := make([]float64, 0, p+2)
						for k := lo; k <= p; k++ {
							kk := kv[s*kvSeq+kvh*maxSeq*c.hd+k*c.hd:]
							var dot float64
							for i := 0; i < c.hd; i++ {
								dot += float64(qv[i]) * float64(kk[i])
							}
							sc = append(sc, dot*float64(scale))
						}
						mx := float64(sinks[h])
						for _, v := range sc {
							mx = math.Max(mx, v)
						}
						den := math.Exp(float64(sinks[h]) - mx)
						for i := range sc {
							sc[i] = math.Exp(sc[i] - mx)
							den += sc[i]
						}
						for i := 0; i < c.hd; i++ {
							var acc float64
							for k := lo; k <= p; k++ {
								vv := kv[kFloats+s*kvSeq+kvh*maxSeq*c.hd+k*c.hd+i]
								acc += sc[k-lo] * float64(vv)
							}
							v := acc / den
							want[(row*c.nHeads+h)*c.hd+i] = v
							ss += v * v
						}
					}
				}
				rms := math.Sqrt(ss / float64(len(want)))
				bad := 0
				maxd := 0.0
				for i := range want {
					dd := math.Abs(float64(out[i]) - want[i])
					if math.IsNaN(float64(out[i])) || dd > 1.5e-2*rms+1e-4 {
						bad++
					}
					maxd = math.Max(maxd, dd)
				}
				t.Log(fmt.Sprintf("rms %.3g maxdiff %.3g bad %d/%d cmds %d", rms, maxd, bad, len(want), compiled.NumCommands))
				require.Zero(t, bad)
			})
		}
	})
}
