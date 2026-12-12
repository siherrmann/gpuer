package shaders

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestKVQuantFlashDecode(t *testing.T) {
	t.Run("QuantKVAttentionMatchesDequantizedFP32", func(t *testing.T) {
		type tc struct {
			name                     string
			nHeads, nKV, hd          int
			window                   int
			softcap                  float32
			seqs, T, base, validRows int
		}
		cases := []tc{
			{"gemma_256_gqa4", 8, 2, 256, 0, 0, 1, 64, 0, 64},
			{"gemma_256_window128_softcap", 8, 2, 256, 128, 30, 1, 64, 200, 64},
			{"gemma_global_512", 8, 2, 512, 0, 0, 1, 32, 100, 32},
			{"llama_64_gqa3", 9, 3, 64, 0, 0, 1, 64, 0, 41},
			{"qwen_128_gqa7_ragged_tail", 28, 4, 128, 0, 0, 1, 64, 130, 37},
			{"two_sequences", 8, 2, 128, 0, 0, 2, 32, 40, 32},
		}
		for _, format := range backend.KVQuantFormats {
			for _, tiled := range []bool{false, true} {
				for _, c := range cases {
					name := fmt.Sprintf("%s/%s/tiled=%v", format, c.name, tiled)
					t.Run(name, func(t *testing.T) {
						bh := harness.NewRaw(t)
						defer bh.Close()
						kvQuantKernels(t, bh, format)
						d := bh.D
						ref := hostBlocks(format)

						rows := c.seqs * c.T
						maxSeq := 1024
						qElems := rows * c.nHeads * c.hd
						scratch := rows * c.nHeads * 16 * (c.hd + 2)
						kvSeq := c.nKV * maxSeq * c.hd
						kFloats := c.seqs * kvSeq

						q := harness.GenerateRandomFloats(11, qElems, -1, 1)
						kv := harness.GenerateRandomFloats(12, 2*kFloats, -1, 1)
						qBytes := ref.quantizePool(kv)
						kvDeq := ref.dequantizePool(qBytes)

						pos := make([]int32, rows)
						for s := 0; s < c.seqs; s++ {
							for r := 0; r < c.T; r++ {
								p := c.base + r
								if r >= c.validRows {
									p = c.base + c.validRows - 1
								}
								pos[s*c.T+r] = int32(p)
							}
						}

						run := func(quantPool bool) []float32 {
							act := make([]float32, 2*qElems+scratch)
							copy(act, q)
							dAct := bh.AllocFloats(t, act)
							defer d.Free(dAct)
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
							dW, err := d.Alloc(4096)
							require.NoError(t, err)
							defer d.Free(dW)

							bufs := gcompile.PlannedBuffers{ActPool: dAct, Weights: dW, State: dState, SeqPos: dPos}
							if tiled {
								bufs.RowsPerSeq = c.T
							}
							if quantPool {
								dKV, err := d.Alloc(int64(len(qBytes)))
								require.NoError(t, err)
								defer d.Free(dKV)
								require.NoError(t, d.MemcpyH2D(dKV, qBytes))
								bufs.KVQuant, bufs.KVQuantFmt, bufs.KVQuantBlkBytes = dKV, format, ref.blkBytes
							} else {
								dKV := bh.AllocFloats(t, kvDeq)
								defer d.Free(dKV)
								bufs.KV = dKV
							}
							prog, err := gprogram.NewProgramBuilder().
								FlashAttentionBatchedDecodeSplit(0, 0, uint64(kFloats), uint64(qElems), uint64(2*qElems),
									rows, c.nHeads, c.nKV, c.hd, 1.0/16.0, c.softcap, c.window).Build()
							require.NoError(t, err)
							compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, bufs)
							require.NoError(t, err)
							require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
							require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
							require.NoError(t, d.SynchronizeDevice())
							out := make([]float32, qElems)
							require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), qElems*4), dAct.Offset(int64(qElems)*4, int64(qElems)*4)))
							return out
						}

						want := run(false)
						got := run(true)
						var ss float64
						for _, v := range want {
							ss += float64(v) * float64(v)
						}
						rms := math.Sqrt(ss / float64(len(want)))
						require.Greater(t, rms, 0.0)
						bad, maxd := 0, 0.0
						for i := range want {
							dd := math.Abs(float64(got[i]) - float64(want[i]))
							if math.IsNaN(float64(got[i])) || dd > 1.5e-2*rms+1e-4 {
								bad++
							}
							maxd = math.Max(maxd, dd)
						}
						t.Log(fmt.Sprintf("rms %.3g maxdiff %.3g bad %d/%d", rms, maxd, bad, len(want)))
						require.Zero(t, bad)
					})
				}
			}
		}
	})

	t.Run("TorchQuantKVFlashDecode", func(t *testing.T) {
		cases := []kvAttnCase{
			{name: "gemma_hd256_gqa4_B1", nH: 8, nKV: 2, hd: 256, seqs: 1, T: 1, pos: []int32{63}},
			{name: "ragged_B4_hd128", nH: 8, nKV: 2, hd: 128, seqs: 4, T: 1, pos: []int32{0, 7, 100, 255}},
			{name: "window128_softcap2_hd256_B2", nH: 8, nKV: 2, hd: 256, window: 128, softcap: 2, seqs: 2, T: 1, pos: []int32{200, 30}, qRange: 3},
			{name: "window16_B3_hd128", nH: 8, nKV: 2, hd: 128, window: 16, seqs: 3, T: 1, pos: []int32{50, 7, 100}},
			{name: "llama_hd64_gqa3", nH: 9, nKV: 3, hd: 64, seqs: 1, T: 1, pos: []int32{40}},
			{name: "qwen_hd128_gqa7_B2", nH: 28, nKV: 4, hd: 128, seqs: 2, T: 1, pos: []int32{130, 129}},
			{name: "global_hd512", nH: 8, nKV: 2, hd: 512, seqs: 1, T: 1, pos: []int32{99}},
			{name: "single_block_hd32_pos16", nH: 4, nKV: 2, hd: 32, seqs: 2, T: 1, pos: []int32{16, 17}},
		}
		for i := range cases {
			cases[i].validRows = 1
			if cases[i].qRange == 0 {
				cases[i].qRange = 2
			}
		}
		runTorchQuantKVAttention(t, false, cases, 2e-4)
	})
}

func TestKVQuantStore(t *testing.T) {
	t.Run("QuantKVStoreBatchedMatchesHostQuantizer", func(t *testing.T) {
		type tc struct {
			name         string
			nKV, hd      int
			seqs, T      int
			base, window int
			circular     bool
		}
		cases := []tc{
			{"decode_B4", 2, 128, 4, 1, 17, 0, false},
			{"prefill_tile_one_seq", 4, 256, 1, 48, 0, 0, false},
			{"prefill_tile_offset_two_seqs", 2, 64, 2, 32, 100, 0, false},
			{"swa_ring", 2, 128, 1, 16, 90, 64, true},
		}
		for _, format := range backend.KVQuantFormats {
			for _, c := range cases {
				t.Run(format+"/"+c.name, func(t *testing.T) {
					bh := harness.NewRaw(t)
					defer bh.Close()
					kvQuantKernels(t, bh, format)
					d := bh.D
					ref := hostBlocks(format)

					rows := c.seqs * c.T
					maxSeq := 512
					rowElems := c.nKV * c.hd
					perSeq := 2 * c.nKV * maxSeq * c.hd // K plane then V plane per sequence region
					kPlane := uint64(c.nKV * maxSeq * c.hd)
					poolFloats := c.seqs * perSeq

					k := harness.GenerateRandomFloats(21, rows*rowElems, -2, 2)
					v := harness.GenerateRandomFloats(22, rows*rowElems, -2, 2)
					act := append(append([]float32{}, k...), v...)
					dAct := bh.AllocFloats(t, act)
					defer d.Free(dAct)

					pos := make([]int32, rows)
					for s := 0; s < c.seqs; s++ {
						for r := 0; r < c.T; r++ {
							pos[s*c.T+r] = int32(c.base + r)
						}
					}
					st := make([]uint32, 16)
					st[0], st[1], st[3], st[12], st[13] = uint32(c.base), uint32(maxSeq), uint32(rows), uint32(perSeq), uint32(c.T)
					dState, err := d.Alloc(64)
					require.NoError(t, err)
					defer d.Free(dState)
					require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
					dPos, err := d.Alloc(int64(rows) * 4)
					require.NoError(t, err)
					defer d.Free(dPos)
					require.NoError(t, d.MemcpyH2D(dPos, unsafe.Slice((*byte)(unsafe.Pointer(&pos[0])), rows*4)))
					dW, err := d.Alloc(4096)
					require.NoError(t, err)
					defer d.Free(dW)

					poolBytes := poolFloats / 32 * ref.blkBytes
					dKV, err := d.Alloc(int64(poolBytes))
					require.NoError(t, err)
					defer d.Free(dKV)
					require.NoError(t, d.MemcpyH2D(dKV, make([]byte, poolBytes)))

					// K plane at float offset 0 of each sequence region, V plane after it.
					prog, err := gprogram.NewProgramBuilder().
						KVStoreBatchedDecode(0, uint64(rows*rowElems), 0, kPlane, c.nKV, c.hd, c.window, c.circular).Build()
					require.NoError(t, err)
					compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{
						ActPool: dAct, Weights: dW, State: dState, SeqPos: dPos,
						KVQuant: dKV, KVQuantFmt: format, KVQuantBlkBytes: ref.blkBytes,
					})
					require.NoError(t, err)
					require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
					require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
					require.NoError(t, d.SynchronizeDevice())
					got := make([]byte, poolBytes)
					require.NoError(t, d.MemcpyD2H(got, dKV))

					// Host reference: the same rows quantized into the same slots.
					want := make([]byte, poolBytes)
					bph := c.hd / 32
					for bt := 0; bt < rows; bt++ {
						seq := bt / c.T
						slot := int(pos[bt])
						headSlots := maxSeq
						if c.circular && c.window > 0 {
							slot %= c.window
							headSlots = c.window // ring: window is the ring length R, heads stride by R slots
						}
						for h := 0; h < c.nKV; h++ {
							for b := 0; b < bph; b++ {
								src := bt*rowElems + h*c.hd + b*32
								for plane, data := range [][]float32{k, v} {
									blk := (seq*perSeq+plane*int(kPlane))/32 + (h*headSlots+slot)*bph + b
									ref.quant(data[src:src+32], want[blk*ref.blkBytes:(blk+1)*ref.blkBytes])
								}
							}
						}
					}
					bad := 0
					for i := range want {
						if got[i] != want[i] {
							bad++
						}
					}
					require.Zero(t, bad, "%d of %d pool bytes differ from the host quantizer", bad, len(want))
				})
			}
		}
	})

	t.Run("QuantKVRejectsFusedFP32OnlyOps", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		d := bh.D
		dAct := bh.AllocFloats(t, make([]float32, 1<<16))
		defer d.Free(dAct)
		dW, err := d.Alloc(4096)
		require.NoError(t, err)
		defer d.Free(dW)
		dState, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(dState)
		dKV, err := d.Alloc(1 << 20)
		require.NoError(t, err)
		defer d.Free(dKV)
		bufs := gcompile.PlannedBuffers{
			ActPool: dAct, Weights: dW, State: dState,
			KVQuant: dKV, KVQuantFmt: backend.KV_QUANT_Q_8_0, KVQuantBlkBytes: 36,
		}

		t.Run("RoPE with the K-cache write fused", func(t *testing.T) {
			prog, err := gprogram.NewProgramBuilder().
				RoPEAdvanced(0, 4096, 4, 2, 128, gprogram.RoPEConfig{
					Mode: gprogram.RO_PE_NEO_X, RotaryDim: 128, ThetaBase: 10000, FuseKCache: true, KCacheOffset: 0,
				}).Build()
			require.NoError(t, err)
			_, err = gcompile.CompileProgram(d, bh.Me.Module(), prog, bufs)
			require.ErrorContains(t, err, "quantized KV pool")
		})
	})

	t.Run("TorchQuantKVStore", func(t *testing.T) {
		env := torchref.Shared(t)

		type tc struct {
			name       string
			nKV, hd    int
			pos        []int32 // one entry per row (seqs*T)
			seqs, T    int
			window     int
			circular   bool
			degenerate bool // zero block + constant block among the rows
		}
		seqPos := func(seqs, T, base int) []int32 {
			p := make([]int32, seqs*T)
			for s := 0; s < seqs; s++ {
				for r := 0; r < T; r++ {
					p[s*T+r] = int32(base + r)
				}
			}
			return p
		}
		cases := []tc{
			{name: "decode_B4_samepos", nKV: 2, hd: 128, pos: seqPos(4, 1, 17), seqs: 4, T: 1},
			{name: "decode_B3_ragged_pos", nKV: 2, hd: 128, pos: []int32{5, 40, 200}, seqs: 3, T: 1},
			{name: "prefill_tile_one_seq_hd256", nKV: 4, hd: 256, pos: seqPos(1, 48, 0), seqs: 1, T: 48},
			{name: "prefill_tile_offset_two_seqs_hd64", nKV: 2, hd: 64, pos: seqPos(2, 32, 100), seqs: 2, T: 32},
			{name: "single_block_hd32", nKV: 1, hd: 32, pos: seqPos(1, 17, 3), seqs: 1, T: 17},
			{name: "hd512_one_row", nKV: 2, hd: 512, pos: seqPos(1, 1, 9), seqs: 1, T: 1},
			{name: "swa_ring", nKV: 2, hd: 128, pos: seqPos(1, 16, 90), seqs: 1, T: 16, window: 64, circular: true},
			{name: "degenerate_zero_and_constant_blocks", nKV: 2, hd: 64, pos: seqPos(1, 4, 7), seqs: 1, T: 4, degenerate: true},
		}
		for _, format := range backend.KVQuantFormats {
			for _, c := range cases {
				t.Run(format+"/"+c.name, func(t *testing.T) {
					rows := c.seqs * c.T
					rowElems := c.nKV * c.hd
					bph := c.hd / 32
					const maxSeq = 512
					perSeq := 2 * c.nKV * maxSeq * c.hd // floats: K plane then V plane per sequence
					kPlane := c.nKV * maxSeq * c.hd
					for _, p := range c.pos {
						require.Less(t, int(p), maxSeq, "fixture position must fit the pool")
					}

					k := harness.GenerateRandomFloats(2101, rows*rowElems, -2, 2)
					v := harness.GenerateRandomFloats(2102, rows*rowElems, -2, 2)
					if c.degenerate {
						// row 0: all zeros (scale 0); row 1: constant 0.75 (q4_1 d == 0).
						for i := 0; i < rowElems; i++ {
							k[i], v[i] = 0, 0
							k[rowElems+i], v[rowElems+i] = 0.75, -0.75
						}
					}
					ref := env.Run(t, torchKVQuantizeScript, map[string]any{
						"fmt": format, "rows": rows, "nkv": c.nKV, "hd": c.hd,
					}, map[string]torchref.Tensor{
						"k": torchref.T(k, rows, c.nKV, c.hd),
						"v": torchref.T(v, rows, c.nKV, c.hd),
					})

					bh := harness.NewRaw(t)
					defer bh.Close()
					kvQuantKernels(t, bh, format)
					d := bh.D
					blkBytes := map[string]int{backend.KV_QUANT_Q_8_0: 36, backend.KV_QUANT_Q_4_1: 24}[format]

					dAct := bh.AllocFloats(t, append(append([]float32{}, k...), v...))
					defer d.Free(dAct)
					st := make([]uint32, 16)
					st[0], st[1], st[3], st[12], st[13] = uint32(c.pos[0]), maxSeq, uint32(rows), uint32(perSeq), uint32(c.T)
					dState, err := d.Alloc(64)
					require.NoError(t, err)
					defer d.Free(dState)
					require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
					dPos, err := d.Alloc(int64(rows) * 4)
					require.NoError(t, err)
					defer d.Free(dPos)
					require.NoError(t, d.MemcpyH2D(dPos, unsafe.Slice((*byte)(unsafe.Pointer(&c.pos[0])), rows*4)))
					dW, err := d.Alloc(4096)
					require.NoError(t, err)
					defer d.Free(dW)

					poolBytes := c.seqs * perSeq / 32 * blkBytes
					dKV, err := d.Alloc(int64(poolBytes))
					require.NoError(t, err)
					defer d.Free(dKV)
					require.NoError(t, d.MemcpyH2D(dKV, make([]byte, poolBytes)))

					prog, err := gprogram.NewProgramBuilder().
						KVStoreBatchedDecode(0, uint64(rows*rowElems), 0, uint64(kPlane), c.nKV, c.hd, c.window, c.circular).Build()
					require.NoError(t, err)
					compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{
						ActPool: dAct, Weights: dW, State: dState, SeqPos: dPos,
						KVQuant: dKV, KVQuantFmt: format, KVQuantBlkBytes: blkBytes,
					})
					require.NoError(t, err)
					require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
					require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
					require.NoError(t, d.SynchronizeDevice())
					got := make([]byte, poolBytes)
					require.NoError(t, d.MemcpyD2H(got, dKV))

					touched := make([]bool, poolBytes/blkBytes)
					var scaleBad, codeOff, codeBig, total, errBad int
					var worstScale float64
					for bt := 0; bt < rows; bt++ {
						seq := bt / c.T
						slot, headSlots := int(c.pos[bt]), maxSeq
						if c.circular && c.window > 0 {
							slot %= c.window
							headSlots = c.window // ring: window is the ring length R
						}
						for h := 0; h < c.nKV; h++ {
							for b := 0; b < bph; b++ {
								ri := (bt*c.nKV+h)*bph + b
								src := bt*rowElems + h*c.hd + b*32
								for plane, name := range []string{"k", "v"} {
									blk := (seq*perSeq+plane*kPlane)/32 + (h*headSlots+slot)*bph + b
									touched[blk] = true
									g := decodeKVQuantBlock(format, got[blk*blkBytes:(blk+1)*blkBytes])
									wantScale := float64(ref[name+"_scale"].Data[ri])
									wantMin := float64(ref[name+"_min"].Data[ri])
									ds := math.Abs(float64(g.scale) - wantScale)
									worstScale = math.Max(worstScale, ds)
									if ds > 1e-6*math.Abs(wantScale)+1e-12 || math.Abs(float64(g.min)-wantMin) > 1e-6*math.Abs(wantMin)+1e-12 {
										scaleBad++
									}
									data := k
									if plane == 1 {
										data = v
									}
									for i := 0; i < 32; i++ {
										total++
										wc := int(ref[name+"_codes"].Data[ri*32+i])
										if g.codes[i] != wc {
											codeOff++
											if g.codes[i]-wc > 1 || wc-g.codes[i] > 1 {
												codeBig++
											}
										}
										// quantisation error bound, independent of the reference codes
										deq := float64(g.codes[i])*float64(g.scale) + float64(g.min)
										if math.Abs(deq-float64(data[src+i])) > 0.5*float64(g.scale)*(1+1e-3)+1e-6 {
											errBad++
										}
									}
								}
							}
						}
					}
					assert.Zero(t, scaleBad, "scale/min blocks differing from torch (worst scale diff %g)", worstScale)
					assert.Zero(t, codeBig, "codes more than one step away from torch")
					assert.LessOrEqual(t, float64(codeOff), 1e-3*float64(total)+1, "codes differing from torch (rounding ties only): %d of %d", codeOff, total)
					assert.Zero(t, errBad, "dequantised values outside scale/2 of the source")

					stray := 0
					for blk, ok := range touched {
						if ok {
							continue
						}
						for _, by := range got[blk*blkBytes : (blk+1)*blkBytes] {
							if by != 0 {
								stray++
								break
							}
						}
					}
					assert.Zero(t, stray, "blocks outside the addressed slots were written")
				})
			}
		}
	})
}

func TestKVQuantFlashPrefill(t *testing.T) {
	t.Run("TorchQuantKVFlashPrefill", func(t *testing.T) {
		cases := []kvAttnCase{
			{name: "h48_hd32_tail17", nH: 4, nKV: 2, hd: 32, seqs: 1, T: 32, validRows: 17, pos: tileKVPositions(1, 32, 20, 17)},
			{name: "h80_hd64_gqa3_tail41", nH: 9, nKV: 3, hd: 64, seqs: 1, T: 64, validRows: 41, pos: tileKVPositions(1, 64, 0, 41)},
			{name: "h128_qwen_gqa7_tail37", nH: 28, nKV: 4, hd: 128, seqs: 1, T: 64, validRows: 37, pos: tileKVPositions(1, 64, 130, 37)},
			{name: "h128_two_sequences", nH: 8, nKV: 2, hd: 128, seqs: 2, T: 32, validRows: 32, pos: tileKVPositions(2, 32, 40, 32)},
			{name: "h256_gqa4", nH: 8, nKV: 2, hd: 256, seqs: 1, T: 64, validRows: 64, pos: tileKVPositions(1, 64, 0, 64)},
			{name: "h256_window128_softcap30", nH: 8, nKV: 2, hd: 256, window: 128, softcap: 30, seqs: 1, T: 64, validRows: 64, pos: tileKVPositions(1, 64, 200, 64), qRange: 4},
			{name: "h512_global", nH: 8, nKV: 2, hd: 512, seqs: 1, T: 32, validRows: 32, pos: tileKVPositions(1, 32, 100, 32)},
			{name: "h512_window64", nH: 8, nKV: 2, hd: 512, window: 64, seqs: 1, T: 32, validRows: 16, pos: tileKVPositions(1, 32, 100, 16)},
		}
		for i := range cases {
			if cases[i].qRange == 0 {
				cases[i].qRange = 2
			}
		}
		runTorchQuantKVAttention(t, true, cases, 1.5e-2)
	})
}

// kvQuantRef is a host reference for one KV block format.
type kvQuantRef struct {
	name     string
	blkBytes int
	quant    func(src []float32, dst []byte)
	dequant  func(src []byte, dst []float32)
}

func hostBlocks(name string) kvQuantRef {
	switch name {
	case backend.KV_QUANT_Q_4_1:
		return kvQuantRef{name: name, blkBytes: 24,
			quant: func(src []float32, dst []byte) {
				mn, mx := src[0], src[0]
				for _, x := range src[:32] {
					mn, mx = float32(math.Min(float64(mn), float64(x))), float32(math.Max(float64(mx), float64(x)))
				}
				d := (mx - mn) * (1.0 / 15.0)
				var inv float32
				if d > 0 {
					inv = 1 / d
				}
				*(*float32)(unsafe.Pointer(&dst[0])) = d
				*(*float32)(unsafe.Pointer(&dst[4])) = mn
				q := func(x float32) int {
					v := int(math.Round(float64((x - mn) * inv)))
					return min(max(v, 0), 15)
				}
				for i := 0; i < 16; i++ {
					dst[8+i] = byte(q(src[2*i]) | q(src[2*i+1])<<4)
				}
			},
			dequant: func(src []byte, dst []float32) {
				d := *(*float32)(unsafe.Pointer(&src[0]))
				m := *(*float32)(unsafe.Pointer(&src[4]))
				for i := 0; i < 16; i++ {
					dst[2*i] = float32(src[8+i]&0xF)*d + m
					dst[2*i+1] = float32(src[8+i]>>4)*d + m
				}
			}}
	default:
		return kvQuantRef{name: backend.KV_QUANT_Q_8_0, blkBytes: 36,
			quant: func(src []float32, dst []byte) {
				var amax float32
				for _, x := range src[:32] {
					amax = float32(math.Max(float64(amax), math.Abs(float64(x))))
				}
				scale := amax / 127
				var inv float32
				if scale > 0 {
					inv = 1 / scale
				}
				*(*float32)(unsafe.Pointer(&dst[0])) = scale
				for i := 0; i < 32; i++ {
					v := int(math.Round(float64(src[i] * inv)))
					dst[4+i] = byte(int8(min(max(v, -127), 127)))
				}
			},
			dequant: func(src []byte, dst []float32) {
				s := *(*float32)(unsafe.Pointer(&src[0]))
				for i := 0; i < 32; i++ {
					dst[i] = float32(int8(src[4+i])) * s
				}
			}}
	}
}

func (r kvQuantRef) quantizePool(floats []float32) []byte {
	out := make([]byte, len(floats)/32*r.blkBytes)
	for b := 0; b < len(floats)/32; b++ {
		r.quant(floats[b*32:(b+1)*32], out[b*r.blkBytes:(b+1)*r.blkBytes])
	}
	return out
}

func (r kvQuantRef) dequantizePool(blocks []byte) []float32 {
	out := make([]float32, len(blocks)/r.blkBytes*32)
	for b := 0; b < len(blocks)/r.blkBytes; b++ {
		r.dequant(blocks[b*r.blkBytes:(b+1)*r.blkBytes], out[b*32:(b+1)*32])
	}
	return out
}

// kvQuantKernels requires the quantised KV kernels of format, which every platform defines. A tiled case only sets
// RowsPerSeq: the compiler takes the FlashPrefillWMMA tiled kernel where the device has it and the split-KV base
// kernels otherwise, and both meet the same reference.
func kvQuantKernels(t *testing.T, bh *harness.Raw, format string) {
	t.Helper()
	require.True(t, backend.SupportsKVQuant(bh.Me, format), "every platform defines the %s KV kernels", format)
}

const torchKVQuantizeScript = `
import numpy as np, torch, protocol
ins, p, blobs = protocol.load()
fmt = p["fmt"]
rows, nkv, hd = int(p["rows"]), int(p["nkv"]), int(p["hd"])
bph = hd // 32

def quant(x):
    x = torch.from_numpy(np.ascontiguousarray(x)).to(torch.float32).reshape(rows, nkv, bph, 32)
    if fmt == "q8_0":
        amax = torch.amax(torch.abs(x), dim=-1, keepdim=True)
        scale = amax / 127.0
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.where(scale > 0, torch.round(x / safe), torch.zeros_like(x))
        q = torch.clamp(q, -127, 127)
        return scale[..., 0], torch.zeros_like(scale[..., 0]), q
    mn = torch.amin(x, dim=-1, keepdim=True)
    mx = torch.amax(x, dim=-1, keepdim=True)
    d = (mx - mn) / 15.0
    safe = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.where(d > 0, torch.round((x - mn) / safe), torch.zeros_like(x))
    q = torch.clamp(q, 0, 15)
    return d[..., 0], mn[..., 0], q

ks, km, kq = quant(ins["k"])
vs, vm, vq = quant(ins["v"])
protocol.save(k_scale=ks, k_min=km, k_codes=kq, v_scale=vs, v_min=vm, v_codes=vq)
`

const torchKVAttentionScript = `
import numpy as np, torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
fmt = p["fmt"]
seqs, T, nh, nkv, hd = int(p["seqs"]), int(p["T"]), int(p["nh"]), int(p["nkv"]), int(p["hd"])
maxseq, window = int(p["maxseq"]), int(p["window"])
softcap, scale = float(p["softcap"]), float(p["scale"])
pos = [int(v) for v in p["pos"]]
rows = seqs * T

def dequant(fmt, blob):
    if fmt == "q8_0":
        a = blob.reshape(-1, 36)
        s = np.ascontiguousarray(a[:, :4]).view("<f4")
        qs = np.ascontiguousarray(a[:, 4:]).view(np.int8).astype(np.float32)
        return (qs * s).reshape(-1)
    a = blob.reshape(-1, 24)
    d = np.ascontiguousarray(a[:, :4]).view("<f4")
    m = np.ascontiguousarray(a[:, 4:8]).view("<f4")
    nib = a[:, 8:]
    v = np.empty((a.shape[0], 32), np.float32)
    v[:, 0::2] = nib & 15
    v[:, 1::2] = nib >> 4
    return (v * d + m).reshape(-1)

kv = dequant(fmt, blobs["pool"]).astype(np.float64)
half = kv.size // 2
K = torch.from_numpy(kv[:half]).reshape(seqs, nkv, maxseq, hd)
V = torch.from_numpy(kv[half:]).reshape(seqs, nkv, maxseq, hd)
q = torch.from_numpy(ins["q"].astype(np.float64)).reshape(rows, nh, hd)
rep = nh // nkv
out = torch.zeros(rows, nh, hd, dtype=torch.float64)
for bt in range(rows):
    s = bt // T
    L = pos[bt] + 1
    lo = max(0, L - window) if window > 0 else 0
    k = K[s, :, lo:L].repeat_interleave(rep, dim=0)
    v = V[s, :, lo:L].repeat_interleave(rep, dim=0)
    qq = q[bt].unsqueeze(1)
    if softcap > 0:
        sc = torch.matmul(qq, k.transpose(1, 2)) * scale
        sc = softcap * torch.tanh(sc / softcap)
        o = torch.matmul(torch.softmax(sc, dim=-1), v)
    else:
        o = F.scaled_dot_product_attention(qq, k, v, scale=scale)
    out[bt] = o[:, 0]
protocol.save(y=out.reshape(-1))
`

// kvQuantBlock is one decoded 32-value block of the device pool.
type kvQuantBlock struct {
	scale, min float32
	codes      [32]int
}

func decodeKVQuantBlock(format string, b []byte) kvQuantBlock {
	var r kvQuantBlock
	r.scale = math.Float32frombits(binary.LittleEndian.Uint32(b[0:4]))
	if format == backend.KV_QUANT_Q_8_0 {
		for i := 0; i < 32; i++ {
			r.codes[i] = int(int8(b[4+i]))
		}
		return r
	}
	r.min = math.Float32frombits(binary.LittleEndian.Uint32(b[4:8]))
	for i := 0; i < 16; i++ {
		r.codes[2*i] = int(b[8+i] & 0xF)
		r.codes[2*i+1] = int(b[8+i] >> 4)
	}
	return r
}

// kvAttnCase is one attention shape over a quantised pool.
type kvAttnCase struct {
	name      string
	nH, nKV   int
	hd        int
	window    int
	softcap   float32
	seqs, T   int
	pos       []int32 // seqs*T entries
	validRows int     // rows per sequence that are compared (rest is tile padding)
	qRange    float32
}

func tileKVPositions(seqs, T, base, valid int) []int32 {
	p := make([]int32, seqs*T)
	for s := 0; s < seqs; s++ {
		for r := 0; r < T; r++ {
			pos := base + r
			if r >= valid {
				pos = base + valid - 1
			}
			p[s*T+r] = int32(pos)
		}
	}
	return p
}

func maxKVPos(p []int32) int32 {
	m := p[0]
	for _, v := range p {
		if v > m {
			m = v
		}
	}
	return m
}

func runTorchQuantKVAttention(t *testing.T, tiled bool, cases []kvAttnCase, relTol float64) {
	env := torchref.Shared(t)
	const maxSeq = 512
	for _, format := range backend.KVQuantFormats {
		for _, c := range cases {
			t.Run(format+"/"+c.name, func(t *testing.T) {
				rows := c.seqs * c.T
				require.Len(t, c.pos, rows)
				require.Less(t, int(maxKVPos(c.pos)), maxSeq, "fixture position must fit the pool")
				qElems := rows * c.nH * c.hd
				scratch := rows * c.nH * 16 * (c.hd + 2)
				kvSeq := c.nKV * maxSeq * c.hd
				kFloats := c.seqs * kvSeq
				scale := float32(1 / math.Sqrt(float64(c.hd)))

				q := harness.GenerateRandomFloats(3101, qElems, -c.qRange, c.qRange)
				kv := harness.GenerateRandomFloats(3102, 2*kFloats, -1, 1)
				hq := hostBlocks(format)
				// The pool bytes are only INPUT data here; the torch side decodes them itself.
				qBytes := hq.quantizePool(kv)

				pos := make([]any, rows)
				for i, p := range c.pos {
					pos[i] = int(p)
				}
				ref := env.RunWithBlobs(t, torchKVAttentionScript, map[string]any{
					"fmt": format, "seqs": c.seqs, "T": c.T, "nh": c.nH, "nkv": c.nKV, "hd": c.hd,
					"maxseq": maxSeq, "window": c.window, "softcap": float64(c.softcap),
					"scale": float64(scale), "pos": pos,
				}, map[string]torchref.Tensor{"q": torchref.T(q, rows, c.nH, c.hd)},
					map[string][]byte{"pool": qBytes})

				bh := harness.NewRaw(t)
				defer bh.Close()
				kvQuantKernels(t, bh, format)
				d := bh.D

				act := make([]float32, 2*qElems+scratch)
				copy(act, q)
				dAct := bh.AllocFloats(t, act)
				defer d.Free(dAct)
				tokenPos := uint32(maxKVPos(c.pos))
				if tiled {
					tokenPos = uint32(c.pos[0])
				}
				st := make([]uint32, 16)
				st[0], st[1], st[3], st[13] = tokenPos, maxSeq, uint32(rows), uint32(c.T)
				dState, err := d.Alloc(64)
				require.NoError(t, err)
				defer d.Free(dState)
				require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
				dPos, err := d.Alloc(int64(rows) * 4)
				require.NoError(t, err)
				defer d.Free(dPos)
				require.NoError(t, d.MemcpyH2D(dPos, unsafe.Slice((*byte)(unsafe.Pointer(&c.pos[0])), rows*4)))
				dW, err := d.Alloc(4096)
				require.NoError(t, err)
				defer d.Free(dW)
				dKV, err := d.Alloc(int64(len(qBytes)))
				require.NoError(t, err)
				defer d.Free(dKV)
				require.NoError(t, d.MemcpyH2D(dKV, qBytes))

				bufs := gcompile.PlannedBuffers{ActPool: dAct, Weights: dW, State: dState, SeqPos: dPos,
					KVQuant: dKV, KVQuantFmt: format, KVQuantBlkBytes: hq.blkBytes}
				if tiled {
					bufs.RowsPerSeq = c.T
				}
				prog, err := gprogram.NewProgramBuilder().
					FlashAttentionBatchedDecodeSplit(0, 0, uint64(kFloats), uint64(qElems), uint64(2*qElems),
						rows, c.nH, c.nKV, c.hd, scale, c.softcap, c.window).Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, bufs)
				require.NoError(t, err)
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				got := make([]float32, qElems)
				require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&got[0])), qElems*4), dAct.Offset(int64(qElems)*4, int64(qElems)*4)))

				want := ref["y"].Data
				require.Len(t, want, qElems)
				rowLen := c.nH * c.hd
				var ss float64
				var n int
				for bt := 0; bt < rows; bt++ {
					if bt%c.T >= c.validRows {
						continue
					}
					for _, w := range want[bt*rowLen : (bt+1)*rowLen] {
						ss += float64(w) * float64(w)
						n++
					}
				}
				rms := math.Sqrt(ss / float64(n))
				require.Greater(t, rms, 0.0)
				bad, worst := 0, 0.0
				for bt := 0; bt < rows; bt++ {
					if bt%c.T >= c.validRows {
						continue
					}
					for i := bt * rowLen; i < (bt+1)*rowLen; i++ {
						dd := math.Abs(float64(got[i]) - float64(want[i]))
						if math.IsNaN(float64(got[i])) || dd > relTol*rms+1e-5 {
							bad++
						}
						worst = math.Max(worst, dd)
					}
				}
				assert.Zero(t, bad, "rms %.3g max|diff| %.3g: %d of %d outputs out of tolerance", rms, worst, bad, n)
			})
		}
	}
}
