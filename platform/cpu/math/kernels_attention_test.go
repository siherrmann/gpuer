package math

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFlashDecodeBatchedPartial(t *testing.T) {
	t.Run("fp32 split KV decode matches the reference", func(t *testing.T) {
		const maxSeq = 1536
		type cfg struct {
			window   int
			circular bool
		}
		cfgs := []cfg{{0, false}, {64, false}, {64, true}, {512, true}, {512, false}}
		positions := []int{0, 1, 5, 31, 32, 127, 128, 129, 511, 512, 513, 1300}
		for _, sh := range kaShapes {
			k := kaRand(11, sh.nKV*maxSeq*sh.hd, -1, 1)
			v := kaRand(12, sh.nKV*maxSeq*sh.hd, -1, 1)
			for _, c := range cfgs {
				for _, softcap := range []float32{0, 20} {
					for _, pos := range positions {
						if c.circular && c.window > 0 && pos >= maxSeq {
							continue
						}
						name := fmt.Sprintf("h%d_kv%d_d%d/win%d_circ%v_cap%v_pos%d", sh.nHeads, sh.nKV, sh.hd, c.window, c.circular, softcap, pos)
						t.Run(name, func(t *testing.T) {
							q := kaRand(int64(pos)+7, sh.nHeads*sh.hd, -1, 1)
							scale := float32(1 / math.Sqrt(float64(sh.hd)))
							state := []uint32{uint32(pos), maxSeq, 0, 1}
							got := runDecodePair(t, "flash_decode_partial_kernel", q, f32Ptr(k), f32Ptr(v), sh.nHeads, sh.nKV, sh.hd, c.window, scale, softcap, c.circular, state)
							want := kaDecodeRef(q, k, v, sh.nHeads, sh.nKV, sh.hd, maxSeq, pos, c.window, c.circular, float64(scale), float64(softcap))
							kaClose(t, "out", got, want, 2e-5)
						})
					}
				}
			}
		}
	})
	t.Run("state buffer shorter than the full runtime state", func(t *testing.T) {
		sh := kaShape{8, 2, 128}
		const maxSeq = 300
		k := kaRand(1, sh.nKV*maxSeq*sh.hd, -1, 1)
		v := kaRand(2, sh.nKV*maxSeq*sh.hd, -1, 1)
		q := kaRand(3, sh.nHeads*sh.hd, -1, 1)
		got := runDecodePair(t, "flash_decode_partial_kernel", q, f32Ptr(k), f32Ptr(v), sh.nHeads, sh.nKV, sh.hd, 0, 0.1, 0, false, []uint32{200, maxSeq, 0, 1})
		want := kaDecodeRef(q, k, v, sh.nHeads, sh.nKV, sh.hd, maxSeq, 200, 0, false, 0.1, 0)
		kaClose(t, "out", got, want, 2e-5)
	})
	t.Run("batched sequences with ragged positions", func(t *testing.T) {
		const (
			nHeads, nKV, hd, maxSeq = 8, 2, 128, 400
		)
		perSeq := 2 * nKV * maxSeq * hd
		for _, tc := range []struct {
			name     string
			B, T     int
			window   int
			circular bool
			softcap  float32
		}{
			{"B1", 1, 1, 0, false, 0},
			{"B3_ragged", 3, 1, 0, false, 0},
			{"B4_swa_circular", 4, 1, 96, true, 0},
			{"B2T3_2d", 6, 3, 0, false, 15},
		} {
			t.Run(tc.name, func(t *testing.T) {
				nSeq := tc.B / tc.T
				kv := kaRand(31, nSeq*perSeq, -1, 1)
				q := kaRand(32, tc.B*nHeads*hd, -1, 1)
				seqPos := make([]int32, tc.B)
				for i := range seqPos {
					seqPos[i] = int32(3 + (i*97)%(maxSeq-4))
				}
				maxPos := 0
				for _, p := range seqPos {
					maxPos = max(maxPos, int(p))
				}
				state := make([]uint32, 16)
				state[0], state[1], state[3] = uint32(maxPos), maxSeq, uint32(tc.B)
				state[12], state[13] = uint32(perSeq), uint32(tc.T)
				part := make([]float32, tc.B*nHeads*16*(hd+2))
				out := make([]float32, tc.B*nHeads*hd)
				circ := uint32(0)
				if tc.circular {
					circ = uint32(tc.window) // ring length R
				}
				scale := float32(1 / math.Sqrt(hd))
				kArg, vArg := kaBytesPtr(kaF32Bytes(kv)), kaBytesPtr(kaF32Bytes(kv[nKV*maxSeq*hd:]))
				grid, blk := [3]uint32{16, 1, 1}, [3]uint32{256, 1, 1}
				require.NoError(t, callKernel(t, "flash_decode_partial_kernel", grid, blk,
					f32Ptr(q), kArg, vArg, f32Ptr(part), u32Ptr(state),
					uint32(tc.B), uint32(nHeads), uint32(nKV), uint32(hd), uint32(tc.window), scale, tc.softcap, circ, i32Ptr(seqPos)))
				require.NoError(t, callKernel(t, "flash_decode_merge_kernel", grid, blk,
					f32Ptr(part), f32Ptr(out), u32Ptr(state), uint32(tc.B), uint32(nHeads), uint32(hd), uint32(tc.window)))
				for bt := 0; bt < tc.B; bt++ {
					b := bt / tc.T
					region := kv[b*perSeq:]
					want := kaDecodeRef(q[bt*nHeads*hd:(bt+1)*nHeads*hd], region, region[nKV*maxSeq*hd:], nHeads, nKV, hd, maxSeq, int(seqPos[bt]), tc.window, tc.circular, float64(scale), float64(tc.softcap))
					kaClose(t, fmt.Sprintf("row %d", bt), out[bt*nHeads*hd:(bt+1)*nHeads*hd], want, 3e-5)

					// The same row decoded alone is bit-identical: its splits follow its own span, not the batch's.
					soloState := make([]uint32, 16)
					soloState[0], soloState[1], soloState[3], soloState[12], soloState[13] = uint32(seqPos[bt]), maxSeq, 1, uint32(perSeq), 1
					soloPart := make([]float32, nHeads*16*(hd+2))
					solo := make([]float32, nHeads*hd)
					soloKV := kv[b*perSeq : (b+1)*perSeq]
					require.NoError(t, callKernel(t, "flash_decode_partial_kernel", grid, blk,
						f32Ptr(q[bt*nHeads*hd:(bt+1)*nHeads*hd]), kaBytesPtr(kaF32Bytes(soloKV)), kaBytesPtr(kaF32Bytes(soloKV[nKV*maxSeq*hd:])), f32Ptr(soloPart), u32Ptr(soloState),
						uint32(1), uint32(nHeads), uint32(nKV), uint32(hd), uint32(tc.window), scale, tc.softcap, circ, i32Ptr(seqPos[bt:bt+1])))
					require.NoError(t, callKernel(t, "flash_decode_merge_kernel", grid, blk,
						f32Ptr(soloPart), f32Ptr(solo), u32Ptr(soloState), uint32(1), uint32(nHeads), uint32(hd), uint32(tc.window)))
					assert.Equal(t, solo, out[bt*nHeads*hd:(bt+1)*nHeads*hd], "row %d alone", bt)
				}
			})
		}
	})
	t.Run("batched sequences with a uniform position", func(t *testing.T) {
		const nHeads, nKV, hd, maxSeq, B, pos = 4, 2, 64, 300, 3, 250
		perSeq := 2 * nKV * maxSeq * hd
		kv := kaRand(41, B*perSeq, -1, 1)
		q := kaRand(42, B*nHeads*hd, -1, 1)
		state := make([]uint32, 16)
		state[0], state[1], state[3] = pos, maxSeq, B
		state[12] = uint32(perSeq)
		part := make([]float32, B*nHeads*16*(hd+2))
		out := make([]float32, B*nHeads*hd)
		grid, blk := [3]uint32{16, 1, 1}, [3]uint32{256, 1, 1}
		require.NoError(t, callKernel(t, "flash_decode_partial_kernel", grid, blk,
			f32Ptr(q), kaBytesPtr(kaF32Bytes(kv)), kaBytesPtr(kaF32Bytes(kv[nKV*maxSeq*hd:])), f32Ptr(part), u32Ptr(state),
			uint32(B), uint32(nHeads), uint32(nKV), uint32(hd), uint32(0), float32(0.125), float32(0), uint32(0)))
		require.NoError(t, callKernel(t, "flash_decode_merge_kernel", grid, blk,
			f32Ptr(part), f32Ptr(out), u32Ptr(state), uint32(B), uint32(nHeads), uint32(hd), uint32(0)))
		for b := 0; b < B; b++ {
			region := kv[b*perSeq:]
			want := kaDecodeRef(q[b*nHeads*hd:(b+1)*nHeads*hd], region, region[nKV*maxSeq*hd:], nHeads, nKV, hd, maxSeq, pos, 0, false, 0.125, 0)
			kaClose(t, fmt.Sprintf("seq %d", b), out[b*nHeads*hd:(b+1)*nHeads*hd], want, 3e-5)
		}
	})
	t.Run("tree rows attend to the visible slots of their tile", func(t *testing.T) {
		const (
			nHeads, nKV, hd, maxSeq = 8, 2, 64, 200
			tBase, n                = 100, 8
		)
		perSeq := 2 * nKV * maxSeq * hd
		kv := kaRand(51, perSeq, -1, 1)
		q := kaRand(52, n*nHeads*hd, -1, 1)
		scale := float32(1 / math.Sqrt(hd))
		for _, tc := range []struct {
			name string
			mask func(r int) uint32
			end  func(r int) int // last attended position of row r
		}{
			{"chain rows end at their own slot", func(r int) uint32 { return 1<<uint(r+1) - 1 }, func(r int) int { return tBase + r }},
			{"block-bidirectional rows see the whole block", func(int) uint32 { return 1<<n - 1 }, func(int) int { return tBase + n - 1 }},
		} {
			t.Run(tc.name, func(t *testing.T) {
				seqPos := make([]int32, 5*n)
				for r := 0; r < n; r++ {
					seqPos[r], seqPos[n+r] = int32(tBase+r), int32(tBase+r)
					seqPos[2*n+r], seqPos[3*n+r], seqPos[4*n+r] = int32(tc.mask(r)), 0, tBase
				}
				state := make([]uint32, 16)
				state[0], state[1], state[3] = tBase+n-1, maxSeq, n
				state[12], state[13], state[14] = uint32(perSeq), n, 1
				part := make([]float32, n*nHeads*16*(hd+2))
				out := make([]float32, n*nHeads*hd)
				grid, blk := [3]uint32{16, 1, 1}, [3]uint32{256, 1, 1}
				require.NoError(t, callKernel(t, "flash_decode_partial_kernel", grid, blk,
					f32Ptr(q), kaBytesPtr(kaF32Bytes(kv)), kaBytesPtr(kaF32Bytes(kv[nKV*maxSeq*hd:])), f32Ptr(part), u32Ptr(state),
					uint32(n), uint32(nHeads), uint32(nKV), uint32(hd), uint32(0), scale, float32(0), uint32(0), i32Ptr(seqPos)))
				require.NoError(t, callKernel(t, "flash_decode_merge_kernel", grid, blk,
					f32Ptr(part), f32Ptr(out), u32Ptr(state), uint32(n), uint32(nHeads), uint32(hd), uint32(0)))
				for r := 0; r < n; r++ {
					want := kaDecodeRef(q[r*nHeads*hd:(r+1)*nHeads*hd], kv, kv[nKV*maxSeq*hd:], nHeads, nKV, hd, maxSeq, tc.end(r), 0, false, float64(scale), 0)
					kaClose(t, fmt.Sprintf("row %d", r), out[r*nHeads*hd:(r+1)*nHeads*hd], want, 3e-5)
				}
			})
		}
	})
	t.Run("ring shorter than the context equals the linear cache", func(t *testing.T) {
		const (
			nHeads, nKV, hd = 8, 2, 64
			N, W, S         = 300, 64, 16
			R               = W + S
			maxSeq          = 320
		)
		require.Less(t, R, N)
		kRows := kaRand(301, N*nKV*hd, -1, 1)
		vRows := kaRand(302, N*nKV*hd, -1, 1)
		q := kaRand(303, nHeads*hd, -1, 1)
		scale := float32(1 / math.Sqrt(hd))
		grid, blk := [3]uint32{16, 1, 1}, [3]uint32{256, 1, 1}

		attend := func(t *testing.T, kind string, kArg, vArg any, ring uint32) []float32 {
			part := make([]float32, nHeads*16*(hd+2))
			out := make([]float32, nHeads*hd)
			state := []uint32{N - 1, maxSeq, 0, 1}
			require.NoError(t, callKernel(t, "flash_decode_partial"+kind+"_kernel", grid, blk,
				f32Ptr(q), kArg, vArg, f32Ptr(part), u32Ptr(state),
				uint32(1), uint32(nHeads), uint32(nKV), uint32(hd), uint32(W), scale, float32(0), ring))
			require.NoError(t, callKernel(t, "flash_decode_merge_kernel", grid, blk,
				f32Ptr(part), f32Ptr(out), u32Ptr(state), uint32(1), uint32(nHeads), uint32(hd), uint32(W)))
			return out
		}

		t.Run("fp32", func(t *testing.T) {
			store := func(kc, vc []float32, window, flags uint32) {
				for base := 0; base < N; base += S {
					n := min(S, N-base)
					require.NoError(t, callKernel(t, "kv_store_kernel", [3]uint32{1, 1, 1}, [3]uint32{192, 1, 1},
						f32Ptr(kRows[base*nKV*hd:]), f32Ptr(vRows[base*nKV*hd:]), f32Ptr(kc), f32Ptr(vc),
						u32Ptr([]uint32{uint32(base), maxSeq, 0, uint32(n)}), uint32(nKV), uint32(hd), float32(window), flags))
				}
			}
			lk, lv := make([]float32, nKV*maxSeq*hd), make([]float32, nKV*maxSeq*hd)
			store(lk, lv, 0, 0)
			rk, rv := make([]float32, nKV*R*hd), make([]float32, nKV*R*hd)
			store(rk, rv, R, 1)
			want := attend(t, "", f32Ptr(lk), f32Ptr(lv), 0)
			got := attend(t, "", f32Ptr(rk), f32Ptr(rv), R)
			for i := range want {
				require.InDelta(t, want[i], got[i], 1e-6, "out[%d]", i)
			}
		})

		t.Run("q8_0", func(t *testing.T) {
			const format = "q8_0"
			bb := kvBlkBytes(format)
			bph := hd / 32
			store := func(kc, vc []byte, window uint32, flags uint32) {
				for base := 0; base < N; base += S {
					n := min(S, N-base)
					require.NoError(t, callKernel(t, "kv_store_"+format+"_kernel", [3]uint32{uint32(nKV * bph), 1, 1}, [3]uint32{32, 1, 1},
						f32Ptr(kRows[base*nKV*hd:]), f32Ptr(vRows[base*nKV*hd:]), kaBytesPtr(kc), kaBytesPtr(vc),
						u32Ptr([]uint32{uint32(base), maxSeq, 0, uint32(n)}), uint32(nKV), uint32(hd), window, flags))
				}
			}
			lk, lv := make([]byte, nKV*maxSeq*bph*bb), make([]byte, nKV*maxSeq*bph*bb)
			store(lk, lv, 0, 0)
			rk, rv := make([]byte, nKV*R*bph*bb), make([]byte, nKV*R*bph*bb)
			store(rk, rv, R, 1)
			want := attend(t, "_"+format, kaBytesPtr(lk), kaBytesPtr(lv), 0)
			got := attend(t, "_"+format, kaBytesPtr(rk), kaBytesPtr(rv), R)
			for i := range want {
				require.InDelta(t, want[i], got[i], 1e-6, "out[%d]", i)
			}
		})
	})
	errArgs := func(t *testing.T) []any {
		t.Helper()
		return decodeArgs(f32Ptr(make([]float32, 8)), f32Ptr(make([]float32, 1024)), f32Ptr(make([]float32, 1024)),
			f32Ptr(make([]float32, 8*16*4)), []uint32{4, 64, 0, 1}, 1, 1, 8, 0, 1, 0)
	}
	t.Run("missing scalar arguments fail", func(t *testing.T) {
		err := callKernel(t, "flash_decode_partial_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 8)))
		assert.Error(t, err)
	})
	t.Run("zero batch is a no-op", func(t *testing.T) {
		args := errArgs(t)
		args[5] = uint32(0)
		part := args[3].(*cpu.DevicePtr)
		assert.NoError(t, callKernel(t, "flash_decode_partial_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...))
		assert.Equal(t, make([]float32, 8*16*4), toFloat32Slice(part))
	})
	t.Run("short query buffer errors", func(t *testing.T) {
		args := errArgs(t)
		args[0] = f32Ptr(make([]float32, 2))
		err := callKernel(t, "flash_decode_partial_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...)
		assert.ErrorContains(t, err, "q holds")
	})
	t.Run("short partial scratch errors", func(t *testing.T) {
		args := errArgs(t)
		args[3] = f32Ptr(make([]float32, 4))
		err := callKernel(t, "flash_decode_partial_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...)
		assert.ErrorContains(t, err, "partials holds")
	})
	t.Run("short K cache errors", func(t *testing.T) {
		args := errArgs(t)
		args[1] = f32Ptr(make([]float32, 8))
		err := callKernel(t, "flash_decode_partial_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...)
		assert.ErrorContains(t, err, "K cache")
	})
	t.Run("short seqPos errors", func(t *testing.T) {
		args := append(errArgs(t), i32Ptr(make([]int32, 1)))
		args[5] = uint32(2)
		args[0] = f32Ptr(make([]float32, 16))
		args[3] = f32Ptr(make([]float32, 2*16*4))
		err := callKernel(t, "flash_decode_partial_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...)
		assert.ErrorContains(t, err, "seqPos")
	})

}

func TestFlashDecodeBatchedPartialQ(t *testing.T) {
	t.Run("quantized KV decode matches the dequantized reference", func(t *testing.T) {
		const (
			nHeads, nKV, maxSeq = 8, 2, 700
		)
		for _, format := range []string{"q8_0", "q4_1"} {
			bb := kvBlkBytes(format)
			q4 := format == "q4_1"
			for _, hd := range []int{64, 128, 256} {
				for _, c := range []struct {
					window   int
					circular bool
					pos      int
				}{{0, false, 100}, {0, false, 650}, {128, true, 100}, {128, true, 600}, {128, false, 600}} {
					name := fmt.Sprintf("%s/hd%d/win%d_circ%v_pos%d", format, hd, c.window, c.circular, c.pos)
					t.Run(name, func(t *testing.T) {
						plane := nKV * maxSeq * hd
						kf := kaRand(21, plane, -1, 1)
						vf := kaRand(22, plane, -0.5, 1.5)
						bph := hd / 32
						blocks := plane / 32
						kq := make([]byte, blocks*bb)
						vq := make([]byte, blocks*bb)
						for b := 0; b < blocks; b++ {
							kvQuantBlock(format, kf[b*32:(b+1)*32], kq[b*bb:(b+1)*bb])
							kvQuantBlock(format, vf[b*32:(b+1)*32], vq[b*bb:(b+1)*bb])
						}

						dq := make([]float32, plane)
						for b := 0; b < blocks; b++ {
							step := float32(0)
							for e := 0; e < 32; e++ {
								dq[b*32+e] = kaDequantBlock(kq[b*bb:(b+1)*bb], q4, e)
							}
							if q4 {
								step = math.Float32frombits(uint32(kq[b*bb]) | uint32(kq[b*bb+1])<<8 | uint32(kq[b*bb+2])<<16 | uint32(kq[b*bb+3])<<24)
							} else {
								step = math.Float32frombits(uint32(kq[b*bb]) | uint32(kq[b*bb+1])<<8 | uint32(kq[b*bb+2])<<16 | uint32(kq[b*bb+3])<<24)
							}
							for e := 0; e < 32; e++ {
								require.LessOrEqual(t, math.Abs(float64(dq[b*32+e]-kf[b*32+e])), float64(step)*0.5+1e-6, "block %d elem %d", b, e)
							}
						}
						dv := make([]float32, plane)
						for b := 0; b < blocks; b++ {
							for e := 0; e < 32; e++ {
								dv[b*32+e] = kaDequantBlock(vq[b*bb:(b+1)*bb], q4, e)
							}
						}
						_ = bph

						q := kaRand(23, nHeads*hd, -1, 1)
						scale := float32(1 / math.Sqrt(float64(hd)))
						state := []uint32{uint32(c.pos), maxSeq, 0, 1}
						got := runDecodePair(t, "flash_decode_partial_"+format+"_kernel", q, kaBytesPtr(kq), kaBytesPtr(vq), nHeads, nKV, hd, c.window, scale, 0, c.circular, state)
						want := kaDecodeRef(q, dq, dv, nHeads, nKV, hd, maxSeq, c.pos, c.window, c.circular, float64(scale), 0)
						kaClose(t, "out", got, want, 5e-5)
					})
				}
			}
		}
	})
	t.Run("batched quantized decode matches fp32 attention over the dequantized pool", func(t *testing.T) {
		const nHeads, nKV, hd, maxSeq = 8, 2, 128, 200
		perSeq := 2 * nKV * maxSeq * hd
		for _, format := range []string{"q8_0", "q4_1"} {
			bb := kvBlkBytes(format)
			for _, tc := range []struct {
				name     string
				B, T     int
				window   int
				circular bool
				softcap  float32
			}{
				{"B1", 1, 1, 0, false, 0},
				{"B3_ragged", 3, 1, 0, false, 0},
				{"B4_swa_circular", 4, 1, 96, true, 0},
				{"B2T3_2d", 6, 3, 0, false, 15},
			} {
				t.Run(format+"/"+tc.name, func(t *testing.T) {
					nSeq := tc.B / tc.T
					kvF32 := kaRand(61, nSeq*perSeq, -1, 1)
					pool := make([]byte, len(kvF32)/32*bb)
					for b := 0; b < len(kvF32)/32; b++ {
						kvQuantBlock(format, kvF32[b*32:(b+1)*32], pool[b*bb:(b+1)*bb])
					}
					deq := make([]float32, len(kvF32))
					for b := 0; b < len(kvF32)/32; b++ {
						if format == "q4_1" {
							kvDequantQ4_1(pool[b*bb:(b+1)*bb], deq[b*32:(b+1)*32])
						} else {
							kvDequantQ8_0(pool[b*bb:(b+1)*bb], deq[b*32:(b+1)*32])
						}
					}
					q := kaRand(62, tc.B*nHeads*hd, -1, 1)
					seqPos := make([]int32, tc.B)
					maxPos := 0
					for i := range seqPos {
						seqPos[i] = int32(3 + (i*37)%(maxSeq-4))
						maxPos = max(maxPos, int(seqPos[i]))
					}
					state := make([]uint32, 16)
					state[0], state[1], state[3] = uint32(maxPos), maxSeq, uint32(tc.B)
					state[12], state[13] = uint32(perSeq), uint32(tc.T)
					part := make([]float32, tc.B*nHeads*16*(hd+2))
					out := make([]float32, tc.B*nHeads*hd)
					circ := uint32(0)
					if tc.circular {
						circ = uint32(tc.window) // ring length R
					}
					scale := float32(1 / math.Sqrt(hd))
					plane := nKV * maxSeq * hd / 32 * bb
					kArg, vArg := kaBytesPtr(pool), kaBytesPtr(pool[plane:])
					grid, blk := [3]uint32{16, 1, 1}, [3]uint32{256, 1, 1}
					require.NoError(t, callKernel(t, "flash_decode_partial_"+format+"_kernel", grid, blk,
						f32Ptr(q), kArg, vArg, f32Ptr(part), u32Ptr(state),
						uint32(tc.B), uint32(nHeads), uint32(nKV), uint32(hd), uint32(tc.window), scale, tc.softcap, circ, i32Ptr(seqPos)))
					require.NoError(t, callKernel(t, "flash_decode_merge_kernel", grid, blk,
						f32Ptr(part), f32Ptr(out), u32Ptr(state), uint32(tc.B), uint32(nHeads), uint32(hd), uint32(tc.window)))
					for bt := 0; bt < tc.B; bt++ {
						region := deq[(bt/tc.T)*perSeq:]
						want := kaDecodeRef(q[bt*nHeads*hd:(bt+1)*nHeads*hd], region, region[nKV*maxSeq*hd:], nHeads, nKV, hd, maxSeq, int(seqPos[bt]), tc.window, tc.circular, float64(scale), float64(tc.softcap))
						kaClose(t, fmt.Sprintf("row %d", bt), out[bt*nHeads*hd:(bt+1)*nHeads*hd], want, 3e-5)
					}
				})
			}
		}
	})
	t.Run("unaligned head dim is rejected for quantized caches", func(t *testing.T) {
		args := decodeArgs(f32Ptr(make([]float32, 8)), cpu.WrapBytes(make([]byte, 36)), cpu.WrapBytes(make([]byte, 36)),
			f32Ptr(make([]float32, 8*16*4)), []uint32{4, 64, 0, 1}, 1, 1, 8, 0, 1, 0)
		err := callKernel(t, "flash_decode_partial_q8_0_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...)
		assert.ErrorContains(t, err, "not a multiple of 32")
	})
	t.Run("short quantized cache errors", func(t *testing.T) {
		args := decodeArgs(f32Ptr(make([]float32, 32)), cpu.WrapBytes(make([]byte, 36)), cpu.WrapBytes(make([]byte, 36)),
			f32Ptr(make([]float32, 32*16*4)), []uint32{100, 128, 0, 1}, 1, 1, 32, 0, 1, 0)
		err := callKernel(t, "flash_decode_partial_q4_1_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...)
		assert.ErrorContains(t, err, "cache blocks")
	})

}

func TestFdSplits(t *testing.T) {
	cases := []struct {
		span, want int
	}{
		{0, 1}, {1, 1}, {128, 1}, {129, 2}, {256, 2}, {257, 3}, {2048, 16}, {100000, 16},
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("span %d", c.span), func(t *testing.T) {
			assert.Equal(t, c.want, fdSplits(c.span))
		})
	}

}

func TestAttnSpanBytes(t *testing.T) {
	t.Run("returns the buffer bytes", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes([]byte{1, 2, 3}))
		assert.Equal(t, []byte{1, 2, 3}, attnSpanBytes(a, 0))
		assert.NoError(t, a.err)
	})
	t.Run("nil argument yields nil", func(t *testing.T) {
		a := newArgs(nil)
		assert.Nil(t, attnSpanBytes(a, 0))
		assert.NoError(t, a.err)
	})
	t.Run("missing argument records an error", func(t *testing.T) {
		a := newArgs()
		assert.Nil(t, attnSpanBytes(a, 2))
		assert.Error(t, a.err)
	})
	t.Run("scalar where a buffer is expected records an error", func(t *testing.T) {
		a := newArgs(int32(4))
		assert.Nil(t, attnSpanBytes(a, 0))
		assert.Error(t, a.err)
	})

}

func TestAttnSpanF32(t *testing.T) {
	t.Run("views the buffer as floats", func(t *testing.T) {
		a := newArgs(devF([]float32{1.5, 2.5}))
		assert.Equal(t, []float32{1.5, 2.5}, attnSpanF32(a, 0))
	})
	t.Run("buffers under four bytes yield nil", func(t *testing.T) {
		assert.Nil(t, attnSpanF32(newArgs(cpu.WrapBytes([]byte{1, 2})), 0))
	})
	t.Run("missing argument yields nil and an error", func(t *testing.T) {
		a := newArgs()
		assert.Nil(t, attnSpanF32(a, 0))
		assert.Error(t, a.err)
	})

}

func TestAttnState(t *testing.T) {
	words := []uint32{7, 300, 0, 4}
	a := newArgs(f32Ptr([]float32{1}), u32Ptr(words))
	t.Run("reads the word at an index", func(t *testing.T) {
		assert.Equal(t, 7, attnState(a, 1, 0))
		assert.Equal(t, 300, attnState(a, 1, 1))
		assert.Equal(t, 4, attnState(a, 1, 3))
	})
	t.Run("index past the state returns zero", func(t *testing.T) {
		assert.Equal(t, 0, attnState(a, 1, 4))
		assert.Equal(t, 0, attnState(a, 1, 100))
	})
	t.Run("absent state returns zero", func(t *testing.T) {
		assert.Equal(t, 0, attnState(newArgs(nil), 0, 0))
	})

}

func TestAttnStateOr(t *testing.T) {
	words := []uint32{7, 300}
	a := newArgs(nil, cpu.WrapBytes(nil), u32Ptr(words))
	t.Run("absent state returns the default", func(t *testing.T) {
		assert.Equal(t, 99, attnStateOr(a, 0, 0, 99))
		assert.Equal(t, 99, attnStateOr(a, 1, 0, 99))
	})
	t.Run("present state returns the stored word", func(t *testing.T) {
		assert.Equal(t, 300, attnStateOr(a, 2, 1, 99))
	})
	t.Run("index past a present state returns zero not the default", func(t *testing.T) {
		assert.Equal(t, 0, attnStateOr(a, 2, 5, 99))
	})

}

func TestAttnNeed(t *testing.T) {
	t.Run("enough elements", func(t *testing.T) {
		assert.NoError(t, attnNeed("k", "q", 10, 10))
		assert.NoError(t, attnNeed("k", "q", 11, 10))
	})
	t.Run("too few elements names the kernel and buffer", func(t *testing.T) {
		err := attnNeed("flash", "partials", 3, 8)
		require.Error(t, err)
		assert.ErrorContains(t, err, "cpu flash")
		assert.ErrorContains(t, err, "partials holds 3")
		assert.ErrorContains(t, err, "need 8")
	})

}

func TestKvRowsF32_scratch(t *testing.T) {
	t.Run("needs no scratch", func(t *testing.T) {
		assert.Equal(t, 0, (&kvRowsF32{hd: 64}).scratch())
	})

}

func TestKvRowsF32_tile(t *testing.T) {
	t.Run("rows alias the cache at head base plus slot", func(t *testing.T) {
		k := []float32{0, 1, 2, 3, 4, 5, 6, 7}
		v := []float32{10, 11, 12, 13, 14, 15, 16, 17}
		r := &kvRowsF32{k: k, v: v, hd: 2}
		kr, vr := make([][]float32, 2), make([][]float32, 2)
		r.tile(2, []int{0, 2}, kr, vr, nil)
		assert.Equal(t, []float32{2, 3}, kr[0])
		assert.Equal(t, []float32{6, 7}, kr[1])
		assert.Equal(t, []float32{12, 13}, vr[0])
		assert.Equal(t, []float32{16, 17}, vr[1])
		kr[0][0] = 99
		assert.Equal(t, float32(99), k[2], "rows alias the cache")
	})
	t.Run("slot past the cache panics", func(t *testing.T) {
		r := &kvRowsF32{k: make([]float32, 4), v: make([]float32, 4), hd: 2}
		assert.Panics(t, func() { r.tile(0, []int{5}, make([][]float32, 1), make([][]float32, 1), nil) })
	})

}

func TestKvRowsQ_scratch(t *testing.T) {
	t.Run("holds a K and V row per tile slot", func(t *testing.T) {
		assert.Equal(t, 2*FLASH_TILE_N*128, (&kvRowsQ{hd: 128}).scratch())
	})

}

func TestKvRowsQ_tile(t *testing.T) {
	for _, format := range []string{"q8_0", "q4_1"} {
		t.Run(format, func(t *testing.T) {
			const hd, slots = 64, 3
			bb := kvBlkBytes(format)
			kf := kaRand(201, slots*hd, -1, 1)
			vf := kaRand(202, slots*hd, 0, 2)
			kq := make([]byte, slots*hd/32*bb)
			vq := make([]byte, slots*hd/32*bb)
			for b := 0; b < slots*hd/32; b++ {
				kvQuantBlock(format, kf[b*32:(b+1)*32], kq[b*bb:(b+1)*bb])
				kvQuantBlock(format, vf[b*32:(b+1)*32], vq[b*bb:(b+1)*bb])
			}
			r := &kvRowsQ{k: kq, v: vq, hd: hd, q4: format == "q4_1", blkBytes: bb}
			buf := make([]float32, r.scratch())
			kr, vr := make([][]float32, 2), make([][]float32, 2)
			r.tile(0, []int{2, 0}, kr, vr, buf)
			for j, slot := range []int{2, 0} {
				for e := 0; e < hd; e++ {
					blk := kq[((slot*hd+e)/32)*bb:]
					assert.Equal(t, kaDequantBlock(blk, r.q4, e%32), kr[j][e], "k slot %d elem %d", slot, e)
					blk = vq[((slot*hd+e)/32)*bb:]
					assert.Equal(t, kaDequantBlock(blk, r.q4, e%32), vr[j][e], "v slot %d elem %d", slot, e)
				}
			}
		})
	}

}

func TestNewFlashWork(t *testing.T) {
	t.Run("float rows need no scratch", func(t *testing.T) {
		w := newFlashWork(&flashCfg{hd: 4}, &kvRowsF32{hd: 4}, 3)
		assert.Nil(t, w.buf)
		assert.Len(t, w.m, 3)
		assert.Len(t, w.l, 3)
		assert.Len(t, w.qs, 3)
		assert.Len(t, w.accs, 3)
	})
	t.Run("quantized rows allocate a dequant buffer", func(t *testing.T) {
		r := &kvRowsQ{hd: 32}
		w := newFlashWork(&flashCfg{hd: 32}, r, 1)
		assert.Len(t, w.buf, r.scratch())
	})

}

func TestFlashWork_begin(t *testing.T) {
	t.Run("resets the running state of the first n heads", func(t *testing.T) {
		w := newFlashWork(&flashCfg{hd: 2}, &kvRowsF32{hd: 2}, 3)
		for i := range w.accs {
			w.accs[i] = []float32{5, 5}
			w.m[i], w.l[i] = 3, 4
		}
		w.begin(2)
		for i := 0; i < 2; i++ {
			assert.Equal(t, float32(-1e30), w.m[i])
			assert.Equal(t, float32(0), w.l[i])
			assert.Equal(t, []float32{0, 0}, w.accs[i])
		}
		assert.Equal(t, float32(3), w.m[2], "heads beyond n are untouched")
		assert.Equal(t, []float32{5, 5}, w.accs[2])
	})

}

func TestFlashWork_fold(t *testing.T) {
	newW := func(softcap float32) *flashWork {
		w := newFlashWork(&flashCfg{hd: 1, scale: 1, softcap: softcap}, &kvRowsF32{hd: 1}, 1)
		w.qs[0] = []float32{1}
		w.accs[0] = make([]float32, 1)
		w.begin(1)
		return w
	}
	t.Run("folds one tile into a normalized softmax state", func(t *testing.T) {
		w := newW(0)
		w.kr[0], w.kr[1] = []float32{1}, []float32{2}
		w.vr[0], w.vr[1] = []float32{10}, []float32{20}
		w.fold(0, 2)
		assert.InDelta(t, 2.0, float64(w.m[0]), 1e-6)
		e0, e1 := math.Exp(-1), 1.0
		assert.InDelta(t, e0+e1, float64(w.l[0]), 1e-5)
		assert.InDelta(t, e0*10+e1*20, float64(w.accs[0][0]), 1e-4)
	})
	t.Run("a second fold rescales the earlier state", func(t *testing.T) {
		w := newW(0)
		w.kr[0], w.vr[0] = []float32{1}, []float32{10}
		w.fold(0, 1)
		w.kr[0], w.vr[0] = []float32{3}, []float32{30}
		w.fold(0, 1)
		e0, e1 := math.Exp(-2), 1.0
		assert.InDelta(t, 3.0, float64(w.m[0]), 1e-6)
		assert.InDelta(t, e0+e1, float64(w.l[0]), 1e-5)
		assert.InDelta(t, (e0*10+e1*30)/(e0+e1), float64(w.accs[0][0]/w.l[0]), 1e-4)
	})
	t.Run("scale multiplies the scores", func(t *testing.T) {
		w := newW(0)
		w.cfg.scale = 0.5
		w.kr[0], w.vr[0] = []float32{4}, []float32{1}
		w.fold(0, 1)
		assert.InDelta(t, 2.0, float64(w.m[0]), 1e-6)
	})
	t.Run("softcap bounds the scores", func(t *testing.T) {
		w := newW(2)
		w.kr[0], w.vr[0] = []float32{1000}, []float32{1}
		w.fold(0, 1)
		assert.InDelta(t, 2.0, float64(w.m[0]), 1e-5)
	})

}

func TestFlashWork_accumulate(t *testing.T) {
	build := func(ring int) (*flashWork, []float32, []float32) {
		const n = 100
		k := make([]float32, n)
		v := make([]float32, n)
		for i := range k {
			k[i] = float32(i%7) * 0.1
			v[i] = float32(i)
		}
		w := newFlashWork(&flashCfg{hd: 1, scale: 1, ring: ring}, &kvRowsF32{k: k, v: v, hd: 1}, 1)
		w.qs[0] = []float32{1}
		w.accs[0] = make([]float32, 1)
		w.begin(1)
		return w, k, v
	}
	ref := func(k, v []float32, slots []int) (l, num float64) {
		mx := math.Inf(-1)
		for _, s := range slots {
			mx = math.Max(mx, float64(k[s]))
		}
		for _, s := range slots {
			e := math.Exp(float64(k[s]) - mx)
			l += e
			num += e * float64(v[s])
		}
		return l, num
	}
	t.Run("linear range spanning several tiles", func(t *testing.T) {
		w, k, v := build(0)
		w.accumulate(1, 0, 0, 100)
		var slots []int
		for s := 0; s < 100; s++ {
			slots = append(slots, s)
		}
		_, num := ref(k, v, slots)
		l, _ := ref(k, v, slots)
		assert.InDelta(t, num/l, float64(w.accs[0][0]/w.l[0]), 1e-3)
	})
	t.Run("ring maps positions to slots modulo the ring length", func(t *testing.T) {
		w, k, v := build(8)
		w.accumulate(1, 0, 20, 30)
		var slots []int
		for s := 20; s < 30; s++ {
			slots = append(slots, s%8)
		}
		l, num := ref(k, v, slots)
		assert.InDelta(t, num/l, float64(w.accs[0][0]/w.l[0]), 1e-4)
	})
	t.Run("empty range leaves the state untouched", func(t *testing.T) {
		w, _, _ := build(0)
		w.accumulate(1, 0, 5, 5)
		assert.Equal(t, float32(0), w.l[0])
		assert.Equal(t, float32(-1e30), w.m[0])
	})
	t.Run("base offset shifts the head plane", func(t *testing.T) {
		w, _, v := build(0)
		w.accumulate(1, 10, 0, 1)
		assert.InDelta(t, float64(v[10]), float64(w.accs[0][0]/w.l[0]), 1e-5)
	})

}

func TestFdGroups(t *testing.T) {
	cases := []struct {
		name             string
		nHeads, nKV      int
		wantGQA, wantGrp int
	}{
		{"grouped query attention", 8, 2, 4, 2},
		{"multi head", 8, 8, 1, 8},
		{"single kv head", 4, 1, 4, 1},
		{"zero kv heads falls back to one per group", 8, 0, 1, 8},
		{"more kv heads than heads", 2, 4, 1, 2},
		{"uneven split rounds the groups up", 6, 4, 1, 6},
		{"remainder heads form a final group", 7, 2, 3, 3},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			gqa, groups := fdGroups(c.nHeads, c.nKV)
			assert.Equal(t, c.wantGQA, gqa)
			assert.Equal(t, c.wantGrp, groups)
		})
	}

}

func TestFdMaxSlot(t *testing.T) {
	t.Run("linear cache uses the last position", func(t *testing.T) {
		assert.Equal(t, 9, fdMaxSlot(10, 0))
	})
	t.Run("ring shorter than the sequence caps the slot", func(t *testing.T) {
		assert.Equal(t, 7, fdMaxSlot(100, 8))
	})
	t.Run("ring longer than the sequence uses the sequence", func(t *testing.T) {
		assert.Equal(t, 4, fdMaxSlot(5, 8))
	})

}

func TestMergePartials(t *testing.T) {
	rec := func(m, l float32, acc ...float32) []float32 { return append([]float32{m, l}, acc...) }
	t.Run("single split is normalized by its sum", func(t *testing.T) {
		out := make([]float32, 2)
		mergePartials(rec(0, 2, 4, 6), 1, 2, out)
		assert.Equal(t, []float32{2, 3}, out)
	})
	t.Run("equal maxima add the accumulators", func(t *testing.T) {
		base := append(rec(0, 1, 2, 0), rec(0, 1, 0, 4)...)
		out := make([]float32, 2)
		mergePartials(base, 2, 2, out)
		assert.InDelta(t, 1.0, float64(out[0]), 1e-6)
		assert.InDelta(t, 2.0, float64(out[1]), 1e-6)
	})
	t.Run("different maxima rescale the smaller split", func(t *testing.T) {
		base := append(rec(1, 1, 2, 0), rec(0, 1, 0, 4)...)
		out := make([]float32, 2)
		mergePartials(base, 2, 2, out)
		w := math.Exp(-1)
		l := 1 + w
		assert.InDelta(t, 2/l, float64(out[0]), 1e-5)
		assert.InDelta(t, w*4/l, float64(out[1]), 1e-5)
	})
	t.Run("empty splits produce zeros", func(t *testing.T) {
		base := append(rec(-1e30, 0, 0, 0), rec(-1e30, 0, 0, 0)...)
		out := []float32{9, 9}
		mergePartials(base, 2, 2, out)
		assert.Equal(t, []float32{0, 0}, out)
	})

}

func TestKvExtent(t *testing.T) {
	t.Run("float rows check both caches", func(t *testing.T) {
		r := &kvRowsF32{k: make([]float32, 10), v: make([]float32, 10)}
		assert.NoError(t, kvExtent("k", r, 10))
		assert.ErrorContains(t, kvExtent("k", r, 11), "K cache")
		r.v = make([]float32, 5)
		assert.ErrorContains(t, kvExtent("k", r, 10), "V cache")
	})
	t.Run("quantized rows count whole blocks", func(t *testing.T) {
		r := &kvRowsQ{k: make([]byte, 2*KV_BLK_Q_8_0_BLOCK_BYTES), v: make([]byte, 2*KV_BLK_Q_8_0_BLOCK_BYTES), blkBytes: KV_BLK_Q_8_0_BLOCK_BYTES}
		assert.NoError(t, kvExtent("k", r, 64))
		assert.ErrorContains(t, kvExtent("k", r, 65), "K cache blocks")
		r.v = make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES)
		assert.ErrorContains(t, kvExtent("k", r, 64), "V cache blocks")
	})
	t.Run("unknown row types are not checked", func(t *testing.T) {
		assert.NoError(t, kvExtent("k", fakeRows{}, 1<<30))
	})

}

func TestNewKVRows(t *testing.T) {
	t.Run("empty format selects float rows", func(t *testing.T) {
		a := newArgs(nil, devF([]float32{1, 2}), devF([]float32{3, 4}))
		rd, err := newKVRows(a, "", 2)
		require.NoError(t, err)
		f, ok := rd.(*kvRowsF32)
		require.True(t, ok)
		assert.Equal(t, 2, f.hd)
		assert.Equal(t, []float32{1, 2}, f.k)
		assert.Equal(t, []float32{3, 4}, f.v)
	})
	t.Run("q8_0 selects thirty six byte blocks", func(t *testing.T) {
		a := newArgs(nil, cpu.WrapBytes(make([]byte, 36)), cpu.WrapBytes(make([]byte, 36)))
		rd, err := newKVRows(a, "q8_0", 32)
		require.NoError(t, err)
		q, ok := rd.(*kvRowsQ)
		require.True(t, ok)
		assert.False(t, q.q4)
		assert.Equal(t, KV_BLK_Q_8_0_BLOCK_BYTES, q.blkBytes)
	})
	t.Run("q4_1 selects twenty four byte blocks", func(t *testing.T) {
		a := newArgs(nil, cpu.WrapBytes(make([]byte, 24)), cpu.WrapBytes(make([]byte, 24)))
		rd, err := newKVRows(a, "q4_1", 32)
		require.NoError(t, err)
		q := rd.(*kvRowsQ)
		assert.True(t, q.q4)
		assert.Equal(t, KV_BLK_Q_4_1_BLOCK_BYTES, q.blkBytes)
	})
	t.Run("quantized head dim must be a multiple of 32", func(t *testing.T) {
		a := newArgs(nil, nil, nil)
		_, err := newKVRows(a, "q8_0", 48)
		assert.ErrorContains(t, err, "not a multiple of 32")
	})

}

func TestFlashDecodeBatchedMerge(t *testing.T) {
	t.Run("short partials error", func(t *testing.T) {
		err := callKernel(t, "flash_decode_merge_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 8)), u32Ptr([]uint32{4}), uint32(1), uint32(1), uint32(8), uint32(0))
		assert.ErrorContains(t, err, "partials holds")
	})
	t.Run("short output errors", func(t *testing.T) {
		err := callKernel(t, "flash_decode_merge_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr(make([]float32, fdMaxSplits*10)), f32Ptr(make([]float32, 2)), u32Ptr([]uint32{4}), uint32(1), uint32(1), uint32(8), uint32(0))
		assert.ErrorContains(t, err, "out holds")
	})
	t.Run("single split record is normalized", func(t *testing.T) {
		part := make([]float32, 16*10)
		part[0], part[1] = 0, 2
		part[2], part[3] = 4, 6
		out := make([]float32, 8)
		require.NoError(t, callKernel(t, "flash_decode_merge_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr(part), f32Ptr(out), u32Ptr([]uint32{3}), uint32(1), uint32(1), uint32(8), uint32(0)))
		assert.Equal(t, []float32{2, 3, 0, 0, 0, 0, 0, 0}, out)
	})

}

func TestFlashWork_treeVisible(t *testing.T) {
	t.Run("mask bits select the visible slots", func(t *testing.T) {
		w := &flashWork{mLo: 0b1010_0001, mHi: 0b11}
		for j, want := range map[int]bool{0: true, 1: false, 5: true, 7: true, 6: false, 31: false, 32: true, 33: true, 34: false, 64: false} {
			assert.Equal(t, want, w.treeVisible(j), "slot %d", j)
		}
	})
}

func TestTreeRowEnd(t *testing.T) {
	for _, tc := range []struct {
		name     string
		mLo, mHi uint32
		want     int
	}{
		{"empty mask ends at the tile base", 0, 0, 100},
		{"a tree row ends after its own slot", 0b1011, 0, 104},
		{"a full low word ends at slot 32", ^uint32(0), 0, 132},
		{"a high-word bit reaches past slot 32", 1, 0b100, 135},
		{"a full mask ends at slot 64", ^uint32(0), ^uint32(0), 164},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, treeRowEnd(100, tc.mLo, tc.mHi))
		})
	}
}

func TestMergePartialsSink(t *testing.T) {
	rec := func(m, l float32, acc ...float32) []float32 { return append([]float32{m, l}, acc...) }
	t.Run("very negative sink equals the plain merge", func(t *testing.T) {
		out := make([]float32, 2)
		mergePartialsSink(rec(0, 2, 4, 6), 1, 2, -100, out)
		assert.InDelta(t, 2, float64(out[0]), 1e-5)
		assert.InDelta(t, 3, float64(out[1]), 1e-5)
	})
	t.Run("sink adds to the denominator only", func(t *testing.T) {
		out := make([]float32, 2)
		mergePartialsSink(rec(0, 2, 4, 6), 1, 2, 0, out)
		assert.InDelta(t, 4.0/3, float64(out[0]), 1e-5)
		assert.InDelta(t, 2, float64(out[1]), 1e-5)
	})
	t.Run("sink above the split maxima rescales the splits", func(t *testing.T) {
		out := make([]float32, 2)
		mergePartialsSink(rec(0, 2, 4, 6), 1, 2, 1, out)
		w := math.Exp(-1)
		l := 1 + 2*w
		assert.InDelta(t, 4*w/l, float64(out[0]), 1e-5)
		assert.InDelta(t, 6*w/l, float64(out[1]), 1e-5)
	})
	t.Run("two splits combine like the plain merge", func(t *testing.T) {
		base := append(rec(1, 1, 2, 0), rec(0, 1, 0, 4)...)
		a, b := make([]float32, 2), make([]float32, 2)
		mergePartials(base, 2, 2, a)
		mergePartialsSink(base, 2, 2, -100, b)
		assert.InDeltaSlice(t, a, b, 1e-5)
	})
}

// fdRecords lays out one split-KV record per (row, head) the way the partial kernels do: record i at the start of
// its fdMaxSplits slots, the other slots empty (m = -1e30, l = 0).
func fdRecords(n, hd int, recs ...[]float32) []float32 {
	pstride := hd + 2
	out := make([]float32, n*fdMaxSplits*pstride)
	for i := range n * fdMaxSplits {
		out[i*pstride] = -1e30
	}
	for i, r := range recs {
		copy(out[i*fdMaxSplits*pstride:], r)
	}
	return out
}

func TestFlashDecodeBatchedMergeSink(t *testing.T) {
	const name = "flash_decode_merge_sink_kernel"
	grid := [3]uint32{1, 1, 1}
	run := func(part, out, sinks []float32) error {
		return callKernel(t, name, grid, grid, f32Ptr(part), f32Ptr(out), u32Ptr([]uint32{3}), f32Ptr(sinks), uint32(1), uint32(2), uint32(2), uint32(0))
	}
	part := fdRecords(2, 2, []float32{0, 2, 4, 6}, []float32{0, 1, 2, 2})
	t.Run("each head uses its own sink", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, run(part, out, []float32{-100, 0}))
		assert.InDeltaSlice(t, []float32{2, 3, 1, 1}, out, 1e-5)
	})
	t.Run("short partials error", func(t *testing.T) {
		assert.ErrorContains(t, run(part[:4], make([]float32, 4), []float32{0, 0}), "partials holds")
	})
	t.Run("short output errors", func(t *testing.T) {
		assert.ErrorContains(t, run(part, make([]float32, 2), []float32{0, 0}), "out holds")
	})
	t.Run("short sinks error", func(t *testing.T) {
		assert.ErrorContains(t, run(part, make([]float32, 4), []float32{0}), "sinks holds")
	})
}

func TestFlashDecodeBatchedPartialImpl(t *testing.T) {
	cases := []struct {
		name           string
		window, extent int
	}{
		{"full attention, bias beyond extent is zero", 0, 3},
		{"sliding window", 4, 4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const nH, nKV, hd, nRel, maxSeq, rows = 4, 2, 32, 4, 16, 3
			q := kaRand(1, rows*nH*hd, -1, 1)
			k := kaRand(2, nKV*maxSeq*hd, -1, 1)
			v := kaRand(3, nKV*maxSeq*hd, -1, 1)
			rel := kaRand(4, rows*nH*nRel, -1, 1)
			table := kaRand(5, tc.extent*nRel, -1, 1)
			sinks := kaRand(6, rows*nH, -1, 1)
			pos := []int32{6, 7, 8}
			e := newKEnv(t, 1<<14, 1024, nKV*maxSeq*hd)
			copy(e.KV, k)
			vOff := uint64(len(k))
			e.KV = append(e.KV[:len(k)], v...)
			e.Bufs.KV = f32Ptr(e.KV)
			copy(e.Act, q)
			relOff, sinkOff, outOff, partOff := uint64(2048), uint64(3072), uint64(4096), uint64(6144)
			copy(e.Act[relOff:], rel)
			copy(e.Act[sinkOff:], sinks)
			ktPutW(e, 0, table)
			copy(e.SeqPos, pos)
			e.StateU[0], e.StateU[1], e.StateU[13] = 8, maxSeq, rows
			scale := float32(1 / math.Sqrt(hd))
			e.run(func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.FlashAttentionRelBias(0, 0, vOff, outOff, partOff, rows, nH, nKV, hd, scale, tc.window, 0, relOff, sinkOff, 0, nRel, tc.extent)
			})
			for row := 0; row < rows; row++ {
				for h := 0; h < nH; h++ {
					kvh := h / (nH / nKV)
					p := int(pos[row])
					lo := 0
					if tc.window > 0 && p+1 > tc.window {
						lo = p + 1 - tc.window
					}
					var sc []float64
					mx := float64(sinks[row*nH+h])
					for s := lo; s <= p; s++ {
						var d float64
						for c := 0; c < hd; c++ {
							d += float64(q[(row*nH+h)*hd+c]) * float64(k[(kvh*maxSeq+s)*hd+c])
						}
						d *= float64(scale)
						if dist := p - s; dist < tc.extent {
							for j := 0; j < nRel; j++ {
								d += float64(rel[(row*nH+h)*nRel+j]) * float64(table[dist*nRel+j])
							}
						}
						sc = append(sc, d)
						mx = math.Max(mx, d)
					}
					den := math.Exp(float64(sinks[row*nH+h]) - mx)
					want := make([]float64, hd)
					for i, d := range sc {
						w := math.Exp(d - mx)
						den += w
						for c := 0; c < hd; c++ {
							want[c] += w * float64(v[(kvh*maxSeq+lo+i)*hd+c])
						}
					}
					for c := range want {
						want[c] /= den
					}
					base := outOff + uint64((row*nH+h)*hd)
					kaClose(t, "relb", e.Act[base:base+hd], want, 1e-5)
				}
			}
		})
	}
	t.Run("qsa attends to the taken groups and the tail only", func(t *testing.T) {
		const nH, nKV, hd, maxSeq, rows, G, stride = 4, 2, 32, 24, 2, 4, 6
		q := kaRand(11, rows*nH*hd, -1, 1)
		k := kaRand(12, nKV*maxSeq*hd, -1, 1)
		v := kaRand(13, nKV*maxSeq*hd, -1, 1)
		pos := []int32{22, 13}
		scores := kaRand(14, rows*stride, 0, 1)
		sel := []uint32{0, 0, 0, 0}
		sel[0], sel[1] = qsaThreshold(scores[:5], 2)
		sel[2], sel[3] = qsaThreshold(scores[stride:stride+3], 2)
		e := newKEnv(t, 1<<14, 1024, nKV*maxSeq*hd)
		vOff := uint64(len(k))
		e.KV = append(append(e.KV[:0], k...), v...)
		e.Bufs.KV = f32Ptr(e.KV)
		copy(e.Act, q)
		scOff, selOff, outOff, partOff := uint64(2048), uint64(2560), uint64(4096), uint64(6144)
		copy(e.Act[scOff:], scores)
		copy(unsafe.Slice((*uint32)(unsafe.Pointer(&e.Act[selOff])), len(sel)), sel)
		copy(e.SeqPos, pos)
		e.StateU[0], e.StateU[1], e.StateU[13] = 22, maxSeq, rows
		scale := float32(1 / math.Sqrt(hd))
		e.run(func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.FlashAttentionQSA(0, 0, vOff, outOff, partOff, rows, nH, nKV, hd, scale, scOff, selOff, stride, G)
		})
		for row := 0; row < rows; row++ {
			p := int(pos[row])
			complete := (p + 1) / G
			for h := 0; h < nH; h++ {
				kvh := h / (nH / nKV)
				var keep []int
				for s := 0; s <= p; s++ {
					if g := s / G; g >= complete || qsaTaken(scores[row*stride+g], uint32(g), sel[2*row], sel[2*row+1]) {
						keep = append(keep, s)
					}
				}
				sc := make([]float64, len(keep))
				mx := math.Inf(-1)
				for i, s := range keep {
					for c := 0; c < hd; c++ {
						sc[i] += float64(q[(row*nH+h)*hd+c]) * float64(k[(kvh*maxSeq+s)*hd+c])
					}
					sc[i] *= float64(scale)
					mx = math.Max(mx, sc[i])
				}
				want := make([]float64, hd)
				var den float64
				for i, s := range keep {
					w := math.Exp(sc[i] - mx)
					den += w
					for c := 0; c < hd; c++ {
						want[c] += w * float64(v[(kvh*maxSeq+s)*hd+c])
					}
				}
				for c := range want {
					want[c] /= den
				}
				base := outOff + uint64((row*nH+h)*hd)
				kaClose(t, "qsa", e.Act[base:base+hd], want, 1e-5)
			}
		}
	})
}

func TestFlashDecodeBatchedMergeRowSink(t *testing.T) {
	const name = "flash_decode_merge_rsink_kernel"
	grid := [3]uint32{1, 1, 1}
	run := func(part, out, sinks []float32) error {
		return callKernel(t, name, grid, grid, f32Ptr(part), f32Ptr(out), u32Ptr([]uint32{3}), f32Ptr(sinks), uint32(2), uint32(1), uint32(2), uint32(0))
	}
	part := fdRecords(2, 2, []float32{0, 2, 4, 6}, []float32{0, 1, 2, 2})
	t.Run("each row uses its own sink", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, run(part, out, []float32{-100, 0}))
		assert.InDeltaSlice(t, []float32{2, 3, 1, 1}, out, 1e-5)
	})
	t.Run("short sinks error", func(t *testing.T) {
		assert.ErrorContains(t, run(part, make([]float32, 4), []float32{0}), "sinks holds")
	})
}
