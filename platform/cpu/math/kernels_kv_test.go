package math

import (
	binenc "encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRopePairwise(t *testing.T) {
	t.Run("pairwise and neox rotation matches the reference", func(t *testing.T) {
		const nHeads, nKV, maxSeq = 8, 2, 4096
		for _, hd := range []int{64, 128, 256} {
			for _, neox := range []bool{false, true} {
				for _, rotDiv := range []int{1, 4} {
					rot := hd / rotDiv
					for _, pos := range []int{0, 17, 4095} {
						name := fmt.Sprintf("hd%d_neox%v_rot%d_pos%d", hd, neox, rot, pos)
						t.Run(name, func(t *testing.T) {
							q := kaRand(81, nHeads*hd, -2, 2)
							k := kaRand(82, nKV*hd, -2, 2)
							gq, gk := kaCopy(q), kaCopy(k)
							mode := uint32(0)
							if neox {
								mode = 1
							}
							state := []uint32{uint32(pos), maxSeq, 0, 1}
							require.NoError(t, callKernel(t, "rope_pairwise_kernel", [3]uint32{1, 1, 1}, [3]uint32{128, 1, 1},
								f32Ptr(gq), f32Ptr(gk), u32Ptr(state),
								uint32(nHeads), uint32(nKV), uint32(hd), float32(1e6), float32(rot), mode))
							for h := 0; h < nHeads; h++ {
								kaClose(t, "q", gq[h*hd:(h+1)*hd], kaRopeRef(q[h*hd:(h+1)*hd], hd, rot, pos, 1e6, neox), 2e-5)
							}
							for h := 0; h < nKV; h++ {
								kaClose(t, "k", gk[h*hd:(h+1)*hd], kaRopeRef(k[h*hd:(h+1)*hd], hd, rot, pos, 1e6, neox), 2e-5)
							}
						})
					}
				}
			}
		}
	})
	t.Run("batched prefill and decode rows", func(t *testing.T) {
		const nHeads, nKV, hd, rows = 4, 2, 128, 7
		for _, neox := range []bool{false, true} {
			mode := uint32(0)
			if neox {
				mode = 1
			}
			q := kaRand(91, rows*nHeads*hd, -2, 2)
			k := kaRand(92, rows*nKV*hd, -2, 2)
			theta := 10000.0

			t.Run(fmt.Sprintf("prefill_neox%v", neox), func(t *testing.T) {
				gq, gk := kaCopy(q), kaCopy(k)
				state := make([]uint32, 16)
				state[0], state[1], state[3] = 40, 4096, rows
				require.NoError(t, callKernel(t, "rope_pairwise_kernel", [3]uint32{1, 1, 1}, [3]uint32{128, 1, 1},
					f32Ptr(gq), f32Ptr(gk), u32Ptr(state), uint32(nHeads), uint32(nKV), uint32(hd), float32(theta), float32(0), mode))
				for r := 0; r < rows; r++ {
					for h := 0; h < nHeads; h++ {
						o := (r*nHeads + h) * hd
						kaClose(t, "q", gq[o:o+hd], kaRopeRef(q[o:o+hd], hd, hd, 40+r, theta, neox), 2e-5)
					}
					for h := 0; h < nKV; h++ {
						o := (r*nKV + h) * hd
						kaClose(t, "k", gk[o:o+hd], kaRopeRef(k[o:o+hd], hd, hd, 40+r, theta, neox), 2e-5)
					}
				}
			})

			t.Run(fmt.Sprintf("decode_seqpos_neox%v", neox), func(t *testing.T) {
				seqPos := []int32{3, 900, 17, 4000, 0, 55, 123}
				gq, gk := kaCopy(q), kaCopy(k)
				state := make([]uint32, 16)
				state[0], state[1], state[3] = 4000, 4096, rows
				require.NoError(t, callKernel(t, "rope_pairwise_kernel", [3]uint32{1, 1, 1}, [3]uint32{128, 1, 1},
					f32Ptr(gq), f32Ptr(gk), u32Ptr(state), uint32(nHeads), uint32(nKV), uint32(hd), float32(theta), float32(hd), mode|0x100, i32Ptr(seqPos)))
				for r := 0; r < rows; r++ {
					for h := 0; h < nHeads; h++ {
						o := (r*nHeads + h) * hd
						kaClose(t, "q", gq[o:o+hd], kaRopeRef(q[o:o+hd], hd, hd, int(seqPos[r]), theta, neox), 2e-5)
					}
				}
				gq = kaCopy(q)
				require.NoError(t, callKernel(t, "rope_pairwise_kernel", [3]uint32{1, 1, 1}, [3]uint32{128, 1, 1},
					f32Ptr(gq), f32Ptr(kaCopy(k)), u32Ptr(state), uint32(nHeads), uint32(nKV), uint32(hd), float32(theta), float32(hd), mode|0x100))
				for r := 0; r < rows; r++ {
					o := r * nHeads * hd
					kaClose(t, "q uniform", gq[o:o+hd], kaRopeRef(q[o:o+hd], hd, hd, 4000, theta, neox), 2e-5)
				}
			})
		}
	})
	name := "rope_pairwise_kernel"
	t.Run("missing arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, one3, one3, f32Ptr(make([]float32, 4))))
	})
	t.Run("rows come from the state word", func(t *testing.T) {
		q := f32Ptr([]float32{1, 0, 1, 0, 1, 0})
		state := u32Ptr([]uint32{4, 64, 0, 3})
		require.NoError(t, callKernel(t, name, one3, one3, q, nil, state, int32(1), int32(0), int32(2), float32(10000), float32(2), uint32(0)))
		got := toFloat32Slice(q)
		for r := 0; r < 3; r++ {
			assert.InDelta(t, math.Cos(float64(4+r)), float64(got[2*r]), 1e-5, "row %d", r)
			assert.InDelta(t, math.Sin(float64(4+r)), float64(got[2*r+1]), 1e-5, "row %d", r)
		}
	})
	t.Run("batched decode uses the per row positions", func(t *testing.T) {
		q := f32Ptr([]float32{1, 0, 1, 0})
		state := u32Ptr([]uint32{0, 64, 0, 2})
		require.NoError(t, callKernel(t, name, one3, one3, q, nil, state, int32(1), int32(0), int32(2), float32(10000), float32(2), uint32(0x100), i32Ptr([]int32{2, 5})))
		got := toFloat32Slice(q)
		assert.InDelta(t, math.Cos(2), float64(got[0]), 1e-5)
		assert.InDelta(t, math.Cos(5), float64(got[2]), 1e-5)
	})
	t.Run("batched decode without positions repeats the token position", func(t *testing.T) {
		q := f32Ptr([]float32{1, 0, 1, 0})
		state := u32Ptr([]uint32{3, 64, 0, 2})
		require.NoError(t, callKernel(t, name, one3, one3, q, nil, state, int32(1), int32(0), int32(2), float32(10000), float32(2), uint32(0x100)))
		got := toFloat32Slice(q)
		assert.Equal(t, got[:2], got[2:])
	})
	t.Run("short seqPos errors", func(t *testing.T) {
		q := f32Ptr(make([]float32, 4))
		state := u32Ptr([]uint32{0, 64, 0, 2})
		err := callKernel(t, name, one3, one3, q, nil, state, int32(1), int32(0), int32(2), float32(10000), float32(2), uint32(0x100), i32Ptr([]int32{1}))
		assert.ErrorContains(t, err, "seqPos")
	})
	t.Run("short query errors", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 1)), nil, nil, int32(1), int32(0), int32(2), float32(10000), float32(2), uint32(0))
		assert.ErrorContains(t, err, "q holds")
	})

}

func TestRopeLeading(t *testing.T) {
	const nHeads, nKV, hd, rows, theta = 4, 2, 64, 5, 10000.0
	q, k := kaRand(1, rows*nHeads*hd, -2, 2), kaRand(2, rows*nKV*hd, -2, 2)
	state := make([]uint32, 16)
	state[0], state[1], state[3] = 40, 4096, rows
	// ref rotates the first rot dims of vec, frequency i at pos(i).
	ref := func(vec []float32, rot int, pos func(i int) int32) []float64 {
		out := make([]float64, len(vec))
		for i, v := range vec {
			out[i] = float64(v)
		}
		for i := range rot / 2 {
			s, c := math.Sincos(float64(pos(i)) / math.Pow(theta, float64(2*i)/float64(rot)))
			x, y := float64(vec[i]), float64(vec[i+rot/2])
			out[i], out[i+rot/2] = x*c-y*s, x*s+y*c
		}
		return out
	}
	run := func(t *testing.T, rot int, batched, stride, pairsH, pairsW int, positions []int32, pos func(r, i int) int32) {
		gq, gk := kaCopy(q), kaCopy(k)
		args := []any{f32Ptr(gq), f32Ptr(gk), u32Ptr(state), nHeads, nKV, hd, rot, float32(theta), batched, stride, pairsH, pairsW}
		if positions != nil {
			args = append(args, i32Ptr(positions))
		}
		require.NoError(t, callKernel(t, backend.KERNEL_ROPE_LEADING, g1x1, g1x1, args...))
		for r := range rows {
			at := func(i int) int32 { return pos(r, i) }
			for h := r * nHeads; h < (r+1)*nHeads; h++ {
				kaClose(t, "q", gq[h*hd:(h+1)*hd], ref(q[h*hd:(h+1)*hd], rot, at), 2e-5)
			}
			for h := r * nKV; h < (r+1)*nKV; h++ {
				kaClose(t, "k", gk[h*hd:(h+1)*hd], ref(k[h*hd:(h+1)*hd], rot, at), 2e-5)
			}
		}
	}

	for _, rot := range []int{16, 24, hd} {
		t.Run(fmt.Sprintf("consecutive rows, %d rotary dims", rot), func(t *testing.T) {
			run(t, rot, 0, 0, 0, 0, nil, func(r, _ int) int32 { return 40 + int32(r) })
		})
	}
	t.Run("every row at its own position, padding stays", func(t *testing.T) {
		seqPos := []int32{7, 900, -1, 0, 3}
		run(t, 24, 1, 0, 0, 0, seqPos, func(r, _ int) int32 { return max(seqPos[r], 0) }) // position 0 does not rotate
	})
	t.Run("three axes", func(t *testing.T) {
		positions := []int32{1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 100, 200, 300, 400, 500}
		run(t, 24, 0, rows, 4, 3, positions, func(r, i int) int32 { return positions[ropeAxis(i, 4, 3)*rows+r] })
	})
	t.Run("refuses more rotary dims than the head has", func(t *testing.T) {
		assert.Error(t, callKernel(t, backend.KERNEL_ROPE_LEADING, g1x1, g1x1, f32Ptr(q), f32Ptr(k), u32Ptr(state), nHeads, nKV, hd, hd+2, float32(theta), 0, 0, 0, 0))
	})
	t.Run("refuses three axes without positions", func(t *testing.T) {
		assert.Error(t, callKernel(t, backend.KERNEL_ROPE_LEADING, g1x1, g1x1, f32Ptr(q), f32Ptr(k), u32Ptr(state), nHeads, nKV, hd, 16, float32(theta), 0, rows, 2, 2))
	})
}

func TestRopeAxis(t *testing.T) {
	t.Run("the axes take turns until one has its share", func(t *testing.T) {
		var got []int
		for i := range 10 {
			got = append(got, ropeAxis(i, 3, 2))
		}
		assert.Equal(t, []int{0, 1, 2, 0, 1, 2, 0, 1, 0, 0}, got)
	})
}

func TestRotateLeading(t *testing.T) {
	t.Run("a quarter turn of the leading pairs of every head", func(t *testing.T) {
		x := []float32{1, 2, 9, 3, 4, 9}
		rotateLeading(x, 2, 3, []float32{0}, []float32{1})
		assert.Equal(t, []float32{-2, 1, 9, -4, 3, 9}, x)
	})
}

func TestRopeNeoxKCacheFuse(t *testing.T) {
	t.Run("matches the reference", func(t *testing.T) {
		const nHeads, nKV, maxSeq = 8, 2, 300
		for _, hd := range []int{64, 256} {
			for _, rot := range []int{hd, hd / 4} {
				for _, c := range []struct {
					pos, window int
					circular    bool
				}{{5, 0, false}, {5, 32, false}, {70, 32, true}, {299, 0, false}, {300, 0, false}, {750, 64, true}} {
					name := fmt.Sprintf("hd%d_rot%d_pos%d_win%d_circ%v", hd, rot, c.pos, c.window, c.circular)
					t.Run(name, func(t *testing.T) {
						q := kaRand(101, nHeads*hd, -2, 2)
						k := kaRand(102, nKV*hd, -2, 2)
						gq, gk := kaCopy(q), kaCopy(k)
						cache := kaRand(103, nKV*maxSeq*hd, 5, 6)
						gc := kaCopy(cache)
						state := []uint32{uint32(c.pos), maxSeq, 0, 1}
						circ := uint32(0)
						if c.circular {
							circ = 1
						}
						require.NoError(t, callKernel(t, "rope_neox_kvstore_kernel", [3]uint32{1, 1, 1}, [3]uint32{128, 1, 1},
							f32Ptr(gq), f32Ptr(gk), f32Ptr(gc), u32Ptr(state),
							uint32(nHeads), uint32(nKV), uint32(hd), float32(1e4), float32(rot), uint32(c.window), circ))
						for h := 0; h < nHeads; h++ {
							kaClose(t, "q", gq[h*hd:(h+1)*hd], kaRopeRef(q[h*hd:(h+1)*hd], hd, rot, c.pos, 1e4, true), 2e-5)
						}
						require.Equal(t, k, gk, "k must be left untouched when a cache is fused")
						slot, stride := c.pos, maxSeq
						if c.window > 0 && c.circular {
							slot, stride = c.pos%c.window, c.window // ring: stride = R
						}
						for h := 0; h < nKV; h++ {
							for s := 0; s < stride; s++ {
								got := gc[(h*stride+s)*hd : (h*stride+s+1)*hd]
								if s == slot && slot < stride {
									kaClose(t, "kcache slot", got, kaRopeRef(k[h*hd:(h+1)*hd], hd, rot, c.pos, 1e4, true), 2e-5)
								} else {
									require.Equal(t, cache[(h*stride+s)*hd:(h*stride+s+1)*hd], got, "slot %d head %d must be untouched", s, h)
								}
							}
						}
					})
				}
			}
		}
	})
	name := "rope_neox_kvstore_kernel"
	t.Run("without a cache k is rotated in place", func(t *testing.T) {
		q := f32Ptr([]float32{1, 0, 0, 0})
		k := f32Ptr([]float32{1, 0, 0, 0})
		state := u32Ptr([]uint32{1, 16, 0, 1})
		require.NoError(t, callKernel(t, name, one3, one3, q, k, nil, state, int32(1), int32(1), int32(4), float32(10000), float32(4), int32(0), int32(0)))
		assert.Equal(t, toFloat32Slice(q), toFloat32Slice(k))
		assert.InDelta(t, math.Cos(1), float64(toFloat32Slice(k)[0]), 1e-6)
	})
	t.Run("with a cache the rotated k lands in its slot and k is untouched", func(t *testing.T) {
		q := f32Ptr(make([]float32, 4))
		k := f32Ptr([]float32{1, 0, 0, 0})
		kc := f32Ptr(make([]float32, 16*4))
		state := u32Ptr([]uint32{2, 16, 0, 1})
		require.NoError(t, callKernel(t, name, one3, one3, q, k, kc, state, int32(1), int32(1), int32(4), float32(10000), float32(4), int32(0), int32(0)))
		assert.Equal(t, []float32{1, 0, 0, 0}, toFloat32Slice(k))
		got := toFloat32Slice(kc)[2*4 : 3*4]
		assert.InDelta(t, math.Cos(2), float64(got[0]), 1e-6)
		assert.InDelta(t, math.Sin(2), float64(got[2]), 1e-6)
	})
	t.Run("circular window wraps the slot", func(t *testing.T) {
		q := f32Ptr(make([]float32, 4))
		k := f32Ptr([]float32{1, 0, 0, 0})
		kc := f32Ptr(make([]float32, 4*4))
		state := u32Ptr([]uint32{9, 64, 0, 1})
		require.NoError(t, callKernel(t, name, one3, one3, q, k, kc, state, int32(1), int32(1), int32(4), float32(10000), float32(4), int32(4), int32(1)))
		assert.InDelta(t, math.Cos(9), float64(toFloat32Slice(kc)[1*4]), 1e-5)
	})
	t.Run("short cache errors", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 4)), u32Ptr([]uint32{5, 16, 0, 1}), int32(1), int32(1), int32(4), float32(10000), float32(4), int32(0), int32(0))
		assert.ErrorContains(t, err, "kCache")
	})
	t.Run("short query errors", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 1)), nil, nil, nil, int32(1), int32(1), int32(4), float32(10000), float32(4), int32(0), int32(0))
		assert.ErrorContains(t, err, "q holds")
	})

}

func TestMropeRotate(t *testing.T) {
	t.Run("matches the reference", func(t *testing.T) {
		const nHeads, nKV, hd, rows = 4, 2, 128, 5
		sec := [2]int{16, 24}
		for _, neox := range []bool{false, true} {
			t.Run(fmt.Sprintf("neox%v", neox), func(t *testing.T) {
				q := kaRand(111, rows*nHeads*hd, -2, 2)
				k := kaRand(112, rows*nKV*hd, -2, 2)
				pos := make([]int32, 3*rows)
				for i := range pos {
					pos[i] = int32(7 + 13*i%200)
				}
				gq, gk := kaCopy(q), kaCopy(k)
				mode := int32(0)
				if neox {
					mode = 1
				}
				require.NoError(t, callKernel(t, "mrope_rotate_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
					f32Ptr(gq), f32Ptr(gk), i32Ptr(pos),
					int32(rows), int32(nHeads), int32(nKV), int32(hd), int32(sec[0]), int32(sec[1]), float32(1e6), mode))
				ref := func(vec []float32, r int) []float64 {
					out := make([]float64, hd)
					for i, v := range vec {
						out[i] = float64(v)
					}
					for i := 0; i < hd/2; i++ {
						axis := 2
						if i < sec[0] {
							axis = 0
						} else if i < sec[0]+sec[1] {
							axis = 1
						}
						f := float64(pos[axis*rows+r]) / math.Pow(1e6, float64(2*i)/float64(hd))
						c, s := math.Cos(f), math.Sin(f)
						ia, ib := 2*i, 2*i+1
						if neox {
							ia, ib = i, i+hd/2
						}
						a, b := float64(vec[ia]), float64(vec[ib])
						out[ia], out[ib] = a*c-b*s, a*s+b*c
					}
					return out
				}
				for r := 0; r < rows; r++ {
					for h := 0; h < nHeads; h++ {
						o := (r*nHeads + h) * hd
						kaClose(t, "q", gq[o:o+hd], ref(q[o:o+hd], r), 2e-5)
					}
					for h := 0; h < nKV; h++ {
						o := (r*nKV + h) * hd
						kaClose(t, "k", gk[o:o+hd], ref(k[o:o+hd], r), 2e-5)
					}
				}
			})
		}
	})
	name := "mrope_rotate_kernel"
	t.Run("each axis section uses its own position", func(t *testing.T) {
		// hd=4 -> half=2; sec0=1 (axis 0), sec1=1 (axis 1); positions are [3][numRows]
		q := f32Ptr([]float32{1, 1, 0, 0})
		pos := i32Ptr([]int32{2, 3, 4})
		require.NoError(t, callKernel(t, name, one3, one3, q, nil, pos, int32(1), int32(1), int32(0), int32(4), int32(1), int32(1), float32(10000), int32(1)))
		got := toFloat32Slice(q)
		assert.InDelta(t, math.Cos(2), float64(got[0]), 1e-6)
		assert.InDelta(t, math.Sin(2), float64(got[2]), 1e-6)
		f := 3 / math.Pow(10000, 2.0/4.0)
		assert.InDelta(t, math.Cos(f), float64(got[1]), 1e-6)
	})
	t.Run("sections larger than the head are a no-op", func(t *testing.T) {
		q := f32Ptr([]float32{1, 2, 3, 4})
		require.NoError(t, callKernel(t, name, one3, one3, q, nil, i32Ptr([]int32{1, 1, 1}), int32(1), int32(1), int32(0), int32(4), int32(2), int32(2), float32(10000), int32(1)))
		assert.Equal(t, []float32{1, 2, 3, 4}, toFloat32Slice(q))
	})
	t.Run("short positions error", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 4)), nil, i32Ptr([]int32{1}), int32(1), int32(1), int32(0), int32(4), int32(1), int32(1), float32(10000), int32(1))
		assert.ErrorContains(t, err, "positions")
	})
	t.Run("short query errors", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 1)), nil, i32Ptr([]int32{1, 1, 1}), int32(1), int32(1), int32(0), int32(4), int32(1), int32(1), float32(10000), int32(1))
		assert.ErrorContains(t, err, "q holds")
	})
	t.Run("short k errors", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 1)), i32Ptr([]int32{1, 1, 1}), int32(1), int32(1), int32(1), int32(4), int32(1), int32(1), float32(10000), int32(1))
		assert.ErrorContains(t, err, "k holds")
	})

}

func TestKvCacheStore(t *testing.T) {
	t.Run("store modes match the reference", func(t *testing.T) {
		const nKV, hd, maxSeq = 3, 64, 50
		plane := nKV * maxSeq * hd
		sentinel := func() []float32 { return kaRand(121, plane, 5, 6) }
		call := func(t *testing.T, k, v, kc, vc []float32, state []uint32, window float32, flags uint32, seqPos []int32) {
			args := []any{f32Ptr(k), f32Ptr(v), f32Ptr(kc), f32Ptr(vc), u32Ptr(state), uint32(nKV), uint32(hd), window, flags}
			if seqPos != nil {
				args = append(args, i32Ptr(seqPos))
			}
			require.NoError(t, callKernel(t, "kv_store_kernel", [3]uint32{1, 1, 1}, [3]uint32{192, 1, 1}, args...))
		}
		slotAtS := func(c []float32, h, s, stride int) []float32 { return c[(h*stride+s)*hd : (h*stride+s+1)*hd] }
		slotAt := func(c []float32, h, s int) []float32 { return slotAtS(c, h, s, maxSeq) }

		t.Run("single_linear_and_circular", func(t *testing.T) {
			for _, c := range []struct {
				pos      int
				window   float32
				flags    uint32
				wantSlot int
			}{{7, 0, 0, 7}, {7, 10, 0, 7}, {27, 10, 1, 7}, {49, 0, 0, 49}, {50, 0, 0, -1}} {
				k := kaRand(122, nKV*hd, -1, 1)
				v := kaRand(123, nKV*hd, -1, 1)
				kc, vc := sentinel(), sentinel()
				call(t, k, v, kc, vc, []uint32{uint32(c.pos), maxSeq, 0, 1}, c.window, c.flags, nil)
				stride := maxSeq
				if c.flags&1 != 0 && c.window > 0 {
					stride = int(c.window) // ring: head stride = R
				}
				for h := 0; h < nKV; h++ {
					for s := 0; s < stride; s++ {
						if s == c.wantSlot {
							require.Equal(t, k[h*hd:(h+1)*hd], slotAtS(kc, h, s, stride))
							require.Equal(t, v[h*hd:(h+1)*hd], slotAtS(vc, h, s, stride))
						} else {
							require.Equal(t, slotAtS(sentinel(), h, s, stride), slotAtS(kc, h, s, stride), "pos %d slot %d touched", c.pos, s)
						}
					}
				}
			}
		})

		t.Run("prefill_rows", func(t *testing.T) {
			const rows = 12
			k := kaRand(124, rows*nKV*hd, -1, 1)
			v := kaRand(125, rows*nKV*hd, -1, 1)
			kc, vc := sentinel(), sentinel()
			call(t, k, v, kc, vc, []uint32{20, maxSeq, 0, rows}, 0, 0, nil)
			for r := 0; r < rows; r++ {
				for h := 0; h < nKV; h++ {
					require.Equal(t, k[(r*nKV+h)*hd:(r*nKV+h+1)*hd], slotAt(kc, h, 20+r))
					require.Equal(t, v[(r*nKV+h)*hd:(r*nKV+h+1)*hd], slotAt(vc, h, 20+r))
				}
			}
			require.Equal(t, slotAt(sentinel(), 0, 19), slotAt(kc, 0, 19))
			require.Equal(t, slotAt(sentinel(), 0, 32), slotAt(kc, 0, 32))
		})

		t.Run("prefill_rows_circular_last_wins", func(t *testing.T) {
			const rows, window = 25, 8
			k := kaRand(126, rows*nKV*hd, -1, 1)
			v := kaRand(127, rows*nKV*hd, -1, 1)
			kc, vc := sentinel(), sentinel()
			call(t, k, v, kc, vc, []uint32{3, maxSeq, 0, rows}, window, 1, nil)
			for s := 0; s < window; s++ {
				last := -1
				for r := 0; r < rows; r++ {
					if (3+r)%window == s {
						last = r
					}
				}
				for h := 0; h < nKV; h++ {
					require.Equal(t, k[(last*nKV+h)*hd:(last*nKV+h+1)*hd], slotAtS(kc, h, s, window), "slot %d", s)
					require.Equal(t, v[(last*nKV+h)*hd:(last*nKV+h+1)*hd], slotAtS(vc, h, s, window), "slot %d", s)
				}
			}
			// nothing beyond the nKV*window ring region may be touched
			require.Equal(t, sentinel()[nKV*window*hd:], kc[nKV*window*hd:])
		})

		t.Run("batched_decode_seqpos", func(t *testing.T) {
			const B, T = 4, 2
			rows := B * T
			region := 2 * plane
			kv := kaRand(128, (B)*region, 5, 6)
			kvOrig := kaCopy(kv)
			k := kaRand(129, rows*nKV*hd, -1, 1)
			v := kaRand(130, rows*nKV*hd, -1, 1)
			seqPos := []int32{4, 5, 30, 31, 0, 1, 12, 13}
			state := make([]uint32, 16)
			state[0], state[1], state[3] = 31, maxSeq, uint32(rows)
			state[12], state[13] = uint32(region), T
			call(t, k, v, kv, kv[plane:], state, 0, 2, seqPos)
			for bt := 0; bt < rows; bt++ {
				b := bt / T
				for h := 0; h < nKV; h++ {
					o := b*region + (h*maxSeq+int(seqPos[bt]))*hd
					require.Equal(t, k[(bt*nKV+h)*hd:(bt*nKV+h+1)*hd], kv[o:o+hd], "row %d head %d K", bt, h)
					vo := o + plane
					require.Equal(t, v[(bt*nKV+h)*hd:(bt*nKV+h+1)*hd], kv[vo:vo+hd], "row %d head %d V", bt, h)
				}
			}
			written := 0
			for i := range kv {
				if kv[i] != kvOrig[i] {
					written++
				}
			}
			require.Equal(t, rows*nKV*hd*2, written)
		})
	})
	name := "kv_store_kernel"
	t.Run("single token goes to its linear slot for every head", func(t *testing.T) {
		k := f32Ptr([]float32{1, 2, 3, 4})
		v := f32Ptr([]float32{5, 6, 7, 8})
		kc, vc := f32Ptr(make([]float32, 2*8*2)), f32Ptr(make([]float32, 2*8*2))
		state := u32Ptr([]uint32{3, 8, 0, 1})
		require.NoError(t, callKernel(t, name, one3, one3, k, v, kc, vc, state, int32(2), int32(2), float32(0), uint32(0)))
		gk, gv := toFloat32Slice(kc), toFloat32Slice(vc)
		assert.Equal(t, []float32{1, 2}, gk[3*2:4*2])
		assert.Equal(t, []float32{3, 4}, gk[(8+3)*2:(8+4)*2])
		assert.Equal(t, []float32{5, 6}, gv[3*2:4*2])
		assert.Equal(t, []float32{7, 8}, gv[(8+3)*2:(8+4)*2])
	})
	t.Run("position past the cache is ignored", func(t *testing.T) {
		kc := f32Ptr(make([]float32, 8))
		require.NoError(t, callKernel(t, name, one3, one3, f32Ptr([]float32{1, 2}), f32Ptr([]float32{3, 4}), kc, nil, u32Ptr([]uint32{9, 4, 0, 1}), int32(1), int32(2), float32(0), uint32(0)))
		assert.Equal(t, make([]float32, 8), toFloat32Slice(kc))
	})
	t.Run("circular window wraps the slot", func(t *testing.T) {
		kc := f32Ptr(make([]float32, 8))
		require.NoError(t, callKernel(t, name, one3, one3, f32Ptr([]float32{1, 2}), f32Ptr([]float32{3, 4}), kc, nil, u32Ptr([]uint32{5, 64, 0, 1}), int32(1), int32(2), float32(4), uint32(1)))
		assert.Equal(t, []float32{1, 2}, toFloat32Slice(kc)[1*2:2*2])
	})
	t.Run("a missing value cache stores keys only", func(t *testing.T) {
		kc := f32Ptr(make([]float32, 8))
		require.NoError(t, callKernel(t, name, one3, one3, f32Ptr([]float32{1, 2}), f32Ptr([]float32{3, 4}), kc, nil, u32Ptr([]uint32{0, 4, 0, 1}), int32(1), int32(2), float32(0), uint32(0)))
		assert.Equal(t, []float32{1, 2}, toFloat32Slice(kc)[:2])
	})
	t.Run("negative position rows in a batched dispatch store nothing", func(t *testing.T) {
		kc := f32Ptr(make([]float32, 16))
		vc := f32Ptr(make([]float32, 16))
		k := f32Ptr([]float32{1, 2, 3, 4})
		v := f32Ptr([]float32{5, 6, 7, 8})
		state := u32Ptr(kvState(0, 8, 2, 8, 1))
		require.NoError(t, callKernel(t, name, one3, one3, k, v, kc, vc, state, int32(1), int32(2), float32(0), uint32(2), i32Ptr([]int32{-1, 3})))
		assert.Equal(t, make([]float32, 14), toFloat32Slice(kc)[:14])
		assert.Equal(t, []float32{3, 4}, toFloat32Slice(kc)[14:16])
	})
	t.Run("short inputs error", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 8)), nil, u32Ptr([]uint32{0, 4, 0, 1}), int32(1), int32(2), float32(0), uint32(0))
		assert.ErrorContains(t, err, "k holds")
		err = callKernel(t, name, one3, one3, f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 8)), nil, u32Ptr([]uint32{0, 4, 0, 1}), int32(1), int32(2), float32(0), uint32(0))
		assert.ErrorContains(t, err, "v holds")
	})
	t.Run("short cache errors", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 2)), nil, u32Ptr([]uint32{3, 8, 0, 1}), int32(1), int32(2), float32(0), uint32(0))
		assert.ErrorContains(t, err, "keyCache")
	})
	t.Run("prefill rows land in consecutive slots", func(t *testing.T) {
		kc := f32Ptr(make([]float32, 16))
		k := f32Ptr([]float32{1, 2, 3, 4, 5, 6})
		v := f32Ptr([]float32{1, 2, 3, 4, 5, 6})
		require.NoError(t, callKernel(t, name, one3, one3, k, v, kc, nil, u32Ptr(kvState(2, 8, 3, 0, 1)), int32(1), int32(2), float32(0), uint32(0)))
		assert.Equal(t, []float32{1, 2, 3, 4, 5, 6}, toFloat32Slice(kc)[4:10])
	})

}

func TestKvStoreBatchedQuant(t *testing.T) {
	t.Run("quantizing store within the format error", func(t *testing.T) {
		const nKV, maxSeq = 2, 40
		for _, format := range []string{"q8_0", "q4_1"} {
			q4 := format == "q4_1"
			bb := kvBlkBytes(format)
			for _, hd := range []int{64, 128, 256} {
				for _, c := range []struct {
					pos, window int
					flags       uint32
				}{{0, 0, 0}, {9, 0, 0}, {9, 4, 0}, {9, 4, 1}, {39, 0, 0}, {40, 0, 0}} {
					t.Run(fmt.Sprintf("%s/hd%d/pos%d_win%d_flags%d", format, hd, c.pos, c.window, c.flags), func(t *testing.T) {
						bph := hd / 32
						blocks := nKV * maxSeq * bph
						kq, vq := make([]byte, blocks*bb), make([]byte, blocks*bb)
						k := kaRand(141, nKV*hd, -3, 3)
						v := kaRand(142, nKV*hd, -1, 4)
						state := []uint32{uint32(c.pos), maxSeq, 0, 1}
						require.NoError(t, callKernel(t, "kv_store_"+format+"_kernel", [3]uint32{uint32(nKV * bph), 1, 1}, [3]uint32{32, 1, 1},
							f32Ptr(k), f32Ptr(v), kaBytesPtr(kq), kaBytesPtr(vq), u32Ptr(state),
							uint32(nKV), uint32(hd), uint32(c.window), c.flags))
						slot, stride := c.pos, maxSeq
						if c.window > 0 && c.flags&1 != 0 {
							slot, stride = c.pos%c.window, c.window // ring: stride = R
						}
						for h := 0; h < nKV; h++ {
							for s := 0; s < stride; s++ {
								for b := 0; b < bph; b++ {
									o := ((h*stride+s)*bph + b) * bb
									if s == slot && slot < stride {
										kaQuantBound(t, kq[o:o+bb], q4, k[h*hd+b*32:h*hd+b*32+32], "K")
										kaQuantBound(t, vq[o:o+bb], q4, v[h*hd+b*32:h*hd+b*32+32], "V")
									} else {
										require.Equal(t, make([]byte, bb), kq[o:o+bb], "slot %d written", s)
									}
								}
							}
						}
					})
				}
			}
		}
	})
	t.Run("batched rows land in the right sequence region and slot", func(t *testing.T) {
		const nKV, maxSeq = 2, 64
		for _, format := range []string{"q8_0", "q4_1"} {
			q4 := format == "q4_1"
			bb := kvBlkBytes(format)
			for _, hd := range []int{64, 128} {
				for _, c := range []struct {
					name     string
					seqs, T  int
					base     int
					window   int
					circular bool
				}{
					{"decode_B3", 3, 1, 11, 0, false},
					{"prefill_tile", 1, 16, 5, 0, false},
					{"two_seqs_tiles", 2, 8, 20, 0, false},
					{"swa_ring", 1, 12, 30, 16, true},
				} {
					t.Run(fmt.Sprintf("%s/hd%d/%s", format, hd, c.name), func(t *testing.T) {
						bph := hd / 32
						rows := c.seqs * c.T
						rowElems := nKV * hd
						perSeqFloats := 2 * nKV * maxSeq * hd
						perSeqBlk := perSeqFloats / 32
						kPlaneBlk := nKV * maxSeq * bph
						pool := make([]byte, c.seqs*perSeqBlk*bb)
						k := kaRand(171, rows*rowElems, -3, 3)
						v := kaRand(172, rows*rowElems, -1, 4)
						seqPos := make([]int32, rows)
						for s := 0; s < c.seqs; s++ {
							for r := 0; r < c.T; r++ {
								seqPos[s*c.T+r] = int32(c.base + r)
							}
						}
						state := make([]uint32, 16)
						state[0], state[1], state[3], state[12], state[13] = uint32(c.base), maxSeq, uint32(rows), uint32(perSeqFloats), uint32(c.T)
						flags := uint32(2)
						if c.circular {
							flags |= 1
						}
						kArg := kaBytesPtr(pool)
						vArg := kaBytesPtr(pool[kPlaneBlk*bb:])
						require.NoError(t, callKernel(t, "kv_store_"+format+"_kernel", [3]uint32{uint32(nKV * bph), 4, 1}, [3]uint32{32, 1, 1},
							f32Ptr(k), f32Ptr(v), kArg, vArg, u32Ptr(state),
							uint32(nKV), uint32(hd), uint32(c.window), flags, i32Ptr(seqPos)))
						for bt := 0; bt < rows; bt++ {
							slot := int(seqPos[bt])
							stride := maxSeq
							if c.circular && c.window > 0 {
								slot %= c.window
								stride = c.window // ring: head stride is the ring length
							}
							for h := 0; h < nKV; h++ {
								for b := 0; b < bph; b++ {
									o := ((bt/c.T)*perSeqBlk + (h*stride+slot)*bph + b) * bb
									src := bt*rowElems + h*hd + b*32
									kaQuantBound(t, pool[o:o+bb], q4, k[src:src+32], "K")
									kaQuantBound(t, pool[o+kPlaneBlk*bb:o+kPlaneBlk*bb+bb], q4, v[src:src+32], "V")
								}
							}
						}
					})
				}
			}
		}
	})
	name := "kv_store_q8_0_kernel"
	t.Run("head dim must be a multiple of 32", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 48)), f32Ptr(make([]float32, 48)), cpu.WrapBytes(make([]byte, 72)), cpu.WrapBytes(make([]byte, 72)),
			u32Ptr([]uint32{0, 4, 0, 1}), int32(1), int32(48), int32(0), uint32(0))
		assert.ErrorContains(t, err, "not a multiple of 32")
	})
	t.Run("short cache blocks error", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 32)), f32Ptr(make([]float32, 32)), cpu.WrapBytes(make([]byte, 10)), cpu.WrapBytes(make([]byte, 10)),
			u32Ptr([]uint32{0, 4, 0, 1}), int32(1), int32(32), int32(0), uint32(0))
		assert.ErrorContains(t, err, "kCache blocks")
	})
	t.Run("short inputs error", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, f32Ptr(make([]float32, 8)), f32Ptr(make([]float32, 32)), cpu.WrapBytes(make([]byte, 400)), cpu.WrapBytes(make([]byte, 400)),
			u32Ptr([]uint32{0, 4, 0, 1}), int32(1), int32(32), int32(0), uint32(0))
		assert.ErrorContains(t, err, "k holds")
	})
	t.Run("stored block dequantizes back to the input", func(t *testing.T) {
		src := kaRand(181, 32, -1, 1)
		kc, vc := make([]byte, 4*KV_BLK_Q_8_0_BLOCK_BYTES), make([]byte, 4*KV_BLK_Q_8_0_BLOCK_BYTES)
		require.NoError(t, callKernel(t, name, one3, one3, f32Ptr(src), f32Ptr(src), cpu.WrapBytes(kc), cpu.WrapBytes(vc),
			u32Ptr([]uint32{2, 4, 0, 1}), int32(1), int32(32), int32(0), uint32(0)))
		out := make([]float32, 32)
		kvDequantQ8_0(kc[2*KV_BLK_Q_8_0_BLOCK_BYTES:], out)
		assertClose(t, "k slot 2", out, src, 0, 0.01)
		assert.Equal(t, make([]byte, 2*KV_BLK_Q_8_0_BLOCK_BYTES), kc[:2*KV_BLK_Q_8_0_BLOCK_BYTES])
	})
	t.Run("padding rows store nothing", func(t *testing.T) {
		kc := make([]byte, 8*KV_BLK_Q_8_0_BLOCK_BYTES)
		k := kaRand(182, 64, -1, 1)
		require.NoError(t, callKernel(t, name, one3, one3, f32Ptr(k), f32Ptr(k), cpu.WrapBytes(kc), cpu.WrapBytes(append([]byte(nil), kc...)),
			u32Ptr(kvState(0, 4, 2, 128, 1)), int32(1), int32(32), int32(0), uint32(2), i32Ptr([]int32{-1, -1})))
		assert.Equal(t, make([]byte, len(kc)), kc)
	})
	t.Run("q4_1 kernel uses the smaller block", func(t *testing.T) {
		src := kaRand(183, 32, -1, 1)
		kc, vc := make([]byte, 2*KV_BLK_Q_4_1_BLOCK_BYTES), make([]byte, 2*KV_BLK_Q_4_1_BLOCK_BYTES)
		require.NoError(t, callKernel(t, "kv_store_q4_1_kernel", one3, one3, f32Ptr(src), f32Ptr(src), cpu.WrapBytes(kc), cpu.WrapBytes(vc),
			u32Ptr([]uint32{1, 2, 0, 1}), int32(1), int32(32), int32(0), uint32(0)))
		want := make([]byte, KV_BLK_Q_4_1_BLOCK_BYTES)
		kvQuantQ4_1(src, want)
		assert.Equal(t, want, kc[KV_BLK_Q_4_1_BLOCK_BYTES:])
	})

}

func TestQkNorm(t *testing.T) {
	t.Run("matches the reference", func(t *testing.T) {
		for _, hd := range []int{64, 128, 256} {
			for _, gemma := range []bool{false, true} {
				for _, withV := range []bool{false, true} {
					t.Run(fmt.Sprintf("hd%d_gemma%v_v%v", hd, gemma, withV), func(t *testing.T) {
						const nHeads, nKV = 6, 2
						q := kaRand(161, nHeads*hd, -3, 3)
						k := kaRand(162, nKV*hd, -3, 3)
						v := kaRand(163, nKV*hd, -3, 3)
						wq := kaRand(164, hd, -1, 1)
						wk := kaRand(165, hd, -1, 1)
						gq, gk, gv := kaCopy(q), kaCopy(k), kaCopy(v)
						nt := uint32(1)
						if gemma {
							nt = 0
						}
						var vArg any
						if withV {
							vArg = f32Ptr(gv)
						}
						require.NoError(t, callKernel(t, "qknorm_kernel", [3]uint32{6, 1, 1}, [3]uint32{32, 1, 1},
							f32Ptr(gq), f32Ptr(gk), f32Ptr(wq), f32Ptr(wk), vArg,
							uint32(nHeads), uint32(nKV), uint32(hd), float32(1e-6), nt))
						for h := 0; h < nHeads; h++ {
							kaClose(t, "q", gq[h*hd:(h+1)*hd], kaRMSRef(q[h*hd:(h+1)*hd], wq, 1e-6, gemma), 2e-5)
						}
						for h := 0; h < nKV; h++ {
							kaClose(t, "k", gk[h*hd:(h+1)*hd], kaRMSRef(k[h*hd:(h+1)*hd], wk, 1e-6, gemma), 2e-5)
							if withV {
								kaClose(t, "v", gv[h*hd:(h+1)*hd], kaRMSRef(v[h*hd:(h+1)*hd], nil, 1e-6, gemma), 2e-5)
							}
						}
						if !withV {
							require.Equal(t, v, gv)
						}
					})
				}
			}
		}
	})
	name := "qknorm_kernel"
	t.Run("normalizes q and k heads with their weights", func(t *testing.T) {
		q := f32Ptr([]float32{3, 4})
		k := f32Ptr([]float32{0, 5})
		wq, wk := f32Ptr([]float32{1, 1}), f32Ptr([]float32{2, 2})
		require.NoError(t, callKernel(t, name, one3, one3, q, k, wq, wk, nil, int32(1), int32(1), int32(2), float32(0), uint32(1)))
		inv := 1 / math.Sqrt(12.5+1e-6)
		assert.InDelta(t, 3*inv, float64(toFloat32Slice(q)[0]), 1e-5)
		assert.InDelta(t, 5*inv*2, float64(toFloat32Slice(k)[1]), 1e-5)
	})
	t.Run("normType zero selects the gemma scale", func(t *testing.T) {
		q := f32Ptr([]float32{3, 4})
		require.NoError(t, callKernel(t, name, one3, one3, q, f32Ptr(make([]float32, 2)), f32Ptr([]float32{1, 1}), f32Ptr([]float32{1, 1}), nil, int32(1), int32(1), int32(2), float32(0), uint32(0)))
		inv := 1 / math.Sqrt(12.5+1e-6)
		assert.InDelta(t, 3*inv*2, float64(toFloat32Slice(q)[0]), 1e-5)
	})
	t.Run("v heads are normalized without a weight", func(t *testing.T) {
		v := f32Ptr([]float32{3, 4})
		require.NoError(t, callKernel(t, name, one3, one3, f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 2)), nil, nil, v, int32(1), int32(1), int32(2), float32(0), uint32(1)))
		inv := 1 / math.Sqrt(12.5+1e-6)
		assert.InDelta(t, 3*inv, float64(toFloat32Slice(v)[0]), 1e-5)
	})
	t.Run("missing arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, one3, one3, f32Ptr(make([]float32, 2))))
	})

}

func TestQkNormRun(t *testing.T) {
	t.Run("batched rows", func(t *testing.T) {
		const rows, nHeads, nKV, hd = 9, 4, 2, 128
		q := kaRand(171, rows*nHeads*hd, -3, 3)
		k := kaRand(172, rows*nKV*hd, -3, 3)
		wq, wk := kaRand(173, hd, -1, 1), kaRand(174, hd, -1, 1)
		gq, gk := kaCopy(q), kaCopy(k)
		require.NoError(t, callKernel(t, "qknorm_kernel", [3]uint32{64, 1, 1}, [3]uint32{32, 1, 1},
			f32Ptr(gq), f32Ptr(gk), f32Ptr(wq), f32Ptr(wk), nil,
			uint32(rows*nHeads), uint32(rows*nKV), uint32(hd), float32(1e-6), uint32(1)))
		for i := 0; i < rows*nHeads; i++ {
			kaClose(t, "q", gq[i*hd:(i+1)*hd], kaRMSRef(q[i*hd:(i+1)*hd], wq, 1e-6, false), 2e-5)
		}
		for i := 0; i < rows*nKV; i++ {
			kaClose(t, "k", gk[i*hd:(i+1)*hd], kaRMSRef(k[i*hd:(i+1)*hd], wk, 1e-6, false), 2e-5)
		}
	})
	t.Run("only heads with a weight are normalized", func(t *testing.T) {
		q := []float32{3, 4}
		k := []float32{3, 4}
		require.NoError(t, qkNormRun("n", q, k, nil, nil, []float32{1, 1}, 1, 1, 2, 0, false, nil))
		assert.Equal(t, []float32{3, 4}, q)
		assert.NotEqual(t, []float32{3, 4}, k)
	})
	t.Run("v is normalized in place without a destination", func(t *testing.T) {
		v := []float32{3, 4}
		require.NoError(t, qkNormRun("n", nil, nil, v, nil, nil, 1, 1, 2, 0, false, nil))
		assert.InDelta(t, 3/math.Sqrt(12.5+1e-6), float64(v[0]), 1e-5)
	})
	t.Run("v destination receives the result and v is kept", func(t *testing.T) {
		v := []float32{3, 4}
		dst := make([]float32, 2)
		require.NoError(t, qkNormRun("n", nil, nil, v, nil, nil, 1, 1, 2, 0, false, func(int) []float32 { return dst }))
		assert.Equal(t, []float32{3, 4}, v)
		assert.InDelta(t, 4/math.Sqrt(12.5+1e-6), float64(dst[1]), 1e-5)
	})
	t.Run("short weights and tensors error", func(t *testing.T) {
		assert.ErrorContains(t, qkNormRun("n", make([]float32, 2), nil, nil, make([]float32, 1), nil, 1, 1, 2, 0, false, nil), "wQNorm")
		assert.ErrorContains(t, qkNormRun("n", make([]float32, 1), nil, nil, make([]float32, 2), nil, 1, 1, 2, 0, false, nil), "q holds")
		assert.ErrorContains(t, qkNormRun("n", nil, make([]float32, 2), nil, nil, make([]float32, 1), 1, 1, 2, 0, false, nil), "wKNorm")
		assert.ErrorContains(t, qkNormRun("n", nil, make([]float32, 1), nil, nil, make([]float32, 2), 1, 1, 2, 0, false, nil), "k holds")
		assert.ErrorContains(t, qkNormRun("n", nil, nil, make([]float32, 1), nil, nil, 1, 1, 2, 0, false, nil), "v holds")
	})
	t.Run("many heads are processed in parallel", func(t *testing.T) {
		r := rand.New(rand.NewSource(162))
		const heads, hd = 64, 128
		q := randFloats(r, heads*hd, 1)
		w := randFloats(r, hd, 1)
		got := clone(q)
		require.NoError(t, qkNormRun("n", got, nil, nil, w, nil, heads, 0, hd, 1e-6, false, nil))
		for h := 0; h < heads; h++ {
			want := clone(q[h*hd : (h+1)*hd])
			qkNormHeads(want, w, 1, hd, 1e-6, false, nil)
			assert.Equal(t, want, got[h*hd:(h+1)*hd], "head %d", h)
		}
	})

}

func TestQkNormVCacheFuse(t *testing.T) {
	t.Run("matches the reference", func(t *testing.T) {
		const nHeads, nKV, hd, maxSeq = 4, 2, 128, 60
		for _, c := range []struct {
			pos, window int
			circular    bool
		}{{3, 0, false}, {45, 16, true}, {45, 16, false}, {60, 0, false}} {
			t.Run(fmt.Sprintf("pos%d_win%d_circ%v", c.pos, c.window, c.circular), func(t *testing.T) {
				q := kaRand(181, nHeads*hd, -3, 3)
				k := kaRand(182, nKV*hd, -3, 3)
				v := kaRand(183, nKV*hd, -3, 3)
				wq, wk := kaRand(184, hd, -1, 1), kaRand(185, hd, -1, 1)
				gq, gk, gv := kaCopy(q), kaCopy(k), kaCopy(v)
				cache := kaRand(186, nKV*maxSeq*hd, 5, 6)
				gc := kaCopy(cache)
				circ := uint32(0)
				if c.circular {
					circ = 1
				}
				require.NoError(t, callKernel(t, "qknorm_kvstore_kernel", [3]uint32{16, 1, 1}, [3]uint32{32, 1, 1},
					f32Ptr(gq), f32Ptr(gk), f32Ptr(wq), f32Ptr(wk), f32Ptr(gv), f32Ptr(gc), u32Ptr([]uint32{uint32(c.pos), maxSeq, 0, 1}),
					uint32(nHeads), uint32(nKV), uint32(hd), float32(1e-6), uint32(0), uint32(c.window), circ))
				for h := 0; h < nHeads; h++ {
					kaClose(t, "q", gq[h*hd:(h+1)*hd], kaRMSRef(q[h*hd:(h+1)*hd], wq, 1e-6, true), 2e-5)
				}
				slot, stride := c.pos, maxSeq
				if c.window > 0 && c.circular {
					slot, stride = c.pos%c.window, c.window // ring: stride = R
				}
				require.Equal(t, v, gv, "V must not be written back when a cache is fused")
				for h := 0; h < nKV; h++ {
					kaClose(t, "k", gk[h*hd:(h+1)*hd], kaRMSRef(k[h*hd:(h+1)*hd], wk, 1e-6, true), 2e-5)
					for s := 0; s < stride; s++ {
						got := gc[(h*stride+s)*hd : (h*stride+s+1)*hd]
						if s == slot && slot < stride {
							kaClose(t, "vcache", got, kaRMSRef(v[h*hd:(h+1)*hd], nil, 1e-6, true), 2e-5)
						} else {
							require.Equal(t, cache[(h*stride+s)*hd:(h*stride+s+1)*hd], got)
						}
					}
				}
			})
		}
	})
	name := "qknorm_kvstore_kernel"
	args := func(v, vc any, state []uint32, window, circular int32) []any {
		return []any{f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 2)), nil, nil, v, vc, u32Ptr(state),
			int32(1), int32(1), int32(2), float32(0), uint32(1), window, circular}
	}
	t.Run("normalized v is written into the cache slot", func(t *testing.T) {
		vc := f32Ptr(make([]float32, 8))
		v := f32Ptr([]float32{3, 4})
		require.NoError(t, callKernel(t, name, one3, one3, args(v, vc, []uint32{2, 4, 0, 1}, 0, 0)...))
		inv := 1 / math.Sqrt(12.5+1e-6)
		assert.InDelta(t, 3*inv, float64(toFloat32Slice(vc)[2*2]), 1e-5)
		assert.Equal(t, []float32{3, 4}, toFloat32Slice(v), "v itself is not modified")
	})
	t.Run("position past the cache skips the v write", func(t *testing.T) {
		vc := f32Ptr(make([]float32, 8))
		require.NoError(t, callKernel(t, name, one3, one3, args(f32Ptr([]float32{3, 4}), vc, []uint32{9, 4, 0, 1}, 0, 0)...))
		assert.Equal(t, make([]float32, 8), toFloat32Slice(vc))
	})
	t.Run("circular window wraps the slot", func(t *testing.T) {
		vc := f32Ptr(make([]float32, 8))
		require.NoError(t, callKernel(t, name, one3, one3, args(f32Ptr([]float32{3, 4}), vc, []uint32{5, 64, 0, 1}, 4, 1)...))
		assert.NotEqual(t, float32(0), toFloat32Slice(vc)[1*2])
	})
	t.Run("short cache errors", func(t *testing.T) {
		err := callKernel(t, name, one3, one3, args(f32Ptr([]float32{3, 4}), f32Ptr(make([]float32, 2)), []uint32{3, 4, 0, 1}, 0, 0)...)
		assert.ErrorContains(t, err, "vCache")
	})
	t.Run("missing arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, one3, one3, f32Ptr(make([]float32, 2))))
	})

}

func TestRopeRows(t *testing.T) {
	t.Run("compiled decode step through the program builder", func(t *testing.T) {
		const (
			nHeads, nKV, hd, maxSeq = 8, 2, 128, 200
			pos                     = 130
			eps                     = 1e-6
			theta                   = 10000.0
		)
		for _, tc := range []struct {
			name     string
			window   int
			circular bool
			rot      int
		}{{"global", 0, false, hd}, {"swa_circular", 48, true, hd}, {"partial_rot", 0, false, hd / 4}} {
			t.Run(tc.name, func(t *testing.T) {
				plane := nKV * maxSeq * hd
				qDim, kvDim := nHeads*hd, nKV*hd
				offQ, offK, offV := uint64(0), uint64(qDim), uint64(qDim+kvDim)
				offOut, offPart := uint64(qDim+2*kvDim), uint64(2*qDim+2*kvDim)
				actFloats := int(offPart) + nHeads*16*(hd+2)
				e := newKEnvNoSeq(t, actFloats, 2*hd*4, 2*plane)
				wq, wk := kaRand(191, hd, -0.5, 0.5), kaRand(192, hd, -0.5, 0.5)
				copy(unsafe.Slice((*float32)(unsafe.Pointer(&e.W[0])), hd), wq)
				copy(unsafe.Slice((*float32)(unsafe.Pointer(&e.W[hd*4])), hd), wk)
				q0 := kaRand(193, qDim, -2, 2)
				k0 := kaRand(194, kvDim, -2, 2)
				v0 := kaRand(195, kvDim, -2, 2)
				copy(e.Act[offQ:], q0)
				copy(e.Act[offK:], k0)
				copy(e.Act[offV:], v0)
				kvInit := kaRand(196, 2*plane, -1, 1)
				copy(e.KV, kvInit)
				ringR := 0 // ring length R of the circular SWA region
				if tc.window > 0 && tc.circular {
					ringR = tc.window
				}
				e.StateU[0], e.StateU[1], e.StateU[3] = pos, maxSeq, 1
				scale := float32(1 / math.Sqrt(hd))

				e.run(func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.QKVNormWithVCacheFusion(offQ, offK, offV, 0, uint64(hd*4), nHeads, nKV, hd, eps, 1, uint64(plane), tc.window, tc.circular).
						RoPEAdvanced(offQ, offK, nHeads, nKV, hd, program.RoPEConfig{
							Mode: program.RO_PE_NEO_X, RotaryDim: tc.rot, ThetaBase: theta,
							FuseKCache: true, KCacheOffset: 0, WindowSize: tc.window, Circular: tc.circular,
						}).
						FlashAttentionBatchedDecodeSplitRing(offQ, 0, uint64(plane), offOut, offPart, 1, nHeads, nKV, hd, scale, 0, tc.window, ringR)
				})

				slot, stride := pos, maxSeq
				if ringR > 0 {
					slot, stride = pos%ringR, ringR
				}
				refQ := make([]float32, 0, qDim)
				for h := 0; h < nHeads; h++ {
					n := kaF64ToF32(kaRMSRef(q0[h*hd:(h+1)*hd], wq, eps, false))
					refQ = append(refQ, kaF64ToF32(kaRopeRef(n, hd, tc.rot, pos, theta, true))...)
				}
				refKV := kaCopy(kvInit)
				for h := 0; h < nKV; h++ {
					n := kaF64ToF32(kaRMSRef(k0[h*hd:(h+1)*hd], wk, eps, false))
					copy(refKV[(h*stride+slot)*hd:], kaF64ToF32(kaRopeRef(n, hd, tc.rot, pos, theta, true)))
					copy(refKV[plane+(h*stride+slot)*hd:], kaF64ToF32(kaRMSRef(v0[h*hd:(h+1)*hd], nil, eps, false)))
				}
				for i := range refKV {
					if i >= 0 {
						require.InDeltaf(t, refKV[i], e.KV[i], 3e-5, "KV[%d]", i)
					}
				}
				for i := range refQ {
					require.InDeltaf(t, refQ[i], e.Act[int(offQ)+i], 3e-5, "Q[%d]", i)
				}
				want := kaDecodeRef(refQ, refKV[:plane], refKV[plane:], nHeads, nKV, hd, maxSeq, pos, tc.window, tc.circular, float64(scale), 0)
				kaClose(t, "attn out", e.Act[offOut:offOut+uint64(qDim)], want, 5e-5)
			})
		}
	})
	posOf := func(r int) int { return 3 * r }
	t.Run("each row rotates by its own position", func(t *testing.T) {
		q := []float32{1, 0, 1, 0}
		require.NoError(t, ropeRows("t", q, nil, 1, 0, 2, 0, 10000, false, 2, posOf))
		assert.Equal(t, []float32{1, 0}, q[:2])
		assert.InDelta(t, math.Cos(3), float64(q[2]), 1e-6)
		assert.InDelta(t, math.Sin(3), float64(q[3]), 1e-6)
	})
	t.Run("rot dim outside 1..hd falls back to the head dim", func(t *testing.T) {
		a, b := []float32{1, 0}, []float32{1, 0}
		require.NoError(t, ropeRows("t", a, nil, 1, 0, 2, 0, 10000, false, 1, func(int) int { return 1 }))
		require.NoError(t, ropeRows("t", b, nil, 1, 0, 2, 99, 10000, false, 1, func(int) int { return 1 }))
		assert.Equal(t, a, b)
	})
	t.Run("k is rotated with the same angles", func(t *testing.T) {
		q := []float32{1, 0}
		k := []float32{1, 0}
		require.NoError(t, ropeRows("t", q, k, 1, 1, 2, 2, 10000, false, 1, func(int) int { return 2 }))
		assert.Equal(t, q, k)
	})
	t.Run("nil k or zero kv heads skip k", func(t *testing.T) {
		k := []float32{1, 0}
		require.NoError(t, ropeRows("t", []float32{1, 0}, k, 1, 0, 2, 2, 10000, false, 1, func(int) int { return 2 }))
		assert.Equal(t, []float32{1, 0}, k)
	})
	t.Run("neox and pairwise layouts differ for wider heads", func(t *testing.T) {
		a := []float32{1, 2, 3, 4}
		b := []float32{1, 2, 3, 4}
		require.NoError(t, ropeRows("t", a, nil, 1, 0, 4, 4, 10000, false, 1, func(int) int { return 1 }))
		require.NoError(t, ropeRows("t", b, nil, 1, 0, 4, 4, 10000, true, 1, func(int) int { return 1 }))
		assert.NotEqual(t, a, b)
	})
	t.Run("many rows run in parallel and match single rows", func(t *testing.T) {
		r := rand.New(rand.NewSource(161))
		const rows, heads, hd = 64, 4, 16
		q := randFloats(r, rows*heads*hd, 1)
		got := clone(q)
		require.NoError(t, ropeRows("t", got, nil, heads, 0, hd, hd, 10000, true, rows, func(r int) int { return r + 5 }))
		for row := 0; row < rows; row++ {
			want := clone(q[row*heads*hd : (row+1)*heads*hd])
			require.NoError(t, ropeRows("t", want, nil, heads, 0, hd, hd, 10000, true, 1, func(int) int { return row + 5 }))
			assertClose(t, "row", got[row*heads*hd:(row+1)*heads*hd], want, 1e-6, 1e-6)
		}
	})
	t.Run("short q errors", func(t *testing.T) {
		err := ropeRows("rope", make([]float32, 1), nil, 1, 0, 2, 2, 10000, false, 1, posOf)
		assert.ErrorContains(t, err, "cpu rope: q holds 1")
	})
	t.Run("short k errors", func(t *testing.T) {
		err := ropeRows("rope", make([]float32, 2), make([]float32, 1), 1, 1, 2, 2, 10000, false, 1, posOf)
		assert.ErrorContains(t, err, "k holds 1")
	})

}

func TestAttnF32View(t *testing.T) {
	t.Run("views bytes as floats", func(t *testing.T) {
		assert.Equal(t, []float32{1, -2}, attnF32View(float32Bytes([]float32{1, -2})))
	})
	t.Run("shares memory", func(t *testing.T) {
		b := make([]byte, 8)
		attnF32View(b)[0] = 1
		assert.Equal(t, uint32(math.Float32bits(1)), binenc.LittleEndian.Uint32(b[:4]))
	})
	t.Run("trailing bytes are dropped", func(t *testing.T) {
		assert.Len(t, attnF32View(make([]byte, 7)), 1)
	})
	t.Run("empty input panics", func(t *testing.T) {
		assert.Panics(t, func() { attnF32View(nil) })
	})

}

func TestAttnU32View(t *testing.T) {
	t.Run("views bytes as words", func(t *testing.T) {
		words := []uint32{7, 0xFFFFFFFF}
		b := unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), 8)
		assert.Equal(t, words, attnU32View(b))
	})
	t.Run("trailing bytes are dropped", func(t *testing.T) {
		assert.Len(t, attnU32View(make([]byte, 9)), 2)
	})
	t.Run("empty input panics", func(t *testing.T) {
		assert.Panics(t, func() { attnU32View(nil) })
	})

}

func TestRopeDen(t *testing.T) {
	t.Run("frequency ladder", func(t *testing.T) {
		assert.InDelta(t, 1.0, ropeDen(10000, 4, 2)[0], 1e-12)
		assert.InDelta(t, 100.0, ropeDen(10000, 4, 2)[1], 1e-9)
	})
	t.Run("length follows n", func(t *testing.T) {
		assert.Len(t, ropeDen(10000, 8, 4), 4)
		assert.Empty(t, ropeDen(10000, 8, 0))
	})
	t.Run("rotation dimension scales the exponent", func(t *testing.T) {
		assert.InDelta(t, math.Pow(1e6, 2.0/8.0), ropeDen(1e6, 8, 2)[1], 1e-6)
	})

}

func TestRopeSinCos(t *testing.T) {
	t.Run("position zero is cosine one sine zero", func(t *testing.T) {
		cos, sin := make([]float32, 2), make([]float32, 2)
		ropeSinCos(0, []float64{1, 100}, cos, sin)
		assert.Equal(t, []float32{1, 1}, cos)
		assert.Equal(t, []float32{0, 0}, sin)
	})
	t.Run("angle is position over denominator", func(t *testing.T) {
		cos, sin := make([]float32, 2), make([]float32, 2)
		ropeSinCos(7, []float64{1, 100}, cos, sin)
		assert.InDelta(t, math.Cos(7), float64(cos[0]), 1e-6)
		assert.InDelta(t, math.Sin(7), float64(sin[0]), 1e-6)
		assert.InDelta(t, math.Cos(0.07), float64(cos[1]), 1e-6)
		assert.InDelta(t, math.Sin(0.07), float64(sin[1]), 1e-6)
	})
	t.Run("unit circle", func(t *testing.T) {
		cos, sin := make([]float32, 1), make([]float32, 1)
		ropeSinCos(123, []float64{3}, cos, sin)
		assert.InDelta(t, 1.0, float64(cos[0]*cos[0]+sin[0]*sin[0]), 1e-6)
	})
	t.Run("short output panics", func(t *testing.T) {
		assert.Panics(t, func() { ropeSinCos(1, []float64{1, 2}, make([]float32, 1), make([]float32, 1)) })
	})

}

func TestRopeHeads(t *testing.T) {
	quarter := []float32{0, 0}
	sinOne := []float32{1, 1}
	t.Run("neox rotates split halves", func(t *testing.T) {
		v := []float32{1, 2, 3, 4}
		ropeHeads(v, 1, 4, true, quarter, sinOne)
		assert.Equal(t, []float32{-3, -4, 1, 2}, v)
	})
	t.Run("pairwise rotates adjacent elements", func(t *testing.T) {
		v := []float32{1, 2, 3, 4}
		ropeHeads(v, 1, 4, false, quarter, sinOne)
		assert.Equal(t, []float32{-2, 1, -4, 3}, v)
	})
	t.Run("every head is rotated", func(t *testing.T) {
		v := []float32{1, 2, 3, 4, 1, 2, 3, 4}
		ropeHeads(v, 2, 4, false, quarter, sinOne)
		assert.Equal(t, []float32{-2, 1, -4, 3, -2, 1, -4, 3}, v)
	})
	t.Run("partial rotation leaves the trailing dimensions", func(t *testing.T) {
		v := []float32{1, 2, 3, 4}
		ropeHeads(v, 1, 4, true, []float32{0}, []float32{1})
		assert.Equal(t, []float32{-3, 2, 1, 4}, v)
	})
	t.Run("identity rotation", func(t *testing.T) {
		v := []float32{1, 2, 3, 4}
		ropeHeads(v, 1, 4, true, []float32{1, 1}, []float32{0, 0})
		assert.Equal(t, []float32{1, 2, 3, 4}, v)
	})
	t.Run("zero heads touch nothing", func(t *testing.T) {
		v := []float32{1, 2}
		ropeHeads(v, 0, 2, true, []float32{0}, []float32{1})
		assert.Equal(t, []float32{1, 2}, v)
	})

}

func TestKvRingLen(t *testing.T) {
	cases := []struct {
		window   int
		circular bool
		want     int
	}{{0, true, 0}, {64, false, 0}, {64, true, 64}, {-1, true, 0}, {0, false, 0}}
	for _, c := range cases {
		t.Run(fmt.Sprintf("window %d circular %v", c.window, c.circular), func(t *testing.T) {
			assert.Equal(t, c.want, kvRingLen(c.window, c.circular))
		})
	}

}

func TestKvSlotPos(t *testing.T) {
	t.Run("linear cache uses the position", func(t *testing.T) {
		assert.Equal(t, 37, kvSlotPos(37, 0))
	})
	t.Run("ring wraps modulo the ring length", func(t *testing.T) {
		assert.Equal(t, 5, kvSlotPos(37, 8))
		assert.Equal(t, 0, kvSlotPos(16, 8))
		assert.Equal(t, 3, kvSlotPos(3, 8))
	})

}

func TestKvHeadStride(t *testing.T) {
	t.Run("linear cache strides by max sequence length", func(t *testing.T) {
		assert.Equal(t, 4096, kvHeadStride(0, 4096))
	})
	t.Run("ring strides by its length", func(t *testing.T) {
		assert.Equal(t, 64, kvHeadStride(64, 4096))
	})

}

func TestKvBlkBytes(t *testing.T) {
	t.Run("q4_1 blocks", func(t *testing.T) {
		assert.Equal(t, KV_BLK_Q_4_1_BLOCK_BYTES, kvBlkBytes("q4_1"))
	})
	t.Run("q8_0 and unknown formats use the q8_0 block", func(t *testing.T) {
		assert.Equal(t, KV_BLK_Q_8_0_BLOCK_BYTES, kvBlkBytes("q8_0"))
		assert.Equal(t, KV_BLK_Q_8_0_BLOCK_BYTES, kvBlkBytes(""))
	})

}

func TestKvQuantQ8_0(t *testing.T) {
	t.Run("scale is amax over 127 and values round half away from zero", func(t *testing.T) {
		src := make([]float32, 32)
		src[0], src[1] = 127, -63.5
		dst := make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES)
		kvQuantQ8_0(src, dst)
		assert.Equal(t, lebFloat(1), dst[:4])
		assert.Equal(t, int8(127), int8(dst[4]))
		assert.Equal(t, int8(-64), int8(dst[5]))
		assert.Equal(t, int8(0), int8(dst[6]))
	})
	t.Run("all zero block has zero scale and zero quants", func(t *testing.T) {
		dst := make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES)
		for i := range dst {
			dst[i] = 0xFF
		}
		kvQuantQ8_0(make([]float32, 32), dst)
		assert.Equal(t, make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES), dst)
	})
	t.Run("round trip error is at most half a step", func(t *testing.T) {
		src := kaRand(171, 32, -3, 3)
		dst := make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES)
		kvQuantQ8_0(src, dst)
		out := make([]float32, 32)
		kvDequantQ8_0(dst, out)
		step := math.Float32frombits(binenc.LittleEndian.Uint32(dst[:4]))
		for i := range src {
			assert.LessOrEqual(t, math.Abs(float64(out[i]-src[i])), float64(step)/2+1e-6, "element %d", i)
		}
	})
	t.Run("short source panics", func(t *testing.T) {
		assert.Panics(t, func() { kvQuantQ8_0(make([]float32, 8), make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES)) })
	})

}

func TestKvDequantQ8_0(t *testing.T) {
	t.Run("scale times int8", func(t *testing.T) {
		blk := make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES)
		copy(blk, lebFloat(0.5))
		blk[4], blk[5], blk[6] = 2, byte(0xFC), 0 // 2, -4, 0
		out := make([]float32, 32)
		kvDequantQ8_0(blk, out)
		assert.Equal(t, float32(1), out[0])
		assert.Equal(t, float32(-2), out[1])
		assert.Equal(t, float32(0), out[2])
	})
	t.Run("zero scale gives zeros", func(t *testing.T) {
		blk := make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES)
		blk[4] = 100
		out := make([]float32, 32)
		kvDequantQ8_0(blk, out)
		assert.Equal(t, make([]float32, 32), out)
	})
	t.Run("short block panics", func(t *testing.T) {
		assert.Panics(t, func() { kvDequantQ8_0(make([]byte, 8), make([]float32, 32)) })
	})

}

func TestKvQuantQ4_1(t *testing.T) {
	t.Run("alternating extremes pack as 0 and 15", func(t *testing.T) {
		src := make([]float32, 32)
		for i := range src {
			if i%2 == 1 {
				src[i] = 15
			}
		}
		dst := make([]byte, KV_BLK_Q_4_1_BLOCK_BYTES)
		kvQuantQ4_1(src, dst)
		assert.Equal(t, lebFloat(1), dst[:4], "step")
		assert.Equal(t, lebFloat(0), dst[4:8], "minimum")
		for j := 0; j < 16; j++ {
			assert.Equal(t, byte(0xF0), dst[8+j], "byte %d", j)
		}
	})
	t.Run("constant block stores the value as the minimum", func(t *testing.T) {
		src := make([]float32, 32)
		for i := range src {
			src[i] = 5
		}
		dst := make([]byte, KV_BLK_Q_4_1_BLOCK_BYTES)
		kvQuantQ4_1(src, dst)
		assert.Equal(t, lebFloat(0), dst[:4])
		assert.Equal(t, lebFloat(5), dst[4:8])
		out := make([]float32, 32)
		kvDequantQ4_1(dst, out)
		assert.Equal(t, src, out)
	})
	t.Run("round trip error is at most half a step", func(t *testing.T) {
		src := kaRand(172, 32, -2, 5)
		dst := make([]byte, KV_BLK_Q_4_1_BLOCK_BYTES)
		kvQuantQ4_1(src, dst)
		out := make([]float32, 32)
		kvDequantQ4_1(dst, out)
		step := math.Float32frombits(binenc.LittleEndian.Uint32(dst[:4]))
		for i := range src {
			assert.LessOrEqual(t, math.Abs(float64(out[i]-src[i])), float64(step)/2+1e-5, "element %d", i)
		}
	})
	t.Run("short source panics", func(t *testing.T) {
		assert.Panics(t, func() { kvQuantQ4_1(make([]float32, 8), make([]byte, KV_BLK_Q_4_1_BLOCK_BYTES)) })
	})

}

func TestKvDequantQ4_1(t *testing.T) {
	t.Run("nibbles times step plus minimum", func(t *testing.T) {
		blk := make([]byte, KV_BLK_Q_4_1_BLOCK_BYTES)
		copy(blk, lebFloat(2))
		copy(blk[4:], lebFloat(1))
		blk[8] = 0x21 // low nibble 1, high nibble 2
		out := make([]float32, 32)
		kvDequantQ4_1(blk, out)
		assert.Equal(t, float32(3), out[0])
		assert.Equal(t, float32(5), out[1])
		assert.Equal(t, float32(1), out[2], "zero nibbles decode to the minimum")
	})
	t.Run("short block panics", func(t *testing.T) {
		assert.Panics(t, func() { kvDequantQ4_1(make([]byte, 8), make([]float32, 32)) })
	})

}

func TestKvQuantBlock(t *testing.T) {
	src := kaRand(173, 32, -1, 1)
	t.Run("q4_1 selects the min max format", func(t *testing.T) {
		a, b := make([]byte, KV_BLK_Q_4_1_BLOCK_BYTES), make([]byte, KV_BLK_Q_4_1_BLOCK_BYTES)
		kvQuantBlock("q4_1", src, a)
		kvQuantQ4_1(src, b)
		assert.Equal(t, b, a)
	})
	t.Run("q8_0 and unknown formats select the absmax format", func(t *testing.T) {
		want := make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES)
		kvQuantQ8_0(src, want)
		for _, f := range []string{"q8_0", "", "other"} {
			got := make([]byte, KV_BLK_Q_8_0_BLOCK_BYTES)
			kvQuantBlock(f, src, got)
			assert.Equal(t, want, got, f)
		}
	})

}

func TestQkNormHeads(t *testing.T) {
	x := []float32{3, 4, 0, 5}
	gamma := []float32{1, 2}
	inv0 := float32(1 / math.Sqrt(12.5+1e-6))
	inv1 := float32(1 / math.Sqrt(12.5+1e-6))
	t.Run("no gamma only scales", func(t *testing.T) {
		v := clone(x)
		qkNormHeads(v, nil, 2, 2, 1e-6, false, nil)
		assert.InDelta(t, float64(3*inv0), float64(v[0]), 1e-6)
		assert.InDelta(t, float64(5*inv1), float64(v[3]), 1e-6)
	})
	t.Run("standard gamma multiplies", func(t *testing.T) {
		v := clone(x)
		qkNormHeads(v, gamma, 2, 2, 1e-6, false, nil)
		assert.InDelta(t, float64(4*inv0*2), float64(v[1]), 1e-6)
	})
	t.Run("gemma gamma uses one plus gamma", func(t *testing.T) {
		v := clone(x)
		qkNormHeads(v, gamma, 2, 2, 1e-6, true, nil)
		assert.InDelta(t, float64(3*inv0*2), float64(v[0]), 1e-6)
		assert.InDelta(t, float64(4*inv0*3), float64(v[1]), 1e-6)
	})
	t.Run("destination callback redirects the output", func(t *testing.T) {
		v := clone(x)
		outs := [][]float32{make([]float32, 2), make([]float32, 2)}
		qkNormHeads(v, nil, 2, 2, 1e-6, false, func(h int) []float32 { return outs[h] })
		assert.Equal(t, x, v, "input is untouched")
		assert.InDelta(t, float64(3*inv0), float64(outs[0][0]), 1e-6)
		assert.InDelta(t, float64(5*inv1), float64(outs[1][1]), 1e-6)
	})
	t.Run("zero heads touch nothing", func(t *testing.T) {
		v := clone(x)
		qkNormHeads(v, nil, 0, 2, 1e-6, false, nil)
		assert.Equal(t, x, v)
	})

}

func TestQkInvScale(t *testing.T) {
	t.Run("inverse root mean square", func(t *testing.T) {
		assert.InDelta(t, 1/math.Sqrt(12.5+1), float64(qkInvScale([]float32{3, 4}, 1)), 1e-6)
	})
	t.Run("invalid eps falls back to 1e-6", func(t *testing.T) {
		want := 1 / math.Sqrt(12.5+1e-6)
		assert.InDelta(t, want, float64(qkInvScale([]float32{3, 4}, 0)), 1e-6)
		assert.InDelta(t, want, float64(qkInvScale([]float32{3, 4}, -2)), 1e-6)
		assert.InDelta(t, want, float64(qkInvScale([]float32{3, 4}, float32(math.NaN()))), 1e-6)
	})
	t.Run("zero vector scales by one over sqrt eps", func(t *testing.T) {
		assert.InDelta(t, 1000.0, float64(qkInvScale(make([]float32, 4), 1e-6)), 1e-2)
	})

}

func TestTreeSeqPos(t *testing.T) {
	withState := func(s14 uint32) *kargs {
		st := make([]uint32, 16)
		st[14] = s14
		return newArgs(nil, nil, nil, nil, u32Ptr(st))
	}
	t.Run("state word 14 set means tree mode", func(t *testing.T) {
		assert.True(t, treeSeqPos(withState(1)))
	})
	t.Run("state word 14 clear", func(t *testing.T) {
		assert.False(t, treeSeqPos(withState(0)))
	})
	t.Run("missing state buffer", func(t *testing.T) {
		assert.False(t, treeSeqPos(newArgs(nil, nil, nil, nil, nil)))
	})
	t.Run("state too short to hold word 14", func(t *testing.T) {
		assert.False(t, treeSeqPos(newArgs(nil, nil, nil, nil, u32Ptr(make([]uint32, 4)))))
	})
}

func TestTreeSeqPosLen(t *testing.T) {
	st := make([]uint32, 16)
	t.Run("plain mode needs one entry per row", func(t *testing.T) {
		assert.Equal(t, 5, treeSeqPosLen(newArgs(nil, nil, nil, nil, u32Ptr(st)), 5))
	})
	t.Run("tree mode needs two arrays per row", func(t *testing.T) {
		st[14] = 1
		assert.Equal(t, 10, treeSeqPosLen(newArgs(nil, nil, nil, nil, u32Ptr(st)), 5))
	})
}
