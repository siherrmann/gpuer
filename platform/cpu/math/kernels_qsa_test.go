package math

import (
	"math"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// qsaTopRef is the budget highest-scoring groups by a stable descending sort (ties towards the lower index), the
// selection torch.topk makes up to the order of ties.
func qsaTopRef(scores []float32, budget int) map[int]bool {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return scores[idx[a]] > scores[idx[b]] })
	top := map[int]bool{}
	for _, g := range idx[:min(budget, len(idx))] {
		top[g] = true
	}
	return top
}

// qsaKeyRef is the group key of raw rows [first, first+G) of hd floats: mean, RMS norm with (1 + gain), rope over the
// leading rot dims with frequency i at position pos(i), all in float64.
func qsaKeyRef(raw []float32, first, G, hd, rot int, gain []float32, eps, theta float64, pos func(i int) int32) []float64 {
	x := make([]float64, hd)
	for j := 0; j < G; j++ {
		for d := 0; d < hd; d++ {
			x[d] += float64(raw[(first+j)*hd+d]) / float64(G)
		}
	}
	var ss float64
	for _, v := range x {
		ss += v * v
	}
	inv := 1 / math.Sqrt(ss/float64(hd)+eps)
	for d := range x {
		x[d] *= inv * (1 + float64(gain[d]))
	}
	out := append([]float64(nil), x...)
	for i := 0; i < rot/2; i++ {
		ang := float64(pos(i)) / math.Pow(theta, float64(2*i)/float64(rot))
		out[i] = x[i]*math.Cos(ang) - x[i+rot/2]*math.Sin(ang)
		out[i+rot/2] = x[i+rot/2]*math.Cos(ang) + x[i]*math.Sin(ang)
	}
	return out
}

func TestQsaRowSel_attends(t *testing.T) {
	sel := qsaRowSel{scores: []float32{3, 1, 2}, thr: math.Float32bits(2), tie: 2, group: 4, complete: 3}

	t.Run("the zero value restricts nothing", func(t *testing.T) {
		assert.True(t, qsaRowSel{}.attends(5))
	})

	t.Run("a complete group attends only when it is taken", func(t *testing.T) {
		assert.True(t, sel.attends(0))
		assert.False(t, sel.attends(5), "group 1 scores below the threshold")
		assert.True(t, sel.attends(11))
	})

	t.Run("the tail after the last complete group always attends", func(t *testing.T) {
		assert.True(t, sel.attends(12))
		assert.True(t, sel.attends(14))
	})
}

func TestQsaTaken(t *testing.T) {
	thr := math.Float32bits(2)

	t.Run("a score above the threshold is taken", func(t *testing.T) {
		assert.True(t, qsaTaken(2.5, 9, thr, 0))
	})

	t.Run("a tie is taken up to the tie index", func(t *testing.T) {
		assert.True(t, qsaTaken(2, 3, thr, 3))
		assert.False(t, qsaTaken(2, 4, thr, 3))
	})

	t.Run("a score below the threshold is not taken", func(t *testing.T) {
		assert.False(t, qsaTaken(1.5, 0, thr, math.MaxUint32))
	})
}

func TestQsaRowPos(t *testing.T) {
	t.Run("seqPos gives the row's position", func(t *testing.T) {
		assert.Equal(t, 7, qsaRowPos([]int32{3, 7}, 99, 1))
	})

	t.Run("without seqPos every row is at the token position", func(t *testing.T) {
		assert.Equal(t, 99, qsaRowPos(nil, 99, 1))
	})
}

func TestNewQSAPlane(t *testing.T) {
	t.Run("fp32 views floats", func(t *testing.T) {
		p := newQSAPlane(&kargs{kc: &cpu.KernelCall{Args: []any{f32Ptr(make([]float32, 64))}}}, 0, "", 32)
		assert.Len(t, p.f32, 64)
		assert.Empty(t, p.quant)
	})

	t.Run("a quantized format views bytes", func(t *testing.T) {
		p := newQSAPlane(&kargs{kc: &cpu.KernelCall{Args: []any{f32Ptr(make([]float32, 18))}}}, 0, "q8_0", 32)
		assert.Len(t, p.q, 72)
		assert.Equal(t, "q8_0", p.quant)
	})
}

func TestQsaPlane_floats(t *testing.T) {
	t.Run("fp32 counts its floats", func(t *testing.T) {
		assert.Equal(t, 64, qsaPlane{f32: make([]float32, 64), hd: 32}.floats())
	})

	t.Run("a quantized plane counts 32 floats per block", func(t *testing.T) {
		assert.Equal(t, 64, qsaPlane{q: make([]byte, 2*KV_BLK_Q_4_1_BLOCK_BYTES), quant: "q4_1", hd: 32}.floats())
	})
}

func TestQsaPlane_read(t *testing.T) {
	t.Run("fp32 copies the row", func(t *testing.T) {
		p := qsaPlane{f32: kaRand(1, 64, -1, 1), hd: 32}
		got := make([]float32, 32)
		p.read(32, got)
		assert.Equal(t, p.f32[32:], got)
	})

	t.Run("q8_0 dequantizes the row", func(t *testing.T) {
		src := kaRand(2, 32, -1, 1)
		p := qsaPlane{q: make([]byte, 2*KV_BLK_Q_8_0_BLOCK_BYTES), quant: "q8_0", hd: 32}
		p.write(32, src)
		got := make([]float32, 32)
		p.read(32, got)
		for i := range src {
			assert.InDelta(t, src[i], got[i], 1.0/127, "element %d", i)
		}
	})
}

func TestQsaPlane_write(t *testing.T) {
	t.Run("fp32 stores the row in place", func(t *testing.T) {
		p := qsaPlane{f32: make([]float32, 64), hd: 32}
		src := kaRand(3, 32, -1, 1)
		p.write(32, src)
		assert.Equal(t, src, p.f32[32:])
		assert.Equal(t, make([]float32, 32), p.f32[:32])
	})

	t.Run("q4_1 stores the row's block", func(t *testing.T) {
		p := qsaPlane{q: make([]byte, 2*KV_BLK_Q_4_1_BLOCK_BYTES), quant: "q4_1", hd: 32}
		src := kaRand(4, 32, -1, 1)
		p.write(32, src)
		assert.Equal(t, make([]byte, KV_BLK_Q_4_1_BLOCK_BYTES), p.q[:KV_BLK_Q_4_1_BLOCK_BYTES])
		got := make([]float32, 32)
		p.read(32, got)
		for i := range src {
			assert.InDelta(t, src[i], got[i], 2.0/15, "element %d", i)
		}
	})
}

func TestQsaSeqBase(t *testing.T) {
	t.Run("uses the state's per-sequence floats", func(t *testing.T) {
		st := make([]uint32, 16)
		st[12] = 1000
		a := &kargs{kc: &cpu.KernelCall{Args: []any{nil, nil, nil, u32Ptr(st)}}}
		assert.Equal(t, 2000, qsaSeqBase(a, 2, 32))
	})

	t.Run("falls back to maxSeqLen rows of one head", func(t *testing.T) {
		st := make([]uint32, 16)
		st[1] = 10
		a := &kargs{kc: &cpu.KernelCall{Args: []any{nil, nil, nil, u32Ptr(st)}}}
		assert.Equal(t, 2*10*32, qsaSeqBase(a, 2, 32))
	})
}

func TestQsaGroupKey(t *testing.T) {
	const hd, G, rot, slots = 64, 4, 32, 16
	const eps, theta = 1e-6, 10000.0
	raw := kaRand(5, 2*slots*hd, -1, 1)
	gain := kaRand(6, hd, -0.5, 0.5)
	state := make([]uint32, 16)
	state[1], state[12], state[13] = slots, slots*hd, 2

	t.Run("writes the key of every group a row ends and nothing else", func(t *testing.T) {
		out := make([]float32, len(raw))
		pos := []int32{3, 5, 7, 11}
		require.NoError(t, callKernel(t, string(backend.KERNEL_QSA_GROUP_KEY), [3]uint32{4, 1, 1}, g1x1,
			f32Ptr(raw), f32Ptr(out), f32Ptr(gain), u32Ptr(state), 4, hd, G, rot, float32(theta), float32(eps), 0, 0, 0, 0, i32Ptr(pos)))
		for r, p := range pos {
			base := (r / 2) * slots * hd
			row := out[base+int(p)*hd : base+int(p+1)*hd]
			if (p+1)%G != 0 {
				assert.Equal(t, make([]float32, hd), row, "row %d ends no group", r)
				continue
			}
			want := qsaKeyRef(raw[base:], int(p)+1-G, G, hd, rot, gain, eps, theta, func(int) int32 { return p + 1 - G })
			kaClose(t, "group key", row, want, 1e-5)
		}
	})

	t.Run("q8_0 stores the key within its quantization step", func(t *testing.T) {
		qraw := make([]byte, len(raw)/32*KV_BLK_Q_8_0_BLOCK_BYTES)
		for b := 0; b < len(raw)/32; b++ {
			kvQuantQ8_0(raw[b*32:], qraw[b*KV_BLK_Q_8_0_BLOCK_BYTES:])
		}
		deq := make([]float32, len(raw))
		for b := 0; b < len(raw)/32; b++ {
			kvDequantQ8_0(qraw[b*KV_BLK_Q_8_0_BLOCK_BYTES:], deq[b*32:b*32+32])
		}
		qout := make([]byte, len(qraw))
		rawPtr := f32Ptr(make([]float32, len(qraw)/4))
		copy(rawPtr.Bytes(), qraw)
		outPtr := f32Ptr(make([]float32, len(qout)/4))
		require.NoError(t, callKernel(t, string(backend.KERNEL_QSA_GROUP_KEY_Q8_0), g1x1, g1x1,
			rawPtr, outPtr, f32Ptr(gain), u32Ptr(state), 1, hd, G, rot, float32(theta), float32(eps), 0, 0, 0, 0, i32Ptr([]int32{7})))
		got := make([]float32, hd)
		qsaPlane{q: outPtr.Bytes(), quant: "q8_0", hd: hd}.read(7*hd, got)
		want := qsaKeyRef(deq, 4, G, hd, rot, gain, eps, theta, func(int) int32 { return 4 })
		for i := range want {
			assert.InDelta(t, want[i], got[i], 0.05, "element %d", i)
		}
	})

	t.Run("refuses rotary dims beyond the head", func(t *testing.T) {
		err := callKernel(t, string(backend.KERNEL_QSA_GROUP_KEY), g1x1, g1x1,
			f32Ptr(raw), f32Ptr(make([]float32, len(raw))), f32Ptr(gain), u32Ptr(state), 1, hd, G, hd+2, float32(theta), float32(eps), 0, 0, 0, 0, i32Ptr([]int32{3}))
		require.Error(t, err)
	})

	t.Run("three axes, at the first token of a group that an earlier tile holds", func(t *testing.T) {
		const pairsH, pairsW = 5, 3
		pos := []int32{6, 7, 8, 11} // two sequences of two rows, neither has the start of the group it completes
		blockPos := []int32{0, 3, 0, 5, 0, 40, 0, 900, 0, 70, 0, 2}
		out := make([]float32, len(raw))
		require.NoError(t, callKernel(t, backend.KERNEL_QSA_GROUP_KEY, [3]uint32{4, 1, 1}, g1x1, f32Ptr(raw), f32Ptr(out), f32Ptr(gain), u32Ptr(state),
			4, hd, G, rot, float32(theta), float32(eps), 0, 4, pairsH, pairsW, i32Ptr(pos), i32Ptr(blockPos)))
		for _, r := range []int{1, 3} {
			base, p := r/2*slots*hd, int(pos[r])
			want := qsaKeyRef(raw[base:], p+1-G, G, hd, rot, gain, eps, theta, func(i int) int32 { return blockPos[ropeAxis(i, pairsH, pairsW)*4+r] })
			kaClose(t, "group key", out[base+p*hd:base+(p+1)*hd], want, 1e-5)
		}
	})

	t.Run("refuses three axes without the positions of the groups", func(t *testing.T) {
		err := callKernel(t, backend.KERNEL_QSA_GROUP_KEY, g1x1, g1x1, f32Ptr(raw), f32Ptr(make([]float32, len(raw))), f32Ptr(gain), u32Ptr(state),
			1, hd, G, rot, float32(theta), float32(eps), 0, 1, 5, 3, i32Ptr([]int32{3}), i32Ptr([]int32{0, 0}))
		require.ErrorContains(t, err, "blockPos")
	})
}

func TestQsaRope(t *testing.T) {
	t.Run("position zero leaves the vector alone", func(t *testing.T) {
		x := []float32{1, 2, 3, 4, 5}
		qsaRope(x, 4, 10000, func(int) int { return 0 })
		assert.Equal(t, []float32{1, 2, 3, 4, 5}, x)
	})

	t.Run("rotates dim i with dim i + rot/2 and leaves the rest", func(t *testing.T) {
		x := []float32{1, 0, 0, 0, 7}
		qsaRope(x, 4, 10000, func(int) int { return 3 })
		assert.InDelta(t, math.Cos(3), x[0], 1e-6)
		assert.InDelta(t, math.Sin(3), x[2], 1e-6)
		assert.Equal(t, float32(7), x[4])
	})

	t.Run("every frequency at its own position", func(t *testing.T) {
		x := []float32{1, 1, 0, 0}
		qsaRope(x, 4, 1, func(i int) int { return 3 * i })
		assert.InDeltaSlice(t, []float64{1, math.Cos(3), 0, math.Sin(3)}, x, 1e-6)
	})
}

func TestQsaScore(t *testing.T) {
	const heads, hd, G, stride, slots = 2, 32, 4, 8, 32
	q := kaRand(7, 3*heads*hd, -1, 1)
	keys := kaRand(8, slots*hd, -1, 1)
	state := make([]uint32, 16)
	state[1], state[12], state[13] = slots, slots*hd, 3

	t.Run("sums the positive head dots of every complete group", func(t *testing.T) {
		scores := make([]float32, 3*stride)
		for i := range scores {
			scores[i] = -1
		}
		pos := []int32{2, 9, 30}
		require.NoError(t, callKernel(t, string(backend.KERNEL_QSA_SCORE), g1x1, g1x1,
			f32Ptr(q), f32Ptr(keys), f32Ptr(scores), u32Ptr(state), 3, heads, hd, G, stride, float32(0.5), i32Ptr(pos)))
		for r, p := range pos {
			complete := min((int(p)+1)/G, stride)
			for g := 0; g < stride; g++ {
				got := scores[r*stride+g]
				if g >= complete {
					assert.Equal(t, float32(-1), got, "row %d group %d is not complete", r, g)
					continue
				}
				var want float64
				for h := 0; h < heads; h++ {
					var d float64
					for c := 0; c < hd; c++ {
						d += float64(q[(r*heads+h)*hd+c]) * float64(keys[(g*G+G-1)*hd+c])
					}
					want += math.Max(d, 0)
				}
				assert.InDelta(t, 0.5*want, got, 1e-5, "row %d group %d", r, g)
			}
		}
	})
}

func TestQsaSelect(t *testing.T) {
	const G, stride, budget = 4, 16, 5
	scores := kaRand(9, 2*stride, 0, 1)
	scores[3], scores[7], scores[9] = 0.5, 0.5, 0.5

	t.Run("keeps exactly the budget best complete groups", func(t *testing.T) {
		sel := make([]uint32, 4)
		pos := []int32{63, 39}
		require.NoError(t, callKernel(t, string(backend.KERNEL_QSA_SELECT), [3]uint32{2, 1, 1}, g1x1,
			f32Ptr(scores), u32Ptr(sel), u32Ptr(make([]uint32, 16)), 2, G, stride, budget, i32Ptr(pos)))
		for r, p := range pos {
			n := (int(p) + 1) / G
			row := scores[r*stride : r*stride+n]
			want := qsaTopRef(row, budget)
			taken := 0
			for g, s := range row {
				ok := qsaTaken(s, uint32(g), sel[2*r], sel[2*r+1])
				assert.Equal(t, want[g], ok, "row %d group %d", r, g)
				if ok {
					taken++
				}
			}
			assert.Equal(t, budget, taken)
		}
	})

	t.Run("a row with no more groups than the budget keeps them all", func(t *testing.T) {
		sel := make([]uint32, 2)
		require.NoError(t, callKernel(t, string(backend.KERNEL_QSA_SELECT), g1x1, g1x1,
			f32Ptr(scores), u32Ptr(sel), u32Ptr(make([]uint32, 16)), 1, G, stride, budget, i32Ptr([]int32{18})))
		assert.Equal(t, []uint32{0, math.MaxUint32}, sel)
	})
}

func TestQsaThreshold(t *testing.T) {
	t.Run("matches a stable sort on ties", func(t *testing.T) {
		scores := []float32{1, 3, 2, 2, 2, 0, 3}
		thr, tie := qsaThreshold(scores, 4)
		assert.Equal(t, math.Float32bits(2), thr)
		assert.Equal(t, uint32(3), tie)
		want := qsaTopRef(scores, 4)
		for g, s := range scores {
			assert.Equal(t, want[g], qsaTaken(s, uint32(g), thr, tie), "group %d", g)
		}
	})

	t.Run("all-zero scores keep the lowest indices", func(t *testing.T) {
		thr, tie := qsaThreshold(make([]float32, 10), 3)
		assert.Equal(t, [2]uint32{0, 2}, [2]uint32{thr, tie})
	})

	t.Run("a short row keeps everything", func(t *testing.T) {
		thr, tie := qsaThreshold([]float32{1, 2}, 3)
		assert.Equal(t, [2]uint32{0, math.MaxUint32}, [2]uint32{thr, tie})
	})
}
