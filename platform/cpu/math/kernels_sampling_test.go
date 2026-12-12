package math

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGpuTopKBatchKernel(t *testing.T) {
	t.Run("single stage and two stage top k match a naive reference", func(t *testing.T) {
		r := rand.New(rand.NewSource(31))
		for _, tc := range []struct{ B, vocab, K int }{{1, 50, 5}, {3, 1000, 16}, {2, 70000, 8}, {2, 6, 9}, {1, 64, 1}} {
			mk := func() []float32 {
				l := randFloats(r, tc.B*tc.vocab, 5)
				l[1] = float32(math.Inf(-1))
				if tc.vocab > 10 {
					l[2] = float32(math.NaN())
				}
				return l
			}
			base := mk()
			wantV, wantI := make([]float32, tc.B*tc.K), make([]int32, tc.B*tc.K)
			for b := 0; b < tc.B; b++ {
				v, i := naiveTopK(base[b*tc.vocab:(b+1)*tc.vocab], tc.K)
				copy(wantV[b*tc.K:], v)
				copy(wantI[b*tc.K:], i)
			}
			check := func(name string, gotV []float32, gotI []int32) {
				for i := range wantV {
					require.Equalf(t, wantV[i], gotV[i], "%s %+v val %d", name, tc, i)
					require.Equalf(t, wantI[i], gotI[i], "%s %+v idx %d", name, tc, i)
				}
			}

			logits := append([]float32(nil), base...)
			outV, outI := make([]float32, tc.B*tc.K), make([]int32, tc.B*tc.K)
			require.NoError(t, callKernel(t, "topk_batch_kernel", [3]uint32{uint32(tc.B), 1, 1}, [3]uint32{256, 1, 1},
				f32Ptr(logits), f32Ptr(outV), i32Ptr(outI), uint32(tc.vocab), uint32(tc.K)))
			check("batch", outV, outI)
			for i := range outI {
				if outI[i] >= 0 {
					require.True(t, math.IsInf(float64(logits[(i/tc.K)*tc.vocab+int(outI[i])]), -1))
				}
			}

			for _, G := range []int{1, 4, 16} {
				if tc.vocab/G < 1 {
					continue
				}
				logits2 := append([]float32(nil), base...)
				nCand := G * tc.K
				partV, partI := make([]float32, tc.B*nCand), make([]int32, tc.B*nCand)
				require.NoError(t, callKernel(t, "topk_stage1_kernel", [3]uint32{uint32(G), uint32(tc.B), 1}, [3]uint32{256, 1, 1},
					f32Ptr(logits2), f32Ptr(partV), i32Ptr(partI), uint32(tc.vocab), uint32(tc.K), uint32(G)))
				oV, oI := make([]float32, tc.B*tc.K), make([]int32, tc.B*tc.K)
				require.NoError(t, callKernel(t, "topk_stage2_kernel", [3]uint32{uint32(tc.B), 1, 1}, [3]uint32{256, 1, 1},
					f32Ptr(partV), i32Ptr(partI), f32Ptr(oV), i32Ptr(oI), uint32(nCand), uint32(tc.K)))
				check("two-stage", oV, oI)
			}
		}
	})
	const name = "topk_batch_kernel"
	run := func(t *testing.T, grid uint32, logits, outV, outI any, vocab, K uint32) error {
		return callKernel(t, name, [3]uint32{grid, 1, 1}, [3]uint32{256, 1, 1}, logits, outV, outI, vocab, K)
	}
	t.Run("selects and masks the best candidates", func(t *testing.T) {
		logits := []float32{1, 9, 3, 2}
		outV, outI := make([]float32, 2), make([]int32, 2)
		require.NoError(t, run(t, 1, f32Ptr(logits), f32Ptr(outV), i32Ptr(outI), 4, 2))
		assert.Equal(t, []float32{9, 3}, outV)
		assert.Equal(t, []int32{1, 2}, outI)
		assert.True(t, math.IsInf(float64(logits[1]), -1))
		assert.True(t, math.IsInf(float64(logits[2]), -1))
		assert.Equal(t, float32(1), logits[0])
	})
	t.Run("k larger than the vocabulary pads with sentinels", func(t *testing.T) {
		outV, outI := make([]float32, 3), make([]int32, 3)
		require.NoError(t, run(t, 1, f32Ptr([]float32{2, 1}), f32Ptr(outV), i32Ptr(outI), 2, 3))
		assert.Equal(t, []int32{0, 1, -1}, outI)
		assert.True(t, math.IsInf(float64(outV[2]), -1))
	})
	t.Run("grid width selects the number of rows", func(t *testing.T) {
		outV, outI := make([]float32, 2), make([]int32, 2)
		require.NoError(t, run(t, 2, f32Ptr([]float32{1, 5, 7, 2}), f32Ptr(outV), i32Ptr(outI), 2, 1))
		assert.Equal(t, []float32{5, 7}, outV)
		assert.Equal(t, []int32{1, 0}, outI)
	})
	t.Run("non-positive k or vocab is a no-op", func(t *testing.T) {
		logits := []float32{1, 2}
		require.NoError(t, run(t, 1, f32Ptr(logits), f32Ptr(make([]float32, 1)), i32Ptr(make([]int32, 1)), 2, 0))
		require.NoError(t, run(t, 1, f32Ptr(logits), f32Ptr(make([]float32, 1)), i32Ptr(make([]int32, 1)), 0, 1))
		assert.Equal(t, []float32{1, 2}, logits)
	})
	t.Run("short buffers error", func(t *testing.T) {
		err := run(t, 1, f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 4)), i32Ptr(make([]int32, 4)), 4, 2)
		assert.ErrorContains(t, err, "buffers too small")
		err = run(t, 1, f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 1)), i32Ptr(make([]int32, 4)), 4, 2)
		assert.ErrorContains(t, err, "buffers too small")
	})
	t.Run("missing arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 1))))
	})

}

func TestUnsafeF32(t *testing.T) {
	t.Run("views bytes as floats", func(t *testing.T) {
		b := float32Bytes([]float32{1, -2.5})
		assert.Equal(t, []float32{1, -2.5}, unsafeF32(b))
	})
	t.Run("trailing bytes are dropped", func(t *testing.T) {
		b := make([]byte, 10)
		assert.Len(t, unsafeF32(b), 2)
	})
	t.Run("shares memory", func(t *testing.T) {
		b := make([]byte, 8)
		f := unsafeF32(b)
		f[1] = 1
		assert.Equal(t, math.Float32bits(1), uint32(b[4])|uint32(b[5])<<8|uint32(b[6])<<16|uint32(b[7])<<24)
	})
	t.Run("empty input panics", func(t *testing.T) {
		assert.Panics(t, func() { unsafeF32(nil) })
	})

}

func TestUnsafeI32(t *testing.T) {
	t.Run("reinterprets float bits as int32", func(t *testing.T) {
		f := []float32{math.Float32frombits(7), math.Float32frombits(0xFFFFFFFF)}
		assert.Equal(t, []int32{7, -1}, unsafeI32(f))
	})
	t.Run("shares memory", func(t *testing.T) {
		f := make([]float32, 2)
		i := unsafeI32(f)
		i[0] = 0x3f800000
		assert.Equal(t, float32(1), f[0])
	})
	t.Run("empty input panics", func(t *testing.T) {
		assert.Panics(t, func() { unsafeI32(nil) })
	})

}

func TestErrShort(t *testing.T) {
	t.Run("formats the sizes", func(t *testing.T) {
		assert.EqualError(t, errShort("my_kernel inA", 3, 8), "my_kernel inA: buffer holds 3 elements, need 8")
	})

}

func TestNewKsTopK(t *testing.T) {
	t.Run("seeded with the no candidate sentinel", func(t *testing.T) {
		tk := newKsTopK(3)
		require.Len(t, tk.vals, 3)
		for i := range tk.vals {
			assert.True(t, math.IsInf(float64(tk.vals[i]), -1))
			assert.Equal(t, int32(-1), tk.idx[i])
		}
	})
	t.Run("zero k is empty", func(t *testing.T) {
		tk := newKsTopK(0)
		assert.Empty(t, tk.vals)
		assert.Empty(t, tk.idx)
	})

}

func TestKsTopK_offer(t *testing.T) {
	t.Run("keeps descending order", func(t *testing.T) {
		tk := newKsTopK(3)
		for i, v := range []float32{2, 9, 5, 7, 1} {
			tk.offer(v, int32(i))
		}
		assert.Equal(t, []float32{9, 7, 5}, tk.vals)
		assert.Equal(t, []int32{1, 3, 2}, tk.idx)
	})
	t.Run("ties keep the earlier index", func(t *testing.T) {
		tk := newKsTopK(2)
		tk.offer(5, 0)
		tk.offer(5, 1)
		tk.offer(5, 2)
		assert.Equal(t, []int32{0, 1}, tk.idx)
	})
	t.Run("negative infinity and NaN are never offered a slot", func(t *testing.T) {
		tk := newKsTopK(2)
		tk.offer(float32(math.Inf(-1)), 0)
		tk.offer(float32(math.NaN()), 1)
		assert.Equal(t, []int32{-1, -1}, tk.idx)
	})
	t.Run("zero capacity ignores offers", func(t *testing.T) {
		tk := newKsTopK(0)
		assert.NotPanics(t, func() { tk.offer(1, 0) })
	})
	t.Run("a value below the current minimum is dropped", func(t *testing.T) {
		tk := newKsTopK(2)
		tk.offer(5, 0)
		tk.offer(6, 1)
		tk.offer(4, 2)
		assert.Equal(t, []float32{6, 5}, tk.vals)
	})

}

func TestKsTopK_scanRange(t *testing.T) {
	row := []float32{1, 8, 3, 9, 2, 7}
	t.Run("only scans the given range", func(t *testing.T) {
		tk := newKsTopK(2)
		tk.scanRange(row, 0, 3)
		assert.Equal(t, []float32{8, 3}, tk.vals)
		assert.Equal(t, []int32{1, 2}, tk.idx)
	})
	t.Run("accumulates across ranges", func(t *testing.T) {
		tk := newKsTopK(2)
		tk.scanRange(row, 0, 3)
		tk.scanRange(row, 3, 6)
		assert.Equal(t, []float32{9, 8}, tk.vals)
		assert.Equal(t, []int32{3, 1}, tk.idx)
	})
	t.Run("empty range changes nothing", func(t *testing.T) {
		tk := newKsTopK(2)
		tk.scanRange(row, 2, 2)
		assert.Equal(t, []int32{-1, -1}, tk.idx)
	})
	t.Run("zero capacity panics", func(t *testing.T) {
		tk := newKsTopK(0)
		assert.Panics(t, func() { tk.scanRange(row, 0, 1) })
	})

}

func TestGpuTopKStage1Kernel(t *testing.T) {
	const name = "topk_stage1_kernel"
	run := func(t *testing.T, rows uint32, logits, pv, pi any, vocab, K, G uint32) error {
		return callKernel(t, name, [3]uint32{G, rows, 1}, [3]uint32{256, 1, 1}, logits, pv, pi, vocab, K, G)
	}
	t.Run("each group reports its local top candidates", func(t *testing.T) {
		logits := []float32{1, 9, 3, 2, 8, 7, 6, 5}
		pv, pi := make([]float32, 4), make([]int32, 4)
		require.NoError(t, run(t, 1, f32Ptr(logits), f32Ptr(pv), i32Ptr(pi), 8, 2, 2))
		assert.Equal(t, []float32{9, 3, 8, 7}, pv)
		assert.Equal(t, []int32{1, 2, 4, 5}, pi)
		assert.True(t, math.IsInf(float64(logits[1]), -1), "chosen logits are masked")
		assert.Equal(t, float32(1), logits[0])
	})
	t.Run("uneven groups leave sentinels", func(t *testing.T) {
		pv, pi := make([]float32, 6), make([]int32, 6)
		require.NoError(t, run(t, 1, f32Ptr([]float32{4, 3}), f32Ptr(pv), i32Ptr(pi), 2, 2, 3))
		assert.Equal(t, int32(0), pi[0])
		assert.Equal(t, int32(-1), pi[1])
		assert.Equal(t, int32(1), pi[2])
	})
	t.Run("several rows are processed independently", func(t *testing.T) {
		pv, pi := make([]float32, 2), make([]int32, 2)
		require.NoError(t, run(t, 2, f32Ptr([]float32{1, 5, 7, 2}), f32Ptr(pv), i32Ptr(pi), 2, 1, 1))
		assert.Equal(t, []float32{5, 7}, pv)
		assert.Equal(t, []int32{1, 0}, pi)
	})
	t.Run("non-positive k group count or vocab is a no-op", func(t *testing.T) {
		logits := []float32{1, 2}
		buf := func() (any, any) { return f32Ptr(make([]float32, 4)), i32Ptr(make([]int32, 4)) }
		pv, pi := buf()
		require.NoError(t, run(t, 1, f32Ptr(logits), pv, pi, 2, 0, 1))
		require.NoError(t, run(t, 1, f32Ptr(logits), pv, pi, 2, 1, 0))
		require.NoError(t, run(t, 1, f32Ptr(logits), pv, pi, 0, 1, 1))
		assert.Equal(t, []float32{1, 2}, logits)
	})
	t.Run("short buffers error", func(t *testing.T) {
		err := run(t, 1, f32Ptr(make([]float32, 8)), f32Ptr(make([]float32, 1)), i32Ptr(make([]int32, 4)), 8, 2, 2)
		assert.ErrorContains(t, err, "buffers too small")
	})

}

func TestGpuTopKStage2Kernel(t *testing.T) {
	const name = "topk_stage2_kernel"
	run := func(t *testing.T, rows uint32, pv, pi, ov, oi any, nCand, K uint32) error {
		return callKernel(t, name, [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1}, pv, pi, ov, oi, nCand, K)
	}
	t.Run("merges the candidate lists", func(t *testing.T) {
		pv := []float32{9, 3, 8, 7}
		ov, oi := make([]float32, 2), make([]int32, 2)
		require.NoError(t, run(t, 1, f32Ptr(pv), i32Ptr([]int32{1, 2, 4, 5}), f32Ptr(ov), i32Ptr(oi), 4, 2))
		assert.Equal(t, []float32{9, 8}, ov)
		assert.Equal(t, []int32{1, 4}, oi)
		assert.True(t, math.IsInf(float64(pv[0]), -1), "chosen candidates are masked")
		assert.True(t, math.IsInf(float64(pv[2]), -1))
		assert.Equal(t, float32(3), pv[1])
	})
	t.Run("fewer candidates than k leaves sentinels", func(t *testing.T) {
		ov, oi := make([]float32, 3), make([]int32, 3)
		require.NoError(t, run(t, 1, f32Ptr([]float32{2, 1}), i32Ptr([]int32{10, 11}), f32Ptr(ov), i32Ptr(oi), 2, 3))
		assert.Equal(t, []int32{10, 11, -1}, oi)
	})
	t.Run("rows are independent", func(t *testing.T) {
		ov, oi := make([]float32, 2), make([]int32, 2)
		require.NoError(t, run(t, 2, f32Ptr([]float32{1, 2, 4, 3}), i32Ptr([]int32{0, 1, 2, 3}), f32Ptr(ov), i32Ptr(oi), 2, 1))
		assert.Equal(t, []float32{2, 4}, ov)
		assert.Equal(t, []int32{1, 2}, oi)
	})
	t.Run("non-positive k or candidate count is a no-op", func(t *testing.T) {
		pv := []float32{1, 2}
		b := func() (any, any) { return f32Ptr(make([]float32, 2)), i32Ptr(make([]int32, 2)) }
		ov, oi := b()
		require.NoError(t, run(t, 1, f32Ptr(pv), i32Ptr([]int32{0, 1}), ov, oi, 2, 0))
		require.NoError(t, run(t, 1, f32Ptr(pv), i32Ptr([]int32{0, 1}), ov, oi, 0, 1))
		assert.Equal(t, []float32{1, 2}, pv)
	})
	t.Run("short buffers error", func(t *testing.T) {
		err := run(t, 1, f32Ptr(make([]float32, 1)), i32Ptr(make([]int32, 4)), f32Ptr(make([]float32, 2)), i32Ptr(make([]int32, 2)), 4, 2)
		assert.ErrorContains(t, err, "buffers too small")
	})

}
