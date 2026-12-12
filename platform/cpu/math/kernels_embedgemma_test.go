package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestKargs_i64(t *testing.T) {
	t.Run("int64", func(t *testing.T) {
		assert.Equal(t, int64(1<<40), newArgs(int64(1<<40)).i64(0))
	})
	t.Run("uint64", func(t *testing.T) {
		assert.Equal(t, int64(77), newArgs(uint64(77)).i64(0))
	})
	t.Run("falls back to a 32 bit scalar", func(t *testing.T) {
		assert.Equal(t, int64(-5), newArgs(int32(-5)).i64(0))
		assert.Equal(t, int64(9), newArgs(9).i64(0))
	})
	t.Run("out of range index", func(t *testing.T) {
		a := newArgs(int64(1))
		assert.Equal(t, int64(0), a.i64(3))
		assert.Error(t, a.err)
	})
}

func TestEgInvFreq(t *testing.T) {
	const hd = 16
	t.Run("theta to the minus 2t over hd", func(t *testing.T) {
		inv := make([]float32, hd/2)
		require.NoError(t, callKernel(t, "rope_invfreq_kernel", [3]uint32{1, 1, 1}, [3]uint32{hd / 2, 1, 1}, f32Ptr(inv), int32(hd), float32(10000)))
		for i := range inv {
			assert.InDelta(t, math.Pow(10000, -float64(2*i)/hd), float64(inv[i]), 1e-6)
		}
	})
	t.Run("missing scalar argument", func(t *testing.T) {
		assert.Error(t, callKernel(t, "rope_invfreq_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 8)), int32(hd)))
	})
}

func TestEgCast(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	t.Run("scales and accepts a 64-bit count", func(t *testing.T) {
		in := egRand(r, 1000, 2)
		out := make([]float32, 1000)
		require.NoError(t, callKernel(t, "cast_f32_f16_kernel", [3]uint32{4, 1, 1}, [3]uint32{256, 1, 1}, f32Ptr(in), f32Ptr(out), uint64(1000), float32(0.25)))
		for i := range in {
			require.Equal(t, in[i]*0.25, out[i])
		}
	})
	t.Run("only the first n elements are written", func(t *testing.T) {
		in := []float32{1, 2, 3, 4}
		out := make([]float32, 4)
		require.NoError(t, callKernel(t, "cast_f32_f16_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(in), f32Ptr(out), int32(2), float32(2)))
		assert.Equal(t, []float32{2, 4, 0, 0}, out)
	})
}

func TestEgRowInv(t *testing.T) {
	t.Run("reciprocal rms with eps", func(t *testing.T) {
		assert.InDelta(t, 1/math.Sqrt(12.5+1e-6), float64(egRowInv([]float32{3, 4, 3, 4}, 1e-6)), 1e-6)
	})
	t.Run("zero row is bounded by eps", func(t *testing.T) {
		assert.InDelta(t, 1/math.Sqrt(1e-2), float64(egRowInv(make([]float32, 4), 1e-2)), 1e-5)
	})
}

func TestEgRMSNorm(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	const rows, dim = 5, 37
	in, gamma := egRand(r, rows*dim, 3), egRand(r, dim, 1)
	t.Run("rmsnorm", func(t *testing.T) {
		out := make([]float32, rows*dim)
		require.NoError(t, callKernel(t, "rmsnorm_f16_kernel", [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1},
			f32Ptr(in), f32Ptr(gamma), f32Ptr(out), int32(dim), float32(1e-6)))
		var want []float64
		for rw := 0; rw < rows; rw++ {
			want = append(want, egNormRef(in, gamma, rw, dim, 1e-6)...)
		}
		egNear(t, want, out, 1e-5, "out")
	})
}

func TestEgRMSNormAdd(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	const rows, dim = 5, 37
	in, gamma := egRand(r, rows*dim, 3), egRand(r, dim, 1)
	t.Run("rmsnorm add with scale and fp16 copy", func(t *testing.T) {
		resid := egRand(r, rows*dim, 1)
		orig := append([]float32(nil), resid...)
		cp := make([]float32, rows*dim)
		require.NoError(t, callKernel(t, "rmsnorm_add_f16_kernel", [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1},
			f32Ptr(in), f32Ptr(gamma), f32Ptr(resid), f32Ptr(cp), int32(dim), float32(1e-6), float32(0.5)))
		var want []float64
		for rw := 0; rw < rows; rw++ {
			n := egNormRef(in, gamma, rw, dim, 1e-6)
			for d := 0; d < dim; d++ {
				want = append(want, (float64(orig[rw*dim+d])+n[d])*0.5)
			}
		}
		egNear(t, want, resid, 1e-5, "resid")
		egNear(t, want, cp, 1e-5, "copy")
	})
	t.Run("a nil out16 is allowed", func(t *testing.T) {
		resid := egRand(r, rows*dim, 1)
		require.NoError(t, callKernel(t, "rmsnorm_add_f16_kernel", [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1},
			f32Ptr(in), f32Ptr(gamma), f32Ptr(resid), nil, int32(dim), float32(1e-6), float32(1)))
	})
}

func TestEgQKVPrep(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	const T, nh, nkv, hd = 4, 4, 2, 16
	const nTot = nh + 2*nkv
	const eps = 1e-6
	t.Run("rmsnorm and rope per head", func(t *testing.T) {
		qkv := egRand(r, T*nTot*hd, 2)
		orig := append([]float32(nil), qkv...)
		qG, kG := egRand(r, hd, 1), egRand(r, hd, 1)
		pos := []int32{0, 1, 2, 7}
		inv := make([]float32, hd/2)
		require.NoError(t, callKernel(t, "rope_invfreq_kernel", [3]uint32{1, 1, 1}, [3]uint32{hd / 2, 1, 1}, f32Ptr(inv), int32(hd), float32(10000)))
		require.NoError(t, callKernel(t, "qkv_prep_f16_kernel", [3]uint32{T * nTot, 1, 1}, [3]uint32{hd / 2, 1, 1},
			f32Ptr(qkv), f32Ptr(qG), f32Ptr(kG), i32Ptr(pos), f32Ptr(inv), int32(nh), int32(nkv), int32(hd), float32(eps)))
		var want []float64
		for tok := 0; tok < T; tok++ {
			for h := 0; h < nTot; h++ {
				v := orig[(tok*nTot+h)*hd : (tok*nTot+h+1)*hd]
				var ss float64
				for _, x := range v {
					ss += float64(x) * float64(x)
				}
				iv := 1 / math.Sqrt(ss/hd+eps)
				a, b := make([]float64, hd/2), make([]float64, hd/2)
				for t2 := 0; t2 < hd/2; t2++ {
					a[t2], b[t2] = float64(v[t2])*iv, float64(v[t2+hd/2])*iv
					switch {
					case h < nh:
						a[t2], b[t2] = a[t2]*float64(qG[t2]), b[t2]*float64(qG[t2+hd/2])
					case h < nh+nkv:
						a[t2], b[t2] = a[t2]*float64(kG[t2]), b[t2]*float64(kG[t2+hd/2])
					}
					if h < nh+nkv {
						f := float64(pos[tok]) * math.Pow(10000, -float64(2*t2)/hd)
						c, s := math.Cos(f), math.Sin(f)
						a[t2], b[t2] = a[t2]*c-b[t2]*s, a[t2]*s+b[t2]*c
					}
				}
				want = append(want, a...)
				want = append(want, b...)
			}
		}
		egNear(t, want, qkv, 2e-5, "qkv")
	})
}

func TestEgGegluCat(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	t.Run("gelu of the gate half times the up half", func(t *testing.T) {
		const T, inter = 3, 16
		in := egRand(r, T*2*inter, 3)
		out := make([]float32, T*inter)
		require.NoError(t, callKernel(t, "geglu_cat_f16_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1}, f32Ptr(in), f32Ptr(out), int32(inter), int32(T*inter/8)))
		var want []float64
		for tk := 0; tk < T; tk++ {
			for i := 0; i < inter; i++ {
				want = append(want, egGeluRef(float64(in[tk*2*inter+i]))*float64(in[tk*2*inter+inter+i]))
			}
		}
		egNear(t, want, out, 1e-5, "geglu")
	})
}

func TestEgGeglu2(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	t.Run("in place", func(t *testing.T) {
		a, b := egRand(r, 50, 3), egRand(r, 50, 2)
		orig := append([]float32(nil), a...)
		require.NoError(t, callKernel(t, "geglu_f16_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1}, f32Ptr(a), f32Ptr(b), f32Ptr(a), int32(50)))
		want := make([]float64, 50)
		for i := range want {
			want[i] = egGeluRef(float64(orig[i])) * float64(b[i])
		}
		egNear(t, want, a, 1e-5, "geglu2")
	})
	t.Run("separate output", func(t *testing.T) {
		a, b, out := []float32{1, -1}, []float32{2, 3}, make([]float32, 2)
		require.NoError(t, callKernel(t, "geglu_f16_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(a), f32Ptr(b), f32Ptr(out), int32(2)))
		egNear(t, []float64{egGeluRef(1) * 2, egGeluRef(-1) * 3}, out, 1e-5, "out")
	})
}

func TestEgMeanPool(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	const D = 12
	t.Run("mean over each sequence", func(t *testing.T) {
		x := egRand(r, 7*D, 1)
		start, ln := []int32{0, 3}, []int32{3, 4}
		out := make([]float32, 2*D)
		require.NoError(t, callKernel(t, "segment_mean_pool_kernel", [3]uint32{2, 1, 1}, [3]uint32{256, 1, 1}, f32Ptr(x), i32Ptr(start), i32Ptr(ln), f32Ptr(out), int32(D)))
		var want []float64
		for s := 0; s < 2; s++ {
			for d := 0; d < D; d++ {
				var acc float64
				for j := 0; j < int(ln[s]); j++ {
					acc += float64(x[(int(start[s])+j)*D+d])
				}
				want = append(want, acc/float64(ln[s]))
			}
		}
		egNear(t, want, out, 1e-6, "mean")
	})
	t.Run("empty padding sequence gives a zero row", func(t *testing.T) {
		out := []float32{9, 9, 9}
		require.NoError(t, callKernel(t, "segment_mean_pool_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr([]float32{1, 2, 3}), i32Ptr([]int32{0}), i32Ptr([]int32{0}), f32Ptr(out), int32(3)))
		assert.Equal(t, []float32{0, 0, 0}, out)
	})
}

func TestEgL2Norm(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	t.Run("rows become unit length", func(t *testing.T) {
		const D = 12
		x := egRand(r, 2*D, 1)
		require.NoError(t, callKernel(t, "l2norm_rows_kernel", [3]uint32{2, 1, 1}, [3]uint32{256, 1, 1}, f32Ptr(x), int32(D)))
		for s := 0; s < 2; s++ {
			var ss float64
			for _, v := range x[s*D : (s+1)*D] {
				ss += float64(v) * float64(v)
			}
			require.InDelta(t, 1, ss, 1e-5)
		}
	})
	t.Run("zero row stays zero", func(t *testing.T) {
		x := make([]float32, 4)
		require.NoError(t, callKernel(t, "l2norm_rows_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(x), int32(4)))
		assert.Equal(t, make([]float32, 4), x)
	})
}

func TestEgLookup(t *testing.T) {
	table := []float32{0, 1, 2, 10, 11, 12, 20, 21, 22}
	t.Run("gathers and scales rows", func(t *testing.T) {
		out := make([]float32, 6)
		require.NoError(t, callKernel(t, "embedding_lookup_scaled_kernel", [3]uint32{2, 1, 1}, [3]uint32{1, 1, 1}, i32Ptr([]int32{2, 0}), f32Ptr(table), f32Ptr(out), int32(3), float32(0.5)))
		assert.Equal(t, []float32{10, 10.5, 11, 0, 0.5, 1}, out)
	})
	t.Run("token id outside the vocabulary", func(t *testing.T) {
		err := callKernel(t, "embedding_lookup_scaled_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, i32Ptr([]int32{3}), f32Ptr(table), f32Ptr(make([]float32, 3)), int32(3), float32(1))
		assert.Error(t, err)
	})
	t.Run("negative token id", func(t *testing.T) {
		err := callKernel(t, "embedding_lookup_scaled_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, i32Ptr([]int32{-1}), f32Ptr(table), f32Ptr(make([]float32, 3)), int32(3), float32(1))
		assert.Error(t, err)
	})
	t.Run("more rows than ids", func(t *testing.T) {
		err := callKernel(t, "embedding_lookup_scaled_kernel", [3]uint32{2, 1, 1}, [3]uint32{1, 1, 1}, i32Ptr([]int32{0}), f32Ptr(table), f32Ptr(make([]float32, 6)), int32(3), float32(1))
		assert.Error(t, err)
	})
}

func TestEgMatmulF32(t *testing.T) {
	t.Run("rows against transposed weights", func(t *testing.T) {
		x := []float32{1, 2, 3, 4}       // 2 rows, K=2
		w := []float32{1, 0, 0, 1, 1, 1} // N=3
		out := make([]float32, 6)
		require.NoError(t, callKernel(t, "gemm_segment_kernel", [3]uint32{1, 2, 1}, [3]uint32{256, 1, 1},
			f32Ptr(x), f32Ptr(w), f32Ptr(out), i32Ptr([]int32{1, 1}), int32(3), int32(2)))
		assert.Equal(t, []float32{1, 2, 3, 3, 4, 7}, out)
	})
	t.Run("empty sequences are skipped", func(t *testing.T) {
		out := []float32{9, 9}
		require.NoError(t, callKernel(t, "gemm_segment_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
			f32Ptr([]float32{1, 2}), f32Ptr([]float32{1, 1, 1, 1}), f32Ptr(out), i32Ptr([]int32{0}), int32(2), int32(2)))
		assert.Equal(t, []float32{9, 9}, out)
	})
}

func TestEgGemm(t *testing.T) {
	t.Run("a times w transposed", func(t *testing.T) {
		a := []float32{1, 2, 3, 4, 5, 6} // 2x3
		w := []float32{1, 0, 1, 0, 1, 0} // 2x3
		out := make([]float32, 4)
		require.NoError(t, callKernel(t, "gemm_f16_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr(a), f32Ptr(w), f32Ptr(out), int32(2), int32(2), int32(3), int32(0)))
		assert.Equal(t, []float32{4, 2, 10, 5}, out)
	})
	t.Run("missing dimensions", func(t *testing.T) {
		assert.Error(t, egGemm(newArgs(f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 4)))))
	})
}

func TestEgAttention(t *testing.T) {
	r := rand.New(rand.NewSource(4))
	const nh, nkv, hd = 4, 2, 8
	const nTot = nh + 2*nkv
	seqLens := []int{5, 40, 1} // packed back to back; the 40-token sequence exceeds the window
	T := 0
	var starts []int
	for _, n := range seqLens {
		starts = append(starts, T)
		T += n
	}
	qkv := egRand(r, T*nTot*hd, 1)
	var t0, tc, ts, tl []int32
	for i, n := range seqLens {
		for q := 0; q < n; q += 16 {
			t0 = append(t0, int32(starts[i]+q))
			tc = append(tc, int32(min(16, n-q)))
			ts = append(ts, int32(starts[i]))
			tl = append(tl, int32(n))
		}
	}
	for _, window := range []int{0, 6} {
		t.Run(fmt.Sprintf("window %d matches the softmax definition", window), func(t *testing.T) {
			out := make([]float32, T*nh*hd)
			require.NoError(t, callKernel(t, "varlen_attention_f16_kernel", [3]uint32{uint32(len(t0)), nh, 1}, [3]uint32{1, 1, 1},
				f32Ptr(qkv), f32Ptr(out), i32Ptr(t0), i32Ptr(tc), i32Ptr(ts), i32Ptr(tl), int32(nh), int32(nkv), int32(hd), int32(window)))
			var want []float64
			for si, n := range seqLens {
				for p := 0; p < n; p++ {
					tok := starts[si] + p
					for h := 0; h < nh; h++ {
						kvh := h / (nh / nkv)
						lo, hi := 0, n-1
						if window > 0 && n > window+1 {
							lo, hi = max(0, p-window), min(n-1, p+window)
						}
						sc := make([]float64, 0, n)
						mx := math.Inf(-1)
						for j := lo; j <= hi; j++ {
							var s float64
							for d := 0; d < hd; d++ {
								s += float64(qkv[(tok*nTot+h)*hd+d]) * float64(qkv[((starts[si]+j)*nTot+nh+kvh)*hd+d])
							}
							sc = append(sc, s)
							mx = math.Max(mx, s)
						}
						var sum float64
						for i := range sc {
							sc[i] = math.Exp(sc[i] - mx)
							sum += sc[i]
						}
						for d := 0; d < hd; d++ {
							var acc float64
							for i, w := range sc {
								acc += w * float64(qkv[((starts[si]+lo+i)*nTot+nh+nkv+kvh)*hd+d])
							}
							want = append(want, acc/sum)
						}
					}
				}
			}
			egNear(t, want, out, 2e-5, "attention")
		})
	}
	t.Run("heads not divisible by kv heads", func(t *testing.T) {
		err := callKernel(t, "varlen_attention_f16_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr(qkv), f32Ptr(make([]float32, T*nh*hd)), i32Ptr(t0), i32Ptr(tc), i32Ptr(ts), i32Ptr(tl), int32(3), int32(2), int32(hd), int32(0))
		assert.Error(t, err)
	})
}
