package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// Packed (varlen, padding-free) EmbeddingGemma 2 batch kernels, the CPU members of the "eg_*" family that
// modalities/embed drives on every platform (ROCm: egkernels.hip, CUDA: egkernels.cu). The embed package launches
// them by name with the GPU argument lists; these are the whole-dispatch CPU forms. On the CPU the "half"
// activation/weight tensors of the GPU kernels are plain fp32 (the CPU has no fp16 matrix units, and the fp32 GEMM
// is the fastest path), so the buffers hold float32 and no clamping to the fp16 range is applied.
//
// Argument orders mirror egkernels.hip. The attention kernel has no head-width template here: it takes hd as a
// scalar, so any head dimension works (the GPU kernels exist for 256 and 512).

func init() {
	regKernel(backend.KERNEL_ROPE_INVFREQ, egInvFreq)
	regKernel(backend.KERNEL_CAST_F32_F16, egCast)
	regKernel(backend.KERNEL_RMSNORM_F16, egRMSNorm)
	regKernel(backend.KERNEL_RMSNORM_ADD_F16, egRMSNormAdd)
	regKernel(backend.KERNEL_QKV_PREP_F16, egQKVPrep)
	regKernel(backend.KERNEL_GEGLU_CAT_F16, egGegluCat)
	regKernel(backend.KERNEL_GEGLU_F16, egGeglu2)
	regKernel(backend.KERNEL_VARLEN_ATTENTION_F16, egAttention)
	regKernel(backend.KERNEL_EMBEDDING_LOOKUP_SCALED, egLookup)
	regKernel(backend.KERNEL_GEMM_SEGMENT, egMatmulF32)
	regKernel(backend.KERNEL_GEMM_F16, egGemm)
	regKernel(backend.KERNEL_SEGMENT_MEAN_POOL, egMeanPool)
	regKernel(backend.KERNEL_L2NORM_ROWS, egL2Norm)
}

// i64 reads a 64-bit scalar argument (the GPU signature takes long long).
func (a *kargs) i64(i int) int64 {
	if i >= 0 && i < len(a.kc.Args) {
		switch v := a.kc.Args[i].(type) {
		case int64:
			return v
		case uint64:
			return intconv.To[int64](v)
		}
	}
	return int64(a.n(i))
}

// inv_freq[t] = theta^(-2t/hd)
func egInvFreq(a *kargs) error {
	out, hd, theta := a.f32(0), a.n(1), a.fl(2)
	if a.err != nil {
		return a.err
	}
	for t := 0; t < hd/2; t++ {
		out[t] = float32(1 / math.Pow(float64(theta), float64(2*t)/float64(hd)))
	}
	return nil
}

// out = in * scale (the GPU form casts fp32 -> fp16).
func egCast(a *kargs) error {
	in, out, n, scale := a.f32(0), a.f32(1), int(a.i64(2)), a.fl(3)
	if a.err != nil {
		return a.err
	}
	parallelFor(n, GRAIN_STREAM, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			out[i] = in[i] * scale
		}
	})
	return nil
}

func egRowInv(x []float32, eps float32) float32 {
	return float32(1 / math.Sqrt(float64(dotF32(x, x)/float32(len(x))+eps)))
}

// RMSNorm (gamma scale) of fp32 rows; grid.x = rows.
func egRMSNorm(a *kargs) error {
	in, gamma, out, dim, eps := a.f32(0), a.f32(1), a.f32(2), a.n(3), a.fl(4)
	rows := int(a.kc.Grid[0])
	if a.err != nil {
		return a.err
	}
	parallelMACs(rows, dim*3, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			x, o := in[r*dim:(r+1)*dim], out[r*dim:(r+1)*dim]
			inv := egRowInv(x, eps)
			for d, v := range x {
				o[d] = v * inv * gamma[d]
			}
		}
	})
	return nil
}

// resid = (resid + RMSNorm(in)*gamma) * outScale; out16 (optional) receives a copy of the new resid.
func egRMSNormAdd(a *kargs) error {
	in, gamma, resid, dim, eps, scale := a.f32(0), a.f32(1), a.f32(2), a.n(4), a.fl(5), a.fl(6)
	var out16 []float32
	if a.has(3) {
		out16 = a.f32(3)
	}
	rows := int(a.kc.Grid[0])
	if a.err != nil {
		return a.err
	}
	parallelMACs(rows, dim*3, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			x, h := in[r*dim:(r+1)*dim], resid[r*dim:(r+1)*dim]
			inv := egRowInv(x, eps)
			for d, v := range x {
				h[d] = (h[d] + v*inv*gamma[d]) * scale
			}
			if out16 != nil {
				copy(out16[r*dim:(r+1)*dim], h)
			}
		}
	})
	return nil
}

// Per (token, head) of the fused [T, (nh+2*nkv)*hd] q|k|v rows: RMSNorm (q: qG, k: kG, v: unit gamma) and, for q and
// k, split-half (NeoX) RoPE, in place. grid.x = T*(nh+2*nkv).
func egQKVPrep(a *kargs) error {
	qkv, qG, kG, pos, invFreq := a.f32(0), a.f32(1), a.f32(2), a.i32(3), a.f32(4)
	nh, nkv, hd, eps := a.n(5), a.n(6), a.n(7), a.fl(8)
	blocks := int(a.kc.Grid[0])
	if a.err != nil {
		return a.err
	}
	nTot := nh + 2*nkv
	half := hd / 2
	parallelMACs(blocks, hd*8, func(lo, hi int) {
		for blk := lo; blk < hi; blk++ {
			tok, h := blk/nTot, blk%nTot
			v := qkv[tok*nTot*hd+h*hd : tok*nTot*hd+(h+1)*hd]
			inv := egRowInv(v, eps)
			var g []float32
			switch {
			case h < nh:
				g = qG
			case h < nh+nkv:
				g = kG
			}
			rope := h < nh+nkv
			p := float64(pos[tok])
			for t := 0; t < half; t++ {
				x, y := v[t]*inv, v[t+half]*inv
				if g != nil {
					x, y = x*g[t], y*g[t+half]
				}
				if rope {
					s, c := math.Sincos(p * float64(invFreq[t]))
					x, y = x*float32(c)-y*float32(s), x*float32(s)+y*float32(c)
				}
				v[t], v[t+half] = x, y
			}
		}
	})
	return nil
}

// in [T, 2*inter] = gate | up per row; out [T, inter] = gelu_tanh(gate) * up. total8 = T*inter/8.
func egGegluCat(a *kargs) error {
	in, out, inter, total8 := a.f32(0), a.f32(1), a.n(2), a.n(3)
	if a.err != nil {
		return a.err
	}
	rows := total8 * 8 / inter
	parallelMACs(rows, inter*8, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			g, u := in[t*2*inter:t*2*inter+inter], in[t*2*inter+inter:(t+1)*2*inter]
			o := out[t*inter : (t+1)*inter]
			for i := range o {
				o[i] = geluTanhVal(g[i]) * u[i]
			}
		}
	})
	return nil
}

// out = gelu_tanh(a) * b elementwise (out may alias a).
func egGeglu2(a *kargs) error {
	x, y, out, total := a.f32(0), a.f32(1), a.f32(2), a.n(3)
	if a.err != nil {
		return a.err
	}
	parallelFor(total, GRAIN_TRANSC, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			out[i] = geluTanhVal(x[i]) * y[i]
		}
	})
	return nil
}

// Bidirectional varlen attention over the packed q|k|v rows, scale 1, optional symmetric window (a window only
// applies to sequences longer than window+1, as in the GPU kernels).
// args: qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen, nh, nkv, hd, window; grid (tiles, nh).
func egAttention(a *kargs) error {
	qkv, out := a.f32(0), a.f32(1)
	tTok0, tCnt, tSS, tSL := a.i32(2), a.i32(3), a.i32(4), a.i32(5)
	nh, nkv, hd, window := a.n(6), a.n(7), a.n(8), a.n(9)
	tiles := int(a.kc.Grid[0])
	if a.err != nil {
		return a.err
	}
	if nkv == 0 || nh%nkv != 0 {
		return fmt.Errorf("varlen_attention_f16_kernel: %d heads not divisible by %d kv heads", nh, nkv)
	}
	rs := (nh + 2*nkv) * hd
	group := nh / nkv
	parallelFor(tiles*nh, 1, func(lo, hi int) {
		var sc []float32
		acc := make([]float32, hd)
		for it := lo; it < hi; it++ {
			tile, h := it/nh, it%nh
			q0, cnt, s0, n := int(tTok0[tile]), int(tCnt[tile]), int(tSS[tile]), int(tSL[tile])
			kvh := h / group
			for r := 0; r < cnt; r++ {
				tok := q0 + r
				pi := tok - s0
				from, to := 0, n-1
				if window > 0 && n > window+1 {
					from, to = max(0, pi-window), min(n-1, pi+window)
				}
				m := to - from + 1
				if cap(sc) < m {
					sc = make([]float32, m)
				}
				sc = sc[:m]
				q := qkv[tok*rs+h*hd : tok*rs+(h+1)*hd]
				mx := float32(math.Inf(-1))
				for j := 0; j < m; j++ {
					kb := (s0+from+j)*rs + (nh+kvh)*hd
					s := dotF32(q, qkv[kb:kb+hd])
					sc[j] = s
					if s > mx {
						mx = s
					}
				}
				sum := expShiftSumF32(sc, sc, 1, mx)
				for d := range acc {
					acc[d] = 0
				}
				for j := 0; j < m; j++ {
					vb := (s0+from+j)*rs + (nh+nkv+kvh)*hd
					axpyF32(sc[j], qkv[vb:vb+hd], acc)
				}
				inv := 1 / sum
				o := out[tok*nh*hd+h*hd : tok*nh*hd+(h+1)*hd]
				for d, v := range acc {
					o[d] = v * inv
				}
			}
		}
	})
	return nil
}

// Mean over the tokens of each sequence (fp32 rows); grid.x = sequences.
func egMeanPool(a *kargs) error {
	x, seqStart, seqLen, out, D := a.f32(0), a.i32(1), a.i32(2), a.f32(3), a.n(4)
	seqs := int(a.kc.Grid[0])
	if a.err != nil {
		return a.err
	}
	parallelFor(seqs, 1, func(lo, hi int) {
		for s := lo; s < hi; s++ {
			st, n := int(seqStart[s]), int(seqLen[s])
			o := out[s*D : (s+1)*D]
			for d := range o {
				o[d] = 0
			}
			for j := 0; j < n; j++ {
				axpyF32(1, x[(st+j)*D:(st+j+1)*D], o)
			}
			var inv float32 // n == 0: padding sequence of a graph-bucketed batch -> zero row
			if n > 0 {
				inv = 1 / float32(n)
			}
			for d := range o {
				o[d] *= inv
			}
		}
	})
	return nil
}

// In-place L2 normalisation of every row; grid.x = rows.
func egL2Norm(a *kargs) error {
	x, D := a.f32(0), a.n(1)
	rows := int(a.kc.Grid[0])
	if a.err != nil {
		return a.err
	}
	for r := 0; r < rows; r++ {
		v := x[r*D : (r+1)*D]
		ss := dotF32(v, v)
		var inv float32
		if ss > 0 {
			inv = float32(1 / math.Sqrt(float64(ss)))
		}
		for d := range v {
			v[d] *= inv
		}
	}
	return nil
}

// out[t,:] = table[ids[t],:] * scale; grid.x = T rows. args: ids, table, out, H, scale.
func egLookup(a *kargs) error {
	ids, table, out, H, scale := a.i32(0), a.f32(1), a.f32(2), a.n(3), a.fl(4)
	rows := int(a.kc.Grid[0])
	if a.err != nil {
		return a.err
	}
	if rows > len(ids) {
		return fmt.Errorf("embedding_lookup_scaled_kernel: %d rows but %d ids", rows, len(ids))
	}
	vocab := len(table) / H
	for _, id := range ids[:rows] {
		if int(id) < 0 || int(id) >= vocab {
			return fmt.Errorf("embedding_lookup_scaled_kernel: token id %d outside vocabulary %d", id, vocab)
		}
	}
	parallelMACs(rows, H, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			src, dst := table[int(ids[r])*H:(int(ids[r])+1)*H], out[r*H:(r+1)*H]
			for d, v := range src {
				dst[d] = v * scale
			}
		}
	})
	return nil
}

// out[s,n] = sum_k a[s,k]*w[n,k] in fp32 (the embedding projection); rows with seqLen[s] == 0 are skipped.
// args: a, w, out, seqLen, N, K; grid (ceil(N/256), rows).
func egMatmulF32(a *kargs) error {
	x, w, out, seqLen, N, K := a.f32(0), a.f32(1), a.f32(2), a.i32(3), a.n(4), a.n(5)
	rows := int(a.kc.Grid[1])
	if a.err != nil {
		return a.err
	}
	parallelMACs(rows, N*K, func(lo, hi int) {
		for s := lo; s < hi; s++ {
			if seqLen[s] == 0 {
				continue
			}
			row := x[s*K : (s+1)*K]
			for n := 0; n < N; n++ {
				out[s*N+n] = dotF32(row, w[n*K:(n+1)*K])
			}
		}
	})
	return nil
}

// C[m,n] = A[m,k] . W[n,k]^T in fp32 (the CPU "half" dtype is fp32). args: a, w, out, m, n, k, out32 (ignored).
func egGemm(a *kargs) error {
	A, W, C, m, n, k := a.f32(0), a.f32(1), a.f32(2), a.n(3), a.n(4), a.n(5)
	if a.err != nil {
		return a.err
	}
	return gemmF32(false, true, m, n, k, 1, A, k, W, k, 0, C, n)
}
