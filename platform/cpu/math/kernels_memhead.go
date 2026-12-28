package math

import (
	"fmt"
	stdmath "math"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// The CPU platform's memory-head ops (backend.MemHeadOps): the Go twins of memhead_scatter_kernel, memhead_dict_add_kernel and memhead_mix_kernel in
// platform/rocm/shaders/memhead.hip (the reference for the formulas and the parameter layout). float32 storage, float64 accumulation.

func init() {
	regKernel(backend.KERNEL_MEMHEAD_SCATTER, memheadScatter)
	regKernel(backend.KERNEL_MEMHEAD_DICT_ADD, memheadDictAdd)
	regKernel(backend.KERNEL_MEMHEAD_MIX, memheadMix)
}

var _ backend.MemHeadOps = (*MathEngine)(nil)

func (e *MathEngine) MemHeadScatter(ctx backend.DriverContext, scores, tok, wt, R, Ze backend.DevicePtr, m, n, vocab int, kb float32) error {
	return e.DispatchKernel(ctx, backend.KERNEL_MEMHEAD_SCATTER, [3]uint32{intconv.To[uint32]((n + 255) / 256), intconv.To[uint32](m), 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{scores, tok, wt, R, Ze}, []any{intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](vocab), kb})
}

func (e *MathEngine) MemHeadDictAdd(ctx backend.DriverContext, S, phi, didx backend.DevicePtr, sign float32, n, dp int) error {
	return e.DispatchKernel(ctx, backend.KERNEL_MEMHEAD_DICT_ADD, [3]uint32{intconv.To[uint32]((dp + 255) / 256), intconv.To[uint32](n), 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{S, phi, didx}, []any{sign, intconv.To[int32](n), intconv.To[int32](dp)})
}

func (e *MathEngine) MemHeadMix(ctx backend.DriverContext, logits, R, Ze, N, dictIdx, params, stats backend.DevicePtr, m, vocab, dictCap int) error {
	return e.DispatchKernel(ctx, backend.KERNEL_MEMHEAD_MIX, [3]uint32{intconv.To[uint32](m), 1, 1}, [3]uint32{512, 1, 1},
		[]backend.DevicePtr{logits, R, Ze, N, dictIdx, params, stats}, []any{intconv.To[int32](m), intconv.To[int32](vocab), intconv.To[int32](dictCap)})
}

func memheadScatter(a *kargs) error {
	scores, tok, wt, R, Ze := a.f32(0), a.i32(1), a.f32(2), a.f32(3), a.f32(4)
	m, n, V, kb := a.n(5), a.n(6), a.n(7), float64(a.fl(8))
	if a.err != nil {
		return a.err
	}
	if len(scores) < m*n || len(tok) < n || len(wt) < n || len(R) < m*V || len(Ze) < m {
		return fmt.Errorf("memhead_scatter: buffers too small (m=%d n=%d V=%d)", m, n, V)
	}
	parallelFor(m, 1, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			sum := 0.0
			for i := 0; i < n; i++ {
				t := int(tok[i])
				if t < 0 || t >= V || wt[i] <= 0 {
					continue
				}
				w := float64(wt[i]) * stdmath.Exp(kb*(float64(scores[r*n+i])-1))
				if w > 1e-30 {
					R[r*V+t] += float32(w)
					sum += w
				}
			}
			Ze[r] += float32(sum)
		}
	})
	return nil
}

var memheadDictMu sync.Mutex

func memheadDictAdd(a *kargs) error {
	S, phi, didx := a.f32(0), a.f32(1), a.i32(2)
	sign, n, dp := a.fl(3), a.n(4), a.n(5)
	if a.err != nil {
		return a.err
	}
	if len(phi) < n*dp || len(didx) < n {
		return fmt.Errorf("memhead_dict_add: buffers too small (n=%d dp=%d)", n, dp)
	}
	memheadDictMu.Lock()
	defer memheadDictMu.Unlock()
	for i := 0; i < n; i++ {
		d := int(didx[i])
		if d < 1 {
			continue
		}
		if (d+1)*dp > len(S) {
			return fmt.Errorf("memhead_dict_add: dictionary id %d outside S", d)
		}
		for j := 0; j < dp; j++ {
			v := sign * phi[i*dp+j]
			S[d*dp+j] += v
			S[j] += v
		}
	}
	return nil
}

func memheadMix(a *kargs) error {
	logits, R, Ze, N, dictIdx, params, stats := a.f32(0), a.f32(1), a.f32(2), a.f32(3), a.i32(4), a.f32(5), a.f32(6)
	m, V, dictCap := a.n(7), a.n(8), a.n(9)
	if a.err != nil {
		return a.err
	}
	if len(params) < backend.MemHeadParamLen || len(logits) < m*V || len(R) < m*V || len(Ze) < m || len(N) < m*dictCap || len(dictIdx) < V {
		return fmt.Errorf("memhead_mix: buffers too small (m=%d V=%d dictCap=%d)", m, V, dictCap)
	}
	cp, kappa, eps, gE, gC := float64(params[0]), float64(params[1]), float64(params[2]), float64(params[3]), float64(params[4])
	nLive := stdmath.Max(float64(params[5]), 1)
	parallelFor(m, 1, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row, rr, nr := logits[r*V:(r+1)*V], R[r*V:(r+1)*V], N[r*dictCap:(r+1)*dictCap]
			ze := float64(Ze[r])
			zc := stdmath.Max(float64(nr[0]), 0)
			wE, wC := gE*ze, gC*zc/nLive
			x := func(v int) float64 {
				y := float64(row[v])
				if cp > 0 {
					y = cp * stdmath.Tanh(y/cp)
				}
				return y
			}
			mx := -3.0e38
			for v := 0; v < V; v++ {
				mx = stdmath.Max(mx, x(v))
			}
			sum := 0.0
			for v := 0; v < V; v++ {
				sum += stdmath.Exp(x(v) - mx)
			}
			lse := mx + stdmath.Log(sum)
			pmax := 1 / sum
			c0 := kappa / stdmath.Max(1-pmax+eps, 1e-6)
			active := wE+wC > 1e-9*c0
			if active {
				inv := 1 / (c0 + wE + wC)
				for v := 0; v < V; v++ {
					p := stdmath.Exp(x(v) - lse)
					cn := 0.0
					if dj := int(dictIdx[v]); dj >= 1 {
						cn = stdmath.Max(float64(nr[dj]), 0)
					}
					num := c0*p + gE*float64(rr[v]) + gC/nLive*cn
					row[v] = float32(stdmath.Log(stdmath.Max(num*inv, 1e-30)))
				}
			}
			for v := range rr {
				rr[v] = 0
			}
			Ze[r] = 0
			if len(stats) >= (r+1)*backend.MemHeadStatsPerRow {
				w := 0.0
				if active {
					w = (wE + wC) / (c0 + wE + wC)
				}
				s := stats[r*8 : r*8+8]
				s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7] = float32(ze), float32(zc/nLive), float32(pmax), float32(c0), float32(w), float32(lse), 0, 0
			}
		}
	})
	return nil
}
