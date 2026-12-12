package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
)

// GEMV / GEMM kernels (quantization.metal, matmul.metal). They all reduce to
// quantMatMul: weights are N rows of K quantized elements (GGUF layout), the
// activation is [M x K] row-major and the output [M x N] row-major.
//
// Argument order (core/engine/compile/compileGEMV.go):
//
//	gemv_*         in, w, out | inDim, outDim
//	gemv_batched_*        in, w, out | batch, inDim, outDim          (small-M batched decode)
//	gemm_mma_icb   in, w, out | batchM, inDim, outDim, quantType
//	gemv_residual_q4_K  in, w, out, residual | inDim, outDim   (out = W.in + residual)

// gemmQuantCode maps the gemm_mma_icb quantType scalar to a
// backend.QuantType, erroring on an unrecognized code.
func gemmQuantCode(code uint32) (backend.QuantType, error) {
	switch code {
	case 0:
		return backend.QUANT_FP_32, nil
	case 1:
		return backend.QUANT_FP_16, nil
	case 2:
		return backend.QUANT_Q_4_K, nil
	case 3:
		return backend.QUANT_Q_8_0, nil
	case 5:
		return backend.QUANT_BF_16, nil
	case 7:
		return backend.QUANT_Q_4_0, nil
	case 8:
		return backend.QUANT_PQ_2_0, nil
	case 9:
		return backend.QUANT_Q_4_1, nil
	case 13:
		return backend.QUANT_Q_5_K, nil
	case 14:
		return backend.QUANT_Q_6_K, nil
	}
	return 0, fmt.Errorf("gemm: unsupported quantType code %d", code)
}

func init() {
	gemv := func(name string, qt backend.QuantType) {
		regKernel(name, func(a *kargs) error {
			in, w, out := a.f32(0), a.bytes(1), a.f32(2)
			k, n := a.n(3), a.n(4)
			if a.err != nil {
				return a.err
			}
			return quantMatMul(in, w, out, 1, n, k, false, qt)
		})
	}
	gemvB := func(name string, qt backend.QuantType) {
		regKernel(name, func(a *kargs) error {
			in, w, out := a.f32(0), a.bytes(1), a.f32(2)
			m, k, n := a.n(3), a.n(4), a.n(5)
			if a.err != nil {
				return a.err
			}
			return quantMatMul(in, w, out, m, n, k, false, qt)
		})
	}
	for name, qt := range map[string]backend.QuantType{
		backend.KERNEL_GEMV_Q4_0:  backend.QUANT_Q_4_0,
		backend.KERNEL_GEMV_Q4_1:  backend.QUANT_Q_4_1,
		backend.KERNEL_GEMV_Q8_0:  backend.QUANT_Q_8_0,
		backend.KERNEL_GEMV_Q4_K:  backend.QUANT_Q_4_K,
		backend.KERNEL_GEMV_Q5_K:  backend.QUANT_Q_5_K,
		backend.KERNEL_GEMV_Q6_K:  backend.QUANT_Q_6_K,
		backend.KERNEL_GEMV_PQ2_0: backend.QUANT_PQ_2_0,
		backend.KERNEL_GEMV_F32:   backend.QUANT_FP_32,
		backend.KERNEL_GEMV_BF16:  backend.QUANT_BF_16,
		backend.KERNEL_GEMV_F16:   backend.QUANT_FP_16,
	} {
		gemv(name, qt)
	}
	for name, qt := range map[string]backend.QuantType{
		backend.KERNEL_GEMV_BATCHED_Q4_0:  backend.QUANT_Q_4_0,
		backend.KERNEL_GEMV_BATCHED_Q4_1:  backend.QUANT_Q_4_1,
		backend.KERNEL_GEMV_BATCHED_Q8_0:  backend.QUANT_Q_8_0,
		backend.KERNEL_GEMV_BATCHED_Q4_K:  backend.QUANT_Q_4_K,
		backend.KERNEL_GEMV_BATCHED_Q5_K:  backend.QUANT_Q_5_K,
		backend.KERNEL_GEMV_BATCHED_Q6_K:  backend.QUANT_Q_6_K,
		backend.KERNEL_GEMV_BATCHED_PQ2_0: backend.QUANT_PQ_2_0,
		backend.KERNEL_GEMV_BATCHED_F32:   backend.QUANT_FP_32,
		backend.KERNEL_GEMV_BATCHED_BF16:  backend.QUANT_BF_16,
		backend.KERNEL_GEMV_BATCHED_F16:   backend.QUANT_FP_16,
	} {
		gemvB(name, qt)
	}

	gemm := func(a *kargs) error {
		in, w, out := a.f32(0), a.bytes(1), a.f32(2)
		m, k, n := a.n(3), a.n(4), a.n(5)
		code := a.un(6)
		if a.err != nil {
			return a.err
		}
		qt, err := gemmQuantCode(code)
		if err != nil {
			return err
		}
		return quantMatMul(in, w, out, m, n, k, false, qt)
	}
	regKernel(backend.KERNEL_GEMM_MMA, gemm)

	regKernel(backend.KERNEL_GEMV_RESIDUAL_Q4_K, func(a *kargs) error {
		in, w, out, res := a.f32(0), a.bytes(1), a.f32(2), a.f32(3)
		k, n := a.n(4), a.n(5)
		if a.err != nil {
			return a.err
		}
		tmp := getF32(n)
		defer f32Pool.Put(tmp)
		if err := quantMatMul(in, w, *tmp, 1, n, k, false, backend.QUANT_Q_4_K); err != nil {
			return err
		}
		for i := 0; i < n; i++ {
			out[i] = (*tmp)[i] + res[i]
		}
		return nil
	})
}

func init() {
	// gemv_x3_q4_1_kernel: x, w0, w1, w2, o0, o1, o2 | inDim, n0, n1, n2 -- three Q4_1 GEMVs over one input.
	regKernel(backend.KERNEL_GEMV_X3_Q4_1, func(a *kargs) error {
		x, w0, w1, w2 := a.f32(0), a.bytes(1), a.bytes(2), a.bytes(3)
		o0, o1, o2 := a.f32(4), a.f32(5), a.f32(6)
		k, n0, n1, n2 := a.n(7), a.n(8), a.n(9), a.n(10)
		if a.err != nil {
			return a.err
		}
		if err := quantMatMul(x, w0, o0, 1, n0, k, false, backend.QUANT_Q_4_1); err != nil {
			return err
		}
		if err := quantMatMul(x, w1, o1, 1, n1, k, false, backend.QUANT_Q_4_1); err != nil {
			return err
		}
		return quantMatMul(x, w2, o2, 1, n2, k, false, backend.QUANT_Q_4_1)
	})
	// gemv_gate_up_q4_1_kernel: x, wg, wu, out | inDim, outDim -- out = silu(Wg.x) * (Wu.x).
	regKernel(backend.KERNEL_GEMV_GATE_UP_Q4_1, func(a *kargs) error {
		x, wg, wu, out := a.f32(0), a.bytes(1), a.bytes(2), a.f32(3)
		k, n := a.n(4), a.n(5)
		if a.err != nil {
			return a.err
		}
		g, u := getF32(n), getF32(n)
		defer f32Pool.Put(g)
		defer f32Pool.Put(u)
		if err := quantMatMul(x, wg, *g, 1, n, k, false, backend.QUANT_Q_4_1); err != nil {
			return err
		}
		if err := quantMatMul(x, wu, *u, 1, n, k, false, backend.QUANT_Q_4_1); err != nil {
			return err
		}
		for i := 0; i < n; i++ {
			gv := (*g)[i]
			out[i] = (*u)[i] * (gv / (1 + float32(math.Exp(float64(-gv)))))
		}
		return nil
	})
}
