package bench

// GPU-time dominated benchmarks of the training kernels (platform/metal/math/training/*.metal): the cost centres of a
// LoRA fine-tuning step of an LLM. One op is a chain of eager DispatchKernel calls, each over its own memory region,
// closed by one commit and sync, with five warm-up ops before the timer (runEager); grids and threadgroups are the ones
// the trainer (modelrunner/core/training) launches. Shapes: a 2048-token sequence through a 2560-wide model with a
// 10240-wide MLP (Gemma 4 E4B), Qwen3's 32 query / 8 KV heads of 128 and Gemma's 8 / 2 heads of 256, a 262144-token
// vocabulary for the loss. These are what the kernel optimisation pass of platform/KERNEL_OPTIMIZATION.md measures
// with -benchtime 10x.

import (
	"fmt"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// Training step geometry.
const (
	trT      = 2048
	trHidden = 2560
	trInter  = 10240
	trVocab  = 262144
)

// trG1 is the block count of the trainer's 1D launch with 256 threads per threadgroup, capped as its grid1D.
func trG1(n int) [3]uint32 { return [3]uint32{uint32(min(max((n+255)/256, 1), 65535)), 1, 1} }

// bf16Regions returns reps regions of n bf16 values each in [lo, hi], converted on the device.
func (e *ewEnv) bf16Regions(b *testing.B, seed int64, n, reps int, lo, hi float32) func(r int) backend.DevicePtr {
	src := e.alloc(b, harness.GenerateRandomFloats(seed, n*reps, lo, hi))
	dst, err := e.bh.D.Alloc(int64(n*reps) * 2)
	require.NoError(b, err)
	e.bufs = append(e.bufs, dst)
	total := n * reps
	require.NoError(b, e.bh.Me.DispatchKernel(e.bh.Ctx, "cast_f32_bf16_kernel", [3]uint32{uint32(min((total+1023)/1024, 65535)), 1, 1},
		[3]uint32{256, 1, 1}, []backend.DevicePtr{src, dst}, []any{uint64(total)}))
	require.NoError(b, e.bh.D.CommitDeferred(e.bh.Ctx.Stream))
	require.NoError(b, e.bh.D.SynchronizeDevice())
	return func(r int) backend.DevicePtr { return dst.Offset(int64(r*n)*2, int64(n)*2) }
}

// dispatch is one DispatchKernel call of a benchmark chain.
func (e *ewEnv) dispatch(kernel string, grid, tg [3]uint32, bufs []backend.DevicePtr, scalars ...any) error {
	return e.bh.Me.DispatchKernel(e.bh.Ctx, kernel, grid, tg, bufs, scalars)
}

// BenchmarkTrainingFamily_Gemm2 measures the trainer's dense bf16 GEMM (gemm2, f32 accumulation) on the products of a
// 2048-token MLP step: the forward x . W^T (nt), the input gradient dy . W (nn) and a weight gradient dy^T . x (tn).
func BenchmarkTrainingFamily_Gemm2(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, c := range []struct {
		name         string
		kernel       string
		m, n, k      int
		lda, ldb     int
		aRows, bRows int
	}{
		{"nt_M2048_N10240_K2560", "gemm_bf16_nt_kernel", trT, trInter, trHidden, trHidden, trHidden, trT, trInter},
		{"nn_M2048_N10240_K2560", "gemm_bf16_nn_kernel", trT, trInter, trHidden, trHidden, trInter, trT, trHidden},
		{"tn_M2560_N10240_K2048", "gemm_bf16_tn_kernel", trHidden, trInter, trT, trHidden, trInter, trT, trT},
	} {
		b.Run(c.name, func(b *testing.B) {
			const reps = 4
			e := &ewEnv{bh: bh}
			defer e.free()
			a := e.bf16Regions(b, 1, c.aRows*c.lda, reps, -1, 1)
			w := e.bf16Regions(b, 2, c.bRows*c.ldb, reps, -0.05, 0.05)
			out := e.regions(b, 3, c.m*c.n, reps, 0, 0)
			grid := [3]uint32{uint32(((c.m + 63) / 64) * ((c.n + 63) / 64)), 1, 1}
			e.runEager(b, reps, func(r int) error {
				return e.dispatch(c.kernel, grid, [3]uint32{128, 1, 1}, []backend.DevicePtr{a(r), w(r), out(r)},
					int32(c.m), int32(c.n), int32(c.k), int32(c.lda), int32(c.ldb), int32(c.n), int32(0),
					uint64(0), uint64(0), uint64(0), int32(1), int32(1), int32(c.k), uint64(0))
			})
		})
	}
}

// trFlashShape is one attention geometry of the flash benchmarks.
type trFlashShape struct {
	name            string
	hd, nH, nKV, tp int
}

var trFlashShapes = []trFlashShape{
	{"h128_T2048_nH32_nKV8", 128, 32, 8, trT},
	{"h256_T2048_nH8_nKV2", 256, 8, 2, trT},
}

// trFlashEnv holds the f16 operands and f32 statistics of one causal attention call.
type trFlashEnv struct {
	q, k, v, vt, dO        func(r int) backend.DevicePtr
	o, lse, lseT, dT, stat func(r int) backend.DevicePtr
	dq, dk, dv             func(r int) backend.DevicePtr
}

func (e *ewEnv) flashEnv(b *testing.B, s trFlashShape, reps int) *trFlashEnv {
	qn, kn := trT*s.nH*s.hd, trT*s.nKV*s.hd
	f := &trFlashEnv{
		q: e.halfRegions(b, 1, qn, reps, -1, 1), k: e.halfRegions(b, 2, kn, reps, -1, 1),
		v: e.halfRegions(b, 3, kn, reps, -1, 1), vt: e.halfRegions(b, 4, s.tp*s.nKV*s.hd, reps, -1, 1),
		dO: e.halfRegions(b, 5, qn, reps, -1, 1),
		o:  e.regions(b, 6, qn, reps, 0, 0), lse: e.regions(b, 7, trT*s.nH, reps, 0, 0),
		lseT: e.regions(b, 8, s.nH*s.tp, reps, 4, 6), dT: e.regions(b, 9, s.nH*s.tp, reps, -0.1, 0.1),
		dq: e.regions(b, 11, qn, reps, 0, 0), dk: e.regions(b, 12, kn, reps, 0, 0), dv: e.regions(b, 13, kn, reps, 0, 0),
	}
	st := e.alloc(b, []float32{0, 1, 1, 0})
	f.stat = func(int) backend.DevicePtr { return st }
	return f
}

// BenchmarkTrainingFamily_Flash measures the fused attention kernels of training_flash.metal on a causal 2048-token
// sequence: the forward, the dQ backward and the dK/dV backward (one combined kernel up to head size 128, one kernel
// each at 256).
func BenchmarkTrainingFamily_Flash(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const reps = 2
	for _, s := range trFlashShapes {
		scale := float32(1 / float64(s.hd))
		rows := [3]uint32{uint32((trT + 63) / 64), uint32(s.nH), 1}
		keys := [3]uint32{uint32((trT + 63) / 64), uint32(s.nKV), 1}
		tg := [3]uint32{128, 1, 1}
		b.Run("fwd_"+s.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			f := e.flashEnv(b, s, reps)
			e.runEager(b, reps, func(r int) error {
				return e.dispatch(fmt.Sprintf("flash_attention_fwd_h%d_kernel", s.hd), rows, tg,
					[]backend.DevicePtr{f.q(r), f.k(r), f.vt(r), f.o(r), f.lse(r), f.lse(r), f.lse(r)},
					int32(trT), int32(s.tp), int32(s.nH), int32(s.nKV), int32(0), int32(0), scale, float32(0), int32(0), int32(0), int32(s.hd))
			})
		})
		b.Run("dq_"+s.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			f := e.flashEnv(b, s, reps)
			e.runEager(b, reps, func(r int) error {
				return e.dispatch(fmt.Sprintf("flash_attention_bwd_dq_h%d_kernel", s.hd), rows, tg,
					[]backend.DevicePtr{f.q(r), f.k(r), f.v(r), f.dO(r), f.k(r), f.lseT(r), f.dT(r), f.stat(r), f.dq(r), f.lse(r)},
					int32(trT), int32(s.tp), int32(s.nH), int32(s.nKV), int32(0), int32(0), scale, float32(0), int32(0), int32(s.hd))
			})
		})
		kernels := []string{fmt.Sprintf("flash_attention_bwd_dkv_h%d_kernel", s.hd)}
		if s.hd > 128 {
			kernels = []string{fmt.Sprintf("flash_attention_bwd_dv_h%d_kernel", s.hd), fmt.Sprintf("flash_attention_bwd_dk_h%d_kernel", s.hd)}
		}
		b.Run("dkv_"+s.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			f := e.flashEnv(b, s, reps)
			e.runEager(b, reps, func(r int) error {
				for _, k := range kernels {
					if err := e.dispatch(k, keys, tg,
						[]backend.DevicePtr{f.q(r), f.k(r), f.v(r), f.dO(r), f.q(r), f.dO(r), f.lseT(r), f.dT(r), f.stat(r), f.dk(r), f.dv(r), f.lse(r), f.lse(r)},
						int32(trT), int32(s.tp), int32(s.nH), int32(s.nKV), int32(0), int32(0), scale, float32(0), int32(0), int32(s.hd)); err != nil {
						return err
					}
				}
				return nil
			})
		})
	}
}

// BenchmarkTrainingFamily_Norm measures the RMSNorm forward, backward and weight gradient over the 2048 x 2560 hidden
// state, the gated RMSNorm weight gradient of a DeltaNet layer (32 heads of 128 per token), the bias gradient (column
// sum) and the attention backward's row statistic D = rowsum(dO * O) over 32 heads of 128.
func BenchmarkTrainingFamily_Norm(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const reps, n = 8, trT * trHidden
	tg := [3]uint32{256, 1, 1}
	rows := [3]uint32{trT, 1, 1}
	run := func(name string, step func(e *ewEnv, x, w, inv, dy, y func(r int) backend.DevicePtr) func(r int) error) {
		b.Run(name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			x, w, inv := e.regions(b, 1, n, reps, -2, 2), e.regions(b, 2, trHidden, reps, 0.5, 1.5), e.regions(b, 3, trT, reps, 0.5, 1.5)
			dy, y := e.regions(b, 4, n, reps, -1, 1), e.regions(b, 5, n, reps, 0, 0)
			e.runEager(b, reps, step(e, x, w, inv, dy, y))
		})
	}
	run("rmsnorm_fwd_R2048_D2560", func(e *ewEnv, x, w, inv, _, y func(r int) backend.DevicePtr) func(r int) error {
		return func(r int) error {
			return e.dispatch("rmsnorm_fwd_kernel", rows, tg, []backend.DevicePtr{x(r), w(r), y(r), inv(r)}, int32(trHidden), float32(1e-6), float32(0), int32(1))
		}
	})
	run("rmsnorm_bwd_R2048_D2560", func(e *ewEnv, x, w, inv, dy, y func(r int) backend.DevicePtr) func(r int) error {
		return func(r int) error {
			return e.dispatch("rmsnorm_bwd_kernel", rows, tg, []backend.DevicePtr{x(r), w(r), inv(r), dy(r), y(r)}, int32(trHidden), float32(0), int32(1))
		}
	})
	run("rmsnorm_dw_R2048_D2560", func(e *ewEnv, x, w, inv, dy, _ func(r int) backend.DevicePtr) func(r int) error {
		return func(r int) error {
			return e.dispatch("rmsnorm_dw_kernel", [3]uint32{(trHidden + 255) / 256, 1, 1}, tg, []backend.DevicePtr{x(r), inv(r), dy(r), w(r)}, int32(trT), int32(trHidden))
		}
	})
	b.Run("gated_rmsnorm_dw_G65536_D128", func(b *testing.B) {
		const groups, dim = trT * 32, 128
		e := &ewEnv{bh: bh}
		defer e.free()
		o, z, dy := e.regions(b, 1, groups*dim, reps, -2, 2), e.regions(b, 2, groups*dim, reps, -2, 2), e.regions(b, 3, groups*dim, reps, -1, 1)
		inv, dw := e.regions(b, 4, groups, reps, 0.5, 1.5), e.regions(b, 5, dim, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("gated_rmsnorm_dw_kernel", [3]uint32{(dim + 255) / 256, 1, 1}, tg, []backend.DevicePtr{o(r), z(r), inv(r), dy(r), dw(r)}, int32(groups), int32(dim))
		})
	})
	b.Run("colsum_acc_R2048_C2560", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		dy, g := e.regions(b, 1, n, reps, -1, 1), e.regions(b, 2, trHidden, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("colsum_acc_kernel", [3]uint32{(trHidden + 255) / 256, 1, 1}, tg, []backend.DevicePtr{dy(r), g(r)}, int32(trT), int32(trHidden))
		})
	})
	b.Run("attn_bwd_delta_T2048_nH32_hd128", func(b *testing.B) {
		const nd = trT * 32 * 128
		e := &ewEnv{bh: bh}
		defer e.free()
		dO, o, delta := e.regions(b, 1, nd, reps, -1, 1), e.regions(b, 2, nd, reps, -1, 1), e.regions(b, 3, trT*32, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("attn_bwd_delta_kernel", [3]uint32{trT * 32, 1, 1}, [3]uint32{128, 1, 1}, []backend.DevicePtr{dO(r), o(r), delta(r)}, int32(128))
		})
	})
}

// BenchmarkTrainingFamily_Loss measures the fused LM-head loss and gradient (ce_rows_kernel) over 64 rows of a
// 262144-token vocabulary, with and without Gemma's final-logit softcap of 30.
func BenchmarkTrainingFamily_Loss(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const rows, reps = 64, 4
	for _, capV := range []float32{0, 30} {
		b.Run(fmt.Sprintf("ce_rows_R64_V262144_cap%g", capV), func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			logits := e.regions(b, 1, rows*trVocab, reps, -20, 20)
			tgt := make([]float32, rows)
			for i := range tgt {
				tgt[i] = float32((i * 7919) % trVocab)
			}
			ids, wts := e.alloc(b, tgt), e.regions(b, 2, rows, 1, 1, 1)
			lr, cr := e.regions(b, 3, rows, reps, 0, 0), e.regions(b, 4, rows, reps, 0, 0)
			e.runEager(b, reps, func(r int) error {
				// the gradient overwrites the logits: later ops see gradients, which costs the same
				return e.dispatch("ce_rows_kernel", [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{logits(r), ids, wts(0), lr(r), cr(r)},
					int32(trVocab), capV, float32(1))
			})
		})
	}
}

// BenchmarkTrainingFamily_Optim measures the AdamW update and the gradient-norm partial sums over 16M parameters.
func BenchmarkTrainingFamily_Optim(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const n, reps = 16 << 20, 4
	b.Run("adamw_N16M", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		w, g, m, v := e.regions(b, 1, n, reps, -1, 1), e.regions(b, 2, n, reps, -1, 1), e.regions(b, 3, n, reps, -1, 1), e.regions(b, 4, n, reps, 0, 1)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("adamw_step_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{w(r), g(r), m(r), v(r)},
				int32(n), float32(1e-4), float32(0.9), float32(0.999), float32(1e-8), float32(0.01), float32(0.5), float32(0.3))
		})
	})
	b.Run("sumsq_N16M", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		x, part := e.regions(b, 1, n, reps, -1, 1), e.regions(b, 2, n/1024, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("sumsq_partial_kernel", [3]uint32{n / 1024, 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{x(r), part(r)}, int32(n))
		})
	})
}

// BenchmarkTrainingFamily_Pointwise measures RoPE (Qwen3's 32 heads of 128 over 2048 rows) and the gated MLP
// activation forward and backward at the 2048 x 10240 MLP width.
func BenchmarkTrainingFamily_Pointwise(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const reps = 8
	b.Run("rope_R2048_nH32_hd128", func(b *testing.B) {
		const n = trT * 32 * 128
		e := &ewEnv{bh: bh}
		defer e.free()
		x, y := e.regions(b, 1, n, reps, -1, 1), e.regions(b, 2, n, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("rope_train_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{x(r), y(r)},
				int32(trT), int32(32), int32(128), int32(128), float32(1e6), int32(0), int32(0), int32(0))
		})
	})
	const n = trT * trInter
	b.Run("glu_fwd_N2048x10240", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		g, u, y := e.regions(b, 1, n, reps, -3, 3), e.regions(b, 2, n, reps, -3, 3), e.regions(b, 3, n, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("glu_fwd_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{g(r), u(r), y(r)}, int32(n), int32(2))
		})
	})
	b.Run("glu_bwd_N2048x10240", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		g, u, dy := e.regions(b, 1, n, reps, -3, 3), e.regions(b, 2, n, reps, -3, 3), e.regions(b, 3, n, reps, -1, 1)
		dg, du := e.regions(b, 4, n, reps, 0, 0), e.regions(b, 5, n, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("glu_bwd_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{g(r), u(r), dy(r), dg(r), du(r)}, int32(n), int32(2))
		})
	})
}

// BenchmarkTrainingFamily_LoRA measures the rank-16 adapter products folded into the bf16 operand (lora_t over the
// 2560-wide input, lora_dt over the 10240-wide output gradient) for 2048 rows.
func BenchmarkTrainingFamily_LoRA(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const reps, rank = 4, 16
	grid := [3]uint32{(trT + 63) / 64, 1, 1}
	tg := [3]uint32{128, 1, 1}
	b.Run("lora_t_n1_M2048_K2560_r16", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		ld := trHidden + rank
		x, a, t := e.bf16Regions(b, 1, trT*ld, reps, -1, 1), e.bf16Regions(b, 2, rank*trHidden, reps, -0.1, 0.1), e.regions(b, 3, trT*rank, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("lora_t_n1_kernel", grid, tg, []backend.DevicePtr{x(r), a(r), t(r)}, int32(trT), int32(trHidden), int32(rank), int32(ld))
		})
	})
	b.Run("lora_dt_n1_M2048_K10240_r16", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		ld := trInter + rank
		dy, bt := e.bf16Regions(b, 1, trT*ld, reps, -1, 1), e.bf16Regions(b, 2, rank*trInter, reps, -0.1, 0.1)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("lora_dt_n1_kernel", grid, tg, []backend.DevicePtr{dy(r), bt(r)}, int32(trT), int32(trInter), int32(rank), int32(ld), float32(2))
		})
	})
}

// BenchmarkTrainingFamily_DeltaNet measures the Gated DeltaNet training kernels of a Qwen3.5 linear-attention layer over
// 2048 steps: the delta-rule recurrence forward and backward (32 value heads over 16 key heads of 128, a state
// checkpoint every 16 steps) and the depthwise causal conv (8192 channels, width 4, SiLU) forward and both gradients.
func BenchmarkTrainingFamily_DeltaNet(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const nv, nk, d, every, reps = 32, 16, 128, 16, 1
	nck := (trT + every - 1) / every
	tg := [3]uint32{d, 1, 1}
	grid := [3]uint32{nv, 1, 1}
	b.Run("delta_fwd_T2048_NV32_D128", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		q, k, v := e.regions(b, 1, trT*nk*d, reps, -0.1, 0.1), e.regions(b, 2, trT*nk*d, reps, -0.1, 0.1), e.regions(b, 3, trT*nv*d, reps, -1, 1)
		br, ar := e.regions(b, 4, trT*nv, reps, -1, 1), e.regions(b, 5, trT*nv, reps, -1, 1)
		a, dt := e.regions(b, 6, nv, reps, -1, -0.1), e.regions(b, 7, nv, reps, -1, 1)
		o, ck := e.regions(b, 8, trT*nv*d, reps, 0, 0), e.regions(b, 9, nv*nck*d*d, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("delta_rule_fwd_d128_kernel", grid, tg, []backend.DevicePtr{q(r), k(r), v(r), br(r), ar(r), a(r), dt(r), o(r), ck(r)},
				int32(trT), int32(nv), int32(nk), int32(every))
		})
	})
	b.Run("delta_bwd_T2048_NV32_D128", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		q, k, v := e.regions(b, 1, trT*nk*d, reps, -0.1, 0.1), e.regions(b, 2, trT*nk*d, reps, -0.1, 0.1), e.regions(b, 3, trT*nv*d, reps, -1, 1)
		br, ar := e.regions(b, 4, trT*nv, reps, -1, 1), e.regions(b, 5, trT*nv, reps, -1, 1)
		a, dt := e.regions(b, 6, nv, reps, -1, -0.1), e.regions(b, 7, nv, reps, -1, 1)
		dO, ck := e.regions(b, 8, trT*nv*d, reps, -1, 1), e.regions(b, 9, nv*nck*d*d, reps, -0.1, 0.1)
		sc := e.regions(b, 10, nv*(every+1)*d*d, reps, 0, 0)
		dqh, dkh, dv := e.regions(b, 11, nv*trT*d, reps, 0, 0), e.regions(b, 12, nv*trT*d, reps, 0, 0), e.regions(b, 13, trT*nv*d, reps, 0, 0)
		dbr, dar, da, ddt := e.regions(b, 14, trT*nv, reps, 0, 0), e.regions(b, 15, trT*nv, reps, 0, 0), e.regions(b, 16, nv, reps, 0, 0), e.regions(b, 17, nv, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("delta_rule_bwd_d128_kernel", grid, tg, []backend.DevicePtr{q(r), k(r), v(r), br(r), ar(r), a(r), dt(r), dO(r), ck(r), sc(r),
				dqh(r), dkh(r), dv(r), dbr(r), dar(r), da(r), ddt(r)}, int32(trT), int32(nv), int32(nk), int32(every))
		})
	})
	const c, kw, creps = 8192, 4, 4
	for _, kn := range []string{"causal_conv1d_fwd_kernel", "causal_conv1d_bwd_dx_kernel", "causal_conv1d_bwd_dw_kernel"} {
		b.Run(kn+"_T2048_C8192_K4", func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			x, w, dy := e.regions(b, 1, trT*c, creps, -1, 1), e.regions(b, 2, c*kw, creps, -0.5, 0.5), e.regions(b, 3, trT*c, creps, -1, 1)
			out := e.regions(b, 4, trT*c, creps, 0, 0)
			e.runEager(b, creps, func(r int) error {
				switch kn {
				case "causal_conv1d_fwd_kernel":
					return e.dispatch(kn, trG1(trT*c), [3]uint32{256, 1, 1}, []backend.DevicePtr{x(r), w(r), out(r)}, int32(trT), int32(c), int32(kw), int32(0))
				case "causal_conv1d_bwd_dx_kernel":
					return e.dispatch(kn, trG1(trT*c), [3]uint32{256, 1, 1}, []backend.DevicePtr{x(r), w(r), dy(r), out(r)}, int32(trT), int32(c), int32(kw), int32(0))
				}
				return e.dispatch(kn, trG1(c*kw), [3]uint32{256, 1, 1}, []backend.DevicePtr{x(r), w(r), dy(r), out(r)}, int32(trT), int32(c), int32(kw), int32(0))
			})
		})
	}
}

// BenchmarkTrainingFamily_Operands measures the gemm2 operand preparation of a 2048-token MLP step: the one-pass decode of
// a Q4_K 10240 x 2560 weight to bf16 (dequantize_to_bf16), the conversion of the 2048 x 2560 activation to bf16 with a
// LoRA-padded row stride (cast_f32_bf16_2d) and flat (cast_f32_bf16).
func BenchmarkTrainingFamily_Operands(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const reps = 4
	tg := [3]uint32{256, 1, 1}
	b.Run("dequantize_q4k_N10240_K2560", func(b *testing.B) {
		const n = trInter * trHidden
		e := &ewEnv{bh: bh}
		defer e.free()
		raw := make([]byte, fixtures.Q4KBytes(trInter, trHidden)*reps)
		fixtures.FillPseudoRandomQ4K(raw)
		src, err := bh.D.Alloc(int64(len(raw)))
		require.NoError(b, err)
		e.bufs = append(e.bufs, src)
		require.NoError(b, bh.D.MemcpyH2D(src, raw))
		dst, err := bh.D.Alloc(int64(n) * 2 * reps)
		require.NoError(b, err)
		e.bufs = append(e.bufs, dst)
		per := int64(len(raw) / reps)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("dequantize_to_bf16_kernel", [3]uint32{uint32((n/8 + 255) / 256), 1, 1}, tg,
				[]backend.DevicePtr{src.Offset(int64(r)*per, per), dst.Offset(int64(r)*n*2, n*2)}, uint64(n), int32(12) /* GGML Q4_K */, int32(trHidden), int32(trHidden))
		})
	})
	b.Run("cast_2d_R2048_C2560_ld2576", func(b *testing.B) {
		const ld = trHidden + 16
		e := &ewEnv{bh: bh}
		defer e.free()
		x := e.regions(b, 1, trT*trHidden, reps, -1, 1)
		dst, err := bh.D.Alloc(int64(trT*ld) * 2 * reps)
		require.NoError(b, err)
		e.bufs = append(e.bufs, dst)
		total := trT * ((trHidden + 3) / 4)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("cast_f32_bf16_2d_kernel", [3]uint32{uint32((total + 255) / 256), 1, 1}, tg, []backend.DevicePtr{x(r), dst.Offset(int64(r*trT*ld)*2, int64(trT*ld)*2)},
				int32(1), int32(trT), int32(trHidden), int32(trHidden), int32(ld), uint64(0), uint64(0))
		})
	})
	b.Run("cast_flat_N2048x10240", func(b *testing.B) {
		const n = trT * trInter
		e := &ewEnv{bh: bh}
		defer e.free()
		x := e.regions(b, 1, n, reps, -1, 1)
		dst, err := bh.D.Alloc(int64(n) * 2 * reps)
		require.NoError(b, err)
		e.bufs = append(e.bufs, dst)
		e.runEager(b, reps, func(r int) error {
			return e.dispatch("cast_f32_bf16_kernel", [3]uint32{uint32(min((n+4095)/4096, 65535)), 1, 1}, tg, []backend.DevicePtr{x(r), dst.Offset(int64(r*n)*2, int64(n)*2)}, uint64(n))
		})
	})
}
