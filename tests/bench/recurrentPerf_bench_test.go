package bench

// GPU-time dominated benchmarks of the recurrent and model-specific family: one op is a chain of dispatches of one
// kernel (or of a kernel pair the compiler emits together), each over its own memory region, closed by one commit and
// sync, with five warm-up ops before the timer. Grids and threadgroups are the compiler's (compileRecurrent.go,
// compileNorm.go's compileL2NormQK, compileSampling.go's compilePLEUpdate). Shapes: the Gated DeltaNet layer of the
// Qwen3.5 hybrid models (32 value heads over 16 key heads, head dim 128, conv kernel 4, conv width 8192) at a decode
// step, a four-sequence batched decode step and a 512-row prefill tile, and Gemma 4 E4B's per-layer-embedding
// projection (42 layers x 256 over hidden 2560, fp32). These are what the kernel optimisation pass of
// platform/KERNEL_OPTIMIZATION.md measures with -benchtime 10x.

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

// Qwen3.5 Gated DeltaNet geometry.
const (
	dnVHeads  = 32
	dnKHeads  = 16
	dnHeadDim = 128
	dnConvK   = 4
	dnConvDim = 2*dnKHeads*dnHeadDim + dnVHeads*dnHeadDim
)

// dnShapes are the decode step, the batched decode step and the prefill tile, with the reps that keep an op GPU-time
// dominated: rep for the recurrence, lightRep for the memory-bound kernels around it.
var dnShapes = []struct {
	name                              string
	batchB, rowsPerSeq, rep, lightRep int
}{{"decode_B1", 1, 1, 64, 64}, {"decode_B4", 4, 1, 32, 64}, {"prefill_T512", 1, 512, 2, 8}}

// dnSeqPos uploads the row positions of batchB sequences of rowsPerSeq rows each, starting at 1024.
func dnSeqPos(b *testing.B, e *ewEnv, batchB, rowsPerSeq int) backend.DevicePtr {
	pos := make([]int32, batchB*rowsPerSeq)
	for i := range pos {
		pos[i] = int32(1024 + i%rowsPerSeq)
	}
	return e.allocInts(b, pos)
}

// BenchmarkRecurrentFamily_GatedDeltaRule measures gated_delta_rule_kernel (batchB*numVHeads threadgroups of headDim
// threads, each walking its sequence's rows).
func BenchmarkRecurrentFamily_GatedDeltaRule(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, s := range dnShapes {
		b.Run(s.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			rows := s.batchB * s.rowsPerSeq
			qk := rows * dnKHeads * dnHeadDim
			vz := rows * dnVHeads * dnHeadDim
			sc := rows * dnVHeads
			// Unit-scale q and k (|x| <= 0.15 over 128 elements) keep the recurrence finite over a prefill tile.
			q := e.regions(b, 1, qk, s.rep, -0.15, 0.15)
			k := e.regions(b, 2, qk, s.rep, -0.15, 0.15)
			v := e.regions(b, 3, vz, s.rep, -1, 1)
			beta := e.regions(b, 4, sc, s.rep, -2, 2)
			alpha := e.regions(b, 5, sc, s.rep, -2, 2)
			z := e.regions(b, 6, vz, s.rep, -2, 2)
			out := e.regions(b, 7, vz, s.rep, 0, 0)
			state := e.regions(b, 8, s.batchB*dnVHeads*dnHeadDim*dnHeadDim, s.rep, -0.1, 0.1)
			normW := e.alloc(b, harness.GenerateRandomFloats(9, dnHeadDim, 0.5, 1.5))
			dtBias := e.alloc(b, harness.GenerateRandomFloats(10, dnVHeads, -1, 1))
			ssmA := e.alloc(b, harness.GenerateRandomFloats(11, dnVHeads, -2, -0.1))
			seqPos := dnSeqPos(b, e, s.batchB, s.rowsPerSeq)
			consts := []backend.DevicePtr{e.u(b, uint32(s.rowsPerSeq)), e.u(b, dnVHeads), e.u(b, dnKHeads), e.u(b, dnHeadDim),
				e.f(b, 1e-6), e.u(b, uint32(s.batchB)), e.u(b, uint32(backend.DELTANET_GATE_SILU))}
			e.run(b, s.rep, ewStep{backend.KERNEL_GATED_DELTA_RULE,
				[3]uint32{uint32(s.batchB * dnVHeads), 1, 1}, [3]uint32{dnHeadDim, 1, 1},
				func(r int) []backend.DevicePtr {
					args := []backend.DevicePtr{state(r), q(r), k(r), v(r), beta(r), alpha(r), z(r), normW, out(r)}
					return append(append(args, consts...), dtBias, ssmA, seqPos)
				}})
		})
	}
}

// BenchmarkRecurrentFamily_CausalConv1D measures causal_conv1d_silu_kernel followed by
// causal_conv1d_update_history_kernel, the pair one OP_CAUSAL_CONV1D_SILU compiles to (256-thread groups, one thread
// per output element, then one per history channel).
func BenchmarkRecurrentFamily_CausalConv1D(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, s := range dnShapes {
		b.Run(s.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			rows := s.batchB * s.rowsPerSeq
			n := rows * dnConvDim
			in := e.regions(b, 1, n, s.lightRep, -1, 1)
			out := e.regions(b, 2, n, s.lightRep, 0, 0)
			hist := e.regions(b, 3, s.batchB*dnConvDim*(dnConvK-1), s.lightRep, -1, 1)
			w := e.alloc(b, harness.GenerateRandomFloats(4, dnConvDim*dnConvK, -0.5, 0.5))
			seqPos := dnSeqPos(b, e, s.batchB, s.rowsPerSeq)
			cRows, cDim, cK, cRps, cB := e.u(b, uint32(rows)), e.u(b, dnConvDim), e.u(b, dnConvK), e.u(b, uint32(s.rowsPerSeq)), e.u(b, uint32(s.batchB))
			g := func(n int) [3]uint32 { return [3]uint32{uint32((n + 255) / 256), 1, 1} }
			e.run(b, s.lightRep,
				ewStep{backend.KERNEL_CAUSAL_CONV1D_SILU, g(n), [3]uint32{256, 1, 1}, func(r int) []backend.DevicePtr {
					return []backend.DevicePtr{in(r), w, hist(r), out(r), seqPos, cRows, cDim, cK, cRps}
				}},
				ewStep{backend.KERNEL_CAUSAL_CONV1D_UPDATE_HISTORY, g(s.batchB * dnConvDim), [3]uint32{256, 1, 1}, func(r int) []backend.DevicePtr {
					return []backend.DevicePtr{in(r), hist(r), cDim, cK, cRps, cB, seqPos}
				}})
		})
	}
}

// BenchmarkRecurrentFamily_QKPrep measures l2norm_qk_kernel over the Q and K heads (min(rows, 1024) groups of 32)
// and deinterleave_qkv_kernel over the conv output (256-thread groups, one thread per element).
func BenchmarkRecurrentFamily_QKPrep(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, s := range dnShapes {
		rows := s.batchB * s.rowsPerSeq
		b.Run(s.name+"/"+string(backend.KERNEL_L2NORM_QK), func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			hr := rows * dnKHeads
			x := e.regions(b, 1, hr*dnHeadDim, s.lightRep, -1, 1)
			consts := []backend.DevicePtr{e.u(b, uint32(rows)), e.u(b, dnKHeads), e.u(b, dnHeadDim), e.f(b, 1e-6)}
			e.run(b, s.lightRep, ewStep{backend.KERNEL_L2NORM_QK, [3]uint32{uint32(min(hr, 1024)), 1, 1}, [3]uint32{32, 1, 1},
				func(r int) []backend.DevicePtr { return append([]backend.DevicePtr{x(r)}, consts...) }})
		})
		b.Run(s.name+"/"+string(backend.KERNEL_DEINTERLEAVE_QKV), func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			n := rows * dnConvDim
			in := e.regions(b, 1, n, s.lightRep, -1, 1)
			out := e.regions(b, 2, n, s.lightRep, 0, 0)
			consts := []backend.DevicePtr{e.u(b, uint32(rows)), e.u(b, dnKHeads*dnHeadDim), e.u(b, dnVHeads*dnHeadDim)}
			e.run(b, s.lightRep, ewStep{backend.KERNEL_DEINTERLEAVE_QKV, [3]uint32{uint32((n + 255) / 256), 1, 1}, [3]uint32{256, 1, 1},
				func(r int) []backend.DevicePtr { return append([]backend.DevicePtr{in(r), out(r)}, consts...) }})
		})
	}
}

// BenchmarkRecurrentFamily_PLEProj measures ple_proj_gemv_kernel (one simdgroup per weight row, ceil(rows/8)
// 256-thread groups) at Gemma 4 E4B's fp32 per-layer-embedding projection: 42 x 256 rows over hidden 2560, 110 MB
// streamed per dispatch (more than the system cache, so one weight serves every rep), for 1 and 4 rows.
func BenchmarkRecurrentFamily_PLEProj(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const layers, pleDim, hidden = 42, 256, 2560
	for _, m := range []int{1, 4} {
		b.Run(map[int]string{1: "M1", 4: "M4"}[m], func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			const reps = 8
			w := e.alloc(b, harness.GenerateRandomFloats(1, layers*pleDim*hidden, -0.05, 0.05))
			in := e.regions(b, 2, m*hidden, reps, -1, 1)
			out := e.regions(b, 3, layers*pleDim*m, reps, 0, 0)
			state := e.allocInts(b, []int32{0, 0, 0, int32(m), 0, 0, 0, 0})
			consts := []backend.DevicePtr{e.u(b, layers), e.u(b, pleDim), e.u(b, hidden), e.f(b, 0.02)}
			b.SetBytes(int64(reps * layers * pleDim * hidden * 4))
			e.run(b, reps, ewStep{backend.KERNEL_PLE_PROJ_GEMV, [3]uint32{(layers*pleDim + 7) / 8, 1, 1}, [3]uint32{256, 1, 1},
				func(r int) []backend.DevicePtr {
					return append([]backend.DevicePtr{in(r), w, out(r), state}, consts...)
				}})
		})
	}
}
