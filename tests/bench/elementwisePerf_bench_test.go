package bench

// GPU-time dominated benchmarks of the elementwise, activation and sampling family: one op is a chain of dispatches
// of one kernel (or of the two top-K stages), each over its own memory region, closed by one commit and sync, with
// five warm-up ops before the timer. Grids and threadgroups are the ones the compiler (compileElementwise.go,
// compileNorm.go, compileTensorOps.go) and the Metal math engine (GPUTopKBatch, SampleRound) launch. Shapes: a decode
// step and a 512-row prefill tile of a 2560-wide model with a 10240-wide MLP (Gemma 4 E4B), Qwen3's 32 x 128 attention
// output, and the top-K / device sampler of a 262144 (Gemma) or 151936 (Qwen) token vocabulary. These are what the
// kernel optimisation pass of platform/KERNEL_OPTIMIZATION.md measures with -benchtime 10x.

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// ewEnv holds the buffers of one benchmark case and the scalar arguments uploaded for it.
type ewEnv struct {
	bh   *harness.Raw
	bufs []backend.DevicePtr
}

// alloc uploads v and keeps the buffer for free.
func (e *ewEnv) alloc(b *testing.B, v []float32) backend.DevicePtr {
	p := e.bh.AllocFloats(b, v)
	e.bufs = append(e.bufs, p)
	return p
}

// allocInts uploads v and keeps the buffer for free.
func (e *ewEnv) allocInts(b *testing.B, v []int32) backend.DevicePtr {
	p, err := e.bh.D.Alloc(int64(len(v)) * 4)
	require.NoError(b, err)
	require.NoError(b, e.bh.D.MemcpyH2D(p, harness.IntsBytes(v)))
	e.bufs = append(e.bufs, p)
	return p
}

// u uploads a uint32 scalar argument.
func (e *ewEnv) u(b *testing.B, v uint32) backend.DevicePtr {
	p := fixtures.MkC(b, e.bh, v)
	e.bufs = append(e.bufs, p)
	return p
}

// f uploads a float32 scalar argument.
func (e *ewEnv) f(b *testing.B, v float32) backend.DevicePtr {
	p := fixtures.MkCF(b, e.bh, v)
	e.bufs = append(e.bufs, p)
	return p
}

func (e *ewEnv) free() {
	for _, p := range e.bufs {
		e.bh.D.Free(p)
	}
}

// ewStep is one dispatch of a chain: kernel, grid and threadgroup, and its buffer arguments for rep r.
type ewStep struct {
	kernel   backend.KernelName
	grid, tg [3]uint32
	args     func(r int) []backend.DevicePtr
}

// run encodes reps x steps commands, all separated by barriers, and times the whole chain.
func (e *ewEnv) run(b *testing.B, reps int, steps ...ewStep) {
	b.ReportAllocs()
	icb, err := e.bh.D.NewPlannedCommandBuffer(reps * len(steps))
	require.NoError(b, err)
	fns := make([]backend.Function, len(steps))
	for i, s := range steps {
		fns[i], err = e.bh.ICBKernel(s.kernel)
		require.NoError(b, err)
	}
	for r := 0; r < reps; r++ {
		for i, s := range steps {
			cmd := icb.CommandAtIndex(r*len(steps) + i)
			cmd.SetComputePipelineState(fns[i])
			for j, p := range s.args(r) {
				cmd.SetKernelBuffer(p, 0, j)
			}
			cmd.ConcurrentDispatchThreadgroups(s.grid, s.tg)
			cmd.SetBarrier()
		}
	}
	chain := func() {
		require.NoError(b, e.bh.D.ExecutePlannedBulk(icb, reps*len(steps), e.bh.Ctx.Stream, e.bufs))
		require.NoError(b, e.bh.D.CommitDeferred(e.bh.Ctx.Stream))
		require.NoError(b, e.bh.D.SynchronizeDevice())
	}
	for range 5 {
		chain()
	}
	b.ResetTimer()
	for range b.N {
		chain()
	}
	b.StopTimer()
	b.ReportMetric(b.Elapsed().Seconds()/float64(b.N)/float64(reps)*1e6, "us/rep")
}

// regions returns reps regions of n floats each, filled with values in [lo, hi].
func (e *ewEnv) regions(b *testing.B, seed int64, n, reps int, lo, hi float32) func(r int) backend.DevicePtr {
	p := e.alloc(b, harness.GenerateRandomFloats(seed, n*reps, lo, hi))
	return func(r int) backend.DevicePtr { return p.Offset(int64(r*n)*4, int64(n)*4) }
}

// BenchmarkElementwiseFamily_Elementwise measures the activation and elementwise kernels with the compiler's grids:
// the gated MLP activations at a decode step and a prefill tile (Gemma 4: 10240 wide), the residual add_scaled and
// add at the 2560-wide hidden state, and mul / scale / silu at Qwen3's 32 x 128 attention width.
func BenchmarkElementwiseFamily_Elementwise(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	g1024 := func(n int) [3]uint32 { return [3]uint32{uint32((n + 1023) / 1024), 1, 1} }
	type ewCase struct {
		name   string
		kernel backend.KernelName
		n      int
		reps   int
	}
	var cases []ewCase
	for _, rr := range []struct {
		name       string
		rows, reps int
	}{{"decode", 1, 64}, {"prefill", 512, 4}} {
		for _, k := range []backend.KernelName{backend.KERNEL_SWIGLU, backend.KERNEL_GEGLU} {
			cases = append(cases, ewCase{rr.name + "/" + string(k), k, rr.rows * 10240, rr.reps})
		}
	}
	cases = append(cases,
		ewCase{"prefill/" + string(backend.KERNEL_ADD_SCALED), backend.KERNEL_ADD_SCALED, 512 * 2560, 16},
		ewCase{"prefill/" + string(backend.KERNEL_ADD), backend.KERNEL_ADD, 512 * 2560, 16},
		ewCase{"prefill/" + string(backend.KERNEL_MUL), backend.KERNEL_MUL, 512 * 4096, 8},
		ewCase{"prefill/" + string(backend.KERNEL_SCALE), backend.KERNEL_SCALE, 512 * 4096, 8},
		ewCase{"prefill/" + string(backend.KERNEL_SILU), backend.KERNEL_SILU, 512 * 4096, 8},
	)
	for _, c := range cases {
		b.Run(c.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			x := e.regions(b, 3, c.n, c.reps, -4, 4)
			y := e.regions(b, 4, c.n, c.reps, -4, 4)
			z := e.regions(b, 5, c.n, c.reps, -4, 4)
			cN, cS := e.u(b, uint32(c.n)), e.f(b, 0.5)
			s := ewStep{kernel: c.kernel, grid: g1024(c.n), tg: [3]uint32{1024, 1, 1}}
			switch c.kernel {
			case backend.KERNEL_SWIGLU, backend.KERNEL_GEGLU, backend.KERNEL_MUL:
				s.args = func(r int) []backend.DevicePtr { return []backend.DevicePtr{x(r), y(r), z(r), cN} }
			case backend.KERNEL_ADD:
				s.grid, s.tg = [3]uint32{uint32((c.n + 255) / 256), 1, 1}, [3]uint32{256, 1, 1}
				s.args = func(r int) []backend.DevicePtr { return []backend.DevicePtr{x(r), y(r), z(r), cN} }
			case backend.KERNEL_ADD_SCALED:
				s.args = func(r int) []backend.DevicePtr { return []backend.DevicePtr{x(r), y(r), z(r), cN, cS} }
			case backend.KERNEL_SCALE:
				s.args = func(r int) []backend.DevicePtr { return []backend.DevicePtr{x(r), z(r), cN, cS} }
			case backend.KERNEL_SILU:
				s.grid, s.tg = [3]uint32{uint32(((c.n+3)/4 + 255) / 256), 1, 1}, [3]uint32{256, 1, 1}
				s.args = func(r int) []backend.DevicePtr { return []backend.DevicePtr{x(r), z(r), cN} }
			}
			e.run(b, c.reps, s)
		})
	}
}

// BenchmarkElementwiseFamily_Softmax measures softmax_kernel (one 32-thread threadgroup per row) over 512 rows of
// 1024 columns.
func BenchmarkElementwiseFamily_Softmax(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const rows, cols, reps = 512, 1024, 8
	e := &ewEnv{bh: bh}
	defer e.free()
	x := e.regions(b, 3, rows*cols, reps, -8, 8)
	z := e.regions(b, 5, rows*cols, reps, 0, 0)
	consts := []backend.DevicePtr{e.u(b, rows), e.u(b, cols), e.f(b, 0.125)}
	e.run(b, reps, ewStep{kernel: backend.KERNEL_SOFTMAX, grid: [3]uint32{rows, 1, 1}, tg: [3]uint32{32, 1, 1},
		args: func(r int) []backend.DevicePtr { return append([]backend.DevicePtr{x(r), z(r)}, consts...) }})
}

// topKGroupsFor mirrors the Metal math engine's stage-1 group count (topKGroups, topKCandidates).
func topKGroupsFor(cores, K, vocab int) int {
	g := 16
	for g < 8*cores && g < 128 {
		g <<= 1
	}
	for g > 1 && vocab/g < K {
		g >>= 1
	}
	return g
}

// BenchmarkSamplingFamily_TopK measures the two-stage top-K the decode step runs over the LM head's logits
// (topk_stage1_kernel over G groups per row, then topk_stage2_kernel per row), at K = 256 (sampling) and K = 1
// (greedy), for one row and a batch of 4.
func BenchmarkSamplingFamily_TopK(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, vocab := range []int{262144, 151936} {
		for _, K := range []int{256, 1} {
			for _, rows := range []int{1, 4} {
				b.Run(fmt.Sprintf("V%d_K%d_B%d", vocab, K, rows), func(b *testing.B) {
					const reps = 8
					G := topKGroupsFor(bh.D.CoreCount(), K, vocab)
					nCand := G * K
					e := &ewEnv{bh: bh}
					defer e.free()
					logits := e.regions(b, 7, rows*vocab, reps, -20, 20)
					partV := e.regions(b, 0, rows*nCand, reps, 0, 0)
					partI := e.regions(b, 0, rows*nCand, reps, 0, 0)
					outV := e.regions(b, 0, rows*K, reps, 0, 0)
					outI := e.regions(b, 0, rows*K, reps, 0, 0)
					cV, cK, cG, cN := e.u(b, uint32(vocab)), e.u(b, uint32(K)), e.u(b, uint32(G)), e.u(b, uint32(nCand))
					e.run(b, reps,
						ewStep{kernel: backend.KERNEL_TOPK_STAGE1, grid: [3]uint32{uint32(G), uint32(rows), 1}, tg: [3]uint32{256, 1, 1},
							args: func(r int) []backend.DevicePtr {
								return []backend.DevicePtr{logits(r), partV(r), partI(r), cV, cK, cG}
							}},
						ewStep{kernel: backend.KERNEL_TOPK_STAGE2, grid: [3]uint32{uint32(rows), 1, 1}, tg: [3]uint32{256, 1, 1},
							args: func(r int) []backend.DevicePtr {
								return []backend.DevicePtr{partV(r), partI(r), outV(r), outI(r), cN, cK}
							}})
				})
			}
		}
	}
}

// BenchmarkSamplingFamily_SamplerRound measures sampler_round_kernel (one 256-thread threadgroup per sequence) on
// K = 256 candidates: greedy, sampling with temperature, top-p, min-p and a repetition penalty over a 256-token
// history, for one sequence and 16, and a greedy draft-tree round of 8 slots.
func BenchmarkSamplingFamily_SamplerRound(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const K, histCap, reps = 256, 256, 32
	f := func(v float32) int32 { return int32(math.Float32bits(v)) }
	for _, c := range []struct {
		name    string
		rows, T int
		sample  bool
	}{{"greedy_B1", 1, 1, false}, {"sample_B1", 1, 1, true}, {"sample_B16", 16, 1, true}, {"greedy_tree8_B1", 1, 8, false}} {
		b.Run(c.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			n := c.rows * c.T
			topV := make([]float32, n*K)
			topI := make([]int32, n*K)
			for r := 0; r < n; r++ {
				for j := 0; j < K; j++ {
					topV[r*K+j] = 12 - 0.04*float32(j) - 0.0001*float32(r)
					topI[r*K+j] = int32((j*7919 + r*31) % 262144)
				}
			}
			meta := make([]int32, c.rows*backend.SamplerMetaInts)
			tree := make([]int32, c.rows*2*c.T)
			hist := make([]int32, c.rows*histCap)
			for s := 0; s < c.rows; s++ {
				m := meta[s*backend.SamplerMetaInts:]
				m[backend.SamplerMetaHistLen], m[backend.SamplerMetaPos], m[backend.SamplerMetaKey] = histCap, 1000, int32(s)
				if c.sample {
					m[backend.SamplerMetaTemp], m[backend.SamplerMetaTopP], m[backend.SamplerMetaMinP] = f(0.8), f(0.95), f(0.02)
					m[backend.SamplerMetaRep] = f(1.1)
				}
				m[backend.SamplerMetaNodes] = int32(c.T - 1)
				for i := 0; i < c.T-1; i++ {
					tree[s*2*c.T+i] = topI[(s*c.T+i)*K] // node i: the argmax of its parent slot i, a chain
					tree[s*2*c.T+c.T+i] = int32(i)
				}
				for j := range histCap {
					hist[s*histCap+j] = int32((j * 104729) % 262144)
				}
			}
			dV, dI := e.alloc(b, topV), e.allocInts(b, topI)
			dMeta, dTree, dHist := e.allocInts(b, meta), e.allocInts(b, tree), e.allocInts(b, hist)
			dG, dGI := e.alloc(b, []float32{0}), e.allocInts(b, []int32{-1})
			stride := backend.SamplerOutStride(c.T)
			out := e.regions(b, 0, c.rows*stride, reps, 0, 0)
			consts := []backend.DevicePtr{e.u(b, uint32(c.T)), e.u(b, K), e.u(b, histCap), e.u(b, 1), e.u(b, 12345), e.u(b, 0)}
			e.run(b, reps, ewStep{kernel: backend.KERNEL_SAMPLER_ROUND, grid: [3]uint32{uint32(c.rows), 1, 1}, tg: [3]uint32{256, 1, 1},
				args: func(r int) []backend.DevicePtr {
					return append([]backend.DevicePtr{dV, dI, dMeta, dTree, dHist, dG, dGI, out(r)}, consts...)
				}})
		})
	}
}
