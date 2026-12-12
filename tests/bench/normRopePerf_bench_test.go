package bench

// GPU-time dominated benchmarks of the normalisation, RoPE and Hadamard family: one op is a chain of dispatches of
// one kernel, each over a different activation region (as consecutive layers), closed by one commit and sync, with
// five warm-up ops before the timer. Grids and threadgroups are the compiler's (compileNorm.go, compileAttention.go's
// compileRoPE, compileHadamard.go). Shapes: a decode step (one row) and a 512-row prefill tile of a 2560-wide model
// (Gemma 4 E4B) with Qwen3's attention (32 over 8 heads, head dim 128) and Gemma 4's (8 over 2, head dim 256). These
// are what the kernel optimisation pass of platform/KERNEL_OPTIMIZATION.md measures with -benchtime 10x.

import (
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// normRopeEnv holds reps activation regions of regionFloats floats each (x, y and z, so a kernel with two inputs and
// an output, or in-place, finds its own region per rep), a norm weight, the state block and the per-row positions.
type normRopeEnv struct {
	bh               *harness.Raw
	regionFloats     int64
	dX, dY, dZ, dW   backend.DevicePtr
	dState, dSeqPos  backend.DevicePtr
	dCache           backend.DevicePtr
	consts           map[string]backend.DevicePtr
	reps             int
	resourcesScratch []backend.DevicePtr
}

func newNormRopeEnv(b *testing.B, bh *harness.Raw, regionFloats int64, reps, rows int) *normRopeEnv {
	e := &normRopeEnv{bh: bh, regionFloats: regionFloats, reps: reps, consts: map[string]backend.DevicePtr{}}
	n := int(regionFloats) * reps
	e.dX = bh.AllocFloats(b, harness.GenerateRandomFloats(3, n, -1, 1))
	e.dY = bh.AllocFloats(b, harness.GenerateRandomFloats(4, n, -1, 1))
	e.dZ = bh.AllocFloats(b, harness.GenerateRandomFloats(5, n, -1, 1))
	e.dW = bh.AllocFloats(b, harness.GenerateRandomFloats(6, 8192, -0.5, 0.5))
	sw := make([]uint32, 16)
	sw[0], sw[1], sw[3], sw[13] = uint32(1024+rows-1), 4096, uint32(rows), uint32(rows)
	if rows == 1 {
		sw[3], sw[13] = 1, 1
	}
	e.dState = bh.AllocFloats(b, unsafe.Slice((*float32)(unsafe.Pointer(&sw[0])), len(sw)))
	pos := make([]int32, rows)
	for i := range pos {
		pos[i] = int32(1024 + i)
	}
	var err error
	e.dSeqPos, err = bh.D.Alloc(int64(len(pos)) * 4)
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(e.dSeqPos, harness.IntsBytes(pos)))
	// A K cache of 8 heads x 4096 slots x head dim 256 per rep is more than any shape below writes.
	e.dCache, err = bh.D.Alloc(int64(reps) * 8 * 4096 * 256 * 4)
	require.NoError(b, err)
	return e
}

// u uploads a uint32 scalar argument that free releases.
func (e *normRopeEnv) u(b *testing.B, v uint32) backend.DevicePtr {
	p := fixtures.MkC(b, e.bh, v)
	e.resourcesScratch = append(e.resourcesScratch, p)
	return p
}

// f uploads a float32 scalar argument that free releases.
func (e *normRopeEnv) f(b *testing.B, v float32) backend.DevicePtr {
	p := fixtures.MkCF(b, e.bh, v)
	e.resourcesScratch = append(e.resourcesScratch, p)
	return p
}

// region is rep r's activation region of p.
func (e *normRopeEnv) region(p backend.DevicePtr, r int) backend.DevicePtr {
	return p.Offset(int64(r)*e.regionFloats*4, e.regionFloats*4)
}

// cache is rep r's K/V cache region.
func (e *normRopeEnv) cache(r int) backend.DevicePtr {
	n := int64(8 * 4096 * 256 * 4)
	return e.dCache.Offset(int64(r)*n, n)
}

func (e *normRopeEnv) free() {
	for _, p := range e.resources() {
		e.bh.D.Free(p)
	}
}

func (e *normRopeEnv) resources() []backend.DevicePtr {
	return append([]backend.DevicePtr{e.dX, e.dY, e.dZ, e.dW, e.dState, e.dSeqPos, e.dCache}, e.resourcesScratch...)
}

// run encodes one command per rep with bind, all separated by barriers, and times the whole chain.
func (e *normRopeEnv) run(b *testing.B, kernel backend.KernelName, grid, tg [3]uint32, bind func(cmd backend.PlannedComputeCommand, r int)) {
	b.ReportAllocs()
	fn, err := e.bh.ICBKernel(kernel)
	require.NoError(b, err)
	icb, err := e.bh.D.NewPlannedCommandBuffer(e.reps)
	require.NoError(b, err)
	for r := 0; r < e.reps; r++ {
		cmd := icb.CommandAtIndex(r)
		cmd.SetComputePipelineState(fn)
		bind(cmd, r)
		cmd.ConcurrentDispatchThreadgroups(grid, tg)
		cmd.SetBarrier()
	}
	res := e.resources()
	chain := func() {
		require.NoError(b, e.bh.D.ExecutePlannedBulk(icb, e.reps, e.bh.Ctx.Stream, res))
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
	b.ReportMetric(b.Elapsed().Seconds()/float64(b.N)/float64(e.reps)*1e6, "us/dispatch")
}

// normRopeRows are the decode step and the prefill tile, with the reps that keep an op GPU-time dominated.
var normRopeRows = []struct {
	name       string
	rows, reps int
}{{"decode", 1, 64}, {"prefill", 512, 8}}

// BenchmarkNormFamily_RMSNorm measures rmsnorm_kernel, rmsnorm_add_kernel and add_rmsnorm_kernel at hidden 2560
// (one 256-thread threadgroup per row).
func BenchmarkNormFamily_RMSNorm(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const dim = 2560
	for _, rr := range normRopeRows {
		for _, k := range []backend.KernelName{backend.KERNEL_RMSNORM, backend.KERNEL_RMSNORM_ADD, backend.KERNEL_ADD_RMSNORM} {
			b.Run(rr.name+"/"+string(k), func(b *testing.B) {
				e := newNormRopeEnv(b, bh, int64(rr.rows*dim), rr.reps, rr.rows)
				defer e.free()
				cDim, cType, cEps, cScale := e.u(b, dim), e.u(b, 1), e.f(b, 1e-6), e.f(b, 1)
				grid, tg := [3]uint32{uint32(rr.rows), 1, 1}, [3]uint32{256, 1, 1}
				e.run(b, k, grid, tg, func(cmd backend.PlannedComputeCommand, r int) {
					switch k {
					case backend.KERNEL_RMSNORM:
						for i, p := range []backend.DevicePtr{e.region(e.dX, r), e.dW, e.region(e.dY, r), cDim, cType, cEps} {
							cmd.SetKernelBuffer(p, 0, i)
						}
					case backend.KERNEL_RMSNORM_ADD:
						for i, p := range []backend.DevicePtr{e.region(e.dX, r), e.dW, e.region(e.dY, r), e.region(e.dZ, r), cDim, cType, cEps} {
							cmd.SetKernelBuffer(p, 0, i)
						}
					default:
						for i, p := range []backend.DevicePtr{e.region(e.dX, r), e.region(e.dZ, r), e.region(e.dX, r), e.dW, e.region(e.dY, r), cDim, cType, cEps, cScale} {
							cmd.SetKernelBuffer(p, 0, i)
						}
					}
				})
			})
		}
	}
}

// BenchmarkNormFamily_QKNorm measures qknorm_kernel (per-head norm of Q and K, the compiler's min(nHeads, 1024) groups
// of 32) at Qwen3's decode step and at Gemma 4's 512-row prefill tile (Q only, nHeads = rows * 8, head dim 256), and
// qknorm_kvstore_kernel (Q, K and V with V into the cache, 16 groups) at the decode step.
func BenchmarkNormFamily_QKNorm(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	b.Run("decode/h32kv8_hd128", func(b *testing.B) {
		e := newNormRopeEnv(b, bh, 32*128, 64, 1)
		defer e.free()
		consts := []backend.DevicePtr{e.u(b, 32), e.u(b, 8), e.u(b, 128), e.f(b, 1e-6), e.u(b, 1)}
		e.run(b, backend.KERNEL_QKNORM, [3]uint32{32, 1, 1}, [3]uint32{32, 1, 1}, func(cmd backend.PlannedComputeCommand, r int) {
			for i, p := range append([]backend.DevicePtr{e.region(e.dX, r), e.region(e.dY, r), e.dW, e.dW, nil}, consts...) {
				cmd.SetKernelBuffer(p, 0, i)
			}
		})
	})
	b.Run("prefill/h8_hd256_T512", func(b *testing.B) {
		e := newNormRopeEnv(b, bh, 512*8*256, 8, 512)
		defer e.free()
		consts := []backend.DevicePtr{e.u(b, 512*8), e.u(b, 0), e.u(b, 256), e.f(b, 1e-6), e.u(b, 1)}
		e.run(b, backend.KERNEL_QKNORM, [3]uint32{1024, 1, 1}, [3]uint32{32, 1, 1}, func(cmd backend.PlannedComputeCommand, r int) {
			for i, p := range append([]backend.DevicePtr{e.region(e.dX, r), nil, e.dW, nil, nil}, consts...) {
				cmd.SetKernelBuffer(p, 0, i)
			}
		})
	})
	b.Run("decode_kvstore/h32kv8_hd128", func(b *testing.B) {
		e := newNormRopeEnv(b, bh, 32*128, 64, 1)
		defer e.free()
		consts := []backend.DevicePtr{e.u(b, 32), e.u(b, 8), e.u(b, 128), e.f(b, 1e-6), e.u(b, 1), e.u(b, 0), e.u(b, 0)}
		e.run(b, backend.KERNEL_QKNORM_KVSTORE, [3]uint32{16, 1, 1}, [3]uint32{32, 1, 1}, func(cmd backend.PlannedComputeCommand, r int) {
			for i, p := range append([]backend.DevicePtr{e.region(e.dX, r), e.region(e.dY, r), e.dW, e.dW, e.region(e.dZ, r), e.cache(r), e.dState}, consts...) {
				cmd.SetKernelBuffer(p, 0, i)
			}
		})
	})
}

// BenchmarkNormFamily_RoPE measures rope_pairwise_kernel (neox and adjacent pairs, the compiler's grid of
// nHeads * rotDim / 2 threads in threadgroups of 128) at the decode step, a batched-decode step of 16 rows and the
// 512-row prefill tile, and rope_neox_kvstore_kernel at the decode step, for Qwen3's (32 over 8, head dim 128) and
// Gemma 4's (8 over 2, head dim 256) attention.
func BenchmarkNormFamily_RoPE(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	type ropeShape struct {
		name             string
		nH, nKV, hd      uint32
		rows, reps       int
		mode             uint32
		kvstore          bool
		batchedDecodeBit bool
	}
	shapes := []ropeShape{
		{"decode/neox/h32kv8_hd128", 32, 8, 128, 1, 64, 1, false, false},
		{"decode/neox/h8kv2_hd256", 8, 2, 256, 1, 64, 1, false, false},
		{"decode/pairwise/h32kv8_hd128", 32, 8, 128, 1, 64, 0, false, false},
		{"batched16/neox/h32kv8_hd128", 32, 8, 128, 16, 32, 1, false, true},
		{"prefill/neox/h32kv8_hd128_T512", 32, 8, 128, 512, 8, 1, false, false},
		{"prefill/neox/h8kv2_hd256_T512", 8, 2, 256, 512, 8, 1, false, false},
		{"prefill/pairwise/h32kv8_hd128_T512", 32, 8, 128, 512, 8, 0, false, false},
		{"decode_kvstore/neox/h32kv8_hd128", 32, 8, 128, 1, 64, 1, true, false},
	}
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			e := newNormRopeEnv(b, bh, int64(s.rows)*int64(s.nH*s.hd), s.reps, s.rows)
			defer e.free()
			total := s.nH * s.hd / 2
			grid, tg := [3]uint32{(total + 127) / 128, 1, 1}, [3]uint32{128, 1, 1}
			if s.kvstore {
				consts := []backend.DevicePtr{e.u(b, s.nH), e.u(b, s.nKV), e.u(b, s.hd), e.f(b, 1e6), e.f(b, float32(s.hd)), e.u(b, 0), e.u(b, 0)}
				e.run(b, backend.KERNEL_ROPE_NEOX_KVSTORE, grid, tg, func(cmd backend.PlannedComputeCommand, r int) {
					for i, p := range append([]backend.DevicePtr{e.region(e.dX, r), e.region(e.dY, r), e.cache(r), e.dState}, consts...) {
						cmd.SetKernelBuffer(p, 0, i)
					}
				})
				return
			}
			mode := s.mode
			if s.batchedDecodeBit {
				mode |= 0x100
			}
			consts := []backend.DevicePtr{e.u(b, s.nH), e.u(b, s.nKV), e.u(b, s.hd), e.f(b, 1e6), e.f(b, float32(s.hd)), e.u(b, mode)}
			e.run(b, backend.KERNEL_ROPE_PAIRWISE, grid, tg, func(cmd backend.PlannedComputeCommand, r int) {
				for i, p := range append(append([]backend.DevicePtr{e.region(e.dX, r), e.region(e.dY, r), e.dState}, consts...), e.dSeqPos) {
					cmd.SetKernelBuffer(p, 0, i)
				}
			})
		})
	}
}

// BenchmarkNormFamily_Hadamard measures hadamard_transform_kernel (one 256-thread threadgroup per (block, row)) at the
// 4-bit KV rotation (block 32 over 32 heads of 128) and at Prism's activation rotation widths (block 128 and 1024).
func BenchmarkNormFamily_Hadamard(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, s := range []struct {
		name               string
		rows, width, block uint32
		reps               int
	}{
		{"decode/w4096_b32", 1, 4096, 32, 64},
		{"prefill/w4096_b32_T512", 512, 4096, 32, 8},
		{"decode/w2560_b128", 1, 2560, 128, 64},
		{"prefill/w2560_b128_T512", 512, 2560, 128, 8},
		{"prefill/w4096_b1024_T512", 512, 4096, 1024, 8},
	} {
		b.Run(s.name, func(b *testing.B) {
			e := newNormRopeEnv(b, bh, int64(s.rows*s.width), s.reps, int(s.rows))
			defer e.free()
			signs := bh.AllocFloats(b, harness.GenerateRandomFloats(7, int(s.width), -1, 1))
			e.resourcesScratch = append(e.resourcesScratch, signs)
			consts := []backend.DevicePtr{e.u(b, s.rows), e.u(b, s.width), e.u(b, s.block), e.u(b, 1), e.u(b, 0)}
			grid, tg := [3]uint32{s.width / s.block, s.rows, 1}, [3]uint32{256, 1, 1}
			e.run(b, backend.KERNEL_HADAMARD_TRANSFORM, grid, tg, func(cmd backend.PlannedComputeCommand, r int) {
				for i, p := range append([]backend.DevicePtr{e.region(e.dX, r), e.region(e.dY, r), signs}, consts...) {
					cmd.SetKernelBuffer(p, 0, i)
				}
			})
		})
	}
}
