package shaders

// Inkling 2 kernel parity: every inkling_* kernel of the GPU backend against the CPU backend's own implementation of
// the same kernel (platform/cpu/math/kernels_inkling.go), which is the one the engine's end-to-end Inkling tests
// already pin to a float64 reference. The CPU kernels had unit tests and the GPU ones had none, so a GPU/CPU
// divergence could only ever show as wrong tokens from a whole model.
//
// Every case runs at one row and at several rows in one dispatch: the multi-row shape is what a prefill tile uses,
// it is the only shape where a row reads another row's input (the short convolution's taps) or shares a history
// with it, and a kernel can be exactly right at one row while being wrong at several.

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

// inklingPair drives one kernel on the harness platform and on the CPU backend.
type inklingPair struct {
	gpu  *harness.Harness
	cgp  *gpuer.Gpuer
	cEng backend.MathEngine
	cCtx backend.DriverContext
}

func newInklingPair(t *testing.T) *inklingPair {
	t.Helper()
	h := harness.New(t)
	cgp, err := gpuer.New(gpuer.PLATFORM_CPU)
	require.NoError(t, err, "CPU backend")
	stream, err := cgp.Driver.CreateStream()
	require.NoError(t, err)
	p := &inklingPair{gpu: h, cgp: cgp, cEng: cgp.Engine, cCtx: backend.DriverContext{Driver: cgp.Driver, Stream: stream}}
	t.Cleanup(func() {
		_ = cgp.Driver.DestroyStream(stream)
		_ = cgp.Close()
		h.Close()
	})
	return p
}

// buf is one kernel argument: floats, ints, or an output of n floats.
type buf struct {
	f   []float32
	i   []int32
	out int
}

func bf(v []float32) buf { return buf{f: v} }
func bi(v []int32) buf   { return buf{i: v} }
func bo(n int) buf       { return buf{out: n} }

func allocOn(t *testing.T, d backend.GPUDriver, b buf) (backend.DevicePtr, int) {
	t.Helper()
	var raw []byte
	n := 0
	switch {
	case b.f != nil:
		raw, n = harness.FloatBytes(b.f), len(b.f)
	case b.i != nil:
		raw = make([]byte, len(b.i)*4)
		for k, v := range b.i {
			u := uint32(v)
			raw[k*4], raw[k*4+1], raw[k*4+2], raw[k*4+3] = byte(u), byte(u>>8), byte(u>>16), byte(u>>24)
		}
		n = len(b.i)
	default:
		raw, n = make([]byte, b.out*4), b.out
	}
	if n == 0 {
		return nil, 0
	}
	p, err := d.Alloc(int64(len(raw)))
	require.NoError(t, err)
	require.NoError(t, d.MemcpyH2D(p, raw))
	t.Cleanup(func() { _ = d.Free(p) })
	return p, n
}

// dispatchAsCompiled launches kernel with its arguments bound the way core/engine/compile binds them: on a driver
// whose command buffers take pointer-argument kernels (ROCm, CUDA) it resolves the _icb twin and passes every scalar
// as a 4-byte device buffer, as the kernels with no eager twin (the split-KV partials and merges) require; elsewhere
// the scalars go by value.
func dispatchAsCompiled(t *testing.T, d backend.GPUDriver, e backend.MathEngine, ctx backend.DriverContext, kernel string,
	grid, tg [3]uint32, ptrs []backend.DevicePtr, args []any) error {
	t.Helper()
	pa, ok := d.(interface{ NeedsPointerArgICBKernels() bool })
	if !ok || !pa.NeedsPointerArgICBKernels() {
		return e.DispatchKernel(ctx, kernel, grid, tg, ptrs, args)
	}
	fn, err := harness.ResolveICBKernel(d, e, kernel)
	require.NoError(t, err)
	all := make([]any, 0, len(ptrs)+len(args))
	for _, p := range ptrs {
		all = append(all, p)
	}
	for _, a := range args {
		var raw [4]byte
		switch v := a.(type) {
		case backend.DevicePtr:
			all = append(all, v)
			continue
		case uint32:
			binary.LittleEndian.PutUint32(raw[:], v)
		case int32:
			binary.LittleEndian.PutUint32(raw[:], uint32(v))
		case float32:
			binary.LittleEndian.PutUint32(raw[:], math.Float32bits(v))
		default:
			return fmt.Errorf("dispatchAsCompiled: unsupported scalar %T", a)
		}
		p, err := d.Alloc(4)
		require.NoError(t, err)
		require.NoError(t, d.MemcpyH2D(p, raw[:]))
		t.Cleanup(func() { _ = d.Free(p) })
		all = append(all, p)
	}
	return d.LaunchKernel(fn, int(grid[0]), int(grid[1]), int(grid[2]), int(tg[0]), int(tg[1]), int(tg[2]), 0, ctx.Stream, all...)
}

// run dispatches kernel on both backends with the same arguments and returns (gpu, cpu) copies of buffer outIdx.
func (p *inklingPair) run(t *testing.T, kernel string, grid, tg [3]uint32, bufs []buf, args []any, outIdx int) ([]float32, []float32) {
	t.Helper()
	exec := func(d backend.GPUDriver, e backend.MathEngine, ctx backend.DriverContext) []float32 {
		ptrs := make([]backend.DevicePtr, len(bufs))
		n := 0
		for i, b := range bufs {
			ptrs[i], _ = allocOn(t, d, b)
			if i == outIdx {
				if b.out > 0 {
					n = b.out
				} else if b.f != nil {
					n = len(b.f)
				}
			}
		}
		ar := make([]any, len(args))
		copy(ar, args)
		for i, a := range ar {
			if b, ok := a.(buf); ok {
				bp, _ := allocOn(t, d, b)
				ar[i] = bp
			}
		}
		require.NoError(t, dispatchAsCompiled(t, d, e, ctx, kernel, grid, tg, ptrs, ar))
		require.NoError(t, d.CommitDeferred(ctx.Stream))
		require.NoError(t, d.SynchronizeDevice())
		raw := make([]byte, n*4)
		require.NoError(t, d.MemcpyD2H(raw, ptrs[outIdx]))
		out := make([]float32, n)
		for k := range out {
			u := uint32(raw[k*4]) | uint32(raw[k*4+1])<<8 | uint32(raw[k*4+2])<<16 | uint32(raw[k*4+3])<<24
			out[k] = math.Float32frombits(u)
		}
		return out
	}
	g := exec(p.gpu.Driver, p.gpu.MathEng, p.gpu.Ctx)
	c := exec(p.cgp.Driver, p.cEng, p.cCtx)
	return g, c
}

func requireClose(t *testing.T, got, want []float32, tol float64) {
	t.Helper()
	require.Equal(t, len(want), len(got))
	worst, at := 0.0, -1
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if rel := d / (1 + math.Abs(float64(want[i]))); rel > worst {
			worst, at = rel, i
		}
	}
	if worst > tol {
		t.Fatalf("GPU and CPU kernels disagree: worst relative difference %.3g at index %d (gpu %v, cpu %v)", worst, at, got[at], want[at])
	}
}

func seqPosRows(rows, rps int) []int32 {
	p := make([]int32, rows)
	for r := range p {
		p[r] = int32(r % rps)
	}
	return p
}

func TestInklingShortConvParity(t *testing.T) {
	p := newInklingPair(t)
	const K = 4
	// real: how many leading rows carry a real position; the rest are padding at a negative position, which is
	// what a prefill tile looks like when the prompt is shorter than the tile (6 real rows of 64, say).
	for _, tc := range []struct{ rows, rps, heads, C, real int }{
		{1, 1, 0, 64, 1}, {1, 1, 8, 64, 1},
		{4, 4, 0, 64, 4}, {4, 4, 8, 64, 4},
		{12, 6, 0, 64, 12}, {12, 6, 8, 64, 12},
		// A padded tile at the real model's K/V width (nKV 8 x head dim 128) and prefill shape.
		{64, 64, 0, 1024, 6}, {64, 64, 0, 1024, 64}, {64, 64, 8, 1024, 6},
		{16, 16, 0, 64, 3}, {16, 8, 0, 64, 5},
	} {
		t.Run(fmt.Sprintf("rows%d_rps%d_heads%d_C%d_real%d", tc.rows, tc.rps, tc.heads, tc.C, tc.real), func(t *testing.T) {
			C := tc.C
			batchB := (tc.rows + tc.rps - 1) / tc.rps
			x := harness.GenerateRandomFloats(1, tc.rows*C, -1, 1)
			w := harness.GenerateRandomFloats(2, C*K, -1, 1)
			hist := harness.GenerateRandomFloats(3, batchB*C*(K-1), -1, 1)
			taps := harness.GenerateRandomFloats(4, max(tc.rows*max(tc.heads, 1)*K, 1), -1, 1)
			pos := make([]int32, tc.rows)
			for r := range pos {
				if r%tc.rps < tc.real {
					pos[r] = int32(r % tc.rps)
				} else {
					pos[r] = -1
				}
			}
			bufs := []buf{bf(x), bf(w), bf(hist), bf(taps), bo(tc.rows * C), bi(pos)}
			args := []any{uint32(tc.rows), uint32(C), uint32(K), uint32(tc.rps), uint32(tc.heads), float32(0.5)}
			g, c := p.run(t, "inkling_short_conv_kernel", [3]uint32{uint32((tc.rows*C + 255) / 256), 1, 1}, [3]uint32{256, 1, 1}, bufs, args, 4)
			requireClose(t, g, c, 1e-5)
		})
	}
}

func TestInklingConvHistoryParity(t *testing.T) {
	p := newInklingPair(t)
	const K = 4
	// real: leading rows at a real position; the rest are padding at a negative one, as in a prefill tile whose
	// prompt is shorter than the tile. Only the last K-1 REAL rows may enter the history.
	for _, tc := range []struct {
		rows, rps, C, real int
		repeatPad          bool
	}{
		{1, 1, 64, 1, false}, {4, 4, 64, 4, false}, {12, 6, 64, 6, false},
		{64, 64, 1024, 20, false}, {64, 64, 1024, 64, false}, {64, 64, 1024, 2, false}, {64, 64, 1024, 0, false},
		{64, 64, 2304, 20, false}, {16, 16, 64, 5, false},
		// The shape a real prefill tile actually has: a padded tail that repeats the last real position.
		{64, 64, 1024, 20, true}, {64, 64, 2304, 20, true}, {64, 64, 1024, 1, true}, {16, 16, 64, 5, true},
		{12, 6, 64, 4, true},
	} {
		t.Run(fmt.Sprintf("rows%d_rps%d_C%d_real%d_rep%v", tc.rows, tc.rps, tc.C, tc.real, tc.repeatPad), func(t *testing.T) {
			C := tc.C
			batchB := (tc.rows + tc.rps - 1) / tc.rps
			x := harness.GenerateRandomFloats(5, tc.rows*C, -1, 1)
			hist := harness.GenerateRandomFloats(6, batchB*C*(K-1), -1, 1)
			pos := make([]int32, tc.rows)
			for r := range pos {
				lr := r % tc.rps
				switch {
				case lr < tc.real:
					pos[r] = int32(lr)
				case tc.repeatPad:
					// The padding convention a real prefill tile uses: the tail holds the last real row again,
					// so its positions REPEAT instead of going negative.
					pos[r] = int32(max(tc.real-1, 0))
				default:
					pos[r] = -1
				}
			}
			bufs := []buf{bf(x), bf(hist), bi(pos)}
			args := []any{uint32(C), uint32(K), uint32(tc.rps), uint32(batchB)}
			g, c := p.run(t, "inkling_conv_history_kernel", [3]uint32{uint32((batchB*C + 255) / 256), 1, 1}, [3]uint32{256, 1, 1}, bufs, args, 1)
			requireClose(t, g, c, 1e-5)
		})
	}
}

func TestInklingDepthMixParity(t *testing.T) {
	p := newInklingPair(t)
	const H = 64
	for _, tc := range []struct{ rows, nBank, nQuery int }{
		{1, 0, 1}, {1, 3, 3}, {5, 0, 1}, {5, 2, 1}, {5, 3, 3}, {17, 4, 4},
	} {
		t.Run(fmt.Sprintf("rows%d_bank%d_q%d", tc.rows, tc.nBank, tc.nQuery), func(t *testing.T) {
			rh := tc.rows * H
			bank := harness.GenerateRandomFloats(7, max(tc.nBank*rh, 1), -1, 1)
			cur := harness.GenerateRandomFloats(8, rh, -1, 1)
			q := harness.GenerateRandomFloats(9, tc.nQuery*H, -1, 1)
			bufs := []buf{bf(bank), bf(cur), bf(q), bo(tc.nQuery * rh)}
			args := []any{uint32(tc.rows), uint32(H), uint32(tc.nBank), uint32(tc.nQuery), uint32(rh), uint32(rh), float32(1e-6)}
			g, c := p.run(t, "inkling_depth_mix_kernel", [3]uint32{uint32(tc.rows), 1, 1}, [3]uint32{256, 1, 1}, bufs, args, 3)
			requireClose(t, g, c, 1e-5)
		})
	}
}

func TestInklingRowClipParity(t *testing.T) {
	p := newInklingPair(t)
	for _, tc := range []struct {
		rows, width, heads int
		flags              uint32
	}{
		{4, 32, 4, 0}, {4, 32, 4, 1}, {4, 32, 4, 4}, {4, 32, 4, 3}, {4, 32, 4, 5},
		{64, 128, 8, 1}, {64, 128, 8, 3}, {64, 16, 8, 1},
		// The real model's K and V clips: 64 prefill rows x 8 KV heads of head dim 128, plain L2 clip for K
		// (flags 0) and the gamma-less RMS norm for V (flags 4).
		{512, 128, 8, 0}, {512, 128, 8, 4},
		{512, 16, 24, 1}, {1536, 128, 24, 1}, {1536, 128, 24, 3},
	} {
		t.Run(fmt.Sprintf("rows%d_w%d_h%d_f%d", tc.rows, tc.width, tc.heads, tc.flags), func(t *testing.T) {
			in := harness.GenerateRandomFloats(10, tc.rows*tc.width, -2, 2)
			sc := harness.GenerateRandomFloats(11, tc.heads*tc.width, -1, 1)
			pos := make([]int32, max(tc.rows/tc.heads, 1))
			for i := range pos {
				pos[i] = int32(i * 37)
			}
			// seqPos is buffer 10, behind the seven constants, so it travels as a trailing argument
			bufs := []buf{bf(in), bo(tc.rows * tc.width), bf(sc)}
			args := []any{uint32(tc.rows), uint32(tc.width), uint32(tc.heads), tc.flags, float32(1.5), float32(0.1), float32(8), bi(pos)}
			g, c := p.run(t, "inkling_row_clip_kernel", [3]uint32{uint32((tc.rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, bufs, args, 1)
			requireClose(t, g, c, 1e-5)
		})
	}
}

func TestInklingLoopPrepParity(t *testing.T) {
	p := newInklingPair(t)
	const H = 64
	for _, rows := range []int{1, 4, 13} {
		t.Run(fmt.Sprintf("rows%d", rows), func(t *testing.T) {
			x := harness.GenerateRandomFloats(12, rows*H, -1, 1)
			m := harness.GenerateRandomFloats(13, rows*H, -1, 1)
			bufs := []buf{bf(x), bf(m), bo(2 * rows * H)}
			args := []any{uint32(rows), uint32(H), float32(1e-6)}
			g, c := p.run(t, "inkling_loop_prep_kernel", [3]uint32{uint32(rows), 1, 1}, [3]uint32{256, 1, 1}, bufs, args, 2)
			requireClose(t, g, c, 1e-5)
		})
	}
}

func TestInklingLoopMixParity(t *testing.T) {
	p := newInklingPair(t)
	for _, n := range []int{64, 256, 1000} {
		t.Run(fmt.Sprintf("n%d", n), func(t *testing.T) {
			x := harness.GenerateRandomFloats(14, n, -1, 1)
			m := harness.GenerateRandomFloats(15, n, -1, 1)
			g0 := harness.GenerateRandomFloats(16, n, -2, 2)
			f0 := harness.GenerateRandomFloats(17, n, -2, 2)
			bufs := []buf{bf(x), bf(m), bf(g0), bf(f0), bo(n)}
			args := []any{uint32(n)}
			g, c := p.run(t, "inkling_loop_mix_kernel", [3]uint32{uint32((n + 255) / 256 * 256), 1, 1}, [3]uint32{256, 1, 1}, bufs, args, 4)
			requireClose(t, g, c, 1e-5)
		})
	}
}

// TestInklingRelBiasAttentionParity pins the Inkling 2 attention pair -- the relative-bias partial pass and the
// per-query-sink merge -- against the CPU backend's own implementation. Both had no test at all, and they are the
// only ops in the Inkling graph that read a multi-row tile's per-row positions while sharing one KV region, which
// is exactly the shape a prefill tile uses.
func TestInklingRelBiasAttentionParity(t *testing.T) {
	p := newInklingPair(t)
	for _, tc := range []struct {
		name                  string
		rows, maxSeq          int
		window, extent        int
		basePos               int
		nHeads, nKV, hd, nRel int
	}{
		{"decode_1row", 1, 32, 0, 8, 5, 4, 2, 32, 8},
		{"prefill_4rows", 4, 32, 0, 8, 0, 4, 2, 32, 8},
		{"prefill_8rows_longspan", 8, 128, 0, 16, 56, 4, 2, 32, 8},
		{"swa_window4_4rows", 4, 32, 4, 4, 0, 4, 2, 32, 8},
		{"prefill_16rows", 16, 128, 0, 16, 0, 4, 2, 32, 8},
		// Inkling 2 Mini's own attention: 24 heads over 8 KV heads of head dim 128, a 16-wide relative vector
		// and an extent of 1024, so the bias applies to every key in range rather than only the nearest few.
		{"real_decode_pos20", 1, 2048, 1024, 1024, 20, 24, 8, 128, 16},
		{"real_decode_pos21", 1, 2048, 1024, 1024, 21, 24, 8, 128, 16},
		{"real_full_pos20", 1, 2048, 0, 1024, 20, 24, 8, 128, 16},
		{"real_prefill_20rows", 20, 2048, 1024, 1024, 0, 24, 8, 128, 16},
		{"real_decode_deep", 1, 2048, 1024, 1024, 700, 24, 8, 128, 16},
	} {
		t.Run(tc.name, func(t *testing.T) {
			nHeads, nKV, hd, nRel := tc.nHeads, tc.nKV, tc.hd, tc.nRel
			rows := tc.rows
			bh := rows * nHeads
			// q / rel / sinks are laid out per (row, head); the KV region is one sequence of maxSeq slots.
			q := harness.GenerateRandomFloats(20, bh*hd, -1, 1)
			kv := harness.GenerateRandomFloats(21, 2*nKV*tc.maxSeq*hd, -1, 1)
			rel := harness.GenerateRandomFloats(22, bh*nRel, -1, 1)
			table := harness.GenerateRandomFloats(23, tc.extent*nRel, -1, 1)
			sinks := harness.GenerateRandomFloats(24, bh, -1, 1)
			kCache := kv[:nKV*tc.maxSeq*hd]
			vCache := kv[nKV*tc.maxSeq*hd:]

			pos := make([]int32, rows)
			for r := range pos {
				pos[r] = int32(tc.basePos + r)
			}
			tokenPos := int32(tc.basePos + rows - 1)
			state := make([]int32, 16)
			state[0] = tokenPos
			state[1] = int32(tc.maxSeq)
			state[13] = int32(rows) // T: rows per sequence of this dispatch
			partials := make([]float32, bh*16*(hd+2))

			// The partial and the merge must agree on the split count, which both derive from their own launch
			// geometry, so they are launched with the same grid and threadgroup size.
			grid, tg := [3]uint32{8, 1, 1}, [3]uint32{64, 1, 1}
			pb := []buf{bf(q), bf(kCache), bf(vCache), bf(partials), bi(state), bf(rel), bf(table)}
			pa := []any{uint32(rows), uint32(nHeads), uint32(nKV), uint32(hd), uint32(tc.window),
				float32(1.0 / 8.0), float32(0), uint32(0), uint32(nRel), uint32(tc.extent), bi(pos)}
			// The split-KV partial records are each backend's own private layout: the CPU splits a span into
			// ceil(span/128) records while the GPU derives its count from the launch geometry, so the records
			// are not comparable between them and only the merged output is. Each backend merges its own.
			gp, cp := p.run(t, "flash_decode_partial_relb_kernel", grid, tg, pb, pa, 3)

			mb := []buf{bf(gp), bo(bh * hd), bi(state), bf(sinks)}
			ma := []any{uint32(rows), uint32(nHeads), uint32(hd), uint32(tc.window)}
			gm, _ := p.run(t, "flash_decode_merge_rsink_kernel", grid, tg, mb, ma, 1)
			mbC := []buf{bf(cp), bo(bh * hd), bi(state), bf(sinks)}
			_, cm := p.run(t, "flash_decode_merge_rsink_kernel", grid, tg, mbC, ma, 1)
			requireClose(t, gm, cm, 1e-4)
		})
	}
}
