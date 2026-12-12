package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func BenchmarkKGatedDeltaRule(b *testing.B) {
	c := kdCfg{48, 16, 128, 1}
	r := rand.New(rand.NewSource(1))
	tk := kdMakeTokens(r, c, 1)
	state := kdRand(r, c.nV*c.d*c.d, -0.1, 0.1)
	out := make([]float32, c.nV*c.d)
	args := []any{f32Ptr(state), f32Ptr(tk.q[0]), f32Ptr(tk.k[0]), f32Ptr(tk.v[0]), f32Ptr(tk.beta[0]), f32Ptr(tk.alpha[0]),
		f32Ptr(tk.z[0]), f32Ptr(tk.normW), f32Ptr(out), 1, c.nV, c.nK, c.d, float32(1e-6), 1, 0, f32Ptr(tk.dtBias), f32Ptr(tk.ssmA)}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := callKernel(b, "gated_delta_rule_kernel", [3]uint32{48, 1, 1}, [3]uint32{128, 1, 1}, args...); err != nil {
			b.Fatal(err)
		}
	}
}

func TestKGatedDeltaRule(t *testing.T) {
	t.Run("prefill matches the reference", func(t *testing.T) {
		for _, c := range kdGDRConfigs {
			t.Run(fmt.Sprintf("nV%d_nK%d_d%d_B%d", c.nV, c.nK, c.d, c.B), func(t *testing.T) {
				runGDRPlan(t, c, []int{9}, 2e-4)
			})
		}
	})
	t.Run("decode steps continue the recurrent state", func(t *testing.T) {
		for _, c := range kdGDRConfigs {
			t.Run(fmt.Sprintf("nV%d_nK%d_d%d_B%d", c.nV, c.nK, c.d, c.B), func(t *testing.T) {
				runGDRPlan(t, c, []int{1, 1, 1, 1, 1, 1, 1, 1}, 2e-4)
			})
		}
	})
	t.Run("prefill followed by decode", func(t *testing.T) {
		for _, c := range kdGDRConfigs {
			t.Run(fmt.Sprintf("nV%d_nK%d_d%d_B%d", c.nV, c.nK, c.d, c.B), func(t *testing.T) {
				runGDRPlan(t, c, []int{7, 1, 1, 3, 1, 5}, 2e-4)
			})
		}
	})
	t.Run("result is invariant to how the sequence is chunked", func(t *testing.T) {
		c := kdCfg{6, 3, 16, 2}
		r := rand.New(rand.NewSource(99))
		tk := kdMakeTokens(r, c, 6)
		eA := kdNewGDREnv(t, c, tk)
		eB := kdNewGDREnv(t, c, tk)
		oneShot := kdRunGDRChunk(t, eA, c, tk, 0, 6)
		var stepped [2][]float64
		for s := 0; s < 6; s++ {
			o := kdRunGDRChunk(t, eB, c, tk, s, 1)
			for b := 0; b < 2; b++ {
				stepped[b] = append(stepped[b], o[b]...)
			}
		}
		for b := 0; b < 2; b++ {
			kdClose(t, "oneShot vs stepped", stepped[b], oneShot[b], 1e-5)
		}
		kdClose(t, "state", kdF64(eB.DeltaSt), kdF64(eA.DeltaSt), 1e-5)
	})
	t.Run("padded rows are skipped", func(t *testing.T) {
		c := kdCfg{4, 2, 8, 1}
		const real, pad = 3, 4
		r := rand.New(rand.NewSource(5))
		tk := kdMakeTokens(r, c, real)
		n := real + pad
		ext := func(x []float32, rowElems int) []float32 {
			last := x[len(x)-rowElems:]
			for i := 0; i < pad; i++ {
				x = append(x, last...)
			}
			return x
		}
		q := ext(append([]float32(nil), tk.q[0]...), c.nK*c.d)
		k := ext(append([]float32(nil), tk.k[0]...), c.nK*c.d)
		v := ext(append([]float32(nil), tk.v[0]...), c.nV*c.d)
		be := ext(append([]float32(nil), tk.beta[0]...), c.nV)
		al := ext(append([]float32(nil), tk.alpha[0]...), c.nV)
		z := ext(append([]float32(nil), tk.z[0]...), c.nV*c.d)
		seqPos := make([]int32, n)
		for i := range seqPos {
			seqPos[i] = int32(min(i, real-1))
		}
		state := make([]float32, c.nV*c.d*c.d)
		out := make([]float32, n*c.nV*c.d)
		err := callKernel(t, "gated_delta_rule_kernel", [3]uint32{uint32(c.nV), 1, 1}, [3]uint32{uint32(c.d), 1, 1},
			f32Ptr(state), f32Ptr(q), f32Ptr(k), f32Ptr(v), f32Ptr(be), f32Ptr(al), f32Ptr(z), f32Ptr(tk.normW), f32Ptr(out),
			n, c.nV, c.nK, c.d, float32(1e-6), 1, 0,
			f32Ptr(tk.dtBias), f32Ptr(tk.ssmA), i32Ptr(seqPos))
		require.NoError(t, err)

		st := kdNewState(c)
		want := kdRefGDR(c, tk, 0, real, st)
		kdClose(t, "real rows", kdF64(out[:real*c.nV*c.d]), want, 2e-4)
		rowLen := c.nV * c.d
		for p := real; p < n; p++ {
			require.Equal(t, out[(real-1)*rowLen:real*rowLen], out[p*rowLen:(p+1)*rowLen], "padded row %d must duplicate last real row", p)
		}
		var wantS []float64
		for h := 0; h < c.nV; h++ {
			for i := 0; i < c.d; i++ {
				wantS = append(wantS, st[h][i]...)
			}
		}
		kdClose(t, "state after padding", kdF64(state), wantS, 2e-4)
	})
	t.Run("padded tiles via the compile layer", func(t *testing.T) {
		c := kdCfg{6, 3, 16, 1}
		const real, pad = 5, 3
		n := real + pad
		r := rand.New(rand.NewSource(11))
		tk := kdMakeTokens(r, c, real+1)
		e := kdNewGDREnv(t, c, tk)

		ext := func(x []float32, rowElems int) []float32 {
			x = append([]float32(nil), x[:real*rowElems]...)
			last := x[(real-1)*rowElems:]
			for i := 0; i < pad; i++ {
				x = append(x, last...)
			}
			return x
		}
		q, k := ext(tk.q[0], c.nK*c.d), ext(tk.k[0], c.nK*c.d)
		v, z := ext(tk.v[0], c.nV*c.d), ext(tk.z[0], c.nV*c.d)
		be, al := ext(tk.beta[0], c.nV), ext(tk.alpha[0], c.nV)
		qOff := 0
		kOff := qOff + n*c.nK*c.d
		vOff := kOff + n*c.nK*c.d
		bOff := vOff + n*c.nV*c.d
		aOff := bOff + n*c.nV
		zOff := aOff + n*c.nV
		oOff := zOff + n*c.nV*c.d
		e.Act = make([]float32, oOff+n*c.nV*c.d)
		e.Bufs.ActPool = f32Ptr(e.Act)
		copy(e.Act[qOff:], q)
		copy(e.Act[kOff:], k)
		copy(e.Act[vOff:], v)
		copy(e.Act[bOff:], be)
		copy(e.Act[aOff:], al)
		copy(e.Act[zOff:], z)
		e.SeqPos = make([]int32, n)
		for i := range e.SeqPos {
			e.SeqPos[i] = int32(min(i, real-1))
		}
		e.Bufs.SeqPos = i32Ptr(e.SeqPos)
		e.runPointerArg(func(p *program.ProgramBuilder) *program.ProgramBuilder {
			return p.GatedDeltaRule(0, uint64(qOff), 0, uint64(oOff), 1, n, c.nV, c.nK, c.d, 1e-6, backend.DELTANET_GATE_SILU)
		})

		st := kdNewState(c)
		want := kdRefGDR(c, kdSlice(tk, c, 0, 0, real), 0, real, st)
		rowLen := c.nV * c.d
		kdClose(t, "real rows", kdF64(e.Act[oOff:oOff+real*rowLen]), want, 2e-4)
		for p := real; p < n; p++ {
			require.Equal(t, e.Act[oOff+(real-1)*rowLen:oOff+real*rowLen], e.Act[oOff+p*rowLen:oOff+(p+1)*rowLen])
		}

		sl := kdSlice(tk, c, 0, real, 1)
		copy(e.Act[qOff:], sl.q[0])
		copy(e.Act[qOff+c.nK*c.d:], sl.k[0])
		kOff2 := qOff + c.nK*c.d
		vOff2 := kOff2 + c.nK*c.d
		bOff2 := vOff2 + c.nV*c.d
		aOff2 := bOff2 + c.nV
		zOff2 := aOff2 + c.nV
		oOff2 := zOff2 + c.nV*c.d
		copy(e.Act[vOff2:], sl.v[0])
		copy(e.Act[bOff2:], sl.beta[0])
		copy(e.Act[aOff2:], sl.alpha[0])
		copy(e.Act[zOff2:], sl.z[0])
		e.SeqPos[0] = int32(real)
		e.runPointerArg(func(p *program.ProgramBuilder) *program.ProgramBuilder {
			return p.GatedDeltaRule(0, uint64(qOff), 0, uint64(oOff2), 1, 1, c.nV, c.nK, c.d, 1e-6, backend.DELTANET_GATE_SILU)
		})
		want2 := kdRefGDR(c, sl, 0, 1, st)
		kdClose(t, "decode after padded tile", kdF64(e.Act[oOff2:oOff2+rowLen]), want2, 2e-4)
	})
	t.Run("negative position pad rows are skipped", func(t *testing.T) {
		c := kdCfg{6, 3, 16, 1}
		const real, pad = 5, 3
		n := real + pad
		r := rand.New(rand.NewSource(14))
		tk := kdMakeTokens(r, c, real+1)
		e := kdNewGDREnv(t, c, tk)

		ext := func(x []float32, rowElems int) []float32 {
			x = append([]float32(nil), x[:real*rowElems]...)
			last := x[(real-1)*rowElems:]
			for i := 0; i < pad; i++ {
				x = append(x, last...)
			}
			return x
		}
		q, k := ext(tk.q[0], c.nK*c.d), ext(tk.k[0], c.nK*c.d)
		v, z := ext(tk.v[0], c.nV*c.d), ext(tk.z[0], c.nV*c.d)
		be, al := ext(tk.beta[0], c.nV), ext(tk.alpha[0], c.nV)
		qOff := 0
		kOff := qOff + n*c.nK*c.d
		vOff := kOff + n*c.nK*c.d
		bOff := vOff + n*c.nV*c.d
		aOff := bOff + n*c.nV
		zOff := aOff + n*c.nV
		oOff := zOff + n*c.nV*c.d
		e.Act = make([]float32, oOff+n*c.nV*c.d)
		e.Bufs.ActPool = f32Ptr(e.Act)
		copy(e.Act[qOff:], q)
		copy(e.Act[kOff:], k)
		copy(e.Act[vOff:], v)
		copy(e.Act[bOff:], be)
		copy(e.Act[aOff:], al)
		copy(e.Act[zOff:], z)
		e.SeqPos = make([]int32, n)
		for i := range e.SeqPos {
			e.SeqPos[i] = int32(i)
			if i >= real {
				e.SeqPos[i] = -1
			}
		}
		e.Bufs.SeqPos = i32Ptr(e.SeqPos)
		e.runPointerArg(func(p *program.ProgramBuilder) *program.ProgramBuilder {
			return p.GatedDeltaRule(0, uint64(qOff), 0, uint64(oOff), 1, n, c.nV, c.nK, c.d, 1e-6, backend.DELTANET_GATE_SILU)
		})

		st := kdNewState(c)
		want := kdRefGDR(c, kdSlice(tk, c, 0, 0, real), 0, real, st)
		rowLen := c.nV * c.d
		kdClose(t, "real rows", kdF64(e.Act[oOff:oOff+real*rowLen]), want, 2e-4)
		for i := real * rowLen; i < n*rowLen; i++ {
			require.Zero(t, e.Act[oOff+i], "a padding row produces nothing")
		}
	})
	const name = "gated_delta_rule_kernel"
	call := func(t *testing.T, bufs map[int]int, rps, nV, nK, d int32) error {
		t.Helper()
		args := make([]any, 18)
		for i := range args {
			n := 1
			if v, ok := bufs[i]; ok {
				n = v
			}
			args[i] = tinyBuf(n)
		}
		args[9], args[10], args[11], args[12] = rps, nV, nK, d
		args[13], args[14], args[15] = float32(1e-6), int32(1), int32(backend.DELTANET_GATE_SILU)
		return callKernel(t, name, g1x1, g1x1, args...)
	}
	t.Run("non-positive dimensions are rejected", func(t *testing.T) {
		err := call(t, nil, 1, 0, 1, 1)
		assert.ErrorContains(t, err, "bad dims")
		err = call(t, nil, 1, 1, 0, 1)
		assert.ErrorContains(t, err, "bad dims")
		err = call(t, nil, 1, 1, 1, 0)
		assert.ErrorContains(t, err, "bad dims")
	})
	t.Run("every buffer is size checked", func(t *testing.T) {
		// nV=1, nK=1, d=2, rps=2 (rows=2): state 4, q 4, k 4, v 4, beta 2, alpha 2, z 4, normW 2, out 4
		ok := map[int]int{0: 4, 1: 4, 2: 4, 3: 4, 4: 2, 5: 2, 6: 4, 7: 2, 8: 4, 16: 1, 17: 1}
		names := map[int]string{0: "state", 1: "q", 2: "k", 3: "v", 4: "betaRaw", 5: "alphaRaw", 6: "z", 7: "normWeight", 8: "out"}
		require.NoError(t, call(t, ok, 2, 1, 1, 2))
		for idx, what := range names {
			bad := map[int]int{}
			for k, v := range ok {
				bad[k] = v
			}
			bad[idx] = 1
			err := call(t, bad, 2, 1, 1, 2)
			assert.ErrorContains(t, err, what, "buffer %d", idx)
		}
	})
	t.Run("zero state and zero inputs produce zero output", func(t *testing.T) {
		out := f32Ptr([]float32{5, 5})
		args := []any{
			f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 2)),
			f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 2)), f32Ptr([]float32{1, 1}), out,
			int32(1), int32(1), int32(1), int32(2), float32(1e-6), int32(1), int32(backend.DELTANET_GATE_SILU),
			f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 1)),
		}
		require.NoError(t, callKernel(t, name, g1x1, g1x1, args...))
		assert.Equal(t, []float32{0, 0}, toFloat32Slice(out))
	})
	t.Run("missing arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, g1x1, g1x1, tinyBuf(2)))
	})
	t.Run("the sigmoid gate is the silu gate divided by z", func(t *testing.T) {
		// silu(z) = z * sigmoid(z), so the sigmoid-gated output times z is the reference-checked silu-gated output.
		c := kdCfg{4, 2, 8, 1}
		r := rand.New(rand.NewSource(17))
		tk := kdMakeTokens(r, c, 3)
		run := func(gate backend.DeltaNetGate) []float32 {
			state := make([]float32, c.nV*c.d*c.d)
			out := make([]float32, 3*c.nV*c.d)
			require.NoError(t, callKernel(t, name, [3]uint32{uint32(c.nV), 1, 1}, [3]uint32{uint32(c.d), 1, 1},
				f32Ptr(state), f32Ptr(tk.q[0]), f32Ptr(tk.k[0]), f32Ptr(tk.v[0]), f32Ptr(tk.beta[0]), f32Ptr(tk.alpha[0]),
				f32Ptr(tk.z[0]), f32Ptr(tk.normW), f32Ptr(out), 3, c.nV, c.nK, c.d, float32(1e-6), 1, int32(gate),
				f32Ptr(tk.dtBias), f32Ptr(tk.ssmA)))
			return out
		}
		silu, sig := run(backend.DELTANET_GATE_SILU), run(backend.DELTANET_GATE_SIGMOID)
		for i := range silu {
			assert.InDelta(t, silu[i], sig[i]*tk.z[0][i], 1e-5, "element %d", i)
		}
		assert.NotEqual(t, silu, sig)
	})
}

func TestKL2NormQK(t *testing.T) {
	t.Run("matches the reference", func(t *testing.T) {
		for _, tc := range []struct{ seq, nh, hd int }{{1, 16, 128}, {5, 4, 8}, {17, 16, 128}, {3, 2, 100}, {64, 16, 128}} {
			t.Run(fmt.Sprintf("s%d_h%d_d%d", tc.seq, tc.nh, tc.hd), func(t *testing.T) {
				r := rand.New(rand.NewSource(int64(tc.seq*tc.hd + 1)))
				n := tc.seq * tc.nh * tc.hd
				x := kdRand(r, n, -3, 3)
				e := newKEnvNoSeq(t, n, 0, 0)
				copy(e.Act, x)
				const eps = float32(1e-6)
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.L2NormQK(0, tc.seq, tc.nh, tc.hd, eps)
				})
				want := make([]float64, n)
				for row := 0; row < tc.seq*tc.nh; row++ {
					var ss float64
					for i := 0; i < tc.hd; i++ {
						ss += float64(x[row*tc.hd+i]) * float64(x[row*tc.hd+i])
					}
					inv := 1 / math.Sqrt(ss+float64(eps))
					for i := 0; i < tc.hd; i++ {
						want[row*tc.hd+i] = float64(x[row*tc.hd+i]) * inv
					}
				}
				kdClose(t, "l2norm", kdF64(e.Act[:n]), want, 1e-5)
			})
		}
	})
	const name = "l2norm_qk_kernel"
	t.Run("rows are scaled to unit length", func(t *testing.T) {
		qk := f32Ptr([]float32{3, 4, 0, 2})
		require.NoError(t, callKernel(t, name, g1x1, g1x1, qk, int32(2), int32(1), int32(2), float32(0)))
		got := toFloat32Slice(qk)
		assert.InDelta(t, 0.6, float64(got[0]), 1e-6)
		assert.InDelta(t, 0.8, float64(got[1]), 1e-6)
		assert.InDelta(t, 0.0, float64(got[2]), 1e-6)
		assert.InDelta(t, 1.0, float64(got[3]), 1e-6)
	})
	t.Run("zero rows stay finite thanks to eps", func(t *testing.T) {
		qk := f32Ptr([]float32{0, 0})
		require.NoError(t, callKernel(t, name, g1x1, g1x1, qk, int32(1), int32(1), int32(2), float32(1e-6)))
		assert.Equal(t, []float32{0, 0}, toFloat32Slice(qk))
	})
	t.Run("eps shrinks the result", func(t *testing.T) {
		qk := f32Ptr([]float32{1, 0})
		require.NoError(t, callKernel(t, name, g1x1, g1x1, qk, int32(1), int32(1), int32(2), float32(3)))
		assert.InDelta(t, 0.5, float64(toFloat32Slice(qk)[0]), 1e-6)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		err := callKernel(t, name, g1x1, g1x1, f32Ptr(make([]float32, 2)), int32(2), int32(1), int32(2), float32(0))
		assert.ErrorContains(t, err, "l2norm_qk: qk has 2")
	})
	t.Run("missing arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, g1x1, g1x1, tinyBuf(2)))
	})

}

func TestKDeinterleaveHalves(t *testing.T) {
	t.Run("matches the reference", func(t *testing.T) {
		for _, tc := range []struct{ seq, nh, hd int }{{1, 24, 256}, {7, 3, 5}, {33, 8, 64}} {
			t.Run(fmt.Sprintf("s%d_h%d_d%d", tc.seq, tc.nh, tc.hd), func(t *testing.T) {
				r := rand.New(rand.NewSource(3))
				tot := tc.seq * tc.nh * tc.hd
				in := kdRand(r, 2*tot, -1, 1)
				e := newKEnvNoSeq(t, 4*tot, 0, 0)
				copy(e.Act, in)
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.DeinterleaveHalves(0, uint64(2*tot), uint64(3*tot), tc.seq, tc.nh, tc.hd)
				})
				for row := 0; row < tc.seq; row++ {
					for h := 0; h < tc.nh; h++ {
						for d := 0; d < tc.hd; d++ {
							base := (row*tc.nh + h) * 2 * tc.hd
							o := (row*tc.nh+h)*tc.hd + d
							require.Equal(t, in[base+d], e.Act[2*tot+o])
							require.Equal(t, in[base+tc.hd+d], e.Act[3*tot+o])
						}
					}
				}
			})
		}
	})
	const name = "deinterleave_halves_kernel"
	t.Run("splits each row into its two halves", func(t *testing.T) {
		outA, outB := tinyBuf(2), tinyBuf(2)
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr([]float32{1, 2, 3, 4}), outA, outB, int32(1), int32(1), int32(2)))
		assert.Equal(t, []float32{1, 2}, toFloat32Slice(outA)[:2])
		assert.Equal(t, []float32{3, 4}, toFloat32Slice(outB)[:2])
	})
	t.Run("rows and heads are flattened", func(t *testing.T) {
		outA, outB := tinyBuf(4), tinyBuf(4)
		in := []float32{1, 2, 3, 4, 5, 6, 7, 8}
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr(in), outA, outB, int32(2), int32(1), int32(2)))
		assert.Equal(t, []float32{1, 2, 5, 6}, toFloat32Slice(outA)[:4])
		assert.Equal(t, []float32{3, 4, 7, 8}, toFloat32Slice(outB)[:4])
	})
	t.Run("missing scalar arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, g1x1, g1x1, tinyBuf(4), tinyBuf(2), tinyBuf(2)))
	})
	t.Run("short input errors", func(t *testing.T) {
		err := callKernel(t, name, g1x1, g1x1, f32Ptr(make([]float32, 2)), tinyBuf(2), tinyBuf(2), int32(1), int32(1), int32(2))
		assert.ErrorContains(t, err, "deinterleave_halves: in has 2")
	})
	t.Run("short outputs error", func(t *testing.T) {
		in := f32Ptr(make([]float32, 4))
		assert.ErrorContains(t, callKernel(t, name, g1x1, g1x1, in, f32Ptr(make([]float32, 1)), tinyBuf(2), int32(1), int32(1), int32(2)), "outA")
		assert.ErrorContains(t, callKernel(t, name, g1x1, g1x1, in, tinyBuf(2), f32Ptr(make([]float32, 1)), int32(1), int32(1), int32(2)), "outB")
	})

}

func TestKDeinterleaveQKV(t *testing.T) {
	t.Run("matches the reference", func(t *testing.T) {
		for _, tc := range []struct{ rows, key, val int }{{1, 2048, 6144}, {5, 8, 16}, {9, 32, 96}} {
			t.Run(fmt.Sprintf("r%d_k%d_v%d", tc.rows, tc.key, tc.val), func(t *testing.T) {
				r := rand.New(rand.NewSource(4))
				cd := 2*tc.key + tc.val
				tot := tc.rows * cd
				in := kdRand(r, tot, -1, 1)
				e := newKEnvNoSeq(t, 2*tot, 0, 0)
				copy(e.Act, in)
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.DeinterleaveQKV(0, uint64(tot), tc.rows, tc.key, tc.val)
				})
				out := e.Act[tot : 2*tot]
				kB := tc.rows * tc.key
				vB := 2 * kB
				for row := 0; row < tc.rows; row++ {
					for c := 0; c < cd; c++ {
						var got float32
						switch {
						case c < tc.key:
							got = out[row*tc.key+c]
						case c < 2*tc.key:
							got = out[kB+row*tc.key+c-tc.key]
						default:
							got = out[vB+row*tc.val+c-2*tc.key]
						}
						require.Equal(t, in[row*cd+c], got)
					}
				}
			})
		}
	})
	const name = "deinterleave_qkv_kernel"
	t.Run("groups q, k and v planes across rows", func(t *testing.T) {
		out := tinyBuf(6)
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr([]float32{1, 2, 3, 4, 5, 6}), out, int32(2), int32(1), int32(1)))
		assert.Equal(t, []float32{1, 4, 2, 5, 3, 6}, toFloat32Slice(out)[:6])
	})
	t.Run("value width may differ from key width", func(t *testing.T) {
		out := tinyBuf(8)
		in := []float32{1, 2, 3, 4, 5, 6, 7, 8} // two rows: q(1) k(1) v(2)
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr(in), out, int32(2), int32(1), int32(2)))
		assert.Equal(t, []float32{1, 5, 2, 6, 3, 4, 7, 8}, toFloat32Slice(out)[:8])
	})
	t.Run("missing scalar arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, g1x1, g1x1, tinyBuf(4), tinyBuf(4)))
	})
	t.Run("short buffers error", func(t *testing.T) {
		err := callKernel(t, name, g1x1, g1x1, f32Ptr(make([]float32, 2)), tinyBuf(8), int32(2), int32(1), int32(1))
		assert.ErrorContains(t, err, "deinterleave_qkv: in has 2")
		err = callKernel(t, name, g1x1, g1x1, tinyBuf(8), f32Ptr(make([]float32, 2)), int32(2), int32(1), int32(1))
		assert.ErrorContains(t, err, "out has 2")
	})

}

func TestKCausalConv1DSiLU(t *testing.T) {
	t.Run("prefill matches the reference", func(t *testing.T) {
		for _, c := range []kdConvCfg{{1, 16, 4}, {2, 40, 4}, {1, 10240, 4}, {3, 7, 3}, {2, 9, 2}, {2, 8, 10}} {
			t.Run(fmt.Sprintf("B%d_c%d_k%d", c.B, c.convDim, c.ks), func(t *testing.T) {
				runConvPlan(t, c, []int{9})
			})
		}
	})
	t.Run("decode steps continue the history", func(t *testing.T) {
		for _, c := range []kdConvCfg{{1, 16, 4}, {2, 40, 4}, {1, 10240, 4}} {
			t.Run(fmt.Sprintf("B%d_c%d_k%d", c.B, c.convDim, c.ks), func(t *testing.T) {
				runConvPlan(t, c, []int{1, 1, 1, 1, 1, 1})
			})
		}
	})
	t.Run("prefill followed by decode", func(t *testing.T) {
		for _, c := range []kdConvCfg{{1, 16, 4}, {2, 40, 4}, {1, 10240, 4}, {2, 8, 10}} {
			t.Run(fmt.Sprintf("B%d_c%d_k%d", c.B, c.convDim, c.ks), func(t *testing.T) {
				runConvPlan(t, c, []int{6, 1, 1, 2, 1, 5, 1})
			})
		}
	})
	t.Run("ragged tile padding", func(t *testing.T) {
		const convDim, ks = 12, 4
		r := rand.New(rand.NewSource(8))
		w := kdRand(r, convDim*ks, -1, 1)
		first, second := 6, 5
		pad := 3
		x := kdRand(r, (first+second)*convDim, -2, 2)
		want := kdRefConv(x, w, first+second, convDim, ks)

		hist := make([]float32, convDim*(ks-1))
		grid, blk := [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1}
		dispatch := func(rowsIn []float32, seqPos []int32, rows int) []float32 {
			out := make([]float32, rows*convDim)
			require.NoError(t, callKernel(t, "causal_conv1d_silu_kernel", grid, blk,
				f32Ptr(rowsIn), f32Ptr(w), f32Ptr(hist), f32Ptr(out), i32Ptr(seqPos),
				rows, convDim, ks, rows))
			require.NoError(t, callKernel(t, "causal_conv1d_update_history_kernel", grid, blk,
				f32Ptr(rowsIn), f32Ptr(hist), convDim, ks, rows, 1, i32Ptr(seqPos)))
			return out
		}

		sp1 := make([]int32, first)
		for i := range sp1 {
			sp1[i] = int32(i)
		}
		out1 := dispatch(x[:first*convDim], sp1, first)
		kdClose(t, "tile1", kdF64(out1), want[:first*convDim], 1e-5)

		rows2 := second + pad
		in2 := make([]float32, 0, rows2*convDim)
		in2 = append(in2, x[first*convDim:]...)
		last := x[(first+second-1)*convDim:]
		for i := 0; i < pad; i++ {
			in2 = append(in2, last...)
		}
		sp2 := make([]int32, rows2)
		for i := range sp2 {
			sp2[i] = int32(first + min(i, second-1))
		}
		out2 := dispatch(in2, sp2, rows2)
		kdClose(t, "tile2 real rows", kdF64(out2[:second*convDim]), want[first*convDim:], 1e-5)

		total := first + second
		for c := 0; c < convDim; c++ {
			for j := 0; j < ks-1; j++ {
				require.Equal(t, x[(total-(ks-1)+j)*convDim+c], hist[c*(ks-1)+j], "hist c=%d j=%d", c, j)
			}
		}

		x3 := kdRand(r, convDim, -2, 2)
		all := append(append([]float32(nil), x...), x3...)
		want3 := kdRefConv(all, w, total+1, convDim, ks)[total*convDim:]
		out3 := dispatch(x3, []int32{int32(total)}, 1)
		kdClose(t, "decode after padded tile", kdF64(out3), want3, 1e-5)
	})
	t.Run("padded tiles via the compile layer", func(t *testing.T) {
		const convDim, ks = 40, 4
		first, second, pad := 6, 5, 4
		r := rand.New(rand.NewSource(12))
		w := kdRand(r, convDim*ks, -1, 1)
		x := kdRand(r, (first+second+1)*convDim, -2, 2)
		want := kdRefConv(x, w, first+second+1, convDim, ks)

		e := newKEnvNoSeq(t, 16, convDim*ks*4, 0)
		e.ConvHis = make([]float32, convDim*(ks-1))
		e.Bufs.DeltaNetConvHistory = f32Ptr(e.ConvHis)
		copy(unsafe.Slice((*float32)(unsafe.Pointer(&e.W[0])), len(e.W)/4), w)

		tile := func(rowsIn []float32, seqPos []int32, rows int) []float32 {
			e.Act = make([]float32, 2*rows*convDim)
			e.Bufs.ActPool = f32Ptr(e.Act)
			copy(e.Act, rowsIn)
			e.SeqPos = seqPos
			e.Bufs.SeqPos = i32Ptr(e.SeqPos)
			e.runPointerArg(func(p *program.ProgramBuilder) *program.ProgramBuilder {
				return p.CausalConv1DSiLU(0, 0, 0, uint64(rows*convDim), rows, convDim, ks, rows)
			})
			return e.Act[rows*convDim:]
		}
		sp1 := make([]int32, first)
		for i := range sp1 {
			sp1[i] = int32(i)
		}
		out1 := tile(x[:first*convDim], sp1, first)
		kdClose(t, "tile1", kdF64(out1), want[:first*convDim], 1e-5)

		rows2 := second + pad
		in2 := append([]float32(nil), x[first*convDim:(first+second)*convDim]...)
		for i := 0; i < pad; i++ {
			in2 = append(in2, x[(first+second-1)*convDim:(first+second)*convDim]...)
		}
		sp2 := make([]int32, rows2)
		for i := range sp2 {
			sp2[i] = int32(first + min(i, second-1))
		}
		out2 := tile(in2, sp2, rows2)
		kdClose(t, "tile2 real rows", kdF64(out2[:second*convDim]), want[first*convDim:(first+second)*convDim], 1e-5)

		total := first + second
		for c := 0; c < convDim; c++ {
			for j := 0; j < ks-1; j++ {
				require.Equal(t, x[(total-(ks-1)+j)*convDim+c], e.ConvHis[c*(ks-1)+j])
			}
		}
		out3 := tile(x[total*convDim:(total+1)*convDim], []int32{int32(total)}, 1)
		kdClose(t, "decode after padded tile", kdF64(out3), want[total*convDim:], 1e-5)
	})
	t.Run("negative position pad rows are skipped", func(t *testing.T) {
		const convDim, ks = 40, 4
		first, second, pad := 6, 5, 4
		r := rand.New(rand.NewSource(13))
		w := kdRand(r, convDim*ks, -1, 1)
		x := kdRand(r, (first+second+1)*convDim, -2, 2)
		want := kdRefConv(x, w, first+second+1, convDim, ks)

		e := newKEnvNoSeq(t, 16, convDim*ks*4, 0)
		e.ConvHis = make([]float32, convDim*(ks-1))
		e.Bufs.DeltaNetConvHistory = f32Ptr(e.ConvHis)
		copy(unsafe.Slice((*float32)(unsafe.Pointer(&e.W[0])), len(e.W)/4), w)

		tile := func(rowsIn []float32, seqPos []int32, rows int) []float32 {
			e.Act = make([]float32, 2*rows*convDim)
			e.Bufs.ActPool = f32Ptr(e.Act)
			copy(e.Act, rowsIn)
			e.SeqPos = seqPos
			e.Bufs.SeqPos = i32Ptr(e.SeqPos)
			e.runPointerArg(func(p *program.ProgramBuilder) *program.ProgramBuilder {
				return p.CausalConv1DSiLU(0, 0, 0, uint64(rows*convDim), rows, convDim, ks, rows)
			})
			return e.Act[rows*convDim:]
		}
		sp1 := make([]int32, first)
		for i := range sp1 {
			sp1[i] = int32(i)
		}
		out1 := tile(x[:first*convDim], sp1, first)
		kdClose(t, "tile1", kdF64(out1), want[:first*convDim], 1e-5)

		rows2 := second + pad
		in2 := append([]float32(nil), x[first*convDim:(first+second)*convDim]...)
		for i := 0; i < pad; i++ {
			in2 = append(in2, x[(first+second-1)*convDim:(first+second)*convDim]...)
		}
		sp2 := make([]int32, rows2)
		for i := range sp2 {
			sp2[i] = -1
			if i < second {
				sp2[i] = int32(first + i)
			}
		}
		out2 := tile(in2, sp2, rows2)
		kdClose(t, "tile2 real rows", kdF64(out2[:second*convDim]), want[first*convDim:(first+second)*convDim], 1e-5)
		for i := second * convDim; i < rows2*convDim; i++ {
			require.Zero(t, out2[i], "a padding row produces nothing")
		}

		total := first + second
		for c := 0; c < convDim; c++ {
			for j := 0; j < ks-1; j++ {
				require.Equal(t, x[(total-(ks-1)+j)*convDim+c], e.ConvHis[c*(ks-1)+j])
			}
		}

		// A tile of nothing but padding leaves the history alone.
		before := append([]float32(nil), e.ConvHis...)
		tile(in2[:3*convDim], []int32{-1, -1, -1}, 3)
		require.Equal(t, before, e.ConvHis)

		out3 := tile(x[total*convDim:(total+1)*convDim], []int32{int32(total)}, 1)
		kdClose(t, "decode after the padded tiles", kdF64(out3), want[total*convDim:], 1e-5)
	})
	const name = "causal_conv1d_silu_kernel"
	silu := func(x float64) float64 { return x / (1 + math.Exp(-x)) }
	run := func(pos int32, x, h, w0, w1 float32) []float32 {
		out := tinyBuf(1)
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr([]float32{x}), f32Ptr([]float32{w0, w1}), f32Ptr([]float32{h}), out, i32Ptr([]int32{pos}),
			int32(1), int32(1), int32(2), int32(1)))
		return toFloat32Slice(out)[:1]
	}
	t.Run("first position sees only the current input", func(t *testing.T) {
		got := run(0, 2, 5, 3, 0.5)
		assert.InDelta(t, silu(0.5*2), float64(got[0]), 1e-5)
	})
	t.Run("later positions read the history for older taps", func(t *testing.T) {
		got := run(1, 2, 5, 3, 0.5)
		assert.InDelta(t, silu(3*5+0.5*2), float64(got[0]), 1e-4)
	})
	t.Run("negative position rows are padding and output zeros", func(t *testing.T) {
		out := f32Ptr([]float32{7})
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr([]float32{2}), f32Ptr([]float32{3, 0.5}), f32Ptr([]float32{5}), out, i32Ptr([]int32{-1}),
			int32(1), int32(1), int32(2), int32(1)))
		assert.Equal(t, []float32{0}, toFloat32Slice(out))
	})
	t.Run("unsupported kernel sizes are rejected", func(t *testing.T) {
		for _, ks := range []int32{0, 17, -1} {
			err := callKernel(t, name, g1x1, g1x1, tinyBuf(1), tinyBuf(9), tinyBuf(8), tinyBuf(1), i32Ptr([]int32{0}), int32(1), int32(1), ks, int32(1))
			assert.ErrorContains(t, err, "unsupported kernelSize", "ks=%d", ks)
		}
	})
	t.Run("short buffers error", func(t *testing.T) {
		seq := i32Ptr([]int32{0})
		assert.ErrorContains(t, callKernel(t, name, g1x1, g1x1, f32Ptr(make([]float32, 1)), tinyBuf(4), tinyBuf(4), tinyBuf(4), seq, int32(2), int32(2), int32(2), int32(1)), "mixedIn")
		assert.ErrorContains(t, callKernel(t, name, g1x1, g1x1, tinyBuf(4), tinyBuf(4), tinyBuf(4), f32Ptr(make([]float32, 1)), seq, int32(2), int32(2), int32(2), int32(1)), "mixedOut")
		assert.ErrorContains(t, callKernel(t, name, g1x1, g1x1, tinyBuf(4), f32Ptr(make([]float32, 1)), tinyBuf(4), tinyBuf(4), seq, int32(2), int32(2), int32(2), int32(1)), "convWeight")
		assert.ErrorContains(t, callKernel(t, name, g1x1, g1x1, tinyBuf(4), tinyBuf(4), f32Ptr(make([]float32, 1)), tinyBuf(4), seq, int32(2), int32(2), int32(2), int32(1)), "history")
		assert.ErrorContains(t, callKernel(t, name, g1x1, g1x1, tinyBuf(4), tinyBuf(4), tinyBuf(4), tinyBuf(4), seq, int32(2), int32(2), int32(2), int32(1)), "seqPos")
	})
	t.Run("missing arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, g1x1, g1x1, tinyBuf(1)))
	})

}

func TestNeedLen(t *testing.T) {
	t.Run("enough elements", func(t *testing.T) {
		assert.NoError(t, needLen("op", "x", 5, 5))
		assert.NoError(t, needLen("op", "x", 6, 5))
	})
	t.Run("too few elements names the op and buffer", func(t *testing.T) {
		err := needLen("gated_delta_rule", "state", 3, 8)
		require.Error(t, err)
		assert.EqualError(t, err, "gated_delta_rule: state has 3 elements, need 8")
	})

}

func TestDecayAxpy(t *testing.T) {
	for _, n := range []int{0, 1, 3, 4, 5, 8, 9} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			x := make([]float32, n+2)
			y := make([]float32, n)
			want := make([]float32, n)
			for i := range x {
				x[i] = float32(i + 1)
			}
			for i := range y {
				y[i] = float32(10 * (i + 1))
				want[i] = y[i]*0.5 + 2*x[i]
			}
			decayAxpy(0.5, 2, x, y)
			assert.Equal(t, want, y)
		})
	}
	t.Run("unit decay and zero alpha leave y", func(t *testing.T) {
		y := []float32{1, 2, 3, 4, 5}
		decayAxpy(1, 0, make([]float32, 5), y)
		assert.Equal(t, []float32{1, 2, 3, 4, 5}, y)
	})
	t.Run("zero decay overwrites y with alpha x", func(t *testing.T) {
		y := []float32{9, 9}
		decayAxpy(0, 3, []float32{1, 2}, y)
		assert.Equal(t, []float32{3, 6}, y)
	})
	t.Run("x shorter than y panics", func(t *testing.T) {
		assert.Panics(t, func() { decayAxpy(1, 1, []float32{1}, make([]float32, 3)) })
	})

}

func TestKCausalConv1DUpdateHistory(t *testing.T) {
	const name = "causal_conv1d_update_history_kernel"
	t.Run("single row shifts the history and appends the input", func(t *testing.T) {
		hist := f32Ptr([]float32{1, 2}) // convDim 1, ks 3 -> two history taps
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr([]float32{9}), hist, int32(1), int32(3), int32(1), int32(1)))
		assert.Equal(t, []float32{2, 9}, toFloat32Slice(hist))
	})
	t.Run("a tile of rows replaces the whole history", func(t *testing.T) {
		hist := f32Ptr([]float32{1, 2})
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr([]float32{7, 8}), hist, int32(1), int32(3), int32(2), int32(1)))
		assert.Equal(t, []float32{7, 8}, toFloat32Slice(hist))
	})
	t.Run("kernel sizes outside two to sixteen leave the history", func(t *testing.T) {
		for _, ks := range []int32{0, 1, 17} {
			hist := f32Ptr([]float32{1, 2})
			require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr([]float32{9}), hist, int32(1), ks, int32(1), int32(1)))
			assert.Equal(t, []float32{1, 2}, toFloat32Slice(hist), "ks=%d", ks)
		}
	})
	t.Run("all padding tile leaves the history", func(t *testing.T) {
		hist := f32Ptr([]float32{1, 2})
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr([]float32{7, 8}), hist, int32(1), int32(3), int32(2), int32(1), i32Ptr([]int32{-1, -1})))
		assert.Equal(t, []float32{1, 2}, toFloat32Slice(hist))
	})
	t.Run("trailing repeated positions are not counted", func(t *testing.T) {
		hist := f32Ptr([]float32{1, 2})
		require.NoError(t, callKernel(t, name, g1x1, g1x1, f32Ptr([]float32{7, 8}), hist, int32(1), int32(3), int32(2), int32(1), i32Ptr([]int32{4, 4})))
		// only one effective row: history shifts by one
		assert.Equal(t, []float32{2, 7}, toFloat32Slice(hist))
	})
	t.Run("short buffers error", func(t *testing.T) {
		err := callKernel(t, name, g1x1, g1x1, f32Ptr(make([]float32, 1)), tinyBuf(2), int32(1), int32(3), int32(2), int32(1))
		assert.ErrorContains(t, err, "mixedIn")
		err = callKernel(t, name, g1x1, g1x1, tinyBuf(2), f32Ptr(make([]float32, 1)), int32(1), int32(3), int32(2), int32(1))
		assert.ErrorContains(t, err, "history")
		err = callKernel(t, name, g1x1, g1x1, tinyBuf(2), tinyBuf(2), int32(1), int32(3), int32(2), int32(1), i32Ptr([]int32{0}))
		assert.ErrorContains(t, err, "seqPos")
	})
	t.Run("missing arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, g1x1, g1x1, tinyBuf(1), tinyBuf(1)))
	})

}

func TestCausalConvUpdateHistory(t *testing.T) {
	// Two channels and two sequences, three history taps each: the indexing
	// the kernel test (one channel, one sequence) cannot reach.
	const convDim, ks, rps, batchB = 2, 4, 3, 2
	const hs = ks - 1

	newHist := func() []float32 {
		h := make([]float32, batchB*convDim*hs)
		for i := range h {
			h[i] = float32(100 + i)
		}
		return h
	}
	// in[(b*rps+row)*convDim + c]
	in := make([]float32, batchB*rps*convDim)
	for i := range in {
		in[i] = float32(i)
	}

	t.Run("every channel of every sequence keeps its own last taps", func(t *testing.T) {
		hist := newHist()
		require.NoError(t, causalConvUpdateHistory(in, hist, nil, convDim, ks, rps, batchB))
		for b := 0; b < batchB; b++ {
			for c := 0; c < convDim; c++ {
				got := hist[b*convDim*hs+c*hs : b*convDim*hs+(c+1)*hs]
				want := make([]float32, hs)
				for j := 0; j < hs; j++ {
					want[j] = in[(b*rps+rps-hs+j)*convDim+c]
				}
				assert.Equalf(t, want, got, "sequence %d channel %d", b, c)
			}
		}
	})

	t.Run("a tile shorter than the history keeps the older taps", func(t *testing.T) {
		hist := newHist()
		before := append([]float32(nil), hist...)
		// One effective row per sequence: the history shifts by one.
		seqPos := []int32{7, -1, -1, 9, -1, -1}
		require.NoError(t, causalConvUpdateHistory(in, hist, seqPos, convDim, ks, rps, batchB))
		for b := 0; b < batchB; b++ {
			for c := 0; c < convDim; c++ {
				base := b*convDim*hs + c*hs
				assert.Equalf(t, before[base+1:base+hs], hist[base:base+hs-1], "sequence %d channel %d shifted", b, c)
				assert.Equalf(t, in[(b*rps)*convDim+c], hist[base+hs-1], "sequence %d channel %d appended", b, c)
			}
		}
	})

	t.Run("a kernel size outside two to sixteen leaves the history", func(t *testing.T) {
		for _, bad := range []int{0, 1, 17} {
			hist := newHist()
			before := append([]float32(nil), hist...)
			require.NoError(t, causalConvUpdateHistory(in, hist, nil, convDim, bad, rps, batchB))
			assert.Equalf(t, before, hist, "ks=%d", bad)
		}
	})

	t.Run("rows per sequence below one counts as one", func(t *testing.T) {
		hist := make([]float32, convDim*hs)
		single := []float32{5, 6}
		require.NoError(t, causalConvUpdateHistory(single, hist, nil, convDim, ks, 0, 1))
		assert.Equal(t, []float32{0, 0, 5, 0, 0, 6}, hist)
	})

	t.Run("a buffer shorter than the geometry is named in the error", func(t *testing.T) {
		assert.ErrorContains(t, causalConvUpdateHistory(in[:2], make([]float32, batchB*convDim*hs), nil, convDim, ks, rps, batchB), "mixedIn")
		assert.ErrorContains(t, causalConvUpdateHistory(in, make([]float32, 2), nil, convDim, ks, rps, batchB), "history")
		assert.ErrorContains(t, causalConvUpdateHistory(in, make([]float32, batchB*convDim*hs), []int32{0}, convDim, ks, rps, batchB), "seqPos")
	})
}
