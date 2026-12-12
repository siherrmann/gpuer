package shaders

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestActCast(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name   string
		n      int
		scale  float32
		lo, hi float32
	}{
		{"UnitScale", 1000, 1, -3, 3},
		{"HalfScale", 513, 0.5, -10, 10},
		{"SaturatesAtHalfMax", 300, 1, -200000, 200000},
		{"SingleElement", 1, 2, 1.5, 1.5},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := harness.GenerateRandomFloats(11, tc.n, tc.lo, tc.hi)
			dIn := actF32(t, h, in)
			dOut := actOut(t, h, tc.n)

			require.NoError(t, h.MathEng.CastToAct(h.Ctx, dIn, dOut, tc.n, tc.scale))
			h.Synchronize(t)

			want := make([]float32, tc.n)
			for i, x := range in {
				want[i] = actClampHalf(x * tc.scale)
			}
			assertActClose(t, actRead(t, h, dOut, tc.n), want, 0)
		})
	}
}

func TestActRMSNorm(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name      string
		rows, dim int
	}{
		{"SmallRow", 3, 8},
		{"DimNotMultipleOfBlock", 2, 300},
		{"WideRow", 2, 1024},
		{"SingleRow", 1, 64},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := harness.GenerateRandomFloats(21, tc.rows*tc.dim, -4, 4)
			gamma := harness.GenerateRandomFloats(22, tc.dim, 0.5, 1.5)
			dIn, dG := actF32(t, h, in), actF32(t, h, gamma)
			dOut := actOut(t, h, tc.rows*tc.dim)

			require.NoError(t, h.MathEng.RMSNormToAct(h.Ctx, dIn, dG, dOut, tc.rows, tc.dim, 1e-6))
			h.Synchronize(t)

			want := make([]float32, len(in))
			for r := 0; r < tc.rows; r++ {
				inv := actRMSInv(in[r*tc.dim:(r+1)*tc.dim], 1e-6)
				for d := 0; d < tc.dim; d++ {
					want[r*tc.dim+d] = float32(float64(in[r*tc.dim+d]) * inv * float64(gamma[d]))
				}
			}
			assertActClose(t, actRead(t, h, dOut, len(in)), want, 0)
		})
	}
}

func TestActRMSNormAdd(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name      string
		rows, dim int
		outScale  float32
		withOut   bool
	}{
		{"WithHalfCopy", 3, 64, 1, true},
		{"ScaledSum", 2, 300, 0.5, true},
		{"NoHalfCopy", 2, 128, 2, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.rows * tc.dim
			in := harness.GenerateRandomFloats(31, n, -3, 3)
			resid := harness.GenerateRandomFloats(32, n, -3, 3)
			gamma := harness.GenerateRandomFloats(33, tc.dim, 0.5, 1.5)
			dIn, dG, dRes := actF32(t, h, in), actF32(t, h, gamma), actF32(t, h, resid)
			var dOut backend.DevicePtr
			if tc.withOut {
				dOut = actOut(t, h, n)
			}

			require.NoError(t, h.MathEng.RMSNormAddToAct(h.Ctx, dIn, dG, dRes, dOut, tc.rows, tc.dim, 1e-6, tc.outScale))
			h.Synchronize(t)

			want := make([]float32, n)
			for r := 0; r < tc.rows; r++ {
				inv := actRMSInv(in[r*tc.dim:(r+1)*tc.dim], 1e-6)
				for d := 0; d < tc.dim; d++ {
					i := r*tc.dim + d
					want[i] = float32((float64(resid[i]) + float64(in[i])*inv*float64(gamma[d])) * float64(tc.outScale))
				}
			}
			got := h.DownloadFloats(t, dRes, n)
			for i := range want {
				assert.InDelta(t, want[i], got[i], 1e-5, fmt.Sprintf("resid %d", i))
			}
			if tc.withOut {
				assertActClose(t, actRead(t, h, dOut, n), want, 0)
			}
		})
	}
}

func TestRopeInvfreq(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name   string
		hd     int
		theta  float32
		tolRel float64
	}{
		{"Head64Theta1e4", 64, 10000, 1e-5},
		{"Head256Theta1e6", 256, 1000000, 1e-5},
		{"Head2", 2, 10000, 1e-6},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			half := tc.hd / 2
			dOut := h.AllocDevice(t, int64(half*4))
			defer h.Driver.Free(dOut)

			require.NoError(t, h.MathEng.RoPEInvFreq(h.Ctx, dOut, tc.hd, tc.theta))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, half)
			for i := 0; i < half; i++ {
				want := math.Pow(float64(tc.theta), -float64(2*i)/float64(tc.hd))
				assert.InDelta(t, want, got[i], want*tc.tolRel, fmt.Sprintf("freq %d", i))
			}
		})
	}
}

func TestActQKVPrep(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name                         string
		tokens, nHeads, nKV, headDim int
	}{
		{"GQA", 3, 4, 2, 16},
		{"MHA", 2, 2, 2, 8},
		{"SingleKVHead", 4, 3, 1, 64},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			nTot := tc.nHeads + 2*tc.nKV
			hd, half := tc.headDim, tc.headDim/2
			qkv := actHalfRound(harness.GenerateRandomFloats(41, tc.tokens*nTot*hd, -2, 2))
			qG := harness.GenerateRandomFloats(42, hd, 0.5, 1.5)
			kG := harness.GenerateRandomFloats(43, hd, 0.5, 1.5)
			pos := make([]int32, tc.tokens)
			for i := range pos {
				pos[i] = int32(3*i*i + i)
			}
			invFreq := make([]float32, half)
			for i := range invFreq {
				invFreq[i] = float32(math.Pow(10000, -float64(2*i)/float64(hd)))
			}
			dQKV := actHalf(t, h, qkv)
			dQG, dKG, dPos, dInv := actF32(t, h, qG), actF32(t, h, kG), actI32(t, h, pos), actF32(t, h, invFreq)

			require.NoError(t, h.MathEng.QKVPrep(h.Ctx, dQKV, dQG, dKG, dPos, dInv, tc.tokens, tc.nHeads, tc.nKV, hd, 1e-6))
			h.Synchronize(t)

			want := make([]float32, len(qkv))
			for tok := 0; tok < tc.tokens; tok++ {
				for hh := 0; hh < nTot; hh++ {
					v := qkv[(tok*nTot+hh)*hd : (tok*nTot+hh+1)*hd]
					inv := actRMSInv(v, 1e-6)
					g := func(i int) float64 {
						switch {
						case hh < tc.nHeads:
							return float64(qG[i])
						case hh < tc.nHeads+tc.nKV:
							return float64(kG[i])
						}
						return 1
					}
					for i := 0; i < half; i++ {
						a := float64(v[i]) * inv * g(i)
						b := float64(v[i+half]) * inv * g(i+half)
						if hh < tc.nHeads+tc.nKV {
							ang := float64(pos[tok]) * float64(invFreq[i])
							a, b = a*math.Cos(ang)-b*math.Sin(ang), a*math.Sin(ang)+b*math.Cos(ang)
						}
						want[(tok*nTot+hh)*hd+i] = float32(a)
						want[(tok*nTot+hh)*hd+i+half] = float32(b)
					}
				}
			}
			assertActClose(t, actRead(t, h, dQKV, len(qkv)), want, 3e-3)
		})
	}
}

func TestActGegluCat(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name        string
		rows, inter int
	}{
		{"OneRow", 1, 8},
		{"Rows", 5, 24},
		{"Wide", 3, 512},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := actHalfRound(harness.GenerateRandomFloats(51, tc.rows*2*tc.inter, -6, 6))
			dIn := actHalf(t, h, in)
			dOut := actOut(t, h, tc.rows*tc.inter)

			require.NoError(t, h.MathEng.GeGLUConcatAct(h.Ctx, dIn, dOut, tc.rows, tc.inter))
			h.Synchronize(t)

			want := make([]float32, tc.rows*tc.inter)
			for r := 0; r < tc.rows; r++ {
				for i := 0; i < tc.inter; i++ {
					want[r*tc.inter+i] = float32(actGeluTanh(float64(in[r*2*tc.inter+i])) * float64(in[r*2*tc.inter+tc.inter+i]))
				}
			}
			assertActClose(t, actRead(t, h, dOut, len(want)), want, 3e-3)
		})
	}

	t.Run("RejectsInterNotMultipleOf8", func(t *testing.T) {
		dIn := actHalf(t, h, make([]float32, 2*12))
		dOut := actOut(t, h, 12)
		assert.Error(t, h.MathEng.GeGLUConcatAct(h.Ctx, dIn, dOut, 1, 12))
	})
}

func TestActGeglu(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name  string
		n     int
		alias bool
	}{
		{"Small", 7, false},
		{"MultiBlock", 1000, false},
		{"OutAliasesA", 513, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			a := actHalfRound(harness.GenerateRandomFloats(61, tc.n, -12, 12))
			b := actHalfRound(harness.GenerateRandomFloats(62, tc.n, -3, 3))
			dA, dB := actHalf(t, h, a), actHalf(t, h, b)
			dOut := dA
			if !tc.alias {
				dOut = actOut(t, h, tc.n)
			}

			require.NoError(t, h.MathEng.GeGLUAct(h.Ctx, dA, dB, dOut, tc.n))
			h.Synchronize(t)

			want := make([]float32, tc.n)
			for i := range want {
				want[i] = float32(actGeluTanh(float64(a[i])) * float64(b[i]))
			}
			assertActClose(t, actRead(t, h, dOut, tc.n), want, 3e-3)
		})
	}
}

func TestEmbedLookupScaled(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name       string
		vocab, dim int
		ids        []int32
		scale      float32
	}{
		{"Small", 10, 5, []int32{3, 0, 9}, 1},
		{"WideDimScaled", 6, 300, []int32{5, 5, 1, 0}, 17.5},
		{"SingleRow", 4, 8, []int32{2}, 0.25},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			table := harness.GenerateRandomFloats(71, tc.vocab*tc.dim, -2, 2)
			dIDs, dTab := actI32(t, h, tc.ids), actF32(t, h, table)
			dOut := h.AllocDevice(t, int64(len(tc.ids)*tc.dim*4))
			defer h.Driver.Free(dOut)

			require.NoError(t, h.MathEng.EmbeddingLookupScaled(h.Ctx, dIDs, dTab, dOut, len(tc.ids), tc.dim, tc.scale))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, len(tc.ids)*tc.dim)
			for r, id := range tc.ids {
				for d := 0; d < tc.dim; d++ {
					assert.InDelta(t, table[int(id)*tc.dim+d]*tc.scale, got[r*tc.dim+d], 1e-6, fmt.Sprintf("row %d col %d", r, d))
				}
			}
		})
	}
}

func TestSegmentMeanPool(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name     string
		dim      int
		start    []int32
		length   []int32
		nTokens  int
		wantZero []int
	}{
		{"ThreeSegments", 7, []int32{0, 3, 4}, []int32{3, 1, 5}, 9, nil},
		{"EmptySegmentGivesZeroRow", 300, []int32{0, 2, 2}, []int32{2, 0, 4}, 6, []int{1}},
		{"SingleSegment", 16, []int32{0}, []int32{8}, 8, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := harness.GenerateRandomFloats(81, tc.nTokens*tc.dim, -2, 2)
			nSeq := len(tc.start)
			dX, dSt, dLen := actF32(t, h, x), actI32(t, h, tc.start), actI32(t, h, tc.length)
			dOut := h.AllocAndUploadFloats(t, harness.GenerateRandomFloats(82, nSeq*tc.dim, 5, 6))
			defer h.Driver.Free(dOut)

			require.NoError(t, h.MathEng.SegmentMeanPool(h.Ctx, dX, dSt, dLen, dOut, nSeq, tc.dim))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, nSeq*tc.dim)
			for s := 0; s < nSeq; s++ {
				for d := 0; d < tc.dim; d++ {
					var want float64
					for j := 0; j < int(tc.length[s]); j++ {
						want += float64(x[(int(tc.start[s])+j)*tc.dim+d])
					}
					if tc.length[s] > 0 {
						want /= float64(tc.length[s])
					}
					assert.InDelta(t, want, got[s*tc.dim+d], 1e-5, fmt.Sprintf("seg %d col %d", s, d))
				}
			}
		})
	}
}

func TestSegmentMatmul(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name      string
		n, k      int
		seqLen    []int32
		wantError bool
	}{
		{"Small", 5, 8, []int32{3, 1, 2}, false},
		{"NAcrossBlocks", 300, 64, []int32{4, 4}, false},
		{"SkipsPaddingSegments", 40, 32, []int32{2, 0, 5, 0}, false},
		{"KTooLarge", 8, 4096, []int32{1}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			nSeq := len(tc.seqLen)
			a := harness.GenerateRandomFloats(91, nSeq*tc.k, -1, 1)
			w := harness.GenerateRandomFloats(92, tc.n*tc.k, -1, 1)
			const sentinel = 7.0
			sent := make([]float32, nSeq*tc.n)
			for i := range sent {
				sent[i] = sentinel
			}
			dA, dW, dLen := actF32(t, h, a), actF32(t, h, w), actI32(t, h, tc.seqLen)
			dOut := h.AllocAndUploadFloats(t, sent)
			defer h.Driver.Free(dOut)

			err := h.MathEng.SegmentMatMul(h.Ctx, dA, dW, dOut, dLen, nSeq, tc.n, tc.k)
			if tc.wantError {
				assert.Error(t, err)
				return
			}
			require.NoError(t, err)
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, nSeq*tc.n)
			for s := 0; s < nSeq; s++ {
				for n := 0; n < tc.n; n++ {
					want := float64(sentinel)
					if tc.seqLen[s] != 0 {
						want = 0
						for k := 0; k < tc.k; k++ {
							want += float64(a[s*tc.k+k]) * float64(w[n*tc.k+k])
						}
					}
					assert.InDelta(t, want, got[s*tc.n+n], 1e-4, fmt.Sprintf("seg %d col %d", s, n))
				}
			}
		})
	}
}

func TestL2NormRows(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name      string
		rows, dim int
		zeroRow   int
	}{
		{"Small", 3, 5, -1},
		{"WideRows", 2, 300, -1},
		{"ZeroRowStaysZero", 3, 64, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := harness.GenerateRandomFloats(101, tc.rows*tc.dim, -3, 3)
			if tc.zeroRow >= 0 {
				for d := 0; d < tc.dim; d++ {
					x[tc.zeroRow*tc.dim+d] = 0
				}
			}
			dX := actF32(t, h, x)

			require.NoError(t, h.MathEng.L2NormRows(h.Ctx, dX, tc.rows, tc.dim))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dX, len(x))
			for r := 0; r < tc.rows; r++ {
				var ss float64
				for d := 0; d < tc.dim; d++ {
					ss += float64(x[r*tc.dim+d]) * float64(x[r*tc.dim+d])
				}
				inv := 0.0
				if ss > 0 {
					inv = 1 / math.Sqrt(ss)
				}
				for d := 0; d < tc.dim; d++ {
					assert.InDelta(t, float64(x[r*tc.dim+d])*inv, got[r*tc.dim+d], 1e-5, fmt.Sprintf("row %d col %d", r, d))
				}
			}
		})
	}
}

func TestActGemm(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	// Shapes whose m, n and k are multiples of 16 take the matrix-unit kernel (gemm_wmma_f16_kernel) on every device that
	// has one; GemmAct chooses that kernel and its grid per platform, so the test goes through it.
	cases := []struct {
		name    string
		m, n, k int
		out32   bool
	}{
		{"F32Out", 16, 64, 32, true},
		{"F16Out", 32, 80, 48, false},
		{"MultiTile", 112, 144, 64, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			actGemmCase(t, h, tc.m, tc.n, tc.k, tc.out32, func(dA, dW, dC backend.DevicePtr) error {
				return h.MathEng.GemmAct(h.Ctx, dA, dW, dC, tc.m, tc.n, tc.k, tc.out32)
			})
		})
	}
}

func TestActGemmPortable(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name    string
		m, n, k int
		out32   bool
	}{
		{"F32Out", 16, 64, 32, true},
		{"F16OutOddShape", 33, 70, 45, false},
		{"MultiTile", 100, 130, 64, true},
		{"SingleRow", 1, 9, 7, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			actGemmCase(t, h, tc.m, tc.n, tc.k, tc.out32, func(dA, dW, dC backend.DevicePtr) error {
				o := uint32(0)
				if tc.out32 {
					o = 1
				}
				return h.MathEng.DispatchKernel(h.Ctx, "gemm_f16_kernel", [3]uint32{uint32((tc.n + 63) / 64), uint32((tc.m + 63) / 64), 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dA, dW, dC}, []any{int32(tc.m), int32(tc.n), int32(tc.k), int32(o)})
			})
		})
	}

	t.Run("GemmActMatchesOracle", func(t *testing.T) {
		actGemmCase(t, h, 20, 50, 48, true, func(dA, dW, dC backend.DevicePtr) error {
			return h.MathEng.GemmAct(h.Ctx, dA, dW, dC, 20, 50, 48, true)
		})
	})
}

func TestActVarlenAttn(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []actAttnCase{
		{name: "TwoSequences", seqLens: []int{5, 20}, nHeads: 2, nKV: 1, headDim: 256},
		{name: "Window", seqLens: []int{40}, nHeads: 1, nKV: 1, headDim: 256, window: 4},
		{name: "Head512", seqLens: []int{17}, nHeads: 2, nKV: 2, headDim: 512},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			actAttnRun(t, h, tc, func(c actAttnCase, p actAttnBufs) error {
				return h.MathEng.DispatchKernel(h.Ctx, "varlen_attention_f16_kernel", [3]uint32{uint32(c.tiles()), uint32(c.nHeads), uint32(c.headDim / 256)}, [3]uint32{32, 1, 1},
					[]backend.DevicePtr{p.qkv, p.out, p.tok0, p.cnt, p.seqStart, p.seqLen}, []any{int32(c.nHeads), int32(c.nKV), int32(c.headDim), int32(c.window)})
			})
		})
	}
}

func TestVarlenAttentionF16(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []actAttnCase{
		{name: "SingleSequence", seqLens: []int{7}, nHeads: 2, nKV: 1, headDim: 64},
		{name: "TwoSequencesGQA", seqLens: []int{5, 20}, nHeads: 4, nKV: 2, headDim: 32},
		{name: "WindowedLongSequence", seqLens: []int{300}, nHeads: 1, nKV: 1, headDim: 64, window: 8},
		{name: "KeysSpanMultipleChunks", seqLens: []int{300}, nHeads: 1, nKV: 1, headDim: 32},
		{name: "Head512", seqLens: []int{9}, nHeads: 1, nKV: 1, headDim: 512},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			actAttnRun(t, h, tc, func(c actAttnCase, p actAttnBufs) error {
				// through the op: the launch shape of varlen_attention_f16_kernel is the platform's own
				return h.MathEng.VarlenAttentionAct(h.Ctx, p.qkv, p.out, p.tok0, p.cnt, p.seqStart, p.seqLen, c.tiles(), c.nHeads, c.nKV, c.headDim, c.window)
			})
		})
	}

	t.Run("VarlenAttentionActMatchesOracle", func(t *testing.T) {
		actAttnRun(t, h, actAttnCase{seqLens: []int{6, 11}, nHeads: 2, nKV: 1, headDim: 64}, func(c actAttnCase, p actAttnBufs) error {
			return h.MathEng.VarlenAttentionAct(h.Ctx, p.qkv, p.out, p.tok0, p.cnt, p.seqStart, p.seqLen, c.tiles(), c.nHeads, c.nKV, c.headDim, c.window)
		})
	})

	t.Run("PaddingTileIsSkipped", func(t *testing.T) {
		c := actAttnCase{seqLens: []int{4}, nHeads: 1, nKV: 1, headDim: 32}
		qkv := actHalfRound(harness.GenerateRandomFloats(111, 4*3*32, -0.3, 0.3))
		dQKV := actHalf(t, h, qkv)
		sent := make([]float32, 4*32)
		for i := range sent {
			sent[i] = 5
		}
		dOut := actHalf(t, h, sent)
		dTok0, dCnt, dStart, dLen := actI32(t, h, []int32{0}), actI32(t, h, []int32{0}), actI32(t, h, []int32{0}), actI32(t, h, []int32{4})

		require.NoError(t, h.MathEng.VarlenAttentionAct(h.Ctx, dQKV, dOut, dTok0, dCnt, dStart, dLen, 1, c.nHeads, c.nKV, c.headDim, 0))
		h.Synchronize(t)

		assertActClose(t, actRead(t, h, dOut, len(sent)), sent, 0)
	})
}

type actAttnCase struct {
	name                         string
	seqLens                      []int
	nHeads, nKV, headDim, window int
}

type actAttnBufs struct{ qkv, out, tok0, cnt, seqStart, seqLen backend.DevicePtr }

func (c actAttnCase) tiles() int {
	n := 0
	for _, l := range c.seqLens {
		n += (l + backend.PackedTileQueries - 1) / backend.PackedTileQueries
	}
	return n
}

// actAttnRun uploads random packed q|k|v rows, launches the attention and compares with a float64 bidirectional-softmax oracle (scale 1).
func actAttnRun(t *testing.T, h *harness.Harness, c actAttnCase, launch func(actAttnCase, actAttnBufs) error) {
	total := 0
	for _, l := range c.seqLens {
		total += l
	}
	nTot := c.nHeads + 2*c.nKV
	hd := c.headDim
	qkv := actHalfRound(harness.GenerateRandomFloats(int64(c.headDim+total), total*nTot*hd, -0.3, 0.3))
	var tok0, cnt, st, ln []int32
	off := 0
	for _, l := range c.seqLens {
		for q := 0; q < l; q += backend.PackedTileQueries {
			tok0 = append(tok0, int32(off+q))
			cnt = append(cnt, int32(min(backend.PackedTileQueries, l-q)))
			st = append(st, int32(off))
			ln = append(ln, int32(l))
		}
		off += l
	}
	p := actAttnBufs{qkv: actHalf(t, h, qkv), out: actOut(t, h, total*c.nHeads*hd),
		tok0: actI32(t, h, tok0), cnt: actI32(t, h, cnt), seqStart: actI32(t, h, st), seqLen: actI32(t, h, ln)}

	require.NoError(t, launch(c, p))
	h.Synchronize(t)

	got := actRead(t, h, p.out, total*c.nHeads*hd)
	want := make([]float32, len(got))
	off = 0
	for _, n := range c.seqLens {
		windowed := c.window > 0 && n > c.window+1
		for qi := 0; qi < n; qi++ {
			for hh := 0; hh < c.nHeads; hh++ {
				kvh := hh / (c.nHeads / c.nKV)
				q := qkv[((off+qi)*nTot+hh)*hd : ((off+qi)*nTot+hh+1)*hd]
				var logits []float64
				var keys []int
				for kj := 0; kj < n; kj++ {
					if windowed && (kj-qi > c.window || qi-kj > c.window) {
						continue
					}
					k := qkv[((off+kj)*nTot+c.nHeads+kvh)*hd:]
					var s float64
					for d := 0; d < hd; d++ {
						s += float64(q[d]) * float64(k[d])
					}
					logits = append(logits, s)
					keys = append(keys, kj)
				}
				mx := math.Inf(-1)
				for _, s := range logits {
					mx = math.Max(mx, s)
				}
				var sum float64
				acc := make([]float64, hd)
				for i, s := range logits {
					e := math.Exp(s - mx)
					sum += e
					v := qkv[((off+keys[i])*nTot+c.nHeads+c.nKV+kvh)*hd:]
					for d := 0; d < hd; d++ {
						acc[d] += e * float64(v[d])
					}
				}
				for d := 0; d < hd; d++ {
					want[((off+qi)*c.nHeads+hh)*hd+d] = float32(acc[d] / sum)
				}
			}
		}
		off += n
	}
	assertActClose(t, got, want, 3e-3)
}

// actGemmCase runs launch on random half operands and compares C = A . W^T with a float64 oracle.
func actGemmCase(t *testing.T, h *harness.Harness, m, n, k int, out32 bool, launch func(dA, dW, dC backend.DevicePtr) error) {
	a := actHalfRound(harness.GenerateRandomFloats(121, m*k, -1, 1))
	w := actHalfRound(harness.GenerateRandomFloats(122, n*k, -1, 1))
	dA, dW := actHalf(t, h, a), actHalf(t, h, w)
	var dC backend.DevicePtr
	if out32 {
		dC = h.AllocDevice(t, int64(m*n*4))
		defer h.Driver.Free(dC)
	} else {
		dC = actOut(t, h, m*n)
	}

	require.NoError(t, launch(dA, dW, dC))
	h.Synchronize(t)

	want := make([]float32, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var s float64
			for kk := 0; kk < k; kk++ {
				s += float64(a[i*k+kk]) * float64(w[j*k+kk])
			}
			want[i*n+j] = float32(s)
		}
	}
	if out32 {
		got := h.DownloadFloats(t, dC, m*n)
		for i := range want {
			assert.InDelta(t, want[i], got[i], 2e-3, fmt.Sprintf("C %d", i))
		}
		return
	}
	assertActClose(t, actRead(t, h, dC, m*n), want, 4e-3)
}

func actUpload(t *testing.T, h *harness.Harness, raw []byte) backend.DevicePtr {
	p := h.AllocAndUploadBytes(t, raw)
	t.Cleanup(func() { _ = h.Driver.Free(p) })
	return p
}

func actF32(t *testing.T, h *harness.Harness, v []float32) backend.DevicePtr {
	return actUpload(t, h, f32Bytes(v))
}

func actI32(t *testing.T, h *harness.Harness, v []int32) backend.DevicePtr {
	return actUpload(t, h, i32Bytes(v))
}

// actHalf uploads v as activation-dtype elements (fp16 on the GPUs).
func actHalf(t *testing.T, h *harness.Harness, v []float32) backend.DevicePtr {
	if h.MathEng.ActivationDType() == backend.DTYPE_F32 {
		return actF32(t, h, v)
	}
	b := make([]byte, 2*len(v))
	for i, x := range v {
		u := f32ToF16(x)
		b[2*i], b[2*i+1] = byte(u), byte(u>>8)
	}
	return actUpload(t, h, b)
}

func actOut(t *testing.T, h *harness.Harness, n int) backend.DevicePtr {
	p := h.AllocDevice(t, int64(n*h.MathEng.ActivationDType().Size()))
	t.Cleanup(func() { _ = h.Driver.Free(p) })
	return p
}

func actRead(t *testing.T, h *harness.Harness, p backend.DevicePtr, n int) []float32 {
	if h.MathEng.ActivationDType() == backend.DTYPE_F32 {
		return h.DownloadFloats(t, p, n)
	}
	b := make([]byte, 2*n)
	require.NoError(t, h.Driver.MemcpyD2H(b, p))
	out := make([]float32, n)
	for i := range out {
		out[i] = f16ToF32(uint16(b[2*i]) | uint16(b[2*i+1])<<8)
	}
	return out
}

func actHalfRound(v []float32) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = f16ToF32(f32ToF16(x))
	}
	return out
}

func actClampHalf(x float32) float32 {
	return float32(math.Min(math.Max(float64(x), -65504), 65504))
}

// assertActClose compares half-precision results within absTol plus half-precision rounding of want.
func assertActClose(t *testing.T, got, want []float32, tol float64) {
	require.Len(t, got, len(want))
	for i := range want {
		d := tol + math.Abs(float64(want[i]))*1.2e-3 + 1e-4
		assert.InDelta(t, want[i], got[i], d, fmt.Sprintf("index %d", i))
	}
}

func actRMSInv(row []float32, eps float64) float64 {
	var ss float64
	for _, x := range row {
		ss += float64(x) * float64(x)
	}
	return 1 / math.Sqrt(ss/float64(len(row))+eps)
}

func actGeluTanh(x float64) float64 {
	if x > 10 {
		return x
	}
	if x < -10 {
		return 0
	}
	y := 0.7978845608 * (x + 0.044715*x*x*x)
	return 0.5 * x * (1 + math.Tanh(math.Min(math.Max(y, -10), 10)))
}
