package shaders

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGeGLU(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	const n = 5000
	gate := harness.GenerateRandomFloats(7101, n, -6, 6)
	up := harness.GenerateRandomFloats(7102, n, -6, 6)

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		gate := harness.GenerateRandomFloats(101, dim, -1.5, 1.5)
		up := harness.GenerateRandomFloats(102, dim, 0.5, 0.95)

		dGate := h.AllocAndUploadFloats(t, gate)
		dUp := h.AllocAndUploadFloats(t, up)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dGate)
			_ = h.Driver.Free(dUp)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
g = gate.clone()
u = up.clone()
for _ in range(%d):
    g = torch.nn.functional.gelu(g, approximate="tanh") * u
result = g.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"gate": gate, "up": up})

		curGate := dGate
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.GeGLU(h.Ctx, curGate, dUp, curOut, dim)
			require.NoError(t, err)
			curGate, curOut = curOut, curGate
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curGate, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-3, fmt.Sprintf("drift at index %d", i))
		}
	})

	requireActGatedICB(t, env, h, actGatedICBCase{"GeGLU_tanh", `torch.nn.functional.gelu(g, approximate="tanh") * u`, 6,
		func(b *gprogram.ProgramBuilder, g, u, out uint64, n int) *gprogram.ProgramBuilder {
			return b.GeGLU(g, u, out, n)
		}, 3e-6})

	requireActGatedICB(t, env, h, actGatedICBCase{"GeGLU_tanh_wide", `torch.nn.functional.gelu(g, approximate="tanh") * u`, 14,
		func(b *gprogram.ProgramBuilder, g, u, out uint64, n int) *gprogram.ProgramBuilder {
			return b.GeGLU(g, u, out, n)
		}, 3e-6})

	requireActGatedEager(t, env, h, gate, up, actGatedEagerCase{"GeGLU", "torch.nn.functional.gelu(g, approximate=\"tanh\") * u",
		func(g, u, o backend.DevicePtr, n int) error { return h.MathEng.GeGLU(h.Ctx, g, u, o, n) }, 2e-5})
}

func TestSwiGLU(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	const n = 5000
	gate := harness.GenerateRandomFloats(7101, n, -6, 6)
	up := harness.GenerateRandomFloats(7102, n, -6, 6)

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		gate := harness.GenerateRandomFloats(201, dim, -1.5, 1.5)
		up := harness.GenerateRandomFloats(202, dim, 0.5, 0.95)

		dGate := h.AllocAndUploadFloats(t, gate)
		dUp := h.AllocAndUploadFloats(t, up)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dGate)
			_ = h.Driver.Free(dUp)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
g = gate.clone()
u = up.clone()
for _ in range(%d):
    g = torch.nn.functional.silu(g) * u
result = g.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"gate": gate, "up": up})

		curGate := dGate
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.SwiGLU(h.Ctx, curGate, dUp, curOut, dim)
			require.NoError(t, err)
			curGate, curOut = curOut, curGate
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curGate, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-3, fmt.Sprintf("drift at index %d", i))
		}
	})

	requireActGatedICB(t, env, h, actGatedICBCase{"SwiGLU_ICB", "torch.nn.functional.silu(g) * u", 6,
		func(b *gprogram.ProgramBuilder, g, u, out uint64, n int) *gprogram.ProgramBuilder {
			return b.SwiGLU(g, u, out, n)
		}, 2e-6})

	requireActGatedEager(t, env, h, gate, up, actGatedEagerCase{"SwiGLU", "torch.nn.functional.silu(g) * u",
		func(g, u, o backend.DevicePtr, n int) error { return h.MathEng.SwiGLU(h.Ctx, g, u, o, n) }, 2e-6})
}

func TestQuickGELU(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	me := h.MathEng
	const n = 5000

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		in := harness.GenerateRandomFloats(301, dim, -2.0, 2.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = x * torch.sigmoid(1.702 * x)
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.QuickGELU(h.Ctx, curIn, curOut, dim)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	requireActUnaryICB(t, env, h, actUnaryICBCase{"QuickGELU_ICB", "x * torch.sigmoid(1.702 * x)", -8, 8,
		func(b *gprogram.ProgramBuilder, in, out uint64, n int) *gprogram.ProgramBuilder {
			return b.QuickGELUPlain(in, out, n)
		}, 2e-5, 7004})

	unary(t, env, h, "QuickGELU", "x * torch.sigmoid(1.702 * x)", n, -8, 8,
		func(i, o backend.DevicePtr, n int) error { return me.QuickGELU(h.Ctx, i, o, n) }, 2e-5)

	t.Run("ICBQuickGELUPlain", func(t *testing.T) {
		const n = 4099
		in := make([]float32, n)
		for i := range in {
			in[i] = float32(math.Sin(float64(i)*0.03)) * 6
		}
		pool := make([]float32, 2*n)
		copy(pool, in)

		ref := h.AllocAndUploadFloats(t, pool)
		defer func() { _ = h.Driver.Free(ref) }()
		require.NoError(t, h.MathEng.QuickGELU(h.Ctx,
			ref.Offset(0, int64(n)*4), ref.Offset(int64(n)*4, int64(n)*4), n))
		h.Synchronize(t)
		want := h.DownloadFloats(t, ref.Offset(int64(n)*4, int64(n)*4), n)

		d := h.AllocAndUploadFloats(t, pool)
		defer func() { _ = h.Driver.Free(d) }()
		dW, err := h.Driver.Alloc(256)
		require.NoError(t, err)
		defer h.Driver.Free(dW)
		prog, err := gprogram.NewProgramBuilder().QuickGELUPlain(0, uint64(n), n).Build()
		require.NoError(t, err)
		c, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
			gcompile.PlannedBuffers{ActPool: d, Weights: dW})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, h.Ctx.Stream, c.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)
		got := h.DownloadFloats(t, d.Offset(int64(n)*4, int64(n)*4), n)
		c.Release()

		for i := range want {
			require.InDeltaf(t, want[i], got[i], 1e-6, "elem %d", i)
		}

		bad, err := gprogram.NewProgramBuilder().QuickGELU(0, uint64(n), uint64(2*n), n).Build()
		require.NoError(t, err)
		_, err = gcompile.CompileProgram(h.Driver, h.MathEng.Module(), bad,
			gcompile.PlannedBuffers{ActPool: d, Weights: dW})
		require.Error(t, err)
		require.Contains(t, err.Error(), "gated form")
	})
}

func TestGELUTanh(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	me := h.MathEng
	const n = 5000

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		in := harness.GenerateRandomFloats(401, dim, -2.0, 2.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = torch.nn.functional.gelu(x, approximate="tanh")
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.GELUTanh(h.Ctx, curIn, curOut, dim)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	unary(t, env, h, "GELU_tanh", `torch.nn.functional.gelu(x, approximate="tanh")`, n, -8, 8,
		func(i, o backend.DevicePtr, n int) error { return me.GELUTanh(h.Ctx, i, o, n) }, 2e-5)
}

func TestGELU(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	me := h.MathEng
	const n = 5000

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		in := harness.GenerateRandomFloats(451, dim, -2.0, 2.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = torch.nn.functional.gelu(x, approximate="none")
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.GELU(h.Ctx, curIn, curOut, dim)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)

		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	requireActUnaryICB(t, env, h, actUnaryICBCase{"GELU_erf", "torch.nn.functional.gelu(x)", -8, 8,
		func(b *gprogram.ProgramBuilder, in, out uint64, n int) *gprogram.ProgramBuilder {
			return b.GELU(in, out, n)
		}, 2e-6, 7001})

	unary(t, env, h, "GELU_exact", "torch.nn.functional.gelu(x)", n, -8, 8,
		func(i, o backend.DevicePtr, n int) error { return me.GELU(h.Ctx, i, o, n) }, 2e-4)
}

func TestSiLU(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	me := h.MathEng
	const n = 5000

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		in := harness.GenerateRandomFloats(501, dim, -2.0, 2.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = torch.nn.functional.silu(x)
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.SiLU(h.Ctx, curIn, curOut, dim)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	requireActUnaryICB(t, env, h, actUnaryICBCase{"SiLU_ICB", "torch.nn.functional.silu(x)", -8, 8,
		func(b *gprogram.ProgramBuilder, in, out uint64, n int) *gprogram.ProgramBuilder {
			return b.SiLU(in, out, n)
		}, 2e-6, 7002})

	unary(t, env, h, "SiLU", "torch.nn.functional.silu(x)", n, -8, 8,
		func(i, o backend.DevicePtr, n int) error { return me.SiLU(h.Ctx, i, o, n) }, 2e-6)

	t.Run("ICBCompilerLongTailOps_SiLU", func(t *testing.T) {
		const dim = 777
		in := harness.GenerateRandomFloats(9701, dim, -3, 3)
		actBuf, err := h.Driver.Alloc(int64(2*dim) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		require.NoError(t, h.Driver.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&in[0])), dim*4)))

		kb := gprogram.NewProgramBuilder()
		kb.SiLU(0, uint64(dim), dim)
		prog, err := kb.Build()
		require.NoError(t, err)
		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: actBuf})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		got := h.DownloadFloats(t, actBuf.Offset(int64(dim)*4, int64(dim)*4), dim)
		for i, x := range in {
			want := x / (1.0 + float32(math.Exp(float64(-x))))
			assert.InDeltaf(t, want, got[i], 1e-4, "elem %d", i)
		}
	})

	t.Run("MemcpyD2D_OrderedAgainstPriorComputeDispatch", func(t *testing.T) {
		const n = 4096

		in := make([]float32, n)
		want := make([]float32, n)
		for i := range in {
			v := float32(i%37) - 18.0
			in[i] = v
			want[i] = v / (1 + float32(math.Exp(float64(-v))))
		}

		dIn := h.AllocAndUploadFloats(t, in)
		defer h.Driver.Free(dIn)

		sentinel := make([]float32, n)
		for i := range sentinel {
			sentinel[i] = -999999.0
		}
		dScratch := h.AllocAndUploadFloats(t, sentinel)
		defer h.Driver.Free(dScratch)
		h.Synchronize(t)

		dOut := h.AllocDevice(t, int64(n)*4)
		defer h.Driver.Free(dOut)

		require.NoError(t, h.MathEng.SiLU(h.Ctx, dIn, dScratch, n))
		h.CopyDevice(t, dOut, dScratch, int64(n)*4)

		got := h.DownloadFloats(t, dOut, n)

		for i := range want {
			if diff := got[i] - want[i]; diff > 1e-3 || diff < -1e-3 {
				require.Failf(t, "MemcpyD2D read a buffer before its producing kernel had run",
					"index %d: got %v (sentinel is -999999), want %v (SiLU output) -- MemcpyD2D is not ordered against the prior compute dispatch", i, got[i], want[i])
			}
		}
		assert.NotEqual(t, sentinel[0], got[0], "destination still holds the pre-kernel sentinel")
	})
}

func TestReLU(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	me := h.MathEng
	const n = 5000

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		in := harness.GenerateRandomFloats(601, dim, 0.1, 2.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = torch.relu(x)
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.ReLU(h.Ctx, curIn, curOut, dim)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	unary(t, env, h, "ReLU", "torch.relu(x)", n, -8, 8,
		func(i, o backend.DevicePtr, n int) error { return me.ReLU(h.Ctx, i, o, n) }, 0)
}

func TestSigmoid(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	me := h.MathEng
	const n = 5000

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		in := harness.GenerateRandomFloats(701, dim, -2.0, 2.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = torch.sigmoid(x)
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.Sigmoid(h.Ctx, curIn, curOut, dim)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	requireActUnaryICB(t, env, h, actUnaryICBCase{"Sigmoid_ICB", "torch.sigmoid(x)", -8, 8,
		func(b *gprogram.ProgramBuilder, in, out uint64, n int) *gprogram.ProgramBuilder {
			return b.Sigmoid(in, out, n)
		}, 2e-6, 7003})

	unary(t, env, h, "Sigmoid", "torch.sigmoid(x)", n, -8, 8,
		func(i, o backend.DevicePtr, n int) error { return me.Sigmoid(h.Ctx, i, o, n) }, 2e-6)

	t.Run("ICBCompilerLongTailOps_Sigmoid", func(t *testing.T) {
		const dim = 513
		in := harness.GenerateRandomFloats(9702, dim, -3, 3)
		actBuf, err := h.Driver.Alloc(int64(2*dim) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		require.NoError(t, h.Driver.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&in[0])), dim*4)))

		kb := gprogram.NewProgramBuilder()
		kb.Sigmoid(0, uint64(dim), dim)
		prog, err := kb.Build()
		require.NoError(t, err)
		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: actBuf})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		got := h.DownloadFloats(t, actBuf.Offset(int64(dim)*4, int64(dim)*4), dim)
		for i, x := range in {
			want := float32(1.0 / (1.0 + math.Exp(float64(-x))))
			assert.InDeltaf(t, want, got[i], 1e-4, "elem %d", i)
		}
	})

	t.Run("SigmoidInPlaceCoversEveryElementExactlyOnce", func(t *testing.T) {
		cpuSigmoid := func(in []float32) []float32 {
			out := make([]float32, len(in))
			for i, x := range in {
				out[i] = float32(1.0 / (1.0 + math.Exp(-float64(x))))
			}
			return out
		}

		for _, dim := range []int{1024, 6144, 1000, 4097, 65536} {
			t.Run(fmt.Sprintf("dim=%d", dim), func(t *testing.T) {
				in := harness.GenerateRandomFloats(int64(dim), dim, -4.0, 4.0)
				want := cpuSigmoid(in)

				dBuf := h.AllocAndUploadFloats(t, in)
				defer func() { _ = h.Driver.Free(dBuf) }()

				require.NoError(t, h.MathEng.Sigmoid(h.Ctx, dBuf, dBuf, dim))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dBuf, dim)

				for i := range want {
					assert.InDelta(t, want[i], got[i], 1e-6,
						"element %d: want sigmoid(%v)=%v, got %v", i, in[i], want[i], got[i])
					if t.Failed() {
						require.Failf(t, "failed", "first mismatch at %d of %d - stopping", i, dim)
					}
				}
			})
		}

		t.Run("repeated in-place runs are bit-identical", func(t *testing.T) {
			const dim = 6144
			in := harness.GenerateRandomFloats(99, dim, -4.0, 4.0)

			var first []float32
			for iter := 0; iter < 10; iter++ {
				dBuf := h.AllocAndUploadFloats(t, in)
				require.NoError(t, h.MathEng.Sigmoid(h.Ctx, dBuf, dBuf, dim))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dBuf, dim)
				_ = h.Driver.Free(dBuf)

				if iter == 0 {
					first = got
					continue
				}
				for i := range first {
					if first[i] != got[i] {
						require.Failf(t, "failed", "iteration %d differs from iteration 0 at element %d: %v vs %v",
							iter, i, first[i], got[i])
					}
				}
			}
		})
	})
}

func TestSoftCap(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	me := h.MathEng
	const n = 5000

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		capVal := float32(30.0)
		in := harness.GenerateRandomFloats(801, dim, -50.0, 50.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = %f * torch.tanh(x / %f)
result = x.numpy()
`, numIters, capVal, capVal)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.SoftCap(h.Ctx, curIn, curOut, capVal, dim)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	unary(t, env, h, "SoftCap", "30.0 * torch.tanh(x / 30.0)", n, -200, 200,
		func(i, o backend.DevicePtr, n int) error { return me.SoftCap(h.Ctx, i, o, 30.0, n) }, 2e-5)
}

func TestELU(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("ELU_MatchesPyTorch", func(t *testing.T) {
		in := seqTTS(12, 12)
		want := []float32{
			1.27142859, 1.12857139, 0.985714257, 0.842857122, 0.699999988, 0.557142854,
			0.414285719, 0.271428585, 0.128571436, -0.0141841574, -0.145418033, -0.259181798,
		}

		dIn := h.AllocAndUploadFloats(t, in)
		defer h.Driver.Free(dIn)
		dOut := h.AllocDevice(t, int64(len(in)*4))
		defer h.Driver.Free(dOut)

		require.NoError(t, h.MathEng.ELU(h.Ctx, dIn, dOut, len(in), 1.0))
		h.Synchronize(t)
		assertCloseF32(t, h.DownloadFloats(t, dOut, len(in)), want, 1e-6, "elu")
	})

	t.Run("ELU_MatchesTorch", func(t *testing.T) {
		const (
			n     = 4096
			alpha = float32(1.0)
		)
		in := harness.GenerateRandomFloats(4401, n, -4.0, 4.0)

		pyScript := fmt.Sprintf(`
import torch.nn.functional as F
result = F.elu(in_, alpha=%f).numpy()
`, alpha)
		want := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_": in})

		dIn := h.AllocAndUploadFloats(t, in)
		defer func() { _ = h.Driver.Free(dIn) }()
		dOut, err := h.Driver.Alloc(int64(n * 4))
		if err != nil {
			require.Failf(t, "failed", "Alloc out: %v", err)
		}
		defer func() { _ = h.Driver.Free(dOut) }()

		if err := h.MathEng.ELU(h.Ctx, dIn, dOut, n, alpha); err != nil {
			require.Failf(t, "failed", "ELU: %v", err)
		}
		h.Synchronize(t)

		got := h.DownloadFloats(t, dOut, n)
		harness.AssertCosineSimilarity(t, got, want, harness.DefaultCosineSimilarity)
		for i := range got {
			if diff := abs64(float64(got[i]) - float64(want[i])); diff > 1e-4 {
				assert.Failf(t, "failed", "drift at index %d: got %v want %v (diff %v)", i, got[i], want[i], diff)
			}
		}
	})
}

func TestSoftmaxCausal(t *testing.T) {
	t.Run("SoftmaxCausalKernel", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		for _, tc := range []struct {
			name            string
			rows, cols, off int
		}{
			{"square_from_zero", 16, 16, 0},
			{"chunk_offset", 8, 32, 8},
			{"wide", 12, 77, 0},
		} {
			t.Run(tc.name, func(t *testing.T) {
				n := tc.rows * tc.cols
				in := make([]float32, n)
				for i := range in {
					in[i] = float32(math.Sin(float64(i)*0.031)) * 3
				}
				const scale = 0.37

				dIn := h.AllocAndUploadFloats(t, in)
				dOut := h.AllocDevice(t, int64(n)*4)
				defer func() { _ = h.Driver.Free(dIn); _ = h.Driver.Free(dOut) }()
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "softmax_causal_kernel",
					[3]uint32{uint32(tc.rows), 1, 1}, [3]uint32{32, 1, 1},
					[]backend.DevicePtr{dIn, dOut},
					[]any{int32(tc.rows), int32(tc.cols), float32(scale), int32(tc.off)}))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dOut, n)

				for r := 0; r < tc.rows; r++ {
					last := tc.off + r

					mx := math.Inf(-1)
					for c := 0; c <= last && c < tc.cols; c++ {
						mx = math.Max(mx, float64(in[r*tc.cols+c])*scale)
					}
					var sum float64
					for c := 0; c <= last && c < tc.cols; c++ {
						sum += math.Exp(float64(in[r*tc.cols+c])*scale - mx)
					}
					var rowSum float64
					for c := 0; c < tc.cols; c++ {
						g := float64(got[r*tc.cols+c])
						if c > last {
							require.Zerof(t, g, "row %d col %d is above the diagonal and must be masked", r, c)
							continue
						}
						want := math.Exp(float64(in[r*tc.cols+c])*scale-mx) / sum
						require.InDeltaf(t, want, g, 1e-6, "row %d col %d", r, c)
						rowSum += g
					}
					require.InDeltaf(t, 1.0, rowSum, 1e-5, "row %d does not sum to 1", r)
				}
			})
		}
	})

	t.Run("TorchSoftmaxCausal", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		want, x := actsmSoftmaxTorch(t, env, actsmCausalCases, true)
		offs := make([]int, len(actsmCausalCases))
		for i := 1; i < len(actsmCausalCases); i++ {
			offs[i] = offs[i-1] + actsmCausalCases[i-1].rows*actsmCausalCases[i-1].cols
		}

		// checkCase compares one case against torch; entries above the diagonal must be exactly zero.
		checkCase := func(t *testing.T, c actsmSoftmaxCase, got, want []float32) {
			t.Helper()
			actsmRequireFinite(t, got, c.name)
			assertClose(t, got, want, 1e-5, c.name)
			for r := 0; r < c.rows; r++ {
				var sum float64
				for col := 0; col < c.cols; col++ {
					v := got[r*c.cols+col]
					if col > c.off+r {
						assert.Zerof(t, v, "row %d col %d is above the diagonal and must be exactly 0", r, col)
					}
					sum += float64(v)
				}
				assert.InDeltaf(t, 1.0, sum, 1e-4, "row %d does not sum to 1", r)
			}
		}

		t.Run("eager", func(t *testing.T) {
			for i, c := range actsmCausalCases {
				t.Run(c.name, func(t *testing.T) {
					n := c.rows * c.cols
					in := x[offs[i] : offs[i]+n]
					dIn := h.AllocAndUploadFloats(t, in)
					sent := make([]float32, n)
					for j := range sent {
						sent[j] = actsmSentinel
					}
					dOut := h.AllocAndUploadFloats(t, sent)
					defer func() { _ = h.Driver.Free(dIn); _ = h.Driver.Free(dOut) }()
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "softmax_causal_kernel",
						[3]uint32{uint32(c.rows), 1, 1}, [3]uint32{32, 1, 1},
						[]backend.DevicePtr{dIn, dOut},
						[]any{int32(c.rows), int32(c.cols), c.scale, int32(c.off)}))
					h.Synchronize(t)
					checkCase(t, c, h.DownloadFloats(t, dOut, n), want[i])
				})
			}
		})

		t.Run("icb", func(t *testing.T) {
			var pool actsmPool
			type region struct{ in, out uint64 }
			regs := make([]region, len(actsmCausalCases))
			for i, c := range actsmCausalCases {
				n := c.rows * c.cols
				regs[i].in = pool.put(x[offs[i] : offs[i]+n])
				regs[i].out = pool.reserve(n)
			}
			got := actsmRunICB(t, h, &pool, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
				for i, c := range actsmCausalCases {
					b = b.SoftmaxRowsCausal(regs[i].in, regs[i].out, c.rows, c.cols, c.off, c.scale)
				}
				return b
			})
			for i, c := range actsmCausalCases {
				t.Run(c.name, func(t *testing.T) {
					n := uint64(c.rows * c.cols)
					checkCase(t, c, got[regs[i].out:regs[i].out+n], want[i])
				})
			}
		})
	})
}

func TestSoftmax(t *testing.T) {
	env := torchref.Shared(t)
	h := harness.New(t)
	defer h.Close()
	fl := func(p backend.DevicePtr, off, cnt int) backend.DevicePtr {
		return p.Offset(int64(off)*4, int64(cnt)*4)
	}
	fill := func(pool []float32, off, n int, f func(int) float32) {
		for i := 0; i < n; i++ {
			pool[off+i] = f(i)
		}
	}
	runICB := func(t *testing.T, pool []float32, build func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder,
		readOff, readN int) []float32 {
		t.Helper()
		d := h.AllocAndUploadFloats(t, pool)
		defer func() { _ = h.Driver.Free(d) }()
		dW, err := h.Driver.Alloc(4096)
		require.NoError(t, err)
		defer h.Driver.Free(dW)
		prog, err := build(gprogram.NewProgramBuilder()).Build()
		require.NoError(t, err)
		c, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
			gcompile.PlannedBuffers{ActPool: d, Weights: dW})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, h.Ctx.Stream, c.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)
		return h.DownloadFloats(t, fl(d, readOff, readN), readN)
	}
	numIters := 20

	t.Run("TorchSoftmaxICB", func(t *testing.T) {
		want, x := actsmSoftmaxTorch(t, env, actsmSoftmaxCases, false)

		var pool actsmPool
		type region struct{ in, out uint64 }
		regs := make([]region, len(actsmSoftmaxCases))
		pos := 0
		for i, c := range actsmSoftmaxCases {
			n := c.rows * c.cols
			regs[i].in = pool.put(x[pos : pos+n])
			regs[i].out = pool.reserve(n)
			pos += n
		}
		got := actsmRunICB(t, h, &pool, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			for i, c := range actsmSoftmaxCases {
				b = b.SoftmaxRows(regs[i].in, regs[i].out, c.rows, c.cols, c.scale)
			}
			return b
		})
		for i, c := range actsmSoftmaxCases {
			t.Run(c.name, func(t *testing.T) {
				n := uint64(c.rows * c.cols)
				g := got[regs[i].out : regs[i].out+n]
				actsmRequireFinite(t, g, c.name)
				assertClose(t, g, want[i], 1e-5, c.name)
				for r := 0; r < c.rows; r++ {
					var sum float64
					for col := 0; col < c.cols; col++ {
						sum += float64(g[r*c.cols+col])
					}
					assert.InDeltaf(t, 1.0, sum, 1e-4, "row %d does not sum to 1", r)
				}
			})
		}
	})

	t.Run("Softmax", func(t *testing.T) {
		for _, sh := range []struct{ rows, cols int }{{4, 8192}, {3, 777}, {1, 32}} {
			x := harness.GenerateRandomFloats(7201, sh.rows*sh.cols, -20, 20)
			ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32)
protocol.save(y=torch.softmax(x * float(p["scale"]), dim=-1))
`, map[string]any{"scale": 1.0}, map[string]torchref.Tensor{"x": torchref.T(x, sh.rows, sh.cols)})

			dIn := h.AllocAndUploadFloats(t, x)
			dOut := h.AllocDevice(t, int64(len(x)*4))
			require.NoError(t, h.MathEng.Softmax(h.Ctx, dIn, dOut, sh.rows, sh.cols, 1.0))
			h.Synchronize(t)
			assertClose(t, h.DownloadFloats(t, dOut, len(x)), ref["y"].Data, 2e-6, "Softmax")
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}
	})

	t.Run("Softmax_NNShaders", func(t *testing.T) {
		rows := 4
		cols := 128
		total := rows * cols

		inData := harness.GenerateRandomFloats(501, total, -3.0, 3.0)

		dIn := h.AllocAndUploadFloats(t, inData)
		dOut := h.AllocDevice(t, int64(total*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.view(%d, %d)
out = torch.softmax(x, dim=-1)
result = out.view(-1).numpy()
`, rows, cols)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": inData})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.Softmax(h.Ctx, dIn, dOut, rows, cols, 1.0)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, total)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < total; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("ICBSoftmaxRows", func(t *testing.T) {
		const rows, cols = 12, 40
		n := rows * cols
		pool := make([]float32, 2*n)
		fill(pool, 0, n, func(i int) float32 { return float32(math.Sin(float64(i)*0.07)) * 4 })

		ref := h.AllocAndUploadFloats(t, pool)
		defer func() { _ = h.Driver.Free(ref) }()
		require.NoError(t, h.MathEng.Softmax(h.Ctx, fl(ref, 0, n), fl(ref, n, n), rows, cols, 0.7))
		h.Synchronize(t)
		want := h.DownloadFloats(t, fl(ref, n, n), n)

		got := runICB(t, pool, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.SoftmaxRows(0, uint64(n), rows, cols, 0.7)
		}, n, n)
		require.True(t, allFinite(got))
		for i := range want {
			require.InDeltaf(t, want[i], got[i], 1e-6, "softmax[%d]", i)
		}
	})
}

const (
	actsmSentinel = float32(-31337.5) // pre-fill for every not-yet-written pool element
	actsmGuard    = 256               // sentinel floats after the used pool: an over-write shows up here
)

type actsmPool struct{ data []float32 }

func (p *actsmPool) align() {
	for len(p.data)%4 != 0 {
		p.data = append(p.data, 0) // alignment padding is zero, not sentinel: it is never an output element
	}
}

func (p *actsmPool) put(v []float32) uint64 {
	p.align()
	off := uint64(len(p.data))
	p.data = append(p.data, v...)
	return off
}

func (p *actsmPool) reserve(n int) uint64 {
	p.align()
	off := uint64(len(p.data))
	for i := 0; i < n; i++ {
		p.data = append(p.data, actsmSentinel)
	}
	return off
}

func actsmRunICB(t *testing.T, h *harness.Harness, p *actsmPool, build func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder) []float32 {
	t.Helper()
	used := len(p.data)
	pool := append(append([]float32{}, p.data...), make([]float32, actsmGuard)...)
	for i := used; i < len(pool); i++ {
		pool[i] = actsmSentinel
	}
	d := h.AllocAndUploadFloats(t, pool)
	defer func() { _ = h.Driver.Free(d) }()
	dW, err := h.Driver.Alloc(256)
	require.NoError(t, err)
	defer func() { _ = h.Driver.Free(dW) }()

	prog, err := build(gprogram.NewProgramBuilder()).Build()
	require.NoError(t, err)
	c, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
		gcompile.PlannedBuffers{ActPool: d, Weights: dW})
	require.NoError(t, err)
	defer c.Release()
	require.NoError(t, h.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, h.Ctx.Stream, c.Resources))
	require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
	h.Synchronize(t)
	got := h.DownloadFloats(t, d, len(pool))
	for i := used; i < len(pool); i++ {
		require.Equalf(t, actsmSentinel, got[i], "guard float %d behind the pool was overwritten", i-used)
	}
	return got[:used]
}

func actsmRequireFinite(t *testing.T, got []float32, what string) {
	t.Helper()
	for i, v := range got {
		require.Falsef(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0), "%s: element %d is %v", what, i, v)
		require.NotEqualf(t, actsmSentinel, v, "%s: element %d was never written", what, i)
	}
}

var actsmSegments = []int{1, 5, 64, 1027, 4099}

func actsmTotal(segs []int) int {
	n := 0
	for _, s := range segs {
		n += s
	}
	return n
}

type actsmSoftmaxCase struct {
	name            string
	rows, cols, off int
	scale           float32
	lo, hi          float32
}

func actsmSoftmaxTorch(t *testing.T, env *torchref.Env, cases []actsmSoftmaxCase, causal bool) ([][]float32, []float32) {
	t.Helper()
	var x []float32
	params := make([][]float64, 0, len(cases))
	for i, c := range cases {
		x = append(x, harness.GenerateRandomFloats(int64(9100+i), c.rows*c.cols, c.lo, c.hi)...)
		params = append(params, []float64{float64(c.rows), float64(c.cols), float64(c.off), float64(c.scale)})
	}
	flag := 0
	if causal {
		flag = 1
	}
	ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32)
pos = 0
outs = []
for rows, cols, off, scale in p["cases"]:
    rows, cols, off = int(rows), int(cols), int(off)
    s = x[pos:pos + rows * cols].reshape(rows, cols) * torch.tensor(scale, dtype=torch.float32)
    pos += rows * cols
    if p["causal"]:
        r = torch.arange(rows)[:, None]
        c = torch.arange(cols)[None, :]
        s = s.masked_fill(c > r + off, float("-inf"))
    outs.append(torch.softmax(s, dim=-1).reshape(-1))
protocol.save(y=torch.cat(outs))
`, map[string]any{"cases": params, "causal": flag}, map[string]torchref.Tensor{"x": torchref.T(x, len(x))})
	y := ref["y"].Data
	require.Len(t, y, len(x))
	per := make([][]float32, len(cases))
	pos := 0
	for i, c := range cases {
		per[i] = y[pos : pos+c.rows*c.cols]
		pos += c.rows * c.cols
	}
	return per, x
}

var actsmCausalCases = []actsmSoftmaxCase{
	{"1x1", 1, 1, 0, 1.0, -4, 4},
	{"square16", 16, 16, 0, 0.37, -8, 8},
	{"square17", 17, 17, 0, 1.0, -8, 8},
	{"decode_row_full_cache", 1, 64, 63, 0.125, -30, 30},
	{"decode_row_partial_cache", 1, 300, 40, 1.0, -8, 8},
	{"chunk_offset", 8, 32, 8, 0.37, -8, 8},
	{"wide77", 12, 77, 0, 1.0, -8, 8},
	{"wide1000_scaled", 5, 1000, 0, 0.088, -20, 20},
	{"rows_pass_the_end", 4, 130, 128, 1.0, -8, 8},
	{"prefill_head_dim_scale", 64, 64, 0, 0.125, -30, 30},
	{"ragged_33x257", 33, 257, 200, 0.5, -8, 8},
	{"large_logits_stable", 6, 96, 4, 2.0, -60, 60}, // scaled logits reach +-120: expf overflows without max-subtraction
}

var actsmSoftmaxCases = []actsmSoftmaxCase{
	{"1x1", 1, 1, 0, 1.0, -4, 4},
	{"1x32", 1, 32, 0, 1.0, -20, 20},
	{"3x777", 3, 777, 0, 1.0, -20, 20},
	{"16x64_scaled", 16, 64, 0, 0.125, -30, 30},
	{"17x65_scaled", 17, 65, 0, 0.37, -8, 8},
	{"4x8192", 4, 8192, 0, 1.0, -20, 20},
	{"2x4099_peaked", 2, 4099, 0, 3.0, -10, 10},
	{"2x300_large_logits", 2, 300, 0, 2.0, -60, 60}, // scaled logits reach +-120: expf overflows without max-subtraction
}

type actUnaryICBCase struct {
	name   string
	expr   string
	lo, hi float32
	emit   func(b *gprogram.ProgramBuilder, in, out uint64, n int) *gprogram.ProgramBuilder
	relTol float64
	seed   int64
}

func requireActUnaryICB(t *testing.T, env *torchref.Env, h *harness.Harness, c actUnaryICBCase) {
	t.Helper()
	total := actsmTotal(actsmSegments)
	t.Run(c.name, func(t *testing.T) {
		x := harness.GenerateRandomFloats(c.seed, total, c.lo, c.hi)
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32)
protocol.save(y=`+c.expr+`)
`, nil, map[string]torchref.Tensor{"x": torchref.T(x, total)})
		require.Len(t, ref["y"].Data, total)

		var pool actsmPool
		type seg struct {
			in, out uint64
			n, base int
		}
		var segs []seg
		base := 0
		for _, n := range actsmSegments {
			in := pool.put(x[base : base+n])
			out := pool.reserve(n)
			segs = append(segs, seg{in, out, n, base})
			base += n
		}
		got := actsmRunICB(t, h, &pool, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			for _, s := range segs {
				b = c.emit(b, s.in, s.out, s.n)
			}
			return b
		})
		actsmRequireFinite(t, got, c.name)
		for _, s := range segs {
			assertClose(t, got[s.out:s.out+uint64(s.n)], ref["y"].Data[s.base:s.base+s.n], c.relTol, c.name)
		}
	})
}

type actGatedICBCase struct {
	name string
	expr string
	lim  float32
	emit func(b *gprogram.ProgramBuilder, g, u, out uint64, n int) *gprogram.ProgramBuilder
	tol  float64
}

func requireActGatedICB(t *testing.T, env *torchref.Env, h *harness.Harness, c actGatedICBCase) {
	t.Helper()
	total := actsmTotal(actsmSegments)
	t.Run(c.name, func(t *testing.T) {
		gate := harness.GenerateRandomFloats(8101, total, -c.lim, c.lim)
		up := harness.GenerateRandomFloats(8102, total, -6, 6)
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
g = torch.tensor(ins["g"], dtype=torch.float32)
u = torch.tensor(ins["u"], dtype=torch.float32)
protocol.save(y=`+c.expr+`)
`, nil, map[string]torchref.Tensor{"g": torchref.T(gate, total), "u": torchref.T(up, total)})
		require.Len(t, ref["y"].Data, total)

		var pool actsmPool
		type seg struct {
			g, u, out uint64
			n, base   int
		}
		var segs []seg
		base := 0
		for _, n := range actsmSegments {
			g := pool.put(gate[base : base+n])
			u := pool.put(up[base : base+n])
			out := pool.reserve(n)
			segs = append(segs, seg{g, u, out, n, base})
			base += n
		}
		got := actsmRunICB(t, h, &pool, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			for _, s := range segs {
				b = c.emit(b, s.g, s.u, s.out, s.n)
			}
			return b
		})
		actsmRequireFinite(t, got, c.name)
		for _, s := range segs {
			assertClose(t, got[s.out:s.out+uint64(s.n)], ref["y"].Data[s.base:s.base+s.n], c.tol, c.name)
		}
	})
}

type actGatedEagerCase struct {
	name, expr string
	call       func(g, u, o backend.DevicePtr, n int) error
	relTol     float64
}

func requireActGatedEager(t *testing.T, env *torchref.Env, h *harness.Harness, gate, up []float32, c actGatedEagerCase) {
	t.Helper()
	n := len(gate)
	t.Run(c.name, func(t *testing.T) {
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
g = torch.tensor(ins["g"], dtype=torch.float32)
u = torch.tensor(ins["u"], dtype=torch.float32)
protocol.save(y=`+c.expr+`)
`, nil, map[string]torchref.Tensor{"g": torchref.T(gate, n), "u": torchref.T(up, n)})

		dG := h.AllocAndUploadFloats(t, gate)
		dU := h.AllocAndUploadFloats(t, up)
		dO := h.AllocDevice(t, int64(n*4))
		defer func() { _ = h.Driver.Free(dG); _ = h.Driver.Free(dU); _ = h.Driver.Free(dO) }()
		require.NoError(t, c.call(dG, dU, dO, n))
		h.Synchronize(t)
		assertClose(t, h.DownloadFloats(t, dO, n), ref["y"].Data, c.relTol, c.name)
	})
}
