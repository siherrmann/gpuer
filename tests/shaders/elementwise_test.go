package shaders

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRowScale(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("RowScale_ScalesRows", func(t *testing.T) {
		const rows, cols = 5, 7
		in := harness.GenerateRandomFloats(1600, rows*cols, -2, 2)
		sc := harness.GenerateRandomFloats(1700, rows, -1.5, 1.5)

		dIn := h.AllocAndUploadFloats(t, in)
		defer h.Driver.Free(dIn)
		dSc := h.AllocAndUploadFloats(t, sc)
		defer h.Driver.Free(dSc)
		dOut := h.AllocDevice(t, int64(rows*cols*4))
		defer h.Driver.Free(dOut)

		require.NoError(t, h.MathEng.RowScale(h.Ctx, dIn, dSc, dOut, rows, cols))
		h.Synchronize(t)
		got := h.DownloadFloats(t, dOut, rows*cols)

		want := make([]float64, rows*cols)
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				want[r*cols+c] = float64(in[r*cols+c]) * float64(sc[r])
			}
		}
		assertCloseF64(t, got, want, 1e-6, "row scale")
	})

	t.Run("TorchRowScale", func(t *testing.T) {
		// {rows, cols}: includes a multi-block case (4.2M elements).
		shapes := [][2]int{{1, 1}, {1, 300}, {300, 1}, {6, 17}, {17, 256}, {33, 1000}, {1031, 4099}}
		var dims, inLens, scaleLens []int
		for _, s := range shapes {
			dims = append(dims, s[0], s[1])
			inLens = append(inLens, s[0]*s[1])
			scaleLens = append(scaleLens, s[0])
		}
		x := eltConcat(32000, inLens, -2, 2)
		scale := eltConcat(32100, scaleLens, -3, 3)
		scale[0] = 0 // a zero row factor
		want := harness.RunPyTorchReference(t, pyEltRowScale, map[string]any{"x": x, "scale": scale, "dims": eltInt32(dims)})
		require.Len(t, want, eltSum(inLens))

		inOff, sOff := 0, 0
		for _, s := range shapes {
			rows, cols := s[0], s[1]
			n := rows * cols
			is, ss := inOff, sOff
			inOff += n
			sOff += rows
			t.Run(fmt.Sprintf("rows=%d/cols=%d", rows, cols), func(t *testing.T) {
				dIn, dScale, dOut := eltUpload(t, h, eltSegment(x, is, n)), eltUpload(t, h, eltSegment(scale, ss, rows)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.RowScale(h.Ctx, dIn, dScale, dOut, rows, cols))
				h.Synchronize(t)
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, is, n), 1e-6, 1e-6)
			})
		}
	})

	t.Run("RowScale_ScalesEachRowByItsOwnFactor", func(t *testing.T) {
		const rows, cols = 6, 17
		in := harness.GenerateRandomFloats(4601, rows*cols, -2.0, 2.0)
		scale := harness.GenerateRandomFloats(4602, rows, 0.1, 3.0)

		want := make([]float32, rows*cols)
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				want[r*cols+c] = in[r*cols+c] * scale[r]
			}
		}

		dIn := h.AllocAndUploadFloats(t, in)
		defer func() { _ = h.Driver.Free(dIn) }()
		dScale := h.AllocAndUploadFloats(t, scale)
		defer func() { _ = h.Driver.Free(dScale) }()
		dOut, err := h.Driver.Alloc(int64(rows * cols * 4))
		if err != nil {
			require.Failf(t, "failed", "Alloc out: %v", err)
		}
		defer func() { _ = h.Driver.Free(dOut) }()

		if err := h.MathEng.RowScale(h.Ctx, dIn, dScale, dOut, rows, cols); err != nil {
			require.Failf(t, "failed", "RowScale: %v", err)
		}
		h.Synchronize(t)

		got := h.DownloadFloats(t, dOut, rows*cols)
		for i := range got {
			if diff := abs64(float64(got[i]) - float64(want[i])); diff > 1e-5 {
				assert.Failf(t, "failed", "drift at index %d: got %v want %v (diff %v)", i, got[i], want[i], diff)
			}
		}
	})
}

func TestElementwiseAdd(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		a := harness.GenerateRandomFloats(1001, dim, -5.0, 5.0)
		b := harness.GenerateRandomFloats(1002, dim, -5.0, 5.0)

		dA := h.AllocAndUploadFloats(t, a)
		dB := h.AllocAndUploadFloats(t, b)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dA)
			_ = h.Driver.Free(dB)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = a_val.clone()
y = b_val.clone()
for _ in range(%d):
    x = x + y
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"a_val": a, "b_val": b})

		curA := dA
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.ElementwiseAdd(h.Ctx, curA, dB, curOut, dim)
			require.NoError(t, err)
			curA, curOut = curOut, curA
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curA, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchElementwiseAdd", func(t *testing.T) {
		a := eltConcat(21000, eltSizes, -5, 5)
		b := eltConcat(21100, eltSizes, -5, 5)
		want := harness.RunPyTorchReference(t, pyEltAdd, map[string]any{"a": a, "b": b})
		require.Len(t, want, eltSum(eltSizes))

		off := 0
		for _, n := range eltSizes {
			start := off
			off += n
			t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
				dA, dB, dOut := eltUpload(t, h, eltSegment(a, start, n)), eltUpload(t, h, eltSegment(b, start, n)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.ElementwiseAdd(h.Ctx, dA, dB, dOut, n))
				h.Synchronize(t)
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, start, n), 1e-6, 1e-6)
			})
		}
	})
}

func TestElementwiseMul(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		a := harness.GenerateRandomFloats(3001, dim, -2.0, 2.0)
		b := harness.GenerateRandomFloats(3002, dim, 0.8, 1.05)

		dA := h.AllocAndUploadFloats(t, a)
		dB := h.AllocAndUploadFloats(t, b)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dA)
			_ = h.Driver.Free(dB)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = a_val.clone()
y = b_val.clone()
for _ in range(%d):
    x = x * y
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"a_val": a, "b_val": b})

		curA := dA
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.ElementwiseMul(h.Ctx, curA, dB, curOut, dim)
			require.NoError(t, err)
			curA, curOut = curOut, curA
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curA, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-3, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchElementwiseMul", func(t *testing.T) {
		a := eltConcat(22000, eltSizes, -4, 4)
		b := eltConcat(22100, eltSizes, -3, 3)
		want := harness.RunPyTorchReference(t, pyEltMul, map[string]any{"a": a, "b": b})
		require.Len(t, want, eltSum(eltSizes))

		off := 0
		for _, n := range eltSizes {
			start := off
			off += n
			t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
				dA, dB, dOut := eltUpload(t, h, eltSegment(a, start, n)), eltUpload(t, h, eltSegment(b, start, n)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.ElementwiseMul(h.Ctx, dA, dB, dOut, n))
				h.Synchronize(t)
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, start, n), 1e-6, 1e-6)
			})
		}
	})
}

func TestScale(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		factor := float32(0.95)
		in := harness.GenerateRandomFloats(5001, dim, -5.0, 5.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = x * %f
result = x.numpy()
`, numIters, factor)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.Scale(h.Ctx, curIn, curOut, dim, factor)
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

	t.Run("ICBBulkBarrierProbe_TwoCommandChain_BarrierOnConsumer", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()

		fn, err := bh.ICBKernel("scale_kernel")
		require.NoError(t, err)

		const dim = 32
		bufA, err := bh.D.Alloc(dim * 4)
		require.NoError(t, err)
		defer bh.D.Free(bufA)
		bufB, err := bh.D.Alloc(dim * 4)
		require.NoError(t, err)
		defer bh.D.Free(bufB)
		bufC, err := bh.D.Alloc(dim * 4)
		require.NoError(t, err)
		defer bh.D.Free(bufC)

		seedA := make([]float32, dim)
		for i := range seedA {
			seedA[i] = 2.0
		}
		require.NoError(t, bh.D.MemcpyH2D(bufA, unsafe.Slice((*byte)(unsafe.Pointer(&seedA[0])), dim*4)))
		poison := make([]float32, dim)
		for i := range poison {
			poison[i] = 999.0
		}
		require.NoError(t, bh.D.MemcpyH2D(bufB, unsafe.Slice((*byte)(unsafe.Pointer(&poison[0])), dim*4)))

		mk := func(v uint32) backend.DevicePtr {
			p, err := bh.D.Alloc(4)
			require.NoError(t, err)
			require.NoError(t, bh.D.MemcpyH2D(p, unsafe.Slice((*byte)(unsafe.Pointer(&v)), 4)))
			return p
		}
		mkF := func(v float32) backend.DevicePtr {
			p, err := bh.D.Alloc(4)
			require.NoError(t, err)
			require.NoError(t, bh.D.MemcpyH2D(p, unsafe.Slice((*byte)(unsafe.Pointer(&v)), 4)))
			return p
		}
		cDim := mk(dim)
		cFactor1 := mkF(3.0)
		cFactor2 := mkF(5.0)

		icb, err := bh.D.NewPlannedCommandBuffer(2)
		require.NoError(t, err)
		grid := [3]uint32{1, 1, 1}
		tg := [3]uint32{32, 1, 1}

		cmd0 := icb.CommandAtIndex(0)
		cmd0.SetComputePipelineState(fn)
		cmd0.SetKernelBuffer(bufA, 0, 0)
		cmd0.SetKernelBuffer(bufB, 0, 1)
		cmd0.SetKernelBuffer(cDim, 0, 2)
		cmd0.SetKernelBuffer(cFactor1, 0, 3)
		cmd0.ConcurrentDispatchThreadgroups(grid, tg)

		cmd1 := icb.CommandAtIndex(1)
		cmd1.SetComputePipelineState(fn)
		cmd1.SetKernelBuffer(bufB, 0, 0)
		cmd1.SetKernelBuffer(bufC, 0, 1)
		cmd1.SetKernelBuffer(cDim, 0, 2)
		cmd1.SetKernelBuffer(cFactor2, 0, 3)
		cmd1.ConcurrentDispatchThreadgroups(grid, tg)
		cmd1.SetBarrier()

		resources := []backend.DevicePtr{bufA, bufB, bufC, cDim, cFactor1, cFactor2}
		require.NoError(t, bh.D.ExecutePlannedBulk(icb, 2, bh.Ctx.Stream, resources))
		require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(t, bh.D.SynchronizeDevice())

		out := downloadFloatsTB(t, bh.D, bufC, dim)
		for i, v := range out {
			require.InDeltaf(t, 30.0, v, 1e-3, "bufC[%d]: expected 2*3*5=30 (correctly ordered), got %v", i, v)
		}
	})

	t.Run("TorchScale", func(t *testing.T) {
		factors := []float32{0.5, -1.7, 0, 3.25, -0.001, 1, 12.5, 0.95}
		require.Len(t, factors, len(eltSizes))
		x := eltConcat(23000, eltSizes, -5, 5)
		want := harness.RunPyTorchReference(t, pyEltScale, map[string]any{
			"x": x, "sizes": eltInt32(eltSizes), "params": factors,
		})
		require.Len(t, want, eltSum(eltSizes))

		off := 0
		for i, n := range eltSizes {
			start, f := off, factors[i]
			off += n
			t.Run(fmt.Sprintf("n=%d/factor=%g", n, f), func(t *testing.T) {
				dIn, dOut := eltUpload(t, h, eltSegment(x, start, n)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.Scale(h.Ctx, dIn, dOut, n, f))
				h.Synchronize(t)
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, start, n), 1e-6, 1e-6)
			})
		}
	})
}

func TestResidualAdd(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		accum := harness.GenerateRandomFloats(6001, dim, -3.0, 3.0)
		residual := harness.GenerateRandomFloats(6002, dim, -1.0, 1.0)

		dAccum := h.AllocAndUploadFloats(t, accum)
		dResidual := h.AllocAndUploadFloats(t, residual)
		defer func() {
			_ = h.Driver.Free(dAccum)
			_ = h.Driver.Free(dResidual)
		}()

		pyScript := fmt.Sprintf(`
x = accum_val.clone()
res = residual_val.clone()
for _ in range(%d):
    x = x + res
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"accum_val": accum, "residual_val": residual})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.ResidualAdd(h.Ctx, dAccum, dResidual, dim)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dAccum, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchResidualAdd", func(t *testing.T) {
		accum := eltConcat(24000, eltSizes, -3, 3)
		residual := eltConcat(24100, eltSizes, -1, 1)
		want := harness.RunPyTorchReference(t, pyEltResidualAdd, map[string]any{"accum": accum, "residual": residual})
		require.Len(t, want, eltSum(eltSizes))

		off := 0
		for _, n := range eltSizes {
			start := off
			off += n
			t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
				dAccum, dRes := eltUpload(t, h, eltSegment(accum, start, n)), eltUpload(t, h, eltSegment(residual, start, n))
				require.NoError(t, h.MathEng.ResidualAdd(h.Ctx, dAccum, dRes, n))
				h.Synchronize(t)
				eltAssertClose(t, h.DownloadFloats(t, dAccum, n), eltSegment(want, start, n), 1e-6, 1e-6)
			})
		}
	})
}

func TestBiasAdd(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		numRows := 16
		numCols := 128
		total := numRows * numCols
		in := harness.GenerateRandomFloats(7001, total, -3.0, 3.0)
		bias := harness.GenerateRandomFloats(7002, numCols, -0.5, 0.5)

		dIn := h.AllocAndUploadFloats(t, in)
		dBias := h.AllocAndUploadFloats(t, bias)
		dOut := h.AllocDevice(t, int64(total*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dBias)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.view(%d, %d).clone()
b = bias_val.view(1, %d)
for _ in range(%d):
    x = x + b
result = x.view(-1).numpy()
`, numRows, numCols, numCols, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in, "bias_val": bias})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.BiasAdd(h.Ctx, curIn, dBias, curOut, numRows, numCols)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, total)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < total; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchBiasAdd", func(t *testing.T) {
		// {rows, cols}: single element/row/column, tile-boundary rows (16/17), ragged cols, wide model-like rows.
		shapes := [][2]int{{1, 1}, {1, 128}, {16, 1}, {7, 33}, {16, 128}, {17, 129}, {64, 513}, {5, 2048}}
		var dims, inLens, biasLens []int
		for _, s := range shapes {
			dims = append(dims, s[0], s[1])
			inLens = append(inLens, s[0]*s[1])
			biasLens = append(biasLens, s[1])
		}
		x := eltConcat(25000, inLens, -3, 3)
		bias := eltConcat(25100, biasLens, -0.5, 0.5)
		want := harness.RunPyTorchReference(t, pyEltBiasAdd, map[string]any{"x": x, "bias": bias, "dims": eltInt32(dims)})
		require.Len(t, want, eltSum(inLens))

		inOff, bOff := 0, 0
		for _, s := range shapes {
			rows, cols := s[0], s[1]
			n := rows * cols
			is, bs := inOff, bOff
			inOff += n
			bOff += cols
			t.Run(fmt.Sprintf("rows=%d/cols=%d", rows, cols), func(t *testing.T) {
				dIn, dBias, dOut := eltUpload(t, h, eltSegment(x, is, n)), eltUpload(t, h, eltSegment(bias, bs, cols)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.BiasAdd(h.Ctx, dIn, dBias, dOut, rows, cols))
				h.Synchronize(t)
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, is, n), 1e-6, 1e-6)
			})
		}
	})
}

func TestBiasAddNCHW(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		batch := 2
		channels := 8
		spatial := 64
		total := batch * channels * spatial
		in := harness.GenerateRandomFloats(8001, total, -3.0, 3.0)
		bias := harness.GenerateRandomFloats(8002, channels, -0.5, 0.5)

		dIn := h.AllocAndUploadFloats(t, in)
		dBias := h.AllocAndUploadFloats(t, bias)
		dOut := h.AllocDevice(t, int64(total*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dBias)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.view(%d, %d, %d).clone()
b = bias_val.view(1, %d, 1)
for _ in range(%d):
    x = x + b
result = x.view(-1).numpy()
`, batch, channels, spatial, channels, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in, "bias_val": bias})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.BiasAddNCHW(h.Ctx, curIn, dBias, curOut, batch, channels, spatial)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, total)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < total; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchBiasAddNCHW", func(t *testing.T) {
		// {batch, channels, spatial}
		shapes := [][3]int{{1, 1, 1}, {2, 8, 64}, {1, 3, 257}, {3, 17, 100}, {4, 64, 49}, {1, 320, 256}}
		var dims, inLens, biasLens []int
		for _, s := range shapes {
			dims = append(dims, s[0], s[1], s[2])
			inLens = append(inLens, s[0]*s[1]*s[2])
			biasLens = append(biasLens, s[1])
		}
		x := eltConcat(26000, inLens, -3, 3)
		bias := eltConcat(26100, biasLens, -0.5, 0.5)
		want := harness.RunPyTorchReference(t, pyEltBiasAddNCHW, map[string]any{"x": x, "bias": bias, "dims": eltInt32(dims)})
		require.Len(t, want, eltSum(inLens))

		inOff, bOff := 0, 0
		for _, s := range shapes {
			b, c, sp := s[0], s[1], s[2]
			n := b * c * sp
			is, bs := inOff, bOff
			inOff += n
			bOff += c
			t.Run(fmt.Sprintf("b=%d/c=%d/spatial=%d", b, c, sp), func(t *testing.T) {
				dIn, dBias, dOut := eltUpload(t, h, eltSegment(x, is, n)), eltUpload(t, h, eltSegment(bias, bs, c)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.BiasAddNCHW(h.Ctx, dIn, dBias, dOut, b, c, sp))
				h.Synchronize(t)
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, is, n), 1e-6, 1e-6)
			})
		}
	})
}

func TestSqrt(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	me := h.MathEng
	const n = 5000

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		in := harness.GenerateRandomFloats(9001, dim, 1.1, 10.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = torch.sqrt(x)
result = x.numpy()
`, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.Sqrt(h.Ctx, curIn, curOut, dim)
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

	t.Run("TorchSqrt", func(t *testing.T) {
		// Domain [0, 1e4]; the first element of every case is forced to exactly 0.
		x := eltConcat(27000, eltSizes, 0, 1e4)
		off := 0
		for _, n := range eltSizes {
			x[off] = 0
			off += n
		}
		want := harness.RunPyTorchReference(t, pyEltSqrt, map[string]any{"x": x})
		require.Len(t, want, eltSum(eltSizes))

		off = 0
		for _, n := range eltSizes {
			start := off
			off += n
			t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
				dIn, dOut := eltUpload(t, h, eltSegment(x, start, n)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.Sqrt(h.Ctx, dIn, dOut, n))
				h.Synchronize(t)
				// fp32 sqrt is correctly rounded in torch; GPU sqrtf is within 1 ulp (~1.2e-7 rel).
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, start, n), 5e-7, 0)
			})
		}
	})

	unary(t, env, h, "Sqrt", "torch.sqrt(x)", n, 0.01, 40,
		func(i, o backend.DevicePtr, n int) error { return me.Sqrt(h.Ctx, i, o, n) }, 2e-6)
}

func TestExp(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)
	me := h.MathEng
	const n = 5000

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		in := harness.GenerateRandomFloats(9101, dim, -2.0, 2.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := `result = torch.exp(in_val).numpy()`
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.Exp(h.Ctx, dIn, dOut, dim)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchExp", func(t *testing.T) {
		// [-20, 10] spans ~2e-9 to ~2.2e4; expf error grows with |x|, so rtol 1e-5 bounds it.
		x := eltConcat(28000, eltSizes, -20, 10)
		off := 0
		for _, n := range eltSizes {
			x[off] = 0 // exp(0) == 1 exactly
			off += n
		}
		want := harness.RunPyTorchReference(t, pyEltExp, map[string]any{"x": x})
		require.Len(t, want, eltSum(eltSizes))

		off = 0
		for _, n := range eltSizes {
			start := off
			off += n
			t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
				dIn, dOut := eltUpload(t, h, eltSegment(x, start, n)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.Exp(h.Ctx, dIn, dOut, n))
				h.Synchronize(t)
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, start, n), 1e-5, 1e-30)
			})
		}
	})

	unary(t, env, h, "Exp", "torch.exp(x)", n, -6, 6,
		func(i, o backend.DevicePtr, n int) error { return me.Exp(h.Ctx, i, o, n) }, 2e-6)
}

func TestLogEpsilon(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		const floor = float32(1e-3)
		in := harness.GenerateRandomFloats(9151, dim, 0.0, 50.0)
		in[0] = 0 // silence maps to log(floor)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		require.NoError(t, h.MathEng.LogEpsilon(h.Ctx, dIn, dOut, dim, floor))
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, dim)
		for i := 0; i < dim; i++ {
			want := math.Log(float64(in[i]) + float64(floor))
			assert.InDelta(t, want, float64(actualOut[i]), 1e-5, fmt.Sprintf("log mismatch at index %d", i))
		}
	})

	t.Run("TorchLogEpsilon", func(t *testing.T) {
		// Per-case additive floors over non-negative mel energies (uniform, log-uniform 1e-8..1e4, exact zeros).
		floors := []float32{1e-3, 1e-6, 1e-10, 1e-3, 2.0 / 65536, 1e-5, 1, 1e-3}
		require.Len(t, floors, len(eltSizes))
		x := eltConcat(31000, eltSizes, 0, 50)
		off := 0
		for _, n := range eltSizes {
			x[off] = 0
			for j := 1; j < n; j += 3 { // every third element: log-uniform magnitude
				x[off+j] = float32(math.Pow(10, float64(x[off+j])/50*12-8)) // 1e-8 .. 1e4
			}
			off += n
		}
		want := harness.RunPyTorchReference(t, pyEltLogEpsilon, map[string]any{
			"x": x, "sizes": eltInt32(eltSizes), "params": floors,
		})
		require.Len(t, want, eltSum(eltSizes))

		off = 0
		for i, n := range eltSizes {
			start, f := off, floors[i]
			off += n
			t.Run(fmt.Sprintf("n=%d/floor=%g", n, f), func(t *testing.T) {
				dIn, dOut := eltUpload(t, h, eltSegment(x, start, n)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.LogEpsilon(h.Ctx, dIn, dOut, n, f))
				h.Synchronize(t)
				// logf is a few ulp; outputs are O(1..20) so rtol 1e-5 / atol 1e-5 is tight but safe.
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, start, n), 1e-5, 1e-5)
			})
		}
	})
}

func TestClamp(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		minVal := float32(-1.0)
		maxVal := float32(1.0)
		in := harness.GenerateRandomFloats(9201, dim, -5.0, 5.0)

		dIn := h.AllocAndUploadFloats(t, in)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.clone()
for _ in range(%d):
    x = torch.clamp(x, %f, %f)
result = x.numpy()
`, numIters, minVal, maxVal)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": in})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.Clamp(h.Ctx, curIn, curOut, dim, minVal, maxVal)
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

	t.Run("TorchClamp", func(t *testing.T) {
		// {min, max} per size: symmetric, asymmetric, one-sided, degenerate min==max, wide (no-op) and narrow.
		bounds := [][2]float32{{-1, 1}, {-0.5, 2}, {0, 6}, {0.25, 0.25}, {-100, 100}, {-0.01, 0.01}, {-3, -1}, {-6, 6}}
		require.Len(t, bounds, len(eltSizes))
		params := make([]float32, 0, 2*len(bounds))
		for _, b := range bounds {
			params = append(params, b[0], b[1])
		}
		x := eltConcat(29000, eltSizes, -8, 8)
		// Plant exact boundary values at the start of each case.
		off := 0
		for i, n := range eltSizes {
			x[off] = bounds[i][0]
			if n > 1 {
				x[off+1] = bounds[i][1]
			}
			off += n
		}
		want := harness.RunPyTorchReference(t, pyEltClamp, map[string]any{
			"x": x, "sizes": eltInt32(eltSizes), "params": params,
		})
		require.Len(t, want, eltSum(eltSizes))

		off = 0
		for i, n := range eltSizes {
			start, b := off, bounds[i]
			off += n
			t.Run(fmt.Sprintf("n=%d/min=%g/max=%g", n, b[0], b[1]), func(t *testing.T) {
				dIn, dOut := eltUpload(t, h, eltSegment(x, start, n)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.Clamp(h.Ctx, dIn, dOut, n, b[0], b[1]))
				h.Synchronize(t)
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, start, n), 0, 0)
			})
		}
	})
}

func TestSubkernelCombinations(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("RMSNorm_Scale_ResidualAdd_Chain", func(t *testing.T) {
		dim := 256
		eps := float32(1e-5)
		scaleVal := float32(0.5)

		inA := harness.GenerateRandomFloats(401, dim, -2.0, 2.0)
		wNorm := harness.GenerateRandomFloats(402, dim, 0.5, 1.5)
		inResidual := harness.GenerateRandomFloats(403, dim, -1.0, 1.0)

		offInA := uint64(0)
		offNormOut := uint64(dim)
		offScaleOut := uint64(dim * 2)
		offResOut := uint64(dim * 3)
		offResIn := uint64(dim * 4)
		totalAct := dim * 5
		totalActWithBarrier := totalAct + 64

		dWeights := h.AllocAndUploadFloats(t, wNorm)
		defer h.Driver.Free(dWeights)

		kb := gprogram.NewProgramBuilder()
		kb.
			RMSNorm(offInA, 0, offNormOut, dim, eps, 0).
			Scale(offNormOut, offScaleOut, dim, scaleVal).
			ResidualAdd(offResIn, offScaleOut, offResOut, dim, 1.0)

		prog, errProg := kb.Build()
		require.NoError(t, errProg)

		runner := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runner.Close()

		require.NoError(t, runner.EnsureBuffers(totalActWithBarrier))

		_ = h.Driver.MemcpyH2D(runner.ActivationPool().Offset(int64(offInA*4), int64(dim*4)), unsafe.Slice((*byte)(unsafe.Pointer(&inA[0])), dim*4))
		_ = h.Driver.MemcpyH2D(runner.ActivationPool().Offset(int64(offResIn*4), int64(dim*4)), unsafe.Slice((*byte)(unsafe.Pointer(&inResidual[0])), dim*4))

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 128, ActiveBatchSize: 1}
		st.Pad[0] = uint32(totalAct)

		errExec := runner.ExecutePlanned(h.Ctx, prog, st, totalActWithBarrier, gengine.VMBuffers{Weights: dWeights})
		require.NoError(t, errExec)
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		actual := h.DownloadFloats(t, runner.ActivationPool().Offset(int64(offResOut*4), int64(dim*4)), dim)

		pyScript := fmt.Sprintf(`
in_a = in_a_vec
w_norm = w_norm_vec
in_res = in_res_vec

# RMSNorm (Gemma Style: 1 + w)
inv_rms = torch.rsqrt(torch.mean(in_a * in_a) + %f)
normed = in_a * inv_rms * (1.0 + w_norm)

scaled = normed * %f
result = (in_res + scaled).numpy()
`, eps, scaleVal)

		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{
			"in_a_vec":   inA,
			"w_norm_vec": wNorm,
			"in_res_vec": inResidual,
		})
		harness.AssertCosineSimilarity(t, actual, refOut, 0.9999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actual[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("GEMV_GeGLU_GEMV_Chain", func(t *testing.T) {
		inDim := 128
		interDim := 256
		outDim := 128

		inX := harness.GenerateRandomFloats(501, inDim, -1.0, 1.0)
		wGate := harness.GenerateRandomFloats(502, interDim*inDim, -0.1, 0.1)
		wUp := harness.GenerateRandomFloats(503, interDim*inDim, -0.1, 0.1)
		wDown := harness.GenerateRandomFloats(504, outDim*interDim, -0.1, 0.1)

		var allW []float32
		offWGate := uint64(len(allW) * 4)
		allW = append(allW, wGate...)
		offWUp := uint64(len(allW) * 4)
		allW = append(allW, wUp...)
		offWDown := uint64(len(allW) * 4)
		allW = append(allW, wDown...)

		dW := h.AllocAndUploadFloats(t, allW)
		defer h.Driver.Free(dW)

		offIn := uint64(0)
		offGate := uint64(inDim)
		offUp := uint64(inDim + interDim)
		offAct := uint64(inDim + interDim*2)
		offFinal := uint64(inDim + interDim*3)
		totalAct := inDim + interDim*3 + outDim
		totalActWithBarrier := totalAct + 64

		kb := gprogram.NewProgramBuilder()
		kb.
			DenseGEMV(offIn, offWGate, offGate, inDim, interDim).
			DenseGEMV(offIn, offWUp, offUp, inDim, interDim).
			GeGLU(offGate, offUp, offAct, interDim).
			DenseGEMV(offAct, offWDown, offFinal, interDim, outDim)

		prog, errProg := kb.Build()
		require.NoError(t, errProg)

		runner := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runner.Close()

		require.NoError(t, runner.EnsureBuffers(totalActWithBarrier))
		_ = h.Driver.MemcpyH2D(runner.ActivationPool().Offset(int64(offIn*4), int64(inDim*4)), unsafe.Slice((*byte)(unsafe.Pointer(&inX[0])), inDim*4))

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 128, ActiveBatchSize: 1}
		st.Pad[0] = uint32(totalAct)

		errExec := runner.ExecutePlanned(h.Ctx, prog, st, totalActWithBarrier, gengine.VMBuffers{Weights: dW})
		require.NoError(t, errExec)
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		actual := h.DownloadFloats(t, runner.ActivationPool().Offset(int64(offFinal*4), int64(outDim*4)), outDim)

		pyScript := fmt.Sprintf(`
import torch.nn.functional as F

x = in_x_vec.unsqueeze(0)
w_g = w_gate_mat.reshape(%d, %d)
w_u = w_up_mat.reshape(%d, %d)
w_d = w_down_mat.reshape(%d, %d)

gate = F.linear(x, w_g)
up = F.linear(x, w_u)
gelu_act = F.gelu(gate, approximate='tanh')
act_out = gelu_act * up
out = F.linear(act_out, w_d).squeeze(0)

result = out.numpy()
`, interDim, inDim, interDim, inDim, outDim, interDim)

		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{
			"in_x_vec":   inX,
			"w_gate_mat": wGate,
			"w_up_mat":   wUp,
			"w_down_mat": wDown,
		})
		harness.AssertCosineSimilarity(t, actual, refOut, 0.9999)
		for i := 0; i < outDim; i++ {
			assert.InDelta(t, refOut[i], actual[i], 1e-3, fmt.Sprintf("drift at index %d", i))
		}
	})
}
