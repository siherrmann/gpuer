//go:build metal || darwin

package math

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

func BenchmarkMathEngine_MatMulCustom(b *testing.B) {
	d := metal.NewDriver()
	if err := d.Init(); err != nil {
		b.Skip("Metal is not supported in this environment")
	}
	mathEng, err := NewMathEngine(d)
	if err != nil {
		b.Fatalf("new metal math engine: %v", err)
	}
	defer mathEng.Close()

	stream, _ := d.CreateStream()
	defer d.DestroyStream(stream)
	ctx := backend.DriverContext{Driver: d, Stream: stream}

	m, n, k := 4096, 320, 320
	hA := make([]float32, m*k)
	hB := make([]float32, n*k)
	for i := range hA {
		hA[i] = float32((i%13)-6) * 0.05
	}
	for i := range hB {
		hB[i] = float32((i%11)-5) * 0.05
	}
	dA, _ := d.Alloc(int64(len(hA) * 4))
	dB, _ := d.Alloc(int64(len(hB) * 4))
	dOut, _ := d.Alloc(int64(m * n * 4))
	defer d.Free(dA)
	defer d.Free(dB)
	defer d.Free(dOut)
	_ = d.MemcpyH2D(dA, testFloat32ToBytes(hA))
	_ = d.MemcpyH2D(dB, testFloat32ToBytes(hB))

	b.Run("naive", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if err := mathEng.fallbackGemm(false, true, m, n, k, 1.0, dA, k, dB, k, 0.0, dOut, n, stream); err != nil {
				b.Fatalf("naive: %v", err)
			}
			_ = d.SynchronizeDevice()
		}
	})
	b.Run("MatMulCustom_DenseGemm", func(b *testing.B) {
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if err := mathEng.MatMulCustom(ctx, dA, dB, dOut, m, n, k, false, true); err != nil {
				b.Fatalf("MatMulCustom: %v", err)
			}
			_ = d.SynchronizeDevice()
		}
	})
}

func TestMathEngine_Gemm(t *testing.T) {
	t.Run("SmallProduct", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dA := devF32(t, d, []float32{1, 2, 3, 4})
		dB := devF32(t, d, []float32{5, 6, 7, 8})
		dC := devZeros(t, d, 4)
		require.NoError(t, eng.Gemm(false, false, 2, 2, 2, 1.0, dA, 2, dB, 2, 0.0, dC, 2, ctx.Stream))
		assertClose(t, []float32{19, 22, 43, 50}, readF32(t, d, dC, 4), 1e-3)

	})
	t.Run("TransposeVariations", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		m, n, k := 4, 4, 4
		dA, dB, dC := devZeros(t, d, m*k), devZeros(t, d, k*n), devZeros(t, d, m*n)
		assert.NotPanics(t, func() {
			_ = eng.Gemm(true, false, m, n, k, 1.0, dA, m, dB, n, 0.0, dC, n, ctx.Stream)
			_ = eng.Gemm(false, true, m, n, k, 1.0, dA, k, dB, k, 0.0, dC, n, ctx.Stream)
			_ = eng.Gemm(true, true, m, n, k, 1.0, dA, m, dB, k, 1.0, dC, n, ctx.Stream)
		})
		dim := 32
		dA32, dB32, dC32 := devZeros(t, d, dim*dim), devZeros(t, d, dim*dim), devZeros(t, d, dim*dim)
		assert.NotPanics(t, func() {
			_ = eng.Gemm(false, false, dim, dim, dim, 1.0, dA32, dim, dB32, dim, 0.0, dC32, dim, ctx.Stream)
			_ = eng.Gemm(true, false, dim, dim, dim, 1.0, dA32, dim, dB32, dim, 0.0, dC32, dim, ctx.Stream)
			_ = eng.Gemm(false, true, dim, dim, dim, 1.0, dA32, dim, dB32, dim, 0.0, dC32, dim, ctx.Stream)
			_ = eng.Gemm(true, true, dim, dim, dim, 1.0, dA32, dim, dB32, dim, 0.0, dC32, dim, ctx.Stream)
		})

	})
	t.Run("SmallBuffers", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 4), devZeros(t, d, 4)
		assert.NotPanics(t, func() {
			_ = eng.Gemm(false, false, 2, 2, 2, 1.0, dIn, 2, dIn, 2, 0.0, dOut, 2, nil)
			_ = eng.Gemm(true, false, 2, 2, 2, 1.0, dIn, 2, dIn, 2, 0.0, dOut, 2, nil)
			_ = eng.Gemm(false, true, 2, 2, 2, 1.0, dIn, 2, dIn, 2, 0.0, dOut, 2, nil)
		})
		_ = ctx

	})
}

func TestMathEngine_MatMulCustom(t *testing.T) {
	t.Run("DispatchMatchesNaive", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		cases := []struct {
			name           string
			m, n, k        int
			transA, transB bool
		}{
			{"linear_layer_shape", 64, 320, 320, false, true},
			{"attention_scores_shape", 128, 257, 40, false, false},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				aRows, aCols := c.m, c.k
				bRows, bCols := c.k, c.n
				if c.transB {
					bRows, bCols = c.n, c.k
				}
				hA := make([]float32, aRows*aCols)
				for i := range hA {
					hA[i] = float32((i%13)-6) * 0.083
				}
				hB := make([]float32, bRows*bCols)
				for i := range hB {
					hB[i] = float32((i%11)-5) * 0.071
				}

				dA, _ := d.Alloc(int64(len(hA) * 4))
				dB, _ := d.Alloc(int64(len(hB) * 4))
				dOutNaive, _ := d.Alloc(int64(c.m * c.n * 4))
				dOutCustom, _ := d.Alloc(int64(c.m * c.n * 4))
				defer d.Free(dA)
				defer d.Free(dB)
				defer d.Free(dOutNaive)
				defer d.Free(dOutCustom)

				_ = d.MemcpyH2D(dA, testFloat32ToBytes(hA))
				_ = d.MemcpyH2D(dB, testFloat32ToBytes(hB))

				ldb := c.n
				if c.transB {
					ldb = c.k
				}
				if err := mathEng.fallbackGemm(c.transA, c.transB, c.m, c.n, c.k, 1.0, dA, c.k, dB, ldb, 0.0, dOutNaive, c.n, stream); err != nil {
					require.Failf(t, "failed", "naive matmul: %v", err)
				}
				if err := mathEng.MatMulCustom(ctx, dA, dB, dOutCustom, c.m, c.n, c.k, c.transA, c.transB); err != nil {
					require.Failf(t, "failed", "MatMulCustom: %v", err)
				}
				_ = d.SynchronizeDevice()

				ref := make([]float32, c.m*c.n)
				out := make([]float32, c.m*c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(ref), dOutNaive)
				_ = d.MemcpyD2H(testFloat32ToBytes(out), dOutCustom)
				if err := testAssertDrift(ref, out, 1e-3); err != nil {
					require.Failf(t, "failed", "MatMulCustom drift: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_MatMul(t *testing.T) {
	t.Run("SmallProduct", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dA := devF32(t, d, []float32{1, 2, 3, 4})
		dB := devF32(t, d, []float32{5, 6, 7, 8})
		dC := devZeros(t, d, 4)
		require.NoError(t, eng.MatMul(ctx, dA, dB, dC, 2, 2, 2, false, false))
		assertClose(t, []float32{19, 22, 43, 50}, readF32(t, d, dC, 4), 1e-3)

	})
	t.Run("AliasedInputs", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 4), devZeros(t, d, 4)
		assert.NotPanics(t, func() { _ = eng.MatMul(ctx, dIn, dIn, dOut, 2, 2, 2, false, false) })

	})
}

func TestMathEngine_Dequantize(t *testing.T) {
	t.Run("VerifyHelper", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifyDequantize(d, eng))

	})
}

func TestMathEngine_QuantizedMatMul(t *testing.T) {
	t.Run("SmallBuffers", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn := devZeros(t, d, 4)
		dCache := devZeros(t, d, 256)
		dOut := devZeros(t, d, 4)
		assert.NotPanics(t, func() {
			_ = eng.QuantizedMatMul(ctx, dIn, dCache, dOut, 1, 4, 4, false, false, backend.QUANT_Q_4_0)
			_ = eng.QuantizedMatMul(ctx, dIn, dCache, dOut, 1, 4, 4, true, false, backend.QUANT_Q_4_0)
			_ = eng.QuantizedMatMul(ctx, dIn, dCache, dOut, 1, 4, 4, false, false, backend.QUANT_Q_8_0)
		})

	})
	t.Run("MissingKernelReturnsError", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn := devZeros(t, d, 4)
		dCache := devZeros(t, d, 256)
		dOut := devZeros(t, d, 4)
		// Hide every pipeline and the library so the missing-pipeline error path fires.
		require.NoError(t, eng.initLoader())
		savedKernels, savedLib := eng.kernels, eng.library
		eng.kernels, eng.library = map[string]uintptr{}, 0
		defer func() { eng.kernels, eng.library = savedKernels, savedLib }()
		assert.NotPanics(t, func() {
			require.Error(t, eng.QuantizedMatMul(ctx, dIn, dCache, dOut, 1, 4, 4, false, false, backend.QUANT_PQ_2_0))
		})
	})
	t.Run("PQ2_0KernelsPresent", func(t *testing.T) {

		_, eng, _ := newTestEngine(t)
		require.NoError(t, eng.initLoader())
		assert.NotZero(t, eng.getKernelPS(backend.KERNEL_GEMV_PQ2_0))
		assert.NotZero(t, eng.getKernelPS(backend.KERNEL_GEMV_BATCHED_PQ2_0))
		assert.NotZero(t, eng.getKernelPS(backend.KERNEL_HADAMARD_TRANSFORM))
	})
	t.Run("DispatchShape_RowsMatchAcrossM", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()
		if err := mathEng.initLoader(); err != nil {
			require.Failf(t, "failed", "initLoader: %v", err)
		}
		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		const (
			K = 512
			N = 70
		)

		quants := []struct {
			name    string
			qt      backend.QuantType
			rowSize int
		}{
			{"q4_0", backend.QUANT_Q_4_0, K / 32 * 18},
			{"q8_0", backend.QUANT_Q_8_0, K / 32 * 34},
			{"q4_K", backend.QUANT_Q_4_K, K / 256 * 144},
			{"q5_K", backend.QUANT_Q_5_K, K / 256 * 176},
			{"q6_K", backend.QUANT_Q_6_K, K / 256 * 210},
		}

		// Every row of a multi-row call must be what a one-row call gives, with fp32 accuracy: the bound is fp32
		// rounding relative to the row's largest output (1e-4; an fp16 path would be off by about 5e-3 of it), since
		// the kernels may sum in a different order and an entry where large products cancel can be off by more than
		// its own size allows. 16 is the widest batched GEMV, 17, 32 and 70 run row by row.
		for _, M := range []int{16, 17, 32, 70} {
			for _, q := range quants {
				t.Run(fmt.Sprintf("%s/M%d", q.name, M), func(t *testing.T) {
					w := make([]byte, N*q.rowSize)
					x := uint32(0x1234567)
					for i := range w {
						x ^= x << 13
						x ^= x >> 17
						x ^= x << 5
						w[i] = byte(x)
					}
					putHalf := func(off int, r uint32) {
						h := (uint16(12+(r%5)) << 10) | (uint16(r>>8) & 0x03FF)
						w[off] = byte(h)
						w[off+1] = byte(h >> 8)
					}
					for row := 0; row < N; row++ {
						for off := row * q.rowSize; off < (row+1)*q.rowSize; {
							switch q.qt {
							case backend.QUANT_Q_4_0:
								putHalf(off, uint32(off))
								off += 18
							case backend.QUANT_Q_8_0:
								putHalf(off, uint32(off))
								off += 34
							case backend.QUANT_Q_4_K:
								putHalf(off, uint32(off))
								putHalf(off+2, uint32(off+7))
								off += 144
							case backend.QUANT_Q_5_K:
								putHalf(off, uint32(off))
								putHalf(off+2, uint32(off+7))
								off += 176
							case backend.QUANT_Q_6_K:
								putHalf(off+208, uint32(off))
								off += 210
							}
						}
					}

					in := make([]float32, M*K)
					for i := range in {
						in[i] = float32(math.Sin(float64(i)*0.017)) * 0.4
					}

					dW, _ := d.Alloc(int64(len(w)))
					dIn, _ := d.Alloc(int64(len(in) * 4))
					dOutM, _ := d.Alloc(int64(M * N * 4))
					dOut1, _ := d.Alloc(int64(N * 4))
					defer d.Free(dW)
					defer d.Free(dIn)
					defer d.Free(dOutM)
					defer d.Free(dOut1)
					_ = d.MemcpyH2D(dW, w)
					_ = d.MemcpyH2D(dIn, testFloat32ToBytes(in))

					if err := mathEng.QuantizedMatMul(ctx, dIn, dW, dOutM, M, N, K, false, false, q.qt); err != nil {
						require.Failf(t, "failed", "M=%d: %v", M, err)
					}
					_ = d.SynchronizeDevice()
					gotM := make([]float32, M*N)
					_ = d.MemcpyD2H(testFloat32ToBytes(gotM), dOutM)

					for m := 0; m < M; m++ {
						rowIn := dIn.Offset(int64(m*K*4), int64(K*4))
						if err := mathEng.QuantizedMatMul(ctx, rowIn, dW, dOut1, 1, N, K, false, false, q.qt); err != nil {
							require.Failf(t, "failed", "M=1 row %d: %v", m, err)
						}
						_ = d.SynchronizeDevice()
						want := make([]float32, N)
						_ = d.MemcpyD2H(testFloat32ToBytes(want), dOut1)

						rowMax := 0.0
						for _, v := range want {
							rowMax = math.Max(rowMax, math.Abs(float64(v)))
						}
						for n := 0; n < N; n++ {
							g, wv := float64(gotM[m*N+n]), float64(want[n])
							if math.Abs(g-wv) > 1e-4*(1+rowMax) {
								require.Failf(t, "failed", "%s: row %d col %d: M=%d gave %g, M=1 gave %g",
									q.name, m, n, M, g, wv)
							}
						}
					}
				})
			}
		}

	})
	t.Run("Q6_K", func(t *testing.T) {

		driver := metal.NewDriver()
		if driver == nil || driver.Init() != nil {
			t.Skip("Metal driver unavailable")
		}
		defer driver.Close()

		mathEng, err := NewMathEngine(driver)
		if err != nil {
			require.Failf(t, "failed", "Failed to create math engine: %v", err)
		}

		stream, err := driver.CreateStream()
		if err != nil {
			require.Failf(t, "failed", "Failed to create stream: %v", err)
		}
		defer driver.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: driver, Stream: stream}

		M, N, K := 1, 16, 256
		numSB := (K + 255) / 256
		q6kBytes := N * numSB * 210
		hB := make([]byte, q6kBytes)
		for i := range hB {
			hB[i] = 0x11
		}
		for col := 0; col < N; col++ {
			sbPtr := col * numSB * 210
			hB[sbPtr+208] = 0x00
			hB[sbPtr+209] = 0x3c
		}

		hA := make([]float32, K)
		for i := range hA {
			hA[i] = 1.0
		}

		dA, _ := driver.Alloc(int64(K * 4))
		dB, _ := driver.Alloc(int64(q6kBytes))
		dC, _ := driver.Alloc(int64(N * 4))
		defer driver.Free(dA)
		defer driver.Free(dB)
		defer driver.Free(dC)

		_ = driver.MemcpyH2D(dA, testFloat32ToBytes(hA))
		_ = driver.MemcpyH2D(dB, hB)

		if err := mathEng.QuantizedMatMul(ctx, dA, dB, dC, M, N, K, false, true, backend.QUANT_Q_6_K); err != nil {
			require.Failf(t, "failed", "QuantizedMatMul Q6_K failed: %v", err)
		}
		_ = driver.SynchronizeDevice()

		hC := make([]float32, N)
		_ = driver.MemcpyD2H(testFloat32ToBytes(hC), dC)

		for i, v := range hC {
			t.Logf("hC[%d] = %v", i, v)
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				require.Failf(t, "failed", "Q6_K result at index %d is NaN/Inf: %v", i, v)
			}
		}

	})
	t.Run("Q4_K", func(t *testing.T) {

		driver := metal.NewDriver()
		if driver == nil || driver.Init() != nil {
			t.Skip("Metal driver unavailable")
		}
		defer driver.Close()

		mathEng, err := NewMathEngine(driver)
		if err != nil {
			require.Failf(t, "failed", "Failed to create math engine: %v", err)
		}

		stream, err := driver.CreateStream()
		if err != nil {
			require.Failf(t, "failed", "Failed to create stream: %v", err)
		}
		defer driver.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: driver, Stream: stream}

		M, N, K := 1, 16, 256
		numSB := (K + 255) / 256
		q4kBytes := N * numSB * 144
		hB := make([]byte, q4kBytes)
		for i := range hB {
			hB[i] = 0x11
		}
		for col := 0; col < N; col++ {
			sbPtr := col * numSB * 144
			hB[sbPtr+0] = 0x00
			hB[sbPtr+1] = 0x3c
		}

		hA := make([]float32, K)
		for i := range hA {
			hA[i] = 1.0
		}

		dA, _ := driver.Alloc(int64(K * 4))
		dB, _ := driver.Alloc(int64(q4kBytes))
		dC, _ := driver.Alloc(int64(N * 4))
		defer driver.Free(dA)
		defer driver.Free(dB)
		defer driver.Free(dC)

		_ = driver.MemcpyH2D(dA, testFloat32ToBytes(hA))
		_ = driver.MemcpyH2D(dB, hB)

		if err := mathEng.QuantizedMatMul(ctx, dA, dB, dC, M, N, K, false, true, backend.QUANT_Q_4_K); err != nil {
			require.Failf(t, "failed", "QuantizedMatMul Q4_K failed: %v", err)
		}
		_ = driver.SynchronizeDevice()

		hC := make([]float32, N)
		_ = driver.MemcpyD2H(testFloat32ToBytes(hC), dC)

		for i, v := range hC {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				require.Failf(t, "failed", "Q4_K result at index %d is NaN/Inf: %v", i, v)
			}
		}

	})
	t.Run("Q4K_BatchedMatchesPerRow", func(t *testing.T) {

		if runtime.GOOS != "darwin" {
			t.Skip("Metal driver unavailable")
		}
		driver := metal.NewDriver()
		if driver == nil || driver.Init() != nil {
			t.Skip("Metal driver unavailable")
		}
		defer driver.Close()
		mathEng, err := NewMathEngine(driver)
		if err != nil {
			require.Failf(t, "failed", "math engine: %v", err)
		}
		stream, _ := driver.CreateStream()
		defer driver.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: driver, Stream: stream}

		const M, N, K = 4, 320, 512
		numSB := (K + 255) / 256
		rowStride := numSB * 144
		r := rand.New(rand.NewSource(7))

		wB := make([]byte, N*rowStride)
		for i := range wB {
			wB[i] = byte(r.Intn(256))
		}
		for col := 0; col < N; col++ {
			for sb := 0; sb < numSB; sb++ {
				p := col*rowStride + sb*144
				wB[p+0], wB[p+1] = 0x00, 0x3c
				wB[p+2], wB[p+3] = 0x00, 0x38
			}
		}
		A := make([]float32, M*K)
		for i := range A {
			A[i] = float32(r.NormFloat64()) * 0.1
		}

		dA, _ := driver.Alloc(int64(len(A) * 4))
		dW, _ := driver.Alloc(int64(len(wB)))
		dBatched, _ := driver.Alloc(int64(M * N * 4))
		dPerRow, _ := driver.Alloc(int64(M * N * 4))
		defer driver.Free(dA)
		defer driver.Free(dW)
		defer driver.Free(dBatched)
		defer driver.Free(dPerRow)
		_ = driver.MemcpyH2D(dA, testFloat32ToBytes(A))
		_ = driver.MemcpyH2D(dW, wB)

		if err := mathEng.QuantizedMatMul(ctx, dA, dW, dBatched, M, N, K, false, false, backend.QUANT_Q_4_K); err != nil {
			require.Failf(t, "failed", "batched QuantizedMatMul: %v", err)
		}
		for m := 0; m < M; m++ {
			rin := dA.Offset(int64(m*K*4), int64(K*4))
			rout := dPerRow.Offset(int64(m*N*4), int64(N*4))
			if err := mathEng.QuantizedMatMul(ctx, rin, dW, rout, 1, N, K, false, false, backend.QUANT_Q_4_K); err != nil {
				require.Failf(t, "failed", "per-row QuantizedMatMul m=%d: %v", m, err)
			}
		}
		_ = driver.SynchronizeDevice()

		gotB := make([]float32, M*N)
		gotP := make([]float32, M*N)
		_ = driver.MemcpyD2H(testFloat32ToBytes(gotB), dBatched)
		_ = driver.MemcpyD2H(testFloat32ToBytes(gotP), dPerRow)

		var maxAbs, maxRel float64
		for i := range gotB {
			d := math.Abs(float64(gotB[i] - gotP[i]))
			if d > maxAbs {
				maxAbs = d
			}
			den := math.Abs(float64(gotP[i]))
			if den > 1e-6 {
				if rel := d / den; rel > maxRel {
					maxRel = rel
				}
			}
			if math.IsNaN(float64(gotB[i])) {
				require.Failf(t, "failed", "batched result NaN at %d", i)
			}
		}
		if maxAbs > 2e-3 && maxRel > 1e-3 {
			require.Failf(t, "failed", "batched vs per-row mismatch: maxAbs=%g maxRel=%g", maxAbs, maxRel)
		}
		t.Logf("batched vs per-row: maxAbs=%g maxRel=%g", maxAbs, maxRel)

	})
	t.Run("Q8_0_ActivationsTimesWeights", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		const (
			inDim  = 256
			outDim = 96
		)
		numBlocks := (inDim + 31) / 32
		rowBytes := numBlocks * 34
		wBytes := make([]byte, outDim*rowBytes)
		wDeq := make([]float32, outDim*inDim)
		for r := 0; r < outDim; r++ {
			for b := 0; b < numBlocks; b++ {
				scale := f16ToF32(float16bits(0.01 * float32(1+((r*7+b*3)%11))))
				bp := r*rowBytes + b*34
				hs := float16bits(scale)
				wBytes[bp], wBytes[bp+1] = byte(hs), byte(hs>>8)
				for i := 0; i < 32; i++ {
					q := int8(((r*13 + b*3 + i*5) % 255) - 127)
					wBytes[bp+2+i] = byte(q)
					wDeq[r*inDim+b*32+i] = float32(q) * scale
				}
			}
		}
		ref := func(in []float32, M int) []float32 {
			out := make([]float32, M*outDim)
			for m := 0; m < M; m++ {
				for r := 0; r < outDim; r++ {
					var s float32
					for k := 0; k < inDim; k++ {
						s += in[m*inDim+k] * wDeq[r*inDim+k]
					}
					out[m*outDim+r] = s
				}
			}
			return out
		}

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}
		dW, _ := d.Alloc(int64(len(wBytes)))
		defer d.Free(dW)
		_ = d.MemcpyH2D(dW, wBytes)

		check := func(M int) {
			in := make([]float32, M*inDim)
			for i := range in {
				in[i] = float32((i%17)-8) * 0.05
			}
			dIn, _ := d.Alloc(int64(len(in) * 4))
			dOut, _ := d.Alloc(int64(M * outDim * 4))
			defer d.Free(dIn)
			defer d.Free(dOut)
			_ = d.MemcpyH2D(dIn, testFloat32ToBytes(in))
			if err := mathEng.QuantizedMatMul(ctx, dIn, dW, dOut, M, outDim, inDim, false, false, backend.QUANT_Q_8_0); err != nil {
				require.Failf(t, "failed", "QuantizedMatMul M=%d: %v", M, err)
			}
			_ = d.SynchronizeDevice()
			got := make([]float32, M*outDim)
			_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)
			want := ref(in, M)
			var maxRel float64
			for i := range want {
				den := math.Abs(float64(want[i]))
				if den < 1e-4 {
					den = 1e-4
				}
				rel := math.Abs(float64(got[i]-want[i])) / den
				if rel > maxRel {
					maxRel = rel
				}
			}
			if maxRel > 2e-3 {
				require.Failf(t, "failed", "M=%d: maxRel %g (got[:4]=%v want[:4]=%v)", M, maxRel, got[:4], want[:4])
			}
			t.Logf("✅ QuantizedMatMul Q8_0 (M=%d): maxRel %.2e", M, maxRel)
		}
		check(1)
		check(4)

	})
}

// BenchmarkMathEngine_QuantizedMatMul measures the q4_K LM-head projection of
// one decode step, the throughput a generated token costs.
func BenchmarkMathEngine_QuantizedMatMul(b *testing.B) {
	d := metal.NewDriver()
	if err := d.Init(); err != nil {
		b.Skip("Metal is not supported in this environment")
	}
	defer d.Close()

	mathEng, err := NewMathEngine(d)
	if err != nil {
		b.Fatalf("failed to create metal math engine: %v", err)
	}
	defer mathEng.Close()

	stream, err := d.CreateStream()
	if err != nil {
		b.Fatalf("create stream failed: %v", err)
	}
	defer d.DestroyStream(stream)

	ctx := backend.DriverContext{Driver: d, Stream: stream}

	embDim := 2560
	vocabSize := 262144

	dHidden, _ := d.Alloc(int64(embDim * 4))
	defer d.Free(dHidden)
	dLogits, _ := d.Alloc(int64(vocabSize * 4))
	defer d.Free(dLogits)
	dOutputToken, _ := d.Alloc(4)
	defer d.Free(dOutputToken)
	dHistory, _ := d.Alloc(1024 * 4)
	defer d.Free(dHistory)

	lmHeadBytes := int64(vocabSize * ((embDim + 255) / 256) * 144)
	dLmHead, _ := d.Alloc(lmHeadBytes)
	defer d.Free(dLmHead)

	for i := 0; b.Loop(); i++ {
		_ = mathEng.QuantizedMatMul(ctx, dHidden, dLmHead, dLogits, 1, vocabSize, embDim, false, true, backend.QUANT_Q_4_K)
		_ = d.SynchronizeDevice()
	}
}

func TestMathEngine_QuantizedMatMulHalf(t *testing.T) {
	d := metal.NewDriver()
	require.NoError(t, d.Init())
	mathEng, err := NewMathEngine(d)
	require.NoError(t, err)
	defer mathEng.Close()
	stream, err := d.CreateStream()
	require.NoError(t, err)
	defer d.DestroyStream(stream)
	ctx := backend.DriverContext{Driver: d, Stream: stream}

	const K, N = 512, 70
	r := rand.New(rand.NewSource(7))
	wf := make([]float32, N*K)
	for i := range wf {
		wf[i] = r.Float32()*2 - 1
	}
	bf := make([]byte, 2*len(wf))
	for i, v := range wf {
		h := math.Float32bits(v) >> 16
		bf[2*i], bf[2*i+1] = byte(h), byte(h>>8)
	}
	formats := []struct {
		name string
		q    backend.QuantType
		w    []byte
	}{{"bf16", backend.QUANT_BF_16, bf}, {"f32", backend.QUANT_FP_32, testFloat32ToBytes(wf)}}

	// 32 rows is a partial tile of 64, 70 a full one and a partial one. The bound is fp16 rounding of the activations
	// relative to the row's largest output; QuantizedMatMul is the fp32 result.
	for _, M := range []int{1, 32, 70} {
		for _, f := range formats {
			t.Run(fmt.Sprintf("%s rows of %s weights match the fp32 product to fp16 precision/M%d", f.name, f.name, M), func(t *testing.T) {
				in := make([]float32, M*K)
				for i := range in {
					in[i] = r.Float32()*2 - 1
				}
				dW, _ := d.Alloc(int64(len(f.w)))
				dIn, _ := d.Alloc(int64(len(in) * 4))
				dHalf, _ := d.Alloc(int64(M * N * 4))
				dFull, _ := d.Alloc(int64(M * N * 4))
				defer d.Free(dW)
				defer d.Free(dIn)
				defer d.Free(dHalf)
				defer d.Free(dFull)
				require.NoError(t, d.MemcpyH2D(dW, f.w))
				require.NoError(t, d.MemcpyH2D(dIn, testFloat32ToBytes(in)))

				require.NoError(t, mathEng.QuantizedMatMulHalf(ctx, dIn, dW, dHalf, M, N, K, f.q))
				require.NoError(t, mathEng.QuantizedMatMul(ctx, dIn, dW, dFull, M, N, K, false, false, f.q))
				require.NoError(t, d.SynchronizeDevice())
				got, want := make([]float32, M*N), make([]float32, M*N)
				require.NoError(t, d.MemcpyD2H(testFloat32ToBytes(got), dHalf))
				require.NoError(t, d.MemcpyD2H(testFloat32ToBytes(want), dFull))
				for m := range M {
					rowMax := 0.0
					for n := range N {
						rowMax = math.Max(rowMax, math.Abs(float64(want[m*N+n])))
					}
					for n := range N {
						assert.InDelta(t, want[m*N+n], got[m*N+n], 5e-3*(1+rowMax), "row %d col %d", m, n)
					}
				}
			})
		}
	}

	t.Run("a format the kernel does not read is an error", func(t *testing.T) {
		p, err := d.Alloc(4)
		require.NoError(t, err)
		defer d.Free(p)
		assert.Error(t, mathEng.QuantizedMatMulHalf(ctx, p, p, p, 1, 1, 1, backend.QUANT_FP_8))
	})
}

func TestMathEngine_dequantizedMatMul(t *testing.T) {
	t.Run("fp32 weights with a transposed A", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		// A^T as [K=2, M=2]; B as N=2 rows of K=2.
		dA := devF32(t, d, []float32{1, 3, 2, 4})
		dB := devF32(t, d, []float32{5, 7, 6, 8})
		dC := devZeros(t, d, 4)
		require.NoError(t, eng.dequantizedMatMul(ctx, dA, dB, dC, 2, 2, 2, true, backend.QUANT_FP_32))
		assertClose(t, []float32{19, 22, 43, 50}, readF32(t, d, dC, 4), 1e-4)
	})
	t.Run("a format without a Metal path is an error", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		dA := devF32(t, d, []float32{1, 2})
		dB := devF32(t, d, []float32{1, 2})
		dC := devZeros(t, d, 1)
		assert.ErrorContains(t, eng.dequantizedMatMul(ctx, dA, dB, dC, 1, 1, 2, false, backend.QUANT_TURBO_3_BIT), "no Metal path")
	})
}
