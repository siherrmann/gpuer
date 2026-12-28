//go:build metal || darwin

package math

import (
	"math"
	stdmath "math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

func BenchmarkMathEngine_GatherLogits(b *testing.B) {
	d := metal.NewDriver()
	if err := d.Init(); err != nil {
		b.Skip("Metal is not supported in this environment")
	}
	mathEng, err := NewMathEngine(d)
	if err != nil {
		b.Fatalf("math engine: %v", err)
	}
	defer mathEng.Close()

	const (
		B     = 1
		vocab = 262144
		n     = 8
		K     = 256
	)

	hLogits := make([]float32, B*vocab)
	for i := range hLogits {
		hLogits[i] = float32((i*2654435761)&0xffff) / 1000.0
	}
	hIndices := make([]int32, B*n)
	for i := range hIndices {
		hIndices[i] = int32(i * 1000)
	}

	dLogits, _ := d.Alloc(int64(B * vocab * 4))
	dIndices, _ := d.Alloc(int64(B * n * 4))
	dOut, _ := d.Alloc(int64(B * n * 4))
	dVals, _ := d.Alloc(int64(B * K * 4))
	dIdx, _ := d.Alloc(int64(B * K * 4))
	defer d.Free(dLogits)
	defer d.Free(dIndices)
	defer d.Free(dOut)
	defer d.Free(dVals)
	defer d.Free(dIdx)

	_ = d.MemcpyH2D(dLogits, testFloat32ToBytes(hLogits))
	_ = d.MemcpyH2D(dIndices, testInt32ToBytes(hIndices))

	stream, _ := d.CreateStream()
	defer d.DestroyStream(stream)
	ctx := backend.DriverContext{Driver: d, Stream: stream}

	b.Run("gather", func(b *testing.B) {
		for b.Loop() {
			if err := mathEng.GatherLogits(ctx, dLogits, dIndices, dOut, n, vocab, B); err != nil {
				b.Fatal(err)
			}
			_ = d.SynchronizeDevice()
		}
	})

	b.Run("restore_only", func(b *testing.B) {
		for b.Loop() {
			_ = d.MemcpyH2D(dLogits, testFloat32ToBytes(hLogits))
			_ = d.SynchronizeDevice()
		}
	})

	b.Run("topk", func(b *testing.B) {
		for b.Loop() {
			_ = d.MemcpyH2D(dLogits, testFloat32ToBytes(hLogits))
			if err := mathEng.GPUTopKBatch(ctx, dLogits, dVals, dIdx, K, vocab, B); err != nil {
				b.Fatal(err)
			}
			_ = d.SynchronizeDevice()
		}
	})
}

func TestMathEngine_GatherLogits(t *testing.T) {
	t.Run("Default", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "failed to create metal math engine: %v", err)
		}
		defer mathEng.Close()

		const (
			B     = 3
			vocab = 262144
			n     = 6
		)

		hLogits := make([]float32, B*vocab)
		for b := 0; b < B; b++ {
			for i := 0; i < vocab; i++ {
				x := (i*1103515245 + 12345 + b*2654435761) & 0x7fffffff
				hLogits[b*vocab+i] = float32(x%100000)/1000.0 - 50.0
			}
		}

		hIndices := []int32{
			0, 1, vocab - 1, 12345, -1, -1,
			7, vocab - 2, 100, 99999, -1, vocab + 5,
			3, 4, 5, 6, 7, 8,
		}

		dLogits, _ := d.Alloc(int64(B * vocab * 4))
		dIndices, _ := d.Alloc(int64(B * n * 4))
		dOut, _ := d.Alloc(int64(B * n * 4))
		defer d.Free(dLogits)
		defer d.Free(dIndices)
		defer d.Free(dOut)

		_ = d.MemcpyH2D(dLogits, testFloat32ToBytes(hLogits))
		_ = d.MemcpyH2D(dIndices, testInt32ToBytes(hIndices))

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		if err := mathEng.GatherLogits(ctx, dLogits, dIndices, dOut, n, vocab, B); err != nil {
			require.Failf(t, "failed", "GatherLogits failed: %v", err)
		}
		_ = d.SynchronizeDevice()

		got := make([]float32, B*n)
		_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)

		for b := 0; b < B; b++ {
			for i := 0; i < n; i++ {
				at := b*n + i
				token := int(hIndices[at])

				if token < 0 || token >= vocab {
					if !stdmath.IsInf(float64(got[at]), -1) {
						assert.Failf(t, "failed", "row %d slot %d (index %d): got %v, want -Inf", b, i, token, got[at])
					}
					continue
				}
				if want := hLogits[b*vocab+token]; got[at] != want {
					assert.Failf(t, "failed", "row %d slot %d (index %d): got %v, want %v", b, i, token, got[at], want)
				}
			}
		}

		back := make([]float32, B*vocab)
		_ = d.MemcpyD2H(testFloat32ToBytes(back), dLogits)
		for i := range hLogits {
			if back[i] != hLogits[i] {
				require.Failf(t, "failed", "GatherLogits mutated the logits buffer at %d", i)
			}
		}

	})
}

func TestMathEngine_GPUTopKBatch(t *testing.T) {
	t.Run("Default", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "failed to create metal math engine: %v", err)
		}
		defer mathEng.Close()

		const (
			B     = 3
			vocab = 4096
			K     = 32
		)
		hLogits := make([]float32, B*vocab)
		for b := 0; b < B; b++ {
			for i := 0; i < vocab; i++ {
				x := (i*1103515245 + 12345 + b*2654435761) & 0x7fffffff
				hLogits[b*vocab+i] = float32(x%100000)/1000.0 - 50.0
			}
		}

		type vi struct {
			v float32
			i int
		}
		wantIdx := make([][]int, B)
		wantVal := make([][]float32, B)
		for b := 0; b < B; b++ {
			row := make([]vi, vocab)
			for i := 0; i < vocab; i++ {
				row[i] = vi{hLogits[b*vocab+i], i}
			}
			for a := 0; a < K; a++ {
				best := a
				for c := a + 1; c < vocab; c++ {
					if row[c].v > row[best].v || (row[c].v == row[best].v && row[c].i < row[best].i) {
						best = c
					}
				}
				row[a], row[best] = row[best], row[a]
				wantIdx[b] = append(wantIdx[b], row[a].i)
				wantVal[b] = append(wantVal[b], row[a].v)
			}
		}

		dLogits, _ := d.Alloc(int64(B * vocab * 4))
		dVals, _ := d.Alloc(int64(B * K * 4))
		dIdx, _ := d.Alloc(int64(B * K * 4))
		defer d.Free(dLogits)
		defer d.Free(dVals)
		defer d.Free(dIdx)
		_ = d.MemcpyH2D(dLogits, testFloat32ToBytes(hLogits))

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		if err := mathEng.GPUTopKBatch(ctx, dLogits, dVals, dIdx, K, vocab, B); err != nil {
			require.Failf(t, "failed", "GPUTopKBatch failed: %v", err)
		}
		_ = d.SynchronizeDevice()

		gotVals := make([]float32, B*K)
		gotIdxF := make([]int32, B*K)
		_ = d.MemcpyD2H(testFloat32ToBytes(gotVals), dVals)
		gotIdxBytes := make([]byte, B*K*4)
		_ = d.MemcpyD2H(gotIdxBytes, dIdx)
		for i := 0; i < B*K; i++ {
			gotIdxF[i] = int32(uint32(gotIdxBytes[i*4]) | uint32(gotIdxBytes[i*4+1])<<8 |
				uint32(gotIdxBytes[i*4+2])<<16 | uint32(gotIdxBytes[i*4+3])<<24)
		}

		for b := 0; b < B; b++ {
			for k := 0; k < K; k++ {
				gv := gotVals[b*K+k]
				gi := int(gotIdxF[b*K+k])
				if gv != wantVal[b][k] {
					require.Failf(t, "failed", "row %d slot %d: value got %f want %f", b, k, gv, wantVal[b][k])
				}
				if gi != wantIdx[b][k] {
					require.Failf(t, "failed", "row %d slot %d: index got %d want %d (val %f)", b, k, gi, wantIdx[b][k], gv)
				}
				if k > 0 && gv > gotVals[b*K+k-1] {
					require.Failf(t, "failed", "row %d slot %d not descending: %f > %f", b, k, gv, gotVals[b*K+k-1])
				}
			}
		}
		t.Logf("✅ GPUTopKBatch: B=%d vocab=%d K=%d exact match", B, vocab, K)

	})
}

func TestTopKGroups(t *testing.T) {
	t.Run("Table", func(t *testing.T) {

		cases := []struct {
			name  string
			cores int
			want  int
		}{
			{"no cores reported", 0, 16},
			{"fewer cores than the minimum", 1, 16},
			{"exactly the minimum", 2, 16},
			{"rounds up to the next power of two", 3, 32},
			{"mid range", 8, 64},
			{"at the cap", 16, 128},
			{"far above the cap", 200, 128},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				assert.Equal(t, c.want, topKGroups(c.cores))
			})
		}

	})
}

func TestMathEngine_topKTwoStage(t *testing.T) {
	t.Run("MatchesSingleKernel", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		me, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer me.Close()
		if err := me.initLoader(); err != nil {
			require.Failf(t, "failed", "initLoader: %v", err)
		}
		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		cases := []struct {
			name            string
			vocab, K, batch int
		}{
			{"gemma_vocab_262144_k256", 262144, 256, 1},
			{"k1", 65536, 1, 1},
			{"ragged_vocab", 100003, 64, 1},
			{"batched", 32768, 32, 3},
			{"tiny_chunks", 16384, 512, 1},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				rng := rand.New(rand.NewSource(7))
				base := make([]float32, tc.batch*tc.vocab)
				for i := range base {
					base[i] = float32(rng.NormFloat64()) * 3
				}
				bytesOf := func(f []float32) []byte {
					return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
				}

				// The single-kernel path masks its winners in the logits, so each run takes its own copy.
				run := func(twoStage bool) ([]float32, []int32) {
					logits := append([]float32(nil), base...)
					dL, _ := d.Alloc(int64(len(logits) * 4))
					dV, _ := d.Alloc(int64(tc.batch * tc.K * 4))
					dI, _ := d.Alloc(int64(tc.batch * tc.K * 4))
					defer d.Free(dL)
					defer d.Free(dV)
					defer d.Free(dI)
					_ = d.MemcpyH2D(dL, bytesOf(logits))

					var err error
					if twoStage {
						err = me.topKTwoStage(ctx, dL, dV, dI, tc.K, tc.vocab, tc.batch)
					} else {
						ps := me.getKernelPS("topk_batch_kernel")
						err = me.loader.DispatchCompute(ps,
							[3]uint32{uint32(tc.batch), 1, 1}, [3]uint32{256, 1, 1},
							[]backend.DevicePtr{dL, dV, dI},
							[]any{uint32(tc.vocab), uint32(tc.K)}, me.getQueue(ctx))
					}
					if err != nil {
						require.Failf(t, "failed", "twoStage=%v: %v", twoStage, err)
					}
					_ = d.SynchronizeDevice()
					gv := make([]float32, tc.batch*tc.K)
					gi := make([]int32, tc.batch*tc.K)
					_ = d.MemcpyD2H(bytesOf(gv), dV)
					_ = d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&gi[0])), len(gi)*4), dI)
					return gv, gi
				}

				wantV, wantI := run(false)
				gotV, gotI := run(true)

				for i := range wantV {
					if gotV[i] != wantV[i] || gotI[i] != wantI[i] {
						require.Failf(t, "failed", "entry %d: two-stage (%v,%d) != single (%v,%d)",
							i, gotV[i], gotI[i], wantV[i], wantI[i])
					}
					if i > 0 && i%tc.K != 0 && gotV[i] > gotV[i-1] {
						require.Failf(t, "failed", "entry %d not descending: %v > %v", i, gotV[i], gotV[i-1])
					}
					if gotI[i] < 0 || int(gotI[i]) >= tc.vocab {
						require.Failf(t, "failed", "entry %d index %d out of range", i, gotI[i])
					}
					row := i / tc.K
					if v := base[row*tc.vocab+int(gotI[i])]; math.Abs(float64(v-gotV[i])) > 0 {
						require.Failf(t, "failed", "entry %d: value %v does not match logits[%d]=%v", i, gotV[i], gotI[i], v)
					}
				}
			})
		}

	})
}

func TestMathEngine_ensureTopKScratch(t *testing.T) {
	t.Run("GrowsAndReuses", func(t *testing.T) {

		_, eng, _ := newOwnedTestEngine(t)
		v, i, err := eng.ensureTopKScratch(10)
		require.NoError(t, err)
		require.NotNil(t, v)
		require.NotNil(t, i)
		assert.Equal(t, 10, eng.topkScratchN)
		v2, i2, err := eng.ensureTopKScratch(5)
		require.NoError(t, err)
		assert.Equal(t, v, v2, "a smaller request reuses the scratch buffers")
		assert.Equal(t, i, i2)
		assert.Equal(t, 10, eng.topkScratchN)
		_, _, err = eng.ensureTopKScratch(20)
		require.NoError(t, err)
		assert.Equal(t, 20, eng.topkScratchN, "a larger request regrows the scratch buffers")
		assert.Len(t, eng.topkRetired, 2, "the replaced buffers are retired, not freed")

	})
}

func TestMathEngine_EmbeddingLookup(t *testing.T) {
	t.Run("FP32Row", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const vocab, embDim = 8, 4
		table := make([]float32, vocab*embDim)
		for i := range table {
			table[i] = float32(i)
		}
		dTable, dOut := devF32(t, d, table), devZeros(t, d, embDim)
		require.NoError(t, eng.EmbeddingLookup(ctx, dTable, dOut, 3, embDim, backend.QUANT_FP_32, 1.0))
		assertClose(t, []float32{12, 13, 14, 15}, readF32(t, d, dOut, embDim), 1e-6)

	})
	t.Run("Basic", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		vocabSize, embDim := 64, 32
		dTable, dOut := devZeros(t, d, vocabSize*embDim), devZeros(t, d, embDim)
		require.NoError(t, eng.EmbeddingLookup(ctx, dTable, dOut, 5, embDim, backend.QUANT_FP_32, 1.0))

	})
	t.Run("QuantTypes", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		vocabSize, embDim := 32, 16
		dTable, dOut := devZeros(t, d, vocabSize*embDim), devZeros(t, d, embDim)
		for _, qt := range []backend.QuantType{backend.QUANT_Q_4_0, backend.QUANT_Q_8_0, backend.QUANT_FP_8, backend.QUANT_Q_4_K, backend.QUANT_Q_5_K, backend.QUANT_Q_6_K, backend.QUANT_BF_16, backend.QUANT_FP_16} {
			assert.NotPanics(t, func() { _ = eng.EmbeddingLookup(ctx, dTable, dOut, 1, embDim, qt, 1.0) })
		}

	})

	t.Run("Q4_1Row", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		raw := make([]byte, 40)
		raw[21], raw[23], raw[24] = 0x38, 0x3c, 0x21 // row 1: scale 0.5, minimum 1, weights 1 and 2 in the first byte
		want := make([]float32, 32)
		for i := range want {
			want[i] = 2
		}
		want[0], want[16] = 3, 4
		dOut := devZeros(t, d, 32)
		require.NoError(t, eng.EmbeddingLookup(ctx, devBytes(t, d, raw), dOut, 1, 32, backend.QUANT_Q_4_1, 2))
		assertClose(t, want, readF32(t, d, dOut, 32), 1e-6)
	})
}

func TestMathEngine_BatchEmbeddingLookup(t *testing.T) {
	t.Run("FP32Rows", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const vocab, embDim = 8, 4
		table := make([]float32, vocab*embDim)
		for i := range table {
			table[i] = float32(i)
		}
		ids := []int32{3, 1, 7}
		dTable := devF32(t, d, table)
		dIDs := devBytes(t, d, testInt32ToBytes(ids))
		dOut := devZeros(t, d, len(ids)*embDim)
		t.Run("gathers one row per token", func(t *testing.T) {
			require.NoError(t, eng.BatchEmbeddingLookup(ctx, dTable, dOut, dIDs, len(ids), embDim, backend.QUANT_FP_32, 1.0))
			assertClose(t, []float32{12, 13, 14, 15, 4, 5, 6, 7, 28, 29, 30, 31}, readF32(t, d, dOut, len(ids)*embDim), 1e-6)
		})
		t.Run("empty sequence is a no-op", func(t *testing.T) {
			assert.NoError(t, eng.BatchEmbeddingLookup(ctx, dTable, dOut, dIDs, 0, embDim, backend.QUANT_FP_32, 1.0))
		})

	})

	t.Run("Q4_1Row", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		raw := make([]byte, 40)
		raw[21], raw[23], raw[24] = 0x38, 0x3c, 0x21 // row 1: scale 0.5, minimum 1, weights 1 and 2 in the first byte
		want := make([]float32, 32)
		for i := range want {
			want[i] = 2
		}
		want[0], want[16] = 3, 4
		dOut := devZeros(t, d, 32)
		require.NoError(t, eng.BatchEmbeddingLookup(ctx, devBytes(t, d, raw), dOut, devBytes(t, d, testInt32ToBytes([]int32{1})), 1, 32, backend.QUANT_Q_4_1, 2))
		assertClose(t, want, readF32(t, d, dOut, 32), 1e-6)
	})
}

func TestMathEngine_topKCandidates(t *testing.T) {
	t.Run("large vocab keeps the full group count", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		g, nCand := eng.topKCandidates(8, 1<<20)
		assert.Equal(t, topKGroups(eng.driver.CoreCount()), g)
		assert.Equal(t, g*8, nCand)
	})

	t.Run("small vocab halves the groups until each holds K entries", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		const k, vocab = 64, 256
		g, nCand := eng.topKCandidates(k, vocab)
		assert.GreaterOrEqual(t, g, 1)
		assert.True(t, g == 1 || vocab/g >= k, "groups=%d", g)
		assert.Equal(t, g*k, nCand)
	})
}

func TestMathEngine_PrepareCall(t *testing.T) {
	t.Run("other methods and malformed arguments are ignored", func(t *testing.T) {
		_, eng, _ := newOwnedTestEngine(t)
		assert.NoError(t, eng.PrepareCall("OtherMethod", nil))
		assert.NoError(t, eng.PrepareCall("GPUTopKBatch", []any{1}))
		assert.Zero(t, eng.topkScratchN)
	})

	t.Run("small vocab needs no scratch", func(t *testing.T) {
		_, eng, _ := newOwnedTestEngine(t)
		assert.NoError(t, eng.PrepareCall("GPUTopKBatch", []any{nil, nil, nil, 8, 4096, 2}))
		assert.Zero(t, eng.topkScratchN)
	})

	t.Run("large vocab allocates the two stage scratch", func(t *testing.T) {
		_, eng, _ := newOwnedTestEngine(t)
		const k, vocab, batch = 8, 32768, 2
		require.NoError(t, eng.PrepareCall("GPUTopKBatch", []any{nil, nil, nil, k, vocab, batch}))
		_, nCand := eng.topKCandidates(k, vocab)
		assert.Equal(t, batch*nCand, eng.topkScratchN)
	})
}
