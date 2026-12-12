package shaders

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

const (
	encTokens = 64
	encDim    = 256
	encHeads  = 4
	encFF     = 1024
	encLayers = 6
)

// encWeights are one encoder layer's weights: two LayerNorms, Q/K/V and output
// projections and the two MLP matrices.
type encWeights struct {
	ln1g, ln1b, wq, wk, wv, wo, ln2g, ln2b, w1, w2 []float32
}

// encLayerWeights draws the weights of every layer; the LayerNorm gains are
// centred on one so the forward does not collapse.
func encLayerWeights() []encWeights {
	ws := make([]encWeights, encLayers)
	for i := range ws {
		s := int64(i * 10)
		ws[i] = encWeights{
			ln1g: harness.GenerateRandomFloats(70+s, encDim, 0.8, 1.2),
			ln1b: harness.GenerateRandomFloats(71+s, encDim, -0.1, 0.1),
			wq:   harness.GenerateRandomFloats(72+s, encDim*encDim, -0.06, 0.06),
			wk:   harness.GenerateRandomFloats(73+s, encDim*encDim, -0.06, 0.06),
			wv:   harness.GenerateRandomFloats(74+s, encDim*encDim, -0.06, 0.06),
			wo:   harness.GenerateRandomFloats(75+s, encDim*encDim, -0.06, 0.06),
			ln2g: harness.GenerateRandomFloats(76+s, encDim, 0.8, 1.2),
			ln2b: harness.GenerateRandomFloats(77+s, encDim, -0.1, 0.1),
			w1:   harness.GenerateRandomFloats(78+s, encDim*encFF, -0.05, 0.05),
			w2:   harness.GenerateRandomFloats(79+s, encFF*encDim, -0.05, 0.05),
		}
	}
	return ws
}

// encRecord records the encoder forward through the generic recorder: LayerNorm,
// Q/K/V projections, attention, output projection, residual, GELU MLP, residual,
// for every layer. x is updated in place and is also the output. The
// projections are MatMulCustom, the kernel GEMM: MatMul's vendor-library path
// encodes on its own command buffer and so cannot be part of a compiled
// program (the "recorded no dispatch" case below).
func encRecord(t *testing.T, h *harness.Harness, ws []encWeights, x backend.DevicePtr, arena *backend.Arena) *backend.Program {
	t.Helper()
	rec := backend.NewRec(h.MathEng, h.Ctx)
	up := func(v []float32) backend.Slot { return rec.Ext(h.AllocAndUploadFloats(t, v)) }
	xs := rec.Ext(x)
	n := int64(encTokens * encDim * 4)
	hid, q, k, v, a, o := rec.Scratch(n), rec.Scratch(n), rec.Scratch(n), rec.Scratch(n), rec.Scratch(n), rec.Scratch(n)
	f := rec.Scratch(int64(encTokens * encFF * 4))
	f2 := rec.Scratch(int64(encTokens * encFF * 4))
	scale := float32(1 / math.Sqrt(float64(encDim/encHeads)))
	for _, w := range ws {
		rec.Call("LayerNorm", xs, up(w.ln1g), up(w.ln1b), hid, encTokens, encDim, 1e-5)
		rec.Call("MatMulCustom", hid, up(w.wq), q, encTokens, encDim, encDim, false, false)
		rec.Call("MatMulCustom", hid, up(w.wk), k, encTokens, encDim, encDim, false, false)
		rec.Call("MatMulCustom", hid, up(w.wv), v, encTokens, encDim, encDim, false, false)
		rec.Call("CrossAttention", q, k, v, a, 1, encTokens, encTokens, encHeads, encDim/encHeads, scale)
		rec.Call("MatMulCustom", a, up(w.wo), o, encTokens, encDim, encDim, false, false)
		rec.Call("ResidualAdd", xs, o, encTokens*encDim)
		rec.Call("LayerNorm", xs, up(w.ln2g), up(w.ln2b), hid, encTokens, encDim, 1e-5)
		rec.Call("MatMulCustom", hid, up(w.w1), f, encTokens, encFF, encDim, false, false)
		rec.Call("GELUTanh", f, f2, encTokens*encFF)
		rec.Call("MatMulCustom", f2, up(w.w2), o, encTokens, encDim, encFF, false, false)
		rec.Call("ResidualAdd", xs, o, encTokens*encDim)
	}
	require.NoError(t, rec.Err())
	prog, err := rec.Build(arena)
	require.NoError(t, err)
	return prog
}

// TestNewRec records a small but real encoder forward through the generic
// recorder and checks that the compiled program is the replay of the op list:
// one launch of it must give bit for bit what running the same ops eagerly
// gives.
func TestNewRec(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	ws := encLayerWeights()
	x0 := harness.GenerateRandomFloats(7, encTokens*encDim, -1, 1)
	x := h.AllocAndUploadFloats(t, x0)
	arena, err := backend.NewArena(h.Driver, 4<<20)
	require.NoError(t, err)
	defer arena.Free()
	prog := encRecord(t, h, ws, x, arena)
	defer prog.Release()

	reset := func() { require.NoError(t, h.Driver.MemcpyH2D(x, harness.FloatBytes(x0))) }
	read := func() []float32 {
		h.Synchronize(t)
		return h.DownloadFloats(t, x, encTokens*encDim)
	}

	reset()
	require.NoError(t, prog.RunEager())
	eager := read()

	t.Run("the replay equals the eager op sequence bit for bit", func(t *testing.T) {
		reset()
		require.NoError(t, prog.Launch())
		assert.Equal(t, eager, read())
	})

	t.Run("replaying twice from the same input gives the same output", func(t *testing.T) {
		reset()
		require.NoError(t, prog.Launch())
		first := read()
		reset()
		require.NoError(t, prog.Launch())
		assert.Equal(t, first, read())
	})

	t.Run("the forward produces finite activations", func(t *testing.T) {
		for i, v := range eager {
			require.Falsef(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0), "element %d is %v", i, v)
		}
	})

	t.Run("a program sees what the program before it wrote, with no sync between", func(t *testing.T) {
		// What a decode step does: the top-k program writes the candidates and the
		// sampler program reads them, two launches with nothing in between. The
		// sampler's buffers travel inside a struct, so only Rec.Use tells the
		// platform the program touches them -- without it Metal ordered the two
		// against nothing and the sampler emitted the PREVIOUS round's token.
		const vocab, k = 4096, 64
		rs, ok := h.MathEng.(backend.RoundSampler)
		require.True(t, ok)
		dLogits := h.AllocDevice(t, vocab*4)
		dTopV, dTopI := h.AllocDevice(t, k*4), h.AllocDevice(t, k*4)
		dMeta := h.AllocDevice(t, int64(backend.SamplerMetaInts)*4)
		dTree, dHist := h.AllocDevice(t, 2*4), h.AllocDevice(t, 4)
		dGramV, dGramI := h.AllocDevice(t, 4), h.AllocDevice(t, 4)
		dOut := h.AllocDevice(t, int64(backend.SamplerOutStride(1))*4)
		args := backend.SampleRoundArgs{
			Rows: 1, Tile: 1, K: k, HistCap: 1, GramWidth: 1,
			TopV: dTopV, TopI: dTopI, Meta: dMeta, Tree: dTree, Hist: dHist,
			GramScores: dGramV, GramIdx: dGramI, Out: dOut, Seed: 7,
		}
		_ = rs
		topK := backend.NewRec(h.MathEng, h.Ctx)
		topK.Call("GPUTopKBatch", topK.Ext(dLogits), topK.Ext(dTopV), topK.Ext(dTopI), k, vocab, 1)
		require.NoError(t, topK.Err())
		topKProg, err := topK.Build(nil)
		require.NoError(t, err)
		defer topKProg.Release()

		sampler := backend.NewRec(h.MathEng, h.Ctx)
		sampler.Use(args.TopV, args.TopI, args.Meta, args.Tree, args.Hist, args.GramScores, args.GramIdx, args.Out)
		sampler.Call("SampleRound", args)
		require.NoError(t, sampler.Err())
		sampProg, err := sampler.Build(nil)
		require.NoError(t, err)
		defer sampProg.Release()

		meta := make([]int32, backend.SamplerMetaInts) // greedy: no temperature, no penalties, no draft
		require.NoError(t, h.Driver.MemcpyH2D(dMeta, harness.IntsBytes(meta)))
		round := func(best int) int32 {
			logits := make([]float32, vocab)
			for i := range logits {
				logits[i] = float32(i%97) * 0.01
			}
			logits[best] = 99
			require.NoError(t, h.Driver.MemcpyH2D(dLogits, harness.FloatBytes(logits)))
			require.NoError(t, topKProg.Launch())
			require.NoError(t, sampProg.Launch())
			h.Synchronize(t)
			rec := h.DownloadInts(t, dOut, backend.SamplerOutStride(1))
			require.Equal(t, int32(1), rec[1], "one token emitted")
			return rec[2]
		}
		assert.Equal(t, int32(11), round(11))
		assert.Equal(t, int32(2222), round(2222), "the second round must emit ITS OWN best token")
		assert.Equal(t, int32(777), round(777))
	})

	t.Run("a kernel that sizes its threadgroup scratch per launch replays with it", func(t *testing.T) {
		// LSTMStep asks for (hidden+128) floats of [[threadgroup(0)]] scratch at
		// dispatch time; the recorded command must carry that length.
		const hd = 128
		gx := harness.GenerateRandomFloats(301, 4*hd, -2, 2)
		hhT := harness.GenerateRandomFloats(302, hd*4*hd, -0.5, 0.5)
		h0 := harness.GenerateRandomFloats(303, hd, -1, 1)
		c0 := harness.GenerateRandomFloats(304, hd, -1, 1)
		dHOut, dCOut := h.AllocDevice(t, hd*4), h.AllocDevice(t, hd*4)
		rec := backend.NewRec(h.MathEng, h.Ctx)
		rec.Call("LSTMStep", rec.Ext(h.AllocAndUploadFloats(t, gx)), rec.Ext(h.AllocAndUploadFloats(t, hhT)),
			rec.Ext(h.AllocAndUploadFloats(t, h0)), rec.Ext(h.AllocAndUploadFloats(t, c0)), rec.Ext(dHOut), rec.Ext(dCOut), hd)
		require.NoError(t, rec.Err())
		prog, err := rec.Build(nil)
		require.NoError(t, err)
		defer prog.Release()

		require.NoError(t, prog.RunEager())
		h.Synchronize(t)
		eagerH, eagerC := h.DownloadFloats(t, dHOut, hd), h.DownloadFloats(t, dCOut, hd)
		require.NoError(t, h.Driver.MemcpyH2D(dHOut, harness.FloatBytes(make([]float32, hd))))
		require.NoError(t, h.Driver.MemcpyH2D(dCOut, harness.FloatBytes(make([]float32, hd))))
		require.NoError(t, prog.Launch())
		h.Synchronize(t)
		assert.Equal(t, eagerH, h.DownloadFloats(t, dHOut, hd))
		assert.Equal(t, eagerC, h.DownloadFloats(t, dCOut, hd))
	})

	t.Run("an op that reaches the device outside a kernel launch is refused", func(t *testing.T) {
		// MatMul's vendor-library path (MPSMatrixMultiplication) encodes on a
		// command buffer of its own, so the capture sees no dispatch for it.
		// Dropping it would leave a program that quietly computes something
		// else than its op list says, so the build fails and names the op.
		rec := backend.NewRec(h.MathEng, h.Ctx)
		w := rec.Ext(h.AllocAndUploadFloats(t, harness.GenerateRandomFloats(3, encDim*encDim, -0.06, 0.06)))
		out := rec.Buf(int64(encTokens*encDim) * 4)
		rec.Call("MatMul", rec.Ext(x), w, out, encTokens, encDim, encDim, false, false)
		require.NoError(t, rec.Err())
		_, err := rec.Build(arena)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "recorded no dispatch")
		assert.Contains(t, err.Error(), "MatMul")
	})
}
