package shaders

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCrossAttention(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		batch := 1
		seqLenQ := 8
		seqLenKV := 16
		nHeads := 4
		headDim := 32
		scale := float32(1.0 / math.Sqrt(float64(headDim)))

		totalQ := batch * seqLenQ * nHeads * headDim
		totalKV := batch * seqLenKV * nHeads * headDim

		q := harness.GenerateRandomFloats(501, totalQ, -0.5, 0.5)
		k := harness.GenerateRandomFloats(502, totalKV, -0.5, 0.5)
		v := harness.GenerateRandomFloats(503, totalKV, -0.5, 0.5)

		dQ := h.AllocAndUploadFloats(t, q)
		dK := h.AllocAndUploadFloats(t, k)
		dV := h.AllocAndUploadFloats(t, v)
		dOut := h.AllocDevice(t, int64(totalQ*4))
		defer func() {
			_ = h.Driver.Free(dQ)
			_ = h.Driver.Free(dK)
			_ = h.Driver.Free(dV)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
B = %d
SQ = %d
SKV = %d
H = %d
D = %d
scale = %f

Q = q_val.view(B, H, SQ, D)
K = k_val.view(B, H, SKV, D)
V = v_val.view(B, H, SKV, D)

scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
attn = torch.softmax(scores, dim=-1)
out = torch.matmul(attn, V).contiguous()
result = out.view(-1).numpy()
`, batch, seqLenQ, seqLenKV, nHeads, headDim, scale)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"q_val": q, "k_val": k, "v_val": v})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.CrossAttention(h.Ctx, dQ, dK, dV, dOut, batch, seqLenQ, seqLenKV, nHeads, headDim, scale)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, totalQ)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < totalQ; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchGemma4VisionCrossAttention", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		const seqLen = 10
		const scale = float32(1.0)

		qNatural := harness.GenerateRandomFloats(7701, seqLen*gemma4VisionHidden, -1, 1)
		kNatural := harness.GenerateRandomFloats(7702, seqLen*gemma4VisionHidden, -1, 1)
		vNatural := harness.GenerateRandomFloats(7703, seqLen*gemma4VisionHidden, -1, 1)

		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
S, H, D = int(p["S"]), int(p["H"]), int(p["D"])
scale = float(p["scale"])
q = torch.tensor(ins["q"], dtype=torch.float32).reshape(S, H, D).permute(1, 0, 2)
k = torch.tensor(ins["k"], dtype=torch.float32).reshape(S, H, D).permute(1, 0, 2)
v = torch.tensor(ins["v"], dtype=torch.float32).reshape(S, H, D).permute(1, 0, 2)
scores = torch.matmul(q, k.transpose(-2, -1)) * scale
attn = torch.softmax(scores, dim=-1)
out = torch.matmul(attn, v).contiguous()  # [H, S, D], matching
                                           # EagerCrossAttentionWithScores'
                                           # head-major output layout.
protocol.save(y=out.reshape(-1))
`, map[string]any{"S": seqLen, "H": gemma4VisionNumHeads, "D": gemma4VisionHeadDim, "scale": scale},
			map[string]torchref.Tensor{
				"q": torchref.T(qNatural, seqLen*gemma4VisionHidden),
				"k": torchref.T(kNatural, seqLen*gemma4VisionHidden),
				"v": torchref.T(vNatural, seqLen*gemma4VisionHidden),
			})

		dQNat := h.AllocAndUploadFloats(t, qNatural)
		dKNat := h.AllocAndUploadFloats(t, kNatural)
		dVNat := h.AllocAndUploadFloats(t, vNatural)
		defer func() {
			_ = h.Driver.Free(dQNat)
			_ = h.Driver.Free(dKNat)
			_ = h.Driver.Free(dVNat)
		}()

		dQp := gemma4VisionPermuteHeads(t, h, dQNat, seqLen, []int{1, 0, 2})
		dKp := gemma4VisionPermuteHeads(t, h, dKNat, seqLen, []int{1, 2, 0})
		dVp := gemma4VisionPermuteHeads(t, h, dVNat, seqLen, []int{1, 0, 2})
		defer func() {
			_ = h.Driver.Free(dQp)
			_ = h.Driver.Free(dKp)
			_ = h.Driver.Free(dVp)
		}()

		dOut := h.AllocDevice(t, int64(seqLen*gemma4VisionHidden*4))
		defer func() { _ = h.Driver.Free(dOut) }()

		scratchAlloc := func(n int64) (backend.DevicePtr, error) { return h.Driver.Alloc(n) }
		scratchFree := func(p backend.DevicePtr) { _ = h.Driver.Free(p) }

		require.NoError(t, gengine.EagerCrossAttentionWithScores(h.Ctx, h.MathEng, scratchAlloc, scratchFree,
			dQp, dKp, dVp, dOut, 1, seqLen, seqLen, gemma4VisionNumHeads, gemma4VisionHeadDim, scale))
		h.Synchronize(t)

		got := h.DownloadFloats(t, dOut, seqLen*gemma4VisionHidden)
		assertClose(t, got, ref["y"].Data, 1e-4, "Gemma4 vision cross-attention (correct K layout)")
	})

	t.Run("TorchCrossAttentionCausal", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		for _, c := range []struct {
			name                      string
			batch, sQ, sKV, heads, hd int
		}{
			{"square_single_head", 1, 9, 9, 1, 64},
			{"square_multi_head", 2, 17, 17, 4, 32},
			{"fewer_queries_than_keys", 1, 6, 15, 2, 64},
			{"more_queries_than_keys", 2, 14, 5, 2, 32},
			{"head_dim_128", 1, 8, 8, 2, 128},
			{"single_query", 2, 1, 7, 2, 64},
			{"single_key", 1, 5, 1, 2, 32},
			{"multi_block_264_threads", 2, 33, 33, 4, 32},
			{"head_dim_256_wider_than_one_accumulator_slice", 1, 11, 11, 2, 256},
			{"head_dim_200_partial_second_slice", 2, 7, 9, 2, 200},
		} {
			t.Run(c.name, func(t *testing.T) {
				nq := c.batch * c.sQ * c.heads * c.hd
				nkv := c.batch * c.sKV * c.heads * c.hd
				q := harness.GenerateRandomFloats(6211, nq, -1, 1)
				k := harness.GenerateRandomFloats(6212, nkv, -1, 1)
				v := harness.GenerateRandomFloats(6213, nkv, -1, 1)
				scale := float32(1.0 / math.Sqrt(float64(c.hd)))

				ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
B, SQ, SKV, H, D = (int(p[k]) for k in ("B","SQ","SKV","H","D"))
q = torch.tensor(ins["q"], dtype=torch.float32).reshape(B, H, SQ, D)
k = torch.tensor(ins["k"], dtype=torch.float32).reshape(B, H, SKV, D)
v = torch.tensor(ins["v"], dtype=torch.float32).reshape(B, H, SKV, D)
o = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=float(p["scale"]), is_causal=True)
protocol.save(y=o.reshape(-1))
`, map[string]any{"B": c.batch, "SQ": c.sQ, "SKV": c.sKV, "H": c.heads, "D": c.hd, "scale": scale},
					map[string]torchref.Tensor{
						"q": torchref.T(q, nq), "k": torchref.T(k, nkv), "v": torchref.T(v, nkv)})

				dQ := h.AllocAndUploadFloats(t, q)
				dK := h.AllocAndUploadFloats(t, k)
				dV := h.AllocAndUploadFloats(t, v)
				dO := h.AllocDevice(t, int64(nq*4))
				defer func() {
					_ = h.Driver.Free(dQ)
					_ = h.Driver.Free(dK)
					_ = h.Driver.Free(dV)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.CrossAttentionCausal(h.Ctx, dQ, dK, dV, dO,
					c.batch, c.sQ, c.sKV, c.heads, c.hd, scale, true))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, nq), ref["y"].Data, 5e-5, "CrossAttentionCausal "+c.name)
			})
		}
	})

	t.Run("TorchCrossAttention", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		for _, c := range []struct {
			name                      string
			batch, sQ, sKV, heads, hd int
		}{
			{"single_head", 1, 8, 8, 1, 64},
			{"multi_head", 1, 12, 20, 4, 64},
			{"ragged_seq", 2, 5, 13, 2, 32},
			{"head_dim_256_wider_than_one_accumulator_slice", 1, 6, 10, 2, 256},
			{"head_dim_352_three_accumulator_slices", 1, 4, 9, 1, 352},
		} {
			t.Run(c.name, func(t *testing.T) {
				nq := c.batch * c.sQ * c.heads * c.hd
				nkv := c.batch * c.sKV * c.heads * c.hd
				q := harness.GenerateRandomFloats(6201, nq, -1, 1)
				k := harness.GenerateRandomFloats(6202, nkv, -1, 1)
				v := harness.GenerateRandomFloats(6203, nkv, -1, 1)
				scale := float32(1.0 / 8.0)

				ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
B, SQ, SKV, H, D = (int(p[k]) for k in ("B","SQ","SKV","H","D"))
q = torch.tensor(ins["q"], dtype=torch.float32).reshape(B, H, SQ, D)
k = torch.tensor(ins["k"], dtype=torch.float32).reshape(B, H, SKV, D)
v = torch.tensor(ins["v"], dtype=torch.float32).reshape(B, H, SKV, D)
o = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=float(p["scale"]))
protocol.save(y=o.reshape(-1))
`, map[string]any{"B": c.batch, "SQ": c.sQ, "SKV": c.sKV, "H": c.heads, "D": c.hd, "scale": scale},
					map[string]torchref.Tensor{
						"q": torchref.T(q, nq), "k": torchref.T(k, nkv), "v": torchref.T(v, nkv)})

				dQ := h.AllocAndUploadFloats(t, q)
				dK := h.AllocAndUploadFloats(t, k)
				dV := h.AllocAndUploadFloats(t, v)
				dO := h.AllocDevice(t, int64(nq*4))
				defer func() {
					_ = h.Driver.Free(dQ)
					_ = h.Driver.Free(dK)
					_ = h.Driver.Free(dV)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.CrossAttention(h.Ctx, dQ, dK, dV, dO,
					c.batch, c.sQ, c.sKV, c.heads, c.hd, scale))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, nq), ref["y"].Data, 5e-5, "CrossAttention "+c.name)
			})
		}
	})
}

func TestFlashDecodeBatched(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("FlashAttention_ViaRunner", func(t *testing.T) {
		runFlashDecodeVsPyTorch(t, h, flashDecodeCase{
			nHeads: 8, nKVHeads: 2, headDim: 64, maxSeqLen: 128, tokenPos: 15,
			softcap: 50.0, windowSize: 512, seed: 300,
		})
	})

	t.Run("Gemma4_FlashAttention_SWA_and_Global", func(t *testing.T) {
		tests := []struct {
			name       string
			headDim    int
			nHeads     int
			nKVHeads   int
			windowSize int
			softcap    float32
			maxSeqLen  int
			tokenPos   int
		}{
			{
				name:       "SWA_HeadDim256",
				headDim:    256,
				nHeads:     8,
				nKVHeads:   2,
				windowSize: 512,
				softcap:    50.0,
				maxSeqLen:  4096,
				tokenPos:   15,
			},
			{
				name:       "Global_HeadDim512",
				headDim:    512,
				nHeads:     8,
				nKVHeads:   2,
				windowSize: 0,
				softcap:    50.0,
				maxSeqLen:  4096,
				tokenPos:   15,
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				runFlashDecodeVsPyTorch(t, h, flashDecodeCase{
					nHeads: tc.nHeads, nKVHeads: tc.nKVHeads, headDim: tc.headDim,
					maxSeqLen: tc.maxSeqLen, tokenPos: tc.tokenPos,
					softcap: tc.softcap, windowSize: tc.windowSize, seed: 400,
				})
			})
		}
	})

	t.Run("Gemma4_UnitScaling_QKNorm_SWA_and_Global", func(t *testing.T) {
		tests := []struct {
			name       string
			headDim    int
			nHeads     int
			nKVHeads   int
			windowSize int
			softcap    float32
			maxSeqLen  int
			tokenPos   int
			qkScale    float32
		}{
			{
				name:       "SWA_UnitScale_HeadDim256",
				headDim:    256,
				nHeads:     8,
				nKVHeads:   2,
				windowSize: 512,
				softcap:    0.0,
				maxSeqLen:  4096,
				tokenPos:   15,
				qkScale:    1.0,
			},
			{
				name:       "Global_UnitScale_HeadDim512",
				headDim:    512,
				nHeads:     8,
				nKVHeads:   2,
				windowSize: 0,
				softcap:    0.0,
				maxSeqLen:  4096,
				tokenPos:   15,
				qkScale:    1.0,
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				runFlashDecodeVsPyTorch(t, h, flashDecodeCase{
					nHeads: tc.nHeads, nKVHeads: tc.nKVHeads, headDim: tc.headDim,
					maxSeqLen: tc.maxSeqLen, tokenPos: tc.tokenPos,
					scale: tc.qkScale, softcap: tc.softcap, windowSize: tc.windowSize, seed: 500,
				})
			})
		}
	})

	t.Run("FlashDecodeBatched_PerSequenceIsolation", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		const B = 4
		for _, s := range []fixtures.BatchedShape{fixtures.BatchedSWA, fixtures.BatchedGlobal} {
			t.Run(s.Name, func(t *testing.T) {
				qData, kvData := fixtures.MkBatchedInputs(s, B)
				batched := runBatchedSplit(t, bh, s, B, qData, kvData)

				qSeq := int(s.NHeads * s.HeadDim)
				kvSeq := int(s.KvSeq())
				kvN := B * kvSeq
				for b := 0; b < B; b++ {
					q1 := qData[b*qSeq*4 : (b+1)*qSeq*4]
					kv1 := make([]byte, 2*kvSeq*4)
					copy(kv1[:kvSeq*4], kvData[b*kvSeq*4:(b+1)*kvSeq*4])
					copy(kv1[kvSeq*4:], kvData[(kvN+b*kvSeq)*4:(kvN+(b+1)*kvSeq)*4])
					solo := runBatchedSplit(t, bh, s, 1, q1, kv1)
					slice := batched[b*qSeq : (b+1)*qSeq]
					for i := range solo {
						require.InDeltaf(t, solo[i], slice[i], 1e-5, "seq %d elem %d", b, i)
					}
				}
			})
		}
	})

	t.Run("FlashDecodeBatched_RaggedPositionsBitIdenticalToSolo", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()

		s := fixtures.BatchedGlobal
		const B = 4
		positions := []int32{1000, 600, 300, 100}

		qData, kvData := fixtures.MkBatchedInputs(s, B)

		sBatch := s
		sBatch.TokenPos = 1000
		dSeqPos, err := bh.D.Alloc(int64(B) * 4)
		require.NoError(t, err)
		defer bh.D.Free(dSeqPos)
		require.NoError(t, bh.D.MemcpyH2D(dSeqPos, unsafe.Slice((*byte)(unsafe.Pointer(&positions[0])), B*4)))
		batchedSeqPosBuf = dSeqPos
		got := runBatchedSplit(t, bh, sBatch, B, qData, kvData)
		batchedSeqPosBuf = nil

		qSeq := int(s.NHeads * s.HeadDim)
		kvSeq := int(s.KvSeq())
		kvN := B * kvSeq
		for b := 0; b < B; b++ {
			q1 := qData[b*qSeq*4 : (b+1)*qSeq*4]
			kv1 := make([]byte, 2*kvSeq*4)
			copy(kv1[:kvSeq*4], kvData[b*kvSeq*4:(b+1)*kvSeq*4])
			copy(kv1[kvSeq*4:], kvData[(kvN+b*kvSeq)*4:(kvN+(b+1)*kvSeq)*4])
			sSolo := s
			sSolo.TokenPos = uint32(positions[b])
			solo := runBatchedSplit(t, bh, sSolo, 1, q1, kv1)
			slice := got[b*qSeq : (b+1)*qSeq]
			require.True(t, allFinite(solo) && allFinite(slice), "seq %d NaN/Inf", b)
			require.Equal(t, solo, slice, "seq %d (pos %d)", b, positions[b])
		}
	})

	t.Run("FlashDecodeBatched_2D", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		s := fixtures.BatchedGlobal
		const B, T = 2, 3
		rowPos := []int32{40, 41, 42, 900, 950, 999}
		kvSeq := int(s.KvSeq())
		qRow := int(s.NHeads * s.HeadDim)

		_, kvData := fixtures.MkBatchedInputs(s, B)
		qN := B * T * qRow
		qData := make([]byte, qN*4)
		qf := unsafe.Slice((*float32)(unsafe.Pointer(&qData[0])), qN)
		for i := range qf {
			qf[i] = float32(0.15 * math.Tanh(float64(i%23-11)*0.19))
		}

		dq, _ := bh.D.Alloc(int64(qN) * 4)
		defer bh.D.Free(dq)
		require.NoError(t, bh.D.MemcpyH2D(dq, qData))
		dKV, _ := bh.D.Alloc(int64(2*B*kvSeq) * 4)
		defer bh.D.Free(dKV)
		require.NoError(t, bh.D.MemcpyH2D(dKV, kvData))
		dOut, _ := bh.D.Alloc(int64(qN) * 4)
		defer bh.D.Free(dOut)
		dScratch, _ := bh.D.Alloc(int64(B*T) * int64(s.NHeads) * 16 * int64(s.HeadDim+2) * 4)
		defer bh.D.Free(dScratch)
		dSeqPos, _ := bh.D.Alloc(int64(B*T) * 4)
		defer bh.D.Free(dSeqPos)
		require.NoError(t, bh.D.MemcpyH2D(dSeqPos, unsafe.Slice((*byte)(unsafe.Pointer(&rowPos[0])), B*T*4)))

		sw := make([]uint32, 16)
		sw[0] = 999
		sw[1] = s.MaxSeqLen
		sw[3] = uint32(B * T)
		sw[12] = uint32(kvSeq)
		sw[13] = T
		dState, _ := bh.D.Alloc(64)
		defer bh.D.Free(dState)
		require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&sw[0])), 64)))

		consts := []backend.DevicePtr{
			fixtures.MkC(t, bh, uint32(B*T)), fixtures.MkC(t, bh, s.NHeads), fixtures.MkC(t, bh, s.NKVHeads), fixtures.MkC(t, bh, s.HeadDim),
			fixtures.MkC(t, bh, s.WindowSize), fixtures.MkCF(t, bh, 1.0/16.0), fixtures.MkCF(t, bh, 0.0), fixtures.MkC(t, bh, 0),
		}
		defer func() {
			for _, p := range consts {
				bh.D.Free(p)
			}
		}()
		grid, tg := fixtures.FlashGridTG(bh)
		fnP, _ := bh.ICBKernel("flash_decode_partial_kernel")
		fnM, _ := bh.ICBKernel("flash_decode_merge_kernel")
		icb, _ := bh.D.NewPlannedCommandBuffer(2)
		c := icb.CommandAtIndex(0)
		c.SetComputePipelineState(fnP)
		c.SetKernelBuffer(dq, 0, 0)
		c.SetKernelBuffer(dKV, 0, 1)
		c.SetKernelBuffer(dKV.Offset(int64(B*kvSeq)*4, int64(B*kvSeq)*4), 0, 2)
		c.SetKernelBuffer(dScratch, 0, 3)
		c.SetKernelBuffer(dState, 0, 4)
		for i, cb := range consts {
			c.SetKernelBuffer(cb, 0, 5+i)
		}
		c.SetKernelBuffer(dSeqPos, 0, 13)
		c.ConcurrentDispatchThreadgroups(grid, tg)
		c = icb.CommandAtIndex(1)
		c.SetComputePipelineState(fnM)
		c.SetKernelBuffer(dScratch, 0, 0)
		c.SetKernelBuffer(dOut, 0, 1)
		c.SetKernelBuffer(dState, 0, 2)
		c.SetKernelBuffer(consts[0], 0, 3)
		c.SetKernelBuffer(consts[1], 0, 4)
		c.SetKernelBuffer(consts[3], 0, 5)
		c.SetKernelBuffer(consts[4], 0, 6)
		c.ConcurrentDispatchThreadgroups(grid, tg)
		c.SetBarrier()
		res := append([]backend.DevicePtr{dq, dKV, dOut, dScratch, dSeqPos, dState}, consts...)
		require.NoError(t, bh.D.ExecutePlannedBulk(icb, 2, bh.Ctx.Stream, res))
		require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(t, bh.D.SynchronizeDevice())
		got := downloadFloatsTB(t, bh.D, dOut, qN)

		kvf := unsafe.Slice((*float32)(unsafe.Pointer(&kvData[0])), 2*B*kvSeq)
		for bt := 0; bt < B*T; bt++ {
			b := bt / T
			q1 := qData[bt*qRow*4 : (bt+1)*qRow*4]
			kv1 := make([]byte, 2*kvSeq*4)
			f1 := unsafe.Slice((*float32)(unsafe.Pointer(&kv1[0])), 2*kvSeq)
			copy(f1[:kvSeq], kvf[b*kvSeq:(b+1)*kvSeq])
			copy(f1[kvSeq:], kvf[B*kvSeq+b*kvSeq:B*kvSeq+(b+1)*kvSeq])
			sSolo := s
			sSolo.TokenPos = uint32(rowPos[bt])
			solo := runBatchedSplit(t, bh, sSolo, 1, q1, kv1)
			slice := got[bt*qRow : (bt+1)*qRow]
			harness.AssertCosineSimilarity(t, slice, solo, 0.999999)
			for i := range solo {
				require.InDeltaf(t, solo[i], slice[i], 2e-4, "row %d (b%d pos %d) elem %d", bt, b, rowPos[bt], i)
			}
		}
	})

	t.Run("FlashDecodeBatchedOp_ICB", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		const B = 3
		for _, s := range []fixtures.BatchedShape{fixtures.BatchedSWA, fixtures.BatchedGlobal} {
			t.Run(s.Name, func(t *testing.T) {
				qData, kvData := fixtures.MkBatchedInputs(s, B)
				ref := runBatchedSplit(t, bh, s, B, qData, kvData)

				qElems := int(s.QElems(B))
				scratch := int(s.Scratch(B))
				kFloats := int64(B) * s.KvSeq()
				offOut := uint64(qElems)
				offPart := uint64(2 * qElems)
				totalAct := 2*qElems + scratch
				twb := totalAct + 64

				dKV, err := bh.D.Alloc(2 * kFloats * 4)
				require.NoError(t, err)
				defer bh.D.Free(dKV)
				require.NoError(t, bh.D.MemcpyH2D(dKV, kvData))

				bld := gprogram.NewProgramBuilder()
				bld.FlashAttentionBatchedDecodeSplit(0, 0, uint64(kFloats), offOut, offPart, B,
					int(s.NHeads), int(s.NKVHeads), int(s.HeadDim), 1.0/16.0, 0.0, int(s.WindowSize))
				prog, err := bld.Build()
				require.NoError(t, err)

				require.NoError(t, bh.RT.EnsureBuffers(twb))
				require.NoError(t, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(qElems)*4), qData))
				st := gprogram.VMRuntimeState{TokenPos: int32(s.TokenPos), MaxSeqLen: int32(s.MaxSeqLen), ActiveBatchSize: 1}
				st.Pad[0] = uint32(totalAct)
				require.NoError(t, bh.RT.ExecutePlanned(bh.Ctx, prog, st, twb, gengine.VMBuffers{KV: dKV}))
				require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, bh.D.SynchronizeDevice())

				got := downloadFloatsTB(t, bh.D, bh.RT.ActivationPool().Offset(int64(offOut)*4, int64(qElems)*4), qElems)
				require.True(t, allFinite(got), "ICB batched NaN/Inf")
				harness.AssertCosineSimilarity(t, got, ref, 0.999999)
				for i := range ref {
					require.InDeltaf(t, ref[i], got[i], 2e-4, "elem %d", i)
				}
			})
		}
	})

	t.Run("Metal_FlashDecodeSplitKV", func(t *testing.T) {
		run := func(t *testing.T, nHeads, nKVHeads, headDim, maxSeqLen, nPos, windowSize int, linearSWA bool, groups uint32, checkAt []int) {
			scale := float32(1.0 / math.Sqrt(float64(headDim)))
			qDim := nHeads * headDim
			kvDim := nKVHeads * headDim
			kPlane := nKVHeads * maxSeqLen * headDim

			offQ := uint64(0)
			offK := uint64(qDim)
			offV := offK + uint64(kvDim)
			offOut := offV + uint64(kvDim)

			offScratch := offOut + uint64(qDim)
			scratchFloats := nHeads * 16 * (headDim + 2)
			totalAct := int(offScratch) + scratchFloats
			twb := totalAct + 64

			dKV := h.AllocDevice(t, int64(2*kPlane*4))
			defer h.Driver.Free(dKV)
			require.NoError(t, h.Driver.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

			kHist := make([][]float32, nPos)
			vHist := make([][]float32, nPos)

			kb := gprogram.NewProgramBuilder()
			ring := 0
			if !linearSWA && windowSize > 0 {
				ring = windowSize
			}
			kb.KVStore(offK, offV, 0, uint64(kPlane), nKVHeads, headDim, windowSize, ring > 0).
				FlashAttentionBatchedDecodeSplitRing(offQ, 0, uint64(kPlane), offOut, offScratch, 1, nHeads, nKVHeads, headDim, scale, 0.0, windowSize, ring)
			prog, err := kb.Build()
			require.NoError(t, err)

			runner := gengine.NewVMRunner(h.Driver, h.MathEng)
			defer runner.Close()
			require.NoError(t, runner.EnsureBuffers(twb))

			checkSet := map[int]bool{}
			for _, c := range checkAt {
				checkSet[c] = true
			}

			for p := 0; p < nPos; p++ {
				q := harness.GenerateRandomFloats(int64(12000+p), qDim, -1, 1)
				k := harness.GenerateRandomFloats(int64(13000+p), kvDim, -1, 1)
				v := harness.GenerateRandomFloats(int64(14000+p), kvDim, -1, 1)
				kHist[p] = k
				vHist[p] = v

				uploadAct(t, h, runner, offQ, q)
				uploadAct(t, h, runner, offK, k)
				uploadAct(t, h, runner, offV, v)

				st := gprogram.VMRuntimeState{TokenPos: int32(p), MaxSeqLen: int32(maxSeqLen), PrefillLength: int32(nPos), ActiveBatchSize: 1}
				st.Pad[0] = uint32(totalAct)
				if groups == 0 {
					require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{KV: dKV}))
				} else {
					require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{KV: dKV}, groups))
				}
				_ = h.Driver.CommitDeferred(h.Ctx.Stream)
				h.Synchronize(t)

				if !checkSet[p] {
					continue
				}

				got := downloadAct(t, h, runner, offOut, qDim)
				require.Truef(t, allFinite(got), "split-KV attn NaN/Inf at pos %d: %v", p, got[:4])

				lo := 0
				if windowSize > 0 && p+1 > windowSize {
					lo = p + 1 - windowSize
				}
				want := make([]float32, qDim)
				gqa := nHeads / nKVHeads
				for hd := 0; hd < nHeads; hd++ {
					kvh := hd / gqa
					qh := q[hd*headDim : hd*headDim+headDim]
					scores := make([]float64, 0, p+1-lo)
					idx := make([]int, 0, p+1-lo)
					mx := math.Inf(-1)
					for s := lo; s <= p; s++ {
						kh := kHist[s][kvh*headDim : kvh*headDim+headDim]
						var dot float64
						for d := 0; d < headDim; d++ {
							dot += float64(qh[d]) * float64(kh[d])
						}
						sc := dot * float64(scale)
						scores = append(scores, sc)
						idx = append(idx, s)
						if sc > mx {
							mx = sc
						}
					}
					var denom float64
					for i := range scores {
						scores[i] = math.Exp(scores[i] - mx)
						denom += scores[i]
					}
					for d := 0; d < headDim; d++ {
						var acc float64
						for i, s := range idx {
							acc += scores[i] / denom * float64(vHist[s][kvh*headDim+d])
						}
						want[hd*headDim+d] = float32(acc)
					}
				}

				harness.AssertCosineSimilarity(t, got, want, 0.99999)
				for i := range want {
					assert.InDeltaf(t, want[i], got[i], 5e-4, "pos %d elem %d (window lo=%d)", p, i, lo)
				}
			}
		}

		t.Run("global/N=256", func(t *testing.T) {
			run(t, 4, 2, 64, 512, 256, 0, false, 0, []int{0, 1, 2, 31, 32, 33, 96, 200, 255})
		})

		t.Run("gqa/N=200/hd128", func(t *testing.T) {
			run(t, 8, 1, 128, 320, 200, 0, false, 0, []int{0, 33, 100, 199})
		})

		t.Run("hd512/N=300", func(t *testing.T) {
			run(t, 4, 1, 512, 384, 300, 0, false, 0, []int{0, 50, 150, 299})
		})

		t.Run("swaLinear/N=180/W=48", func(t *testing.T) {
			run(t, 4, 2, 64, 256, 180, 48, true, 0, []int{0, 20, 47, 48, 49, 120, 179})
		})

		for _, g := range []uint32{2, 4, 8, 16} {
			t.Run(fmt.Sprintf("multicore/g=%d/N=256", g), func(t *testing.T) {
				run(t, 8, 2, 128, 320, 256, 0, false, g, []int{1, 33, 128, 255})
			})
			t.Run(fmt.Sprintf("multicore/g=%d/hd512", g), func(t *testing.T) {
				run(t, 4, 1, 512, 384, 220, 0, false, g, []int{50, 150, 219})
			})
		}
	})

	t.Run("TorchFlashDecodeBatchedPrefillGQA", func(t *testing.T) {
		env := torchref.Shared(t)

		const nHeads, nKVHeads, headDim = 28, 4, 128
		const maxSeqLen = 4096
		rowPos := make([]int32, 192)
		for i := range rowPos {
			if i <= 152 {
				rowPos[i] = int32(i)
			} else {
				rowPos[i] = 152
			}
		}
		T := len(rowPos)
		seqLen := int(rowPos[152]) + 1

		bh := harness.NewRaw(t)
		defer bh.Close()

		qN := T * nHeads * headDim
		kPlaneN := nKVHeads * maxSeqLen * headDim
		qData := harness.GenerateRandomFloats(7501, qN, -1, 1)

		validN := nKVHeads * seqLen * headDim
		validK := harness.GenerateRandomFloats(7502, validN, -1, 1)
		validV := harness.GenerateRandomFloats(7503, validN, -1, 1)
		kFull := make([]float32, kPlaneN)
		vFull := make([]float32, kPlaneN)
		for h := 0; h < nKVHeads; h++ {
			copy(kFull[h*maxSeqLen*headDim:], validK[h*seqLen*headDim:(h+1)*seqLen*headDim])
			copy(vFull[h*maxSeqLen*headDim:], validV[h*seqLen*headDim:(h+1)*seqLen*headDim])
		}

		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
H, KVH, D, T = int(p["H"]), int(p["KVH"]), int(p["D"]), int(p["T"])
scale = float(p["scale"])
positions = [int(p[f"pos{t}"]) for t in range(T)]
q = torch.tensor(ins["q"], dtype=torch.float64).reshape(T, H, D)
k = torch.tensor(ins["k"], dtype=torch.float64).reshape(KVH, -1, D)
v = torch.tensor(ins["v"], dtype=torch.float64).reshape(KVH, -1, D)
ratio = H // KVH
out = torch.zeros(T, H, D, dtype=torch.float64)
for t in range(T):
    seen = positions[t] + 1
    for h in range(H):
        kvh = h // ratio
        scores = (q[t, h] @ k[kvh, :seen].T) * scale
        probs = torch.softmax(scores, dim=-1)
        out[t, h] = probs @ v[kvh, :seen]
protocol.save(y=out.reshape(-1))
`, func() map[string]any {
			params := map[string]any{
				"H": nHeads, "KVH": nKVHeads, "D": headDim, "T": T,
				"scale": float64(1.0 / 16.0),
			}
			for t, p := range rowPos {
				params[fmt.Sprintf("pos%d", t)] = int(p)
			}
			return params
		}(), map[string]torchref.Tensor{
			"q": torchref.T(qData, T, nHeads, headDim),
			"k": torchref.T(validK, nKVHeads, seqLen, headDim),
			"v": torchref.T(validV, nKVHeads, seqLen, headDim),
		})

		dq, err := bh.D.Alloc(int64(qN) * 4)
		require.NoError(t, err)
		defer bh.D.Free(dq)
		require.NoError(t, bh.D.MemcpyH2D(dq, float32sToBytesLocal(qData)))

		dKV, err := bh.D.Alloc(int64(2*kPlaneN) * 4)
		require.NoError(t, err)
		defer bh.D.Free(dKV)
		require.NoError(t, bh.D.MemcpyH2D(dKV, append(float32sToBytesLocal(kFull), float32sToBytesLocal(vFull)...)))

		dOut, err := bh.D.Alloc(int64(qN) * 4)
		require.NoError(t, err)
		defer bh.D.Free(dOut)
		scratchN := T * nHeads * 16 * (headDim + 2)
		dScratch, err := bh.D.Alloc(int64(scratchN) * 4)
		require.NoError(t, err)
		defer bh.D.Free(dScratch)
		dSeqPos, err := bh.D.Alloc(int64(T) * 4)
		require.NoError(t, err)
		defer bh.D.Free(dSeqPos)
		require.NoError(t, bh.D.MemcpyH2D(dSeqPos, unsafe.Slice((*byte)(unsafe.Pointer(&rowPos[0])), T*4)))

		sw := make([]uint32, 16)
		sw[0] = uint32(rowPos[T-1])
		sw[1] = maxSeqLen
		sw[3] = uint32(T)
		sw[12] = uint32(kPlaneN)
		sw[13] = uint32(T)
		dState, err := bh.D.Alloc(64)
		require.NoError(t, err)
		defer bh.D.Free(dState)
		require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&sw[0])), 64)))

		consts := []backend.DevicePtr{
			fixtures.MkC(t, bh, uint32(T)), fixtures.MkC(t, bh, uint32(nHeads)), fixtures.MkC(t, bh, uint32(nKVHeads)), fixtures.MkC(t, bh, uint32(headDim)),
			fixtures.MkC(t, bh, 1<<20), fixtures.MkCF(t, bh, 1.0/16.0), fixtures.MkCF(t, bh, 0.0), fixtures.MkC(t, bh, 0),
		}
		defer func() {
			for _, p := range consts {
				bh.D.Free(p)
			}
		}()

		grid, tg := fixtures.FlashGridTG(bh)
		fnP, err := bh.ICBKernel("flash_decode_partial_kernel")
		require.NoError(t, err)
		fnM, err := bh.ICBKernel("flash_decode_merge_kernel")
		require.NoError(t, err)
		icb, err := bh.D.NewPlannedCommandBuffer(2)
		require.NoError(t, err)
		c := icb.CommandAtIndex(0)
		c.SetComputePipelineState(fnP)
		c.SetKernelBuffer(dq, 0, 0)
		c.SetKernelBuffer(dKV, 0, 1)
		c.SetKernelBuffer(dKV.Offset(int64(kPlaneN)*4, int64(kPlaneN)*4), 0, 2)
		c.SetKernelBuffer(dScratch, 0, 3)
		c.SetKernelBuffer(dState, 0, 4)
		for i, cb := range consts {
			c.SetKernelBuffer(cb, 0, 5+i)
		}
		c.SetKernelBuffer(dSeqPos, 0, 13)
		c.ConcurrentDispatchThreadgroups(grid, tg)
		c = icb.CommandAtIndex(1)
		c.SetComputePipelineState(fnM)
		c.SetKernelBuffer(dScratch, 0, 0)
		c.SetKernelBuffer(dOut, 0, 1)
		c.SetKernelBuffer(dState, 0, 2)
		c.SetKernelBuffer(consts[0], 0, 3)
		c.SetKernelBuffer(consts[1], 0, 4)
		c.SetKernelBuffer(consts[3], 0, 5)
		c.SetKernelBuffer(consts[4], 0, 6)
		c.ConcurrentDispatchThreadgroups(grid, tg)
		c.SetBarrier()

		res := append([]backend.DevicePtr{dq, dKV, dOut, dScratch, dSeqPos, dState}, consts...)
		require.NoError(t, bh.D.ExecutePlannedBulk(icb, 2, bh.Ctx.Stream, res))
		require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(t, bh.D.SynchronizeDevice())
		got := downloadFloatsTB(t, bh.D, dOut, qN)

		for row := 0; row < T; row++ {
			gotRow := got[row*nHeads*headDim : (row+1)*nHeads*headDim]
			wantRow := ref["y"].Data[row*nHeads*headDim : (row+1)*nHeads*headDim]
			var worst float64
			worstI := 0
			for i := range wantRow {
				d := math.Abs(float64(gotRow[i]) - float64(wantRow[i]))
				if d > worst {
					worst, worstI = d, i
				}
			}
			t.Logf("row %d (pos %d): worst diff %.4e at elem %d (got %v want %v)", row, rowPos[row], worst, worstI, gotRow[worstI], wantRow[worstI])
			assertClose(t, gotRow, wantRow, 5e-5, fmt.Sprintf("BatchedPrefill row %d pos %d", row, rowPos[row]))
		}
	})

	t.Run("TorchFlashDecodeGQA", func(t *testing.T) {
		env := torchref.Shared(t)

		for _, c := range []struct {
			name              string
			nHeads, nKVHeads  uint32
			headDim, tokenPos uint32
		}{
			{"real_shape_short_context", 28, 4, 128, 30},
			{"real_shape_mid_context", 28, 4, 128, 105},
			{"real_shape_long_context", 28, 4, 128, 152},
		} {
			t.Run(c.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()

				s := fixtures.BatchedShape{
					Name: c.name, NHeads: c.nHeads, NKVHeads: c.nKVHeads, HeadDim: c.headDim,
					TokenPos: c.tokenPos, MaxSeqLen: 4096, WindowSize: 1 << 20,
				}
				seqLen := int(c.tokenPos) + 1

				qN := int64(s.NHeads * s.HeadDim)
				kvN := s.KvSeq()

				qData := harness.GenerateRandomFloats(int64(7401+c.tokenPos), int(qN), -1, 1)

				kFull := make([]float32, kvN)
				vFull := make([]float32, kvN)
				validK := harness.GenerateRandomFloats(int64(7402+c.tokenPos), int(int64(s.NKVHeads)*int64(seqLen)*int64(s.HeadDim)), -1, 1)
				validV := harness.GenerateRandomFloats(int64(7403+c.tokenPos), int(int64(s.NKVHeads)*int64(seqLen)*int64(s.HeadDim)), -1, 1)
				for h := 0; h < int(s.NKVHeads); h++ {
					copy(kFull[h*int(s.MaxSeqLen)*int(s.HeadDim):], validK[h*seqLen*int(s.HeadDim):(h+1)*seqLen*int(s.HeadDim)])
					copy(vFull[h*int(s.MaxSeqLen)*int(s.HeadDim):], validV[h*seqLen*int(s.HeadDim):(h+1)*seqLen*int(s.HeadDim)])
				}

				ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
H, KVH, D, S = int(p["H"]), int(p["KVH"]), int(p["D"]), int(p["S"])
scale = float(p["scale"])
q = torch.tensor(ins["q"], dtype=torch.float64).reshape(H, D)
k = torch.tensor(ins["k"], dtype=torch.float64).reshape(KVH, S, D)
v = torch.tensor(ins["v"], dtype=torch.float64).reshape(KVH, S, D)
ratio = H // KVH
# GQA: query head h reads KV head h // ratio -- matches mg_flash_decode_partial's
# kvHead = h / gqaRatio exactly.
out = torch.zeros(H, D, dtype=torch.float64)
for h in range(H):
    kvh = h // ratio
    scores = (q[h] @ k[kvh].T) * scale  # [S]
    probs = torch.softmax(scores, dim=-1)
    out[h] = probs @ v[kvh]
protocol.save(y=out.reshape(-1))
`, map[string]any{
					"H": int(s.NHeads), "KVH": int(s.NKVHeads), "D": int(s.HeadDim), "S": seqLen,
					"scale": float64(1.0 / 16.0),
				}, map[string]torchref.Tensor{
					"q": torchref.T(qData, int(s.NHeads), int(s.HeadDim)),
					"k": torchref.T(validK, int(s.NKVHeads), seqLen, int(s.HeadDim)),
					"v": torchref.T(validV, int(s.NKVHeads), seqLen, int(s.HeadDim)),
				})

				qBytes := float32sToBytesLocal(qData)
				kvBytes := append(float32sToBytesLocal(kFull), float32sToBytesLocal(vFull)...)
				got := runBatchedSplitB1(t, bh, s, qBytes, kvBytes)

				assertClose(t, got, ref["y"].Data, 5e-5, fmt.Sprintf("FlashDecode GQA %s", c.name))
			})
		}
	})

	t.Run("TorchFlashDecodeSplitKV", func(t *testing.T) {
		env := torchref.Shared(t)

		// Sweep rows: position 0 (single token), around the 32-token split granule, deeper.
		sweepPos := []int{0, 33, 128, 255}
		cases := []tfsCase{
			{name: "hd64_mha_4x4", nHeads: 4, nKVHeads: 4, headDim: 64, B: 4, T: 1, rowPos: sweepPos},
			{name: "hd64_mqa_8x1", nHeads: 8, nKVHeads: 1, headDim: 64, B: 4, T: 1, rowPos: sweepPos},
			{name: "hd80_gqa_6x2", nHeads: 6, nKVHeads: 2, headDim: 80, B: 4, T: 1, rowPos: sweepPos},
			{name: "hd128_gqa7_28x4", nHeads: 28, nKVHeads: 4, headDim: 128, B: 4, T: 1, rowPos: sweepPos},
			{name: "hd256_gqa2_8x4", nHeads: 8, nKVHeads: 4, headDim: 256, B: 4, T: 1, rowPos: sweepPos},
			{name: "hd512_gqa2_4x2", nHeads: 4, nKVHeads: 2, headDim: 512, B: 4, T: 1, rowPos: sweepPos},
			{name: "split_granule_31_32_33", nHeads: 8, nKVHeads: 2, headDim: 64, B: 3, T: 1, rowPos: []int{31, 32, 33}},
			{name: "ragged_b3_positions", nHeads: 8, nKVHeads: 2, headDim: 128, B: 3, T: 1, rowPos: []int{300, 17, 160}},
			{name: "rows_b2_t3_per_row_pos", nHeads: 8, nKVHeads: 2, headDim: 128, B: 2, T: 3, rowPos: []int{40, 41, 42, 90, 95, 99}},

			// attention softcap: large scores so tanh clipping visibly changes the result
			{name: "softcap5_hd64", nHeads: 8, nKVHeads: 2, headDim: 64, B: 2, T: 1, rowPos: []int{40, 200}, softcap: 5, scale: 0.4, qRange: 3},
			{name: "softcap30_hd512", nHeads: 4, nKVHeads: 2, headDim: 512, B: 2, T: 1, rowPos: []int{60, 130}, softcap: 30, scale: 0.2, qRange: 3},
			{name: "softcap_with_window", nHeads: 8, nKVHeads: 2, headDim: 64, B: 2, T: 1, rowPos: []int{40, 200}, softcap: 5, scale: 0.4, qRange: 3, window: 32},

			// sliding window edges: window > pos, == pos+1, == pos, pos+1 > window, window 1
			{name: "window64_edges", nHeads: 8, nKVHeads: 2, headDim: 128, B: 5, T: 1, rowPos: []int{10, 63, 64, 65, 199}, window: 64},
			{name: "window1", nHeads: 8, nKVHeads: 2, headDim: 64, B: 2, T: 1, rowPos: []int{0, 50}, window: 1},
			{name: "window33_hd256", nHeads: 8, nKVHeads: 4, headDim: 256, B: 3, T: 1, rowPos: []int{20, 100, 250}, window: 33},

			// launch grids change nSplits (1 .. 16)
			{name: "grid1_single_split", nHeads: 8, nKVHeads: 2, headDim: 64, B: 2, T: 1, rowPos: []int{100, 200}, gridX: 1},
			{name: "grid3", nHeads: 8, nKVHeads: 2, headDim: 64, B: 2, T: 1, rowPos: []int{100, 200}, gridX: 3},
			{name: "grid64", nHeads: 8, nKVHeads: 2, headDim: 64, B: 2, T: 1, rowPos: []int{100, 200}, gridX: 64},
			// span 601 -> spanCap 19 and grid/(B*nH) >> 16: nSplits hits the kernel cap of 16
			{name: "nsplits_cap16_span601", nHeads: 4, nKVHeads: 2, headDim: 64, B: 1, T: 1, rowPos: []int{600}, gridX: 64},

			// circular (ring) KV: logical history longer than the ring, attention span <= ring
			{name: "ring_eq_window", nHeads: 8, nKVHeads: 2, headDim: 64, B: 2, T: 1, rowPos: []int{150, 97}, window: 32, ring: 32},
			{name: "ring_larger_than_window", nHeads: 8, nKVHeads: 2, headDim: 64, B: 2, T: 1, rowPos: []int{150, 97}, window: 20, ring: 48},
			{name: "ring_not_yet_wrapped", nHeads: 8, nKVHeads: 2, headDim: 64, B: 1, T: 1, rowPos: []int{10}, window: 32, ring: 32},
			{name: "ring_hd256_softcap", nHeads: 4, nKVHeads: 2, headDim: 256, B: 2, T: 1, rowPos: []int{140, 90}, window: 24, ring: 40, softcap: 8, scale: 0.15, qRange: 3},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()

				rows := c.B * c.T
				S := tfsMaxInt(c.rowPos) + 1
				qRange := c.qRange
				if qRange == 0 {
					qRange = 1
				}
				seed := int64(9100 + c.headDim + 7*len(c.name))
				qData := harness.GenerateRandomFloats(seed, rows*c.nHeads*c.headDim, -qRange, qRange)
				kLog := harness.GenerateRandomFloats(seed+1, c.B*c.nKVHeads*S*c.headDim, -1, 1)
				vLog := harness.GenerateRandomFloats(seed+2, c.B*c.nKVHeads*S*c.headDim, -1, 1)

				ref := env.Run(t, tfsReferenceScript, map[string]any{
					"H": c.nHeads, "KVH": c.nKVHeads, "D": c.headDim, "T": c.T,
					"window": c.window, "softcap": float64(c.softcap), "scale": float64(tfsScale(c)),
					"rowPos": c.rowPos,
				}, map[string]torchref.Tensor{
					"q": torchref.T(qData, rows, c.nHeads, c.headDim),
					"k": torchref.T(kLog, c.B, c.nKVHeads, S, c.headDim),
					"v": torchref.T(vLog, c.B, c.nKVHeads, S, c.headDim),
				})

				got := tfsRun(t, bh, c, qData, kLog, vLog, S)
				require.True(t, allFinite(got), "NaN/Inf in kernel output")
				per := c.nHeads * c.headDim
				for r := 0; r < rows; r++ {
					// Tolerance 1e-4 of the row max |y|: fp32 kernel vs a float64 reference, tight enough to catch an off-by-one token, wrong kv head, scale or missing softcap.
					assertClose(t, got[r*per:(r+1)*per], ref["y"].Data[r*per:(r+1)*per], 1e-4,
						fmt.Sprintf("%s row %d pos %d", c.name, r, c.rowPos[r]))
				}
			})
		}
	})

	t.Run("TreeAttention_FlashDecodeMatchesHost", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		requireTreeAttention(t, bh)
		for _, tc := range []struct {
			name string
			ts   treeShape
		}{{"tree", testTree}, {"block", testBlock}} {
			for _, s := range []fixtures.BatchedShape{fixtures.BatchedSWA, fixtures.BatchedGlobal, fixtures.BatchedGQA128} {
				t.Run(tc.name+"/"+s.Name, func(t *testing.T) {
					const B = 2
					ts := tc.ts
					T := ts.slots()
					BT := B * T
					bases := []int{900, 600}
					kvSeq := int(s.KvSeq())
					nH, hd := int(s.NHeads), int(s.HeadDim)
					q := randF32(BT*nH*hd, 1, 0.5)
					kv := randF32(2*B*kvSeq, 2, 0.5)

					dq, _ := bh.D.Alloc(int64(len(q)) * 4)
					defer bh.D.Free(dq)
					require.NoError(t, bh.D.MemcpyH2D(dq, f32Bytes(q)))
					dKV, _ := bh.D.Alloc(int64(len(kv)) * 4)
					defer bh.D.Free(dKV)
					require.NoError(t, bh.D.MemcpyH2D(dKV, f32Bytes(kv)))
					dOut, _ := bh.D.Alloc(int64(len(q)) * 4)
					defer bh.D.Free(dOut)
					dScratch, _ := bh.D.Alloc(int64(BT) * int64(nH) * 16 * int64(hd+2) * 4)
					defer bh.D.Free(dScratch)
					sp := treeSeqPos(ts, bases)
					dSeqPos, _ := bh.D.Alloc(int64(len(sp)) * 4)
					defer bh.D.Free(dSeqPos)
					require.NoError(t, bh.D.MemcpyH2D(dSeqPos, i32Bytes(sp)))

					sw := make([]uint32, 16)
					sw[0] = uint32(bases[0] + 3)
					sw[1] = s.MaxSeqLen
					sw[3] = uint32(BT)
					sw[12] = uint32(kvSeq)
					sw[13] = uint32(T)
					sw[14] = 1
					dState, _ := bh.D.Alloc(64)
					defer bh.D.Free(dState)
					require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&sw[0])), 64)))

					consts := []backend.DevicePtr{
						fixtures.MkC(t, bh, uint32(BT)), fixtures.MkC(t, bh, s.NHeads), fixtures.MkC(t, bh, s.NKVHeads), fixtures.MkC(t, bh, s.HeadDim),
						fixtures.MkC(t, bh, s.WindowSize), fixtures.MkCF(t, bh, 1.0/16.0), fixtures.MkCF(t, bh, 0.0), fixtures.MkC(t, bh, 0),
					}
					grid, tg := fixtures.FlashGridTG(bh)
					fnP, _ := bh.ICBKernel("flash_decode_partial_kernel")
					fnM, _ := bh.ICBKernel("flash_decode_merge_kernel")
					icb, _ := bh.D.NewPlannedCommandBuffer(2)
					c := icb.CommandAtIndex(0)
					c.SetComputePipelineState(fnP)
					c.SetKernelBuffer(dq, 0, 0)
					c.SetKernelBuffer(dKV, 0, 1)
					c.SetKernelBuffer(dKV.Offset(int64(B*kvSeq)*4, int64(B*kvSeq)*4), 0, 2)
					c.SetKernelBuffer(dScratch, 0, 3)
					c.SetKernelBuffer(dState, 0, 4)
					for i, cb := range consts {
						c.SetKernelBuffer(cb, 0, 5+i)
					}
					c.SetKernelBuffer(dSeqPos, 0, 13)
					c.ConcurrentDispatchThreadgroups(grid, tg)
					c = icb.CommandAtIndex(1)
					c.SetComputePipelineState(fnM)
					c.SetKernelBuffer(dScratch, 0, 0)
					c.SetKernelBuffer(dOut, 0, 1)
					c.SetKernelBuffer(dState, 0, 2)
					c.SetKernelBuffer(consts[0], 0, 3)
					c.SetKernelBuffer(consts[1], 0, 4)
					c.SetKernelBuffer(consts[3], 0, 5)
					c.SetKernelBuffer(consts[4], 0, 6)
					c.ConcurrentDispatchThreadgroups(grid, tg)
					c.SetBarrier()
					res := append([]backend.DevicePtr{dq, dKV, dOut, dScratch, dSeqPos, dState}, consts...)
					require.NoError(t, bh.D.ExecutePlannedBulk(icb, 2, bh.Ctx.Stream, res))
					require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
					require.NoError(t, bh.D.SynchronizeDevice())
					got := downloadFloatsTB(t, bh.D, dOut, len(q))
					want := hostTreeAttention(s, ts, bases, q, kv, B)
					for i := range want {
						require.InDeltaf(t, want[i], got[i], 2e-4, "elem %d (row %d)", i, i/(nH*hd))
					}
				})
			}
		}
	})
}

func TestFlashDecodeBatchedPartialQ8_0Kernel(t *testing.T) {
	for _, c := range flashQuantCases() {
		t.Run(c.name, func(t *testing.T) { runFlashDecodeQuantCase(t, "q8_0", c) })
	}
}

func TestFlashDecodeBatchedPartialQ4_1Kernel(t *testing.T) {
	for _, c := range flashQuantCases() {
		t.Run(c.name, func(t *testing.T) { runFlashDecodeQuantCase(t, "q4_1", c) })
	}
}

func TestKVStoreBatchedQ8_0Kernel(t *testing.T) {
	for _, c := range kvStoreQuantCases() {
		t.Run(c.name, func(t *testing.T) { runKVStoreQuantCase(t, "q8_0", c) })
	}
}

func TestKVStoreBatchedQ4_1Kernel(t *testing.T) {
	for _, c := range kvStoreQuantCases() {
		t.Run(c.name, func(t *testing.T) { runKVStoreQuantCase(t, "q4_1", c) })
	}
}

func TestCachedSelfAttention(t *testing.T) {
	t.Run("CachedSelfAttention_MatchesPlainSoftmaxAttention", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			nHeads        = 4
			headDim       = 16
			cacheCapacity = 32
			validLen      = 12
			windowStart   = 2
			scale         = float32(0.25)
		)
		q := harness.GenerateRandomFloats(4901, nHeads*headDim, -1.0, 1.0)
		kCache := harness.GenerateRandomFloats(4902, cacheCapacity*nHeads*headDim, -1.0, 1.0)
		vCache := harness.GenerateRandomFloats(4903, cacheCapacity*nHeads*headDim, -1.0, 1.0)

		pyScript := fmt.Sprintf(`
nHeads, headDim, cacheCapacity, validLen, windowStart, scale = %d, %d, %d, %d, %d, %f
qv = q_in.reshape(nHeads, headDim)
kv = k_in.reshape(cacheCapacity, nHeads, headDim)[windowStart:validLen].permute(1, 0, 2)  # [nHeads, keys, headDim]
vv = v_in.reshape(cacheCapacity, nHeads, headDim)[windowStart:validLen].permute(1, 0, 2)
scores = torch.einsum('hd,hkd->hk', qv, kv) * scale
weights = torch.softmax(scores, dim=-1)
out = torch.einsum('hk,hkd->hd', weights, vv)
result = out.reshape(-1).numpy()
`, nHeads, headDim, cacheCapacity, validLen, windowStart, scale)

		want := harness.RunPyTorchReference(t, pyScript, map[string]any{"q_in": q, "k_in": kCache, "v_in": vCache})

		dQ := h.AllocAndUploadFloats(t, q)
		defer func() { _ = h.Driver.Free(dQ) }()
		dK := h.AllocAndUploadFloats(t, kCache)
		defer func() { _ = h.Driver.Free(dK) }()
		dV := h.AllocAndUploadFloats(t, vCache)
		defer func() { _ = h.Driver.Free(dV) }()
		dOut, err := h.Driver.Alloc(int64(nHeads * headDim * 4))
		if err != nil {
			require.Failf(t, "failed", "Alloc out: %v", err)
		}
		defer func() { _ = h.Driver.Free(dOut) }()

		if err := h.MathEng.CachedSelfAttention(h.Ctx, dQ, dK, dV, dOut,
			nHeads, headDim, cacheCapacity, validLen, windowStart, scale); err != nil {
			require.Failf(t, "failed", "CachedSelfAttention: %v", err)
		}
		h.Synchronize(t)

		got := h.DownloadFloats(t, dOut, nHeads*headDim)
		harness.AssertCosineSimilarity(t, got, want, harness.DefaultCosineSimilarity)
		for i := range got {
			if diff := abs64(float64(got[i]) - float64(want[i])); diff > 1e-3 {
				assert.Failf(t, "failed", "drift at index %d: got %v want %v (diff %v)", i, got[i], want[i], diff)
			}
		}
	})

	t.Run("CachedSelfAttention_MatchesFloat64Oracle", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name                                             string
			nHeads, headDim, capacity, validLen, windowStart int
		}{
			{"flowlm voice prefix only", 16, 64, 512, 76, 0},
			{"flowlm mid generation", 16, 64, 512, 203, 0},
			{"flowlm cache nearly full", 16, 64, 512, 511, 0},
			{"flowlm exactly full", 16, 64, 128, 128, 0},
			{"mimi sliding window", 8, 64, 400, 300, 50},
			{"single position", 4, 64, 64, 1, 0},
			{"empty window yields zeros", 4, 64, 64, 10, 10},
		}
		for i, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				q := harness.GenerateRandomFloats(int64(700+i), c.nHeads*c.headDim, -1, 1)
				kC := harness.GenerateRandomFloats(int64(800+i), c.nHeads*c.capacity*c.headDim, -1, 1)
				vC := harness.GenerateRandomFloats(int64(900+i), c.nHeads*c.capacity*c.headDim, -1, 1)
				scale := float32(1.0 / math.Sqrt(float64(c.headDim)))

				dQ := h.AllocAndUploadFloats(t, q)
				defer h.Driver.Free(dQ)
				dK := h.AllocAndUploadFloats(t, kC)
				defer h.Driver.Free(dK)
				dV := h.AllocAndUploadFloats(t, vC)
				defer h.Driver.Free(dV)
				dOut := h.AllocDevice(t, int64(c.nHeads*c.headDim*4))
				defer h.Driver.Free(dOut)

				require.NoError(t, h.MathEng.CachedSelfAttention(h.Ctx, dQ, dK, dV, dOut,
					c.nHeads, c.headDim, c.capacity, c.validLen, c.windowStart, scale))
				h.Synchronize(t)

				got := h.DownloadFloats(t, dOut, c.nHeads*c.headDim)
				want := cachedAttnOracleF64(q, kC, vC, c.nHeads, c.headDim, c.capacity, c.validLen, c.windowStart, scale)
				assertCloseF64(t, got, want, 1e-4, c.name)
			})
		}
	})

	t.Run("CachedSelfAttention_IgnoresSlotsPastValidLen", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		nHeads, headDim, capacity, validLen := 16, 64, 256, 40
		scale := float32(1.0 / math.Sqrt(float64(headDim)))
		q := harness.GenerateRandomFloats(1, nHeads*headDim, -1, 1)
		kC := harness.GenerateRandomFloats(2, nHeads*capacity*headDim, -1, 1)
		vC := harness.GenerateRandomFloats(3, nHeads*capacity*headDim, -1, 1)

		run := func(k, v []float32) []float32 {
			dQ := h.AllocAndUploadFloats(t, q)
			defer h.Driver.Free(dQ)
			dK := h.AllocAndUploadFloats(t, k)
			defer h.Driver.Free(dK)
			dV := h.AllocAndUploadFloats(t, v)
			defer h.Driver.Free(dV)
			dOut := h.AllocDevice(t, int64(nHeads*headDim*4))
			defer h.Driver.Free(dOut)
			require.NoError(t, h.MathEng.CachedSelfAttention(h.Ctx, dQ, dK, dV, dOut, nHeads, headDim, capacity, validLen, 0, scale))
			h.Synchronize(t)
			return h.DownloadFloats(t, dOut, nHeads*headDim)
		}

		before := run(kC, vC)

		k2 := append([]float32(nil), kC...)
		v2 := append([]float32(nil), vC...)
		for sk := validLen; sk < capacity; sk++ {
			for hh := 0; hh < nHeads; hh++ {
				for d := 0; d < headDim; d++ {
					k2[sk*nHeads*headDim+hh*headDim+d] = 1e3
					v2[sk*nHeads*headDim+hh*headDim+d] = -1e3
				}
			}
		}
		after := run(k2, v2)

		for i := range before {
			require.InDelta(t, before[i], after[i], 0,
				"slot %d changed when only positions past validLen were modified: the cache stride is wrong", i)
		}
	})

	t.Run("TorchCachedSelfAttention", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []cachedAttnSingleCase{
			{"single_key", 4, 16, 16, 1, 0, 0.25},
			{"short_window_start2", 4, 16, 32, 12, 2, 0.25},
			{"lanes_31_keys", 2, 64, 48, 31, 0, 0.125},
			{"lanes_32_keys", 2, 64, 48, 32, 0, 0.125},
			{"lanes_33_keys", 2, 64, 48, 33, 0, 0.125},
			{"full_capacity_128", 8, 64, 128, 128, 0, 0.125},
			{"sliding_window_ws7", 3, 80, 64, 40, 7, 0.1118},
			{"sliding_window_last_few", 4, 32, 96, 90, 85, 0.1768},
			{"head_dim_128_ragged_keys", 2, 128, 70, 69, 3, 0.0884},
			{"head_dim_8_many_heads", 16, 8, 40, 37, 0, 0.35},
			{"window_start_negative_clamps", 4, 16, 32, 10, -5, 0.25},
			{"empty_window_equal", 4, 16, 32, 10, 10, 0.25},
			{"empty_window_past", 4, 16, 32, 10, 14, 0.25},
		}

		var geoms [][4]int
		var pyCases []map[string]any
		for _, c := range cases {
			require.LessOrEqual(t, c.validLen, c.capacity, c.name)
			geoms = append(geoms, [4]int{1, c.capacity, c.nHeads, c.headDim})
			pyCases = append(pyCases, map[string]any{
				"nHeads": c.nHeads, "headDim": c.headDim, "capacity": c.capacity,
				"validLen": c.validLen, "windowStart": c.windowStart, "scale": float64(c.scale),
			})
		}
		qAll, kAll, vAll := cachedAttnBuffers(7100, geoms)
		ref := env.Run(t, cachedAttnPyScript, map[string]any{"batched": false, "cases": pyCases},
			map[string]torchref.Tensor{
				"q": torchref.T(qAll, len(qAll)),
				"k": torchref.T(kAll, len(kAll)),
				"v": torchref.T(vAll, len(vAll)),
			})["y"].Data

		qo, ko, yo := 0, 0, 0
		for _, c := range cases {
			qN := c.nHeads * c.headDim
			kN := c.capacity * c.nHeads * c.headDim
			q, k, v := qAll[qo:qo+qN], kAll[ko:ko+kN], vAll[ko:ko+kN]
			want := ref[yo : yo+qN]
			qo, ko, yo = qo+qN, ko+kN, yo+qN

			t.Run(c.name, func(t *testing.T) {
				dQ := h.AllocAndUploadFloats(t, q)
				dK := h.AllocAndUploadFloats(t, k)
				dV := h.AllocAndUploadFloats(t, v)
				dO := h.AllocDevice(t, int64(qN*4))
				defer func() {
					_ = h.Driver.Free(dQ)
					_ = h.Driver.Free(dK)
					_ = h.Driver.Free(dV)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.CachedSelfAttention(h.Ctx, dQ, dK, dV, dO,
					c.nHeads, c.headDim, c.capacity, c.validLen, c.windowStart, c.scale))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dO, qN)
				assert.Len(t, got, len(want))
				assertClose(t, got, want, 1e-4, "CachedSelfAttention "+c.name)
			})
		}
	})
}

func TestCachedSelfAttentionBatched(t *testing.T) {
	t.Run("CachedSelfAttentionBatched_MatchesPlainSoftmaxAttention", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			nHeads        = 3
			headDim       = 8
			cacheCapacity = 24
			queryStart    = 5
			numQueries    = 4
			context       = 6
			scale         = float32(0.35)
		)
		q := harness.GenerateRandomFloats(5001, numQueries*nHeads*headDim, -1.0, 1.0)
		kCache := harness.GenerateRandomFloats(5002, cacheCapacity*nHeads*headDim, -1.0, 1.0)
		vCache := harness.GenerateRandomFloats(5003, cacheCapacity*nHeads*headDim, -1.0, 1.0)

		pyScript := fmt.Sprintf(`
nHeads, headDim, cacheCapacity, queryStart, numQueries, context, scale = %d, %d, %d, %d, %d, %d, %f
kAll = k_in.reshape(cacheCapacity, nHeads, headDim)
vAll = v_in.reshape(cacheCapacity, nHeads, headDim)
qAll = q_in.reshape(numQueries, nHeads, headDim)

outs = []
for r in range(numQueries):
    validLen = queryStart + r + 1
    windowStart = max(0, validLen - context) if context > 0 else 0
    qv = qAll[r]  # [nHeads, headDim]
    kv = kAll[windowStart:validLen].permute(1, 0, 2)
    vv = vAll[windowStart:validLen].permute(1, 0, 2)
    scores = torch.einsum('hd,hkd->hk', qv, kv) * scale
    weights = torch.softmax(scores, dim=-1)
    outs.append(torch.einsum('hk,hkd->hd', weights, vv))
result = torch.cat([o.reshape(-1) for o in outs]).numpy()
`, nHeads, headDim, cacheCapacity, queryStart, numQueries, context, scale)

		want := harness.RunPyTorchReference(t, pyScript, map[string]any{"q_in": q, "k_in": kCache, "v_in": vCache})

		dQ := h.AllocAndUploadFloats(t, q)
		defer func() { _ = h.Driver.Free(dQ) }()
		dK := h.AllocAndUploadFloats(t, kCache)
		defer func() { _ = h.Driver.Free(dK) }()
		dV := h.AllocAndUploadFloats(t, vCache)
		defer func() { _ = h.Driver.Free(dV) }()
		dOut, err := h.Driver.Alloc(int64(numQueries * nHeads * headDim * 4))
		if err != nil {
			require.Failf(t, "failed", "Alloc out: %v", err)
		}
		defer func() { _ = h.Driver.Free(dOut) }()

		if err := h.MathEng.CachedSelfAttentionBatched(h.Ctx, dQ, dK, dV, dOut,
			nHeads, headDim, cacheCapacity, queryStart, numQueries, context, scale); err != nil {
			require.Failf(t, "failed", "CachedSelfAttentionBatched: %v", err)
		}
		h.Synchronize(t)

		got := h.DownloadFloats(t, dOut, numQueries*nHeads*headDim)
		harness.AssertCosineSimilarity(t, got, want, harness.DefaultCosineSimilarity)
		for i := range got {
			if diff := abs64(float64(got[i]) - float64(want[i])); diff > 1e-3 {
				assert.Failf(t, "failed", "drift at index %d: got %v want %v (diff %v)", i, got[i], want[i], diff)
			}
		}
	})

	t.Run("CachedSelfAttentionBatched_MatchesSingleQuery", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name                                             string
			nHeads, headDim, capacity, queryStart, numQ, ctx int
		}{
			{"flowlm prefill after voice", 16, 64, 400, 76, 21, 0},
			{"flowlm prefill from empty", 16, 64, 256, 0, 32, 0},
			{"mimi 16 frames, window 250", 8, 64, 600, 320, 16, 250},
			{"mimi first frames, window unfilled", 8, 64, 600, 0, 16, 250},
			{"single row matches too", 16, 64, 128, 40, 1, 0},
		}
		for i, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				rowFloats := c.nHeads * c.headDim
				scale := float32(1.0 / math.Sqrt(float64(c.headDim)))
				q := harness.GenerateRandomFloats(int64(1100+i), c.numQ*rowFloats, -1, 1)
				kC := harness.GenerateRandomFloats(int64(1200+i), c.capacity*rowFloats, -1, 1)
				vC := harness.GenerateRandomFloats(int64(1300+i), c.capacity*rowFloats, -1, 1)

				dQ := h.AllocAndUploadFloats(t, q)
				defer h.Driver.Free(dQ)
				dK := h.AllocAndUploadFloats(t, kC)
				defer h.Driver.Free(dK)
				dV := h.AllocAndUploadFloats(t, vC)
				defer h.Driver.Free(dV)
				dBatch := h.AllocDevice(t, int64(c.numQ*rowFloats*4))
				defer h.Driver.Free(dBatch)
				dOne := h.AllocDevice(t, int64(rowFloats*4))
				defer h.Driver.Free(dOne)

				require.NoError(t, h.MathEng.CachedSelfAttentionBatched(h.Ctx, dQ, dK, dV, dBatch,
					c.nHeads, c.headDim, c.capacity, c.queryStart, c.numQ, c.ctx, scale))
				h.Synchronize(t)
				batched := h.DownloadFloats(t, dBatch, c.numQ*rowFloats)

				for r := 0; r < c.numQ; r++ {
					validLen := c.queryStart + r + 1
					windowStart := 0
					if c.ctx > 0 && validLen > c.ctx {
						windowStart = validLen - c.ctx
					}
					qRow := dQ.Offset(int64(r*rowFloats)*4, int64(rowFloats)*4)
					require.NoError(t, h.MathEng.CachedSelfAttention(h.Ctx, qRow, dK, dV, dOne,
						c.nHeads, c.headDim, c.capacity, validLen, windowStart, scale))
					h.Synchronize(t)
					want := h.DownloadFloats(t, dOne, rowFloats)
					got := batched[r*rowFloats : (r+1)*rowFloats]
					assertCloseF32(t, got, want, 1e-5, c.name+" row "+itoaTTS(r))
				}
			})
		}
	})

	t.Run("TorchCachedSelfAttentionBatched", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []cachedAttnBatchedCase{
			{"single_query_start0", 4, 16, 16, 0, 1, 0, 0.25},
			{"small_window6", 3, 8, 24, 5, 4, 6, 0.35},
			{"prefill_16_rows_full_ctx", 4, 64, 64, 0, 16, 0, 0.125},
			{"prefill_17_rows_full_ctx", 2, 64, 96, 16, 17, 0, 0.125},
			{"window16_crossing_lanes", 2, 32, 80, 31, 3, 16, 0.1768},
			{"window32_16_rows", 4, 64, 128, 60, 16, 32, 0.125},
			{"context_larger_than_valid", 2, 32, 40, 4, 5, 64, 0.1768},
			{"context_1_self_only", 2, 32, 40, 10, 6, 1, 0.1768},
			{"head_dim_128_decode_window", 2, 128, 100, 90, 4, 48, 0.0884},
			{"ragged_head_dim_80", 3, 80, 50, 20, 7, 0, 0.1118},
		}

		var geoms [][4]int
		var pyCases []map[string]any
		for _, c := range cases {
			require.LessOrEqual(t, c.queryStart+c.numQ, c.capacity, c.name)
			geoms = append(geoms, [4]int{c.numQ, c.capacity, c.nHeads, c.headDim})
			pyCases = append(pyCases, map[string]any{
				"nHeads": c.nHeads, "headDim": c.headDim, "capacity": c.capacity,
				"queryStart": c.queryStart, "numQ": c.numQ, "context": c.context, "scale": float64(c.scale),
			})
		}
		qAll, kAll, vAll := cachedAttnBuffers(7300, geoms)
		ref := env.Run(t, cachedAttnPyScript, map[string]any{"batched": true, "cases": pyCases},
			map[string]torchref.Tensor{
				"q": torchref.T(qAll, len(qAll)),
				"k": torchref.T(kAll, len(kAll)),
				"v": torchref.T(vAll, len(vAll)),
			})["y"].Data

		qo, ko, yo := 0, 0, 0
		for _, c := range cases {
			qN := c.numQ * c.nHeads * c.headDim
			kN := c.capacity * c.nHeads * c.headDim
			q, k, v := qAll[qo:qo+qN], kAll[ko:ko+kN], vAll[ko:ko+kN]
			want := ref[yo : yo+qN]
			qo, ko, yo = qo+qN, ko+kN, yo+qN

			t.Run(c.name, func(t *testing.T) {
				dQ := h.AllocAndUploadFloats(t, q)
				dK := h.AllocAndUploadFloats(t, k)
				dV := h.AllocAndUploadFloats(t, v)
				dO := h.AllocDevice(t, int64(qN*4))
				defer func() {
					_ = h.Driver.Free(dQ)
					_ = h.Driver.Free(dK)
					_ = h.Driver.Free(dV)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.CachedSelfAttentionBatched(h.Ctx, dQ, dK, dV, dO,
					c.nHeads, c.headDim, c.capacity, c.queryStart, c.numQ, c.context, c.scale))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dO, qN)
				assert.Len(t, got, len(want))
				assertClose(t, got, want, 1e-4, "CachedSelfAttentionBatched "+c.name)
			})
		}
	})
}

func TestFlashPrefillWMMA(t *testing.T) {
	t.Run("FlashPrefillWMMAMatchesDecodePair", func(t *testing.T) {
		type tc struct {
			name                     string
			nHeads, nKV, hd          int
			window                   int
			softcap                  float32
			seqs, T, base, validRows int
		}
		cases := []tc{
			{"gemma_256_gqa4", 8, 2, 256, 0, 0, 1, 64, 0, 64},
			{"gemma_256_window128_softcap", 8, 2, 256, 128, 30, 1, 64, 200, 64},
			{"gemma_global_512", 8, 2, 512, 0, 0, 1, 32, 100, 32},
			{"smolvlm_64_gqa3", 9, 3, 64, 0, 0, 1, 64, 0, 41},
			{"olmocr_128_gqa7_ragged_tail", 28, 4, 128, 0, 0, 1, 64, 130, 37},
			{"two_sequences", 8, 2, 128, 0, 0, 2, 32, 40, 32},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				rows := c.seqs * c.T
				maxSeq := 1024
				qElems := rows * c.nHeads * c.hd
				scratch := rows * c.nHeads * 16 * (c.hd + 2)
				kvSeq := c.nKV * maxSeq * c.hd
				kFloats := c.seqs * kvSeq

				q := harness.GenerateRandomFloats(11, qElems, -1, 1)
				kv := harness.GenerateRandomFloats(12, 2*kFloats, -1, 1)
				pos := make([]int32, rows)
				for s := 0; s < c.seqs; s++ {
					for r := 0; r < c.T; r++ {
						p := c.base + r
						if r >= c.validRows {
							p = c.base + c.validRows - 1
						}
						pos[s*c.T+r] = int32(p)
					}
				}

				run := func(rowsPerSeq int) []float32 {
					act := make([]float32, 2*qElems+scratch)
					copy(act, q)
					dAct := bh.AllocFloats(t, act)
					defer d.Free(dAct)
					dKV := bh.AllocFloats(t, kv)
					defer d.Free(dKV)
					st := make([]uint32, 16)
					st[0], st[1], st[3], st[13] = uint32(c.base), uint32(maxSeq), uint32(rows), uint32(c.T)
					dState, err := d.Alloc(64)
					require.NoError(t, err)
					defer d.Free(dState)
					require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
					dPos, err := d.Alloc(int64(rows) * 4)
					require.NoError(t, err)
					defer d.Free(dPos)
					require.NoError(t, d.MemcpyH2D(dPos, unsafe.Slice((*byte)(unsafe.Pointer(&pos[0])), rows*4)))
					dW, err := d.Alloc(4096)
					require.NoError(t, err)
					defer d.Free(dW)

					prog, err := gprogram.NewProgramBuilder().
						FlashAttentionBatchedDecodeSplit(0, 0, uint64(kFloats), uint64(qElems), uint64(2*qElems),
							rows, c.nHeads, c.nKV, c.hd, 1.0/16.0, c.softcap, c.window).Build()
					require.NoError(t, err)
					compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{
						ActPool: dAct, Weights: dW, KV: dKV, State: dState, SeqPos: dPos, RowsPerSeq: rowsPerSeq,
					})
					require.NoError(t, err)
					want := 2
					if rowsPerSeq > 0 && flashPrefillWMMA(d) {
						want = 1
					}
					require.Equal(t, want, compiled.NumCommands, "rowsPerSeq=%d", rowsPerSeq)
					require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
					require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
					require.NoError(t, d.SynchronizeDevice())
					out := make([]float32, qElems)
					require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), qElems*4), dAct.Offset(int64(qElems)*4, int64(qElems)*4)))
					return out
				}

				want := run(0)
				got := run(c.T)
				var ss float64
				for _, v := range want {
					ss += float64(v) * float64(v)
				}
				rms := math.Sqrt(ss / float64(len(want)))
				require.Greater(t, rms, 0.0)
				bad := 0
				maxd := 0.0
				for i := range want {
					dd := math.Abs(float64(got[i]) - float64(want[i]))
					if math.IsNaN(float64(got[i])) || dd > 1.5e-2*rms+1e-4 {
						bad++
					}
					maxd = math.Max(maxd, dd)
				}
				t.Log(fmt.Sprintf("rms %.3g maxdiff %.3g bad %d/%d", rms, maxd, bad, len(want)))
				require.Zero(t, bad)
			})
		}
	})

	t.Run("TorchFlashPrefillWMMA", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		env := torchref.Shared(t)
		d := bh.D

		cases := fpwCases()
		params := map[string]any{"ncases": len(cases)}
		inputs := map[string]torchref.Tensor{}
		type caseData struct {
			pos           []int32
			L             int
			q, kLog, vLog []float32
			scale         float32
		}
		data := make([]caseData, len(cases))
		for i, c := range cases {
			pos, L := fpwRowPositions(c)
			scale := float32(1.0 / math.Sqrt(float64(c.hd)))
			rows := c.seqs * c.T
			q := harness.GenerateRandomFloats(int64(1000+i), rows*c.nHeads*c.hd, -2, 2)
			kLog := harness.GenerateRandomFloats(int64(2000+i), c.seqs*c.nKV*L*c.hd, -2, 2)
			vLog := harness.GenerateRandomFloats(int64(3000+i), c.seqs*c.nKV*L*c.hd, -1, 1)
			posF := make([]float32, rows)
			for j, p := range pos {
				posF[j] = float32(p)
			}
			data[i] = caseData{pos, L, q, kLog, vLog, scale}
			params[fmt.Sprintf("nh%d", i)] = c.nHeads
			params[fmt.Sprintf("nkv%d", i)] = c.nKV
			params[fmt.Sprintf("hd%d", i)] = c.hd
			params[fmt.Sprintf("seqs%d", i)] = c.seqs
			params[fmt.Sprintf("T%d", i)] = c.T
			params[fmt.Sprintf("win%d", i)] = c.window
			params[fmt.Sprintf("cap%d", i)] = float64(c.softcap)
			params[fmt.Sprintf("scale%d", i)] = float64(scale)
			inputs[fmt.Sprintf("q%d", i)] = torchref.T(q, c.seqs, c.T, c.nHeads, c.hd)
			inputs[fmt.Sprintf("k%d", i)] = torchref.T(kLog, c.seqs, c.nKV, L, c.hd)
			inputs[fmt.Sprintf("v%d", i)] = torchref.T(vLog, c.seqs, c.nKV, L, c.hd)
			inputs[fmt.Sprintf("pos%d", i)] = torchref.T(posF, c.seqs, c.T)
		}
		ref := env.Run(t, fpwReferenceScript, params, inputs)

		for i, c := range cases {
			cd := data[i]
			t.Run(c.name, func(t *testing.T) {
				rows := c.seqs * c.T
				qElems := rows * c.nHeads * c.hd
				slots := cd.L
				ringSlots := 0
				if c.ring {
					ringSlots = c.window + c.T
					slots = ringSlots
				}
				// Cache layout: [seq][kvHead][slot][hd], K plane then V plane.
				plane := c.seqs * c.nKV * slots * c.hd
				const garbage = 1000.0
				kv := make([]float32, 2*plane)
				for j := range kv {
					kv[j] = garbage
				}
				for s := 0; s < c.seqs; s++ {
					for h := 0; h < c.nKV; h++ {
						for pos := 0; pos < cd.L; pos++ {
							slot := pos
							if c.ring {
								slot = pos % ringSlots
							}
							src := ((s*c.nKV+h)*cd.L + pos) * c.hd
							dst := ((s*c.nKV+h)*slots + slot) * c.hd
							copy(kv[dst:dst+c.hd], cd.kLog[src:src+c.hd])
							copy(kv[plane+dst:plane+dst+c.hd], cd.vLog[src:src+c.hd])
						}
					}
				}
				for _, p := range cd.pos {
					require.Less(t, int(p), cd.L, "row position beyond the logical context")
				}

				scratch := rows * c.nHeads * 16 * (c.hd + 2)
				act := make([]float32, 2*qElems+scratch)
				copy(act, cd.q)
				dAct := bh.AllocFloats(t, act)
				defer d.Free(dAct)
				dKV := bh.AllocFloats(t, kv)
				defer d.Free(dKV)
				st := make([]uint32, 16)
				st[0], st[1], st[3], st[13] = uint32(cd.L-1), uint32(slots), uint32(rows), uint32(c.T)
				dState, err := d.Alloc(64)
				require.NoError(t, err)
				defer d.Free(dState)
				require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
				dPos, err := d.Alloc(int64(rows) * 4)
				require.NoError(t, err)
				defer d.Free(dPos)
				require.NoError(t, d.MemcpyH2D(dPos, unsafe.Slice((*byte)(unsafe.Pointer(&cd.pos[0])), rows*4)))
				dW, err := d.Alloc(4096)
				require.NoError(t, err)
				defer d.Free(dW)

				prog, err := gprogram.NewProgramBuilder().
					FlashAttentionBatchedDecodeSplitRing(0, 0, uint64(plane), uint64(qElems), uint64(2*qElems),
						rows, c.nHeads, c.nKV, c.hd, cd.scale, c.softcap, c.window, ringSlots).Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{
					ActPool: dAct, Weights: dW, KV: dKV, State: dState, SeqPos: dPos, RowsPerSeq: c.T,
				})
				require.NoError(t, err)
				if flashPrefillWMMA(d) {
					require.Equal(t, 1, compiled.NumCommands, "expected the single tiled WMMA prefill kernel")
				}
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				got := make([]float32, qElems)
				require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&got[0])), qElems*4), dAct.Offset(int64(qElems)*4, int64(qElems)*4)))

				want := ref[fmt.Sprintf("y%d", i)].Data
				require.Len(t, want, qElems)
				var ssWant, ssDiff, maxd float64
				bad := 0
				for j := range want {
					ssWant += float64(want[j]) * float64(want[j])
				}
				rms := math.Sqrt(ssWant / float64(len(want)))
				require.Greater(t, rms, 0.0)
				for j := range want {
					dd := math.Abs(float64(got[j]) - float64(want[j]))
					ssDiff += dd * dd
					if math.IsNaN(float64(got[j])) || dd > 1.5e-2*rms+1e-4 {
						bad++
					}
					maxd = math.Max(maxd, dd)
				}
				relRMS := math.Sqrt(ssDiff/float64(len(want))) / rms
				t.Logf("out rms %.3g maxdiff %.3g relRMSerr %.3g bad %d/%d", rms, maxd, relRMS, bad, len(want))
				assert.Zero(t, bad, "elements beyond 1.5e-2*rms+1e-4 (fp16 operand tolerance)")
				assert.Less(t, relRMS, 5e-3, "relative RMS error of fp16-operand attention vs float64 torch")
			})
		}
	})
}

func TestDecoderLayer(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("ICBCompilerFullDecodeStep", func(t *testing.T) {
		bhICB := harness.NewRaw(t)
		defer bhICB.Close()

		o := fixtures.FullDecodeActLayout(fixtures.FULL_DECODE_CORRECTNESS_LAYERS)
		wpICB := fixtures.NewFusedLayerWeightPool(t, bhICB)
		defer bhICB.D.Free(wpICB.Buf)
		lpICB := fixtures.NewPLELMWeightPool(t, bhICB, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)
		defer bhICB.D.Free(lpICB.Buf)
		prog := fixtures.BuildFullDecodeStepProgram(o, wpICB, lpICB, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)

		kPlane := int64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM)
		actBuf, err := bhICB.D.Alloc(int64(o.Total) * 4)
		require.NoError(t, err)
		defer bhICB.D.Free(actBuf)
		seed := make([]float32, o.Total)
		for i := range seed {
			seed[i] = 0.01 * float32(i%13-6)
		}
		require.NoError(t, bhICB.D.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))
		tokID := int32(fixtures.PLE_LM_TEST_TOK_ID)
		require.NoError(t, bhICB.D.MemcpyH2D(actBuf.Offset(int64(o.TokIds)*4, 4), unsafe.Slice((*byte)(unsafe.Pointer(&tokID)), 4)))

		dKV, err := bhICB.D.Alloc(2 * kPlane * fixtures.FULL_DECODE_CORRECTNESS_LAYERS * 4)
		require.NoError(t, err)
		defer bhICB.D.Free(dKV)
		require.NoError(t, bhICB.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*fixtures.FULL_DECODE_CORRECTNESS_LAYERS*4)))

		outputRing, err := bhICB.D.Alloc(256 * 4)
		require.NoError(t, err)
		defer bhICB.D.Free(outputRing)
		require.NoError(t, bhICB.D.MemcpyH2D(outputRing, make([]byte, 256*4)))
		readyCount, err := bhICB.D.Alloc(4)
		require.NoError(t, err)
		defer bhICB.D.Free(readyCount)
		require.NoError(t, bhICB.D.MemcpyH2D(readyCount, make([]byte, 4)))

		stICB := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1, EOSTokenID: -1, MaxTokensToGen: 1, VocabSize: fixtures.PLE_LM_TEST_VOCAB_SIZE}
		dStateICB, err := bhICB.D.Alloc(int64(unsafe.Sizeof(stICB)))
		require.NoError(t, err)
		defer bhICB.D.Free(dStateICB)
		require.NoError(t, bhICB.D.MemcpyH2D(dStateICB, unsafe.Slice((*byte)(unsafe.Pointer(&stICB)), int(unsafe.Sizeof(stICB)))))

		compiled, err := gcompile.CompileProgram(bhICB.D, bhICB.Me.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, Weights: wpICB.Buf, KV: dKV, State: dStateICB,
			PLETokenEmbd: lpICB.Buf.Offset(lpICB.OffPLETokenEmbd, lpICB.SzPLETokenEmbd),
			PLEModelProj: lpICB.Buf.Offset(lpICB.OffPLEModelProj, lpICB.SzPLEModelProj),
			PLEProjNorm:  lpICB.Buf.Offset(lpICB.OffPLENorm, lpICB.SzPLENorm),
			PinnedRows:   lpICB.Buf.Offset(lpICB.OffLMHead, lpICB.SzLMHead),
			OutputRing:   outputRing, ReadyCount: readyCount,
		})
		require.NoError(t, err)
		require.NoError(t, compiled.SetTokenPos(uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN)))

		require.NoError(t, bhICB.D.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bhICB.Ctx.Stream, compiled.Resources))
		require.NoError(t, bhICB.D.CommitDeferred(bhICB.Ctx.Stream))
		require.NoError(t, bhICB.D.SynchronizeDevice())

		icbHidden := downloadFloatsTB(t, bhICB.D, actBuf.Offset(int64(o.HiddenIn)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)
		icbFinalNorm := downloadFloatsTB(t, bhICB.D, actBuf.Offset(int64(o.FinalNormOut)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)

		bhMK := harness.NewRaw(t)
		defer bhMK.Close()
		groups := harness.Groups(bhMK.D)
		wpMK := fixtures.NewFusedLayerWeightPool(t, bhMK)
		defer bhMK.D.Free(wpMK.Buf)
		lpMK := fixtures.NewPLELMWeightPool(t, bhMK, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)
		defer bhMK.D.Free(lpMK.Buf)
		progPLEMK := buildPLEUpdateProgram(o, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)
		progRestMK := buildDecodeLayersProgram(o, wpMK, lpMK, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)

		dKVMK, err := bhMK.D.Alloc(2 * kPlane * fixtures.FULL_DECODE_CORRECTNESS_LAYERS * 4)
		require.NoError(t, err)
		defer bhMK.D.Free(dKVMK)
		require.NoError(t, bhMK.D.MemcpyH2D(dKVMK, make([]byte, 2*kPlane*fixtures.FULL_DECODE_CORRECTNESS_LAYERS*4)))
		outputRingMK, err := bhMK.D.Alloc(256 * 4)
		require.NoError(t, err)
		defer bhMK.D.Free(outputRingMK)
		require.NoError(t, bhMK.D.MemcpyH2D(outputRingMK, make([]byte, 256*4)))
		readyCountMK, err := bhMK.D.Alloc(4)
		require.NoError(t, err)
		defer bhMK.D.Free(readyCountMK)
		require.NoError(t, bhMK.D.MemcpyH2D(readyCountMK, make([]byte, 4)))
		bhMK.RT.SetPLEBuffers(lpMK.Buf.Offset(lpMK.OffPLETokenEmbd, lpMK.SzPLETokenEmbd), lpMK.Buf.Offset(lpMK.OffPLEModelProj, lpMK.SzPLEModelProj), lpMK.Buf.Offset(lpMK.OffPLENorm, lpMK.SzPLENorm))

		twb := int(o.Total) + 64
		require.NoError(t, bhMK.RT.EnsureBuffers(twb))
		require.NoError(t, bhMK.D.MemcpyH2D(bhMK.RT.ActivationPool().Offset(0, int64(o.Total)*4),
			unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))
		require.NoError(t, bhMK.D.MemcpyH2D(bhMK.RT.ActivationPool().Offset(int64(o.TokIds)*4, 4), unsafe.Slice((*byte)(unsafe.Pointer(&tokID)), 4)))

		stMK := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1, EOSTokenID: -1, MaxTokensToGen: 1, VocabSize: fixtures.PLE_LM_TEST_VOCAB_SIZE}
		stMK.Pad[0] = uint32(o.Total)

		require.NoError(t, bhMK.RT.ExecutePlanned(bhMK.Ctx, progPLEMK, stMK, twb, gengine.VMBuffers{
			Weights: wpMK.Buf, KV: dKVMK, OutputRing: outputRingMK, ReadyCount: readyCountMK,
		}, groups))
		require.NoError(t, bhMK.D.SynchronizeDevice())

		require.NoError(t, bhMK.RT.ExecutePlanned(bhMK.Ctx, progRestMK, stMK, twb, gengine.VMBuffers{
			Weights: wpMK.Buf, KV: dKVMK, OutputRing: outputRingMK, ReadyCount: readyCountMK,
			PinnedRows: lpMK.Buf.Offset(lpMK.OffLMHead, lpMK.SzLMHead),
		}, groups))
		require.NoError(t, bhMK.D.SynchronizeDevice())

		vrHidden := downloadFloatsTB(t, bhMK.D, bhMK.RT.ActivationPool().Offset(int64(o.HiddenIn)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)
		vrFinalNorm := downloadFloatsTB(t, bhMK.D, bhMK.RT.ActivationPool().Offset(int64(o.FinalNormOut)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)

		t.Logf("icbHidden finite=%v vrHidden finite=%v icbHidden[:4]=%v vrHidden[:4]=%v", allFinite(icbHidden), allFinite(vrHidden), icbHidden[:4], vrHidden[:4])
		require.True(t, allFinite(icbHidden), "ICB final hiddenIn has NaN/Inf: %v", icbHidden[:8])
		require.True(t, allFinite(vrHidden), "VMRunner.ExecutePlanned final hiddenIn has NaN/Inf: %v", vrHidden[:8])
		harness.AssertCosineSimilarity(t, icbHidden, vrHidden, 0.999999)
		for i := range vrHidden {
			assert.InDeltaf(t, vrHidden[i], icbHidden[i], 1e-2, "hiddenIn elem %d", i)
		}

		require.True(t, allFinite(icbFinalNorm), "ICB finalNormOut has NaN/Inf: %v", icbFinalNorm[:8])
		require.True(t, allFinite(vrFinalNorm), "VMRunner.ExecutePlanned finalNormOut has NaN/Inf: %v", vrFinalNorm[:8])
		harness.AssertCosineSimilarity(t, icbFinalNorm, vrFinalNorm, 0.999999)
	})

	t.Run("ICBCompilerFusedLayer", func(t *testing.T) { testICBCompilerFusedLayer(t, false) })

	t.Run("ICBCompilerFusedLayer_ExecuteBulk", func(t *testing.T) { testICBCompilerFusedLayer(t, true) })

	t.Run("ICBCompilerFullLayer", func(t *testing.T) {
		o := fixtures.FullLayerActOffsets()
		kPlane := int64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM)

		bhICB := harness.NewRaw(t)
		defer bhICB.Close()
		wpICB := fixtures.NewFullLayerWeightPool(t, bhICB)
		defer bhICB.D.Free(wpICB.Buf)
		prog := fixtures.BuildFullLayerProgram(o, wpICB)

		actBuf, err := bhICB.D.Alloc(int64(o.Total) * 4)
		require.NoError(t, err)
		defer bhICB.D.Free(actBuf)
		seed := fixtures.SeedFullLayerActivations(o)
		require.NoError(t, bhICB.D.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))

		dKV, err := bhICB.D.Alloc(2 * kPlane * 4)
		require.NoError(t, err)
		defer bhICB.D.Free(dKV)
		require.NoError(t, bhICB.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

		stateWords := []uint32{uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN), 0, 1}
		dState, err := bhICB.D.Alloc(16)
		require.NoError(t, err)
		defer bhICB.D.Free(dState)
		require.NoError(t, bhICB.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&stateWords[0])), 16)))

		compiled, err := gcompile.CompileProgram(bhICB.D, bhICB.Me.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, Weights: wpICB.Buf, KV: dKV, State: dState,
		})
		require.NoError(t, err)
		require.NoError(t, compiled.SetTokenPos(uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN)))

		require.NoError(t, bhICB.D.ExecutePlanned(compiled.ICB, compiled.NumCommands, bhICB.Ctx.Stream, compiled.Resources))
		require.NoError(t, bhICB.D.CommitDeferred(bhICB.Ctx.Stream))
		require.NoError(t, bhICB.D.SynchronizeDevice())

		icbOut := downloadFloatsTB(t, bhICB.D, actBuf.Offset(int64(o.HiddenIn)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)

		bhMK := harness.NewRaw(t)
		defer bhMK.Close()
		groups := harness.Groups(bhMK.D)
		wpMK := fixtures.NewFullLayerWeightPool(t, bhMK)
		defer bhMK.D.Free(wpMK.Buf)
		progMK := fixtures.BuildFullLayerProgram(o, wpMK)

		dKVMK, err := bhMK.D.Alloc(2 * kPlane * 4)
		require.NoError(t, err)
		defer bhMK.D.Free(dKVMK)
		require.NoError(t, bhMK.D.MemcpyH2D(dKVMK, make([]byte, 2*kPlane*4)))

		twb := int(o.Total) + 64
		require.NoError(t, bhMK.RT.EnsureBuffers(twb))
		require.NoError(t, bhMK.D.MemcpyH2D(bhMK.RT.ActivationPool().Offset(0, int64(o.Total)*4),
			unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))

		st := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1}
		st.Pad[0] = uint32(o.Total)
		require.NoError(t, bhMK.RT.ExecutePlanned(bhMK.Ctx, progMK, st, twb, gengine.VMBuffers{Weights: wpMK.Buf, KV: dKVMK}, groups))
		require.NoError(t, bhMK.D.SynchronizeDevice())

		mkOut := downloadFloatsTB(t, bhMK.D, bhMK.RT.ActivationPool().Offset(int64(o.HiddenIn)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)

		require.True(t, allFinite(icbOut), "ICB path produced NaN/Inf: %v", icbOut[:8])
		require.True(t, allFinite(mkOut), "VMRunner.ExecutePlanned path produced NaN/Inf: %v", mkOut[:8])
		harness.AssertCosineSimilarity(t, icbOut, mkOut, 0.999999)
		for i := range mkOut {
			assert.InDeltaf(t, mkOut[i], icbOut[i], 1e-3, "elem %d", i)
		}
	})

	t.Run("ICBMultiTokenChain_NoSyncBetweenCalls", func(t *testing.T) {
		const numTokens = 3

		bh := harness.NewRaw(t)
		defer bh.Close()

		o := fixtures.FullDecodeActLayout(fixtures.FULL_DECODE_CORRECTNESS_LAYERS)
		wp := fixtures.NewFusedLayerWeightPool(t, bh)
		defer bh.D.Free(wp.Buf)
		lp := fixtures.NewPLELMWeightPool(t, bh, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)
		defer bh.D.Free(lp.Buf)
		prog := fixtures.BuildFullDecodeStepProgram(o, wp, lp, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)

		kPlane := int64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM)
		actBuf, err := bh.D.Alloc(int64(o.Total) * 4)
		require.NoError(t, err)
		defer bh.D.Free(actBuf)
		seed := make([]float32, o.Total)
		for i := range seed {
			seed[i] = 0.01 * float32(i%13-6)
		}
		require.NoError(t, bh.D.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))
		tokID := int32(fixtures.PLE_LM_TEST_TOK_ID)
		require.NoError(t, bh.D.MemcpyH2D(actBuf.Offset(int64(o.TokIds)*4, 4), unsafe.Slice((*byte)(unsafe.Pointer(&tokID)), 4)))

		dKV, err := bh.D.Alloc(2 * kPlane * fixtures.FULL_DECODE_CORRECTNESS_LAYERS * 4)
		require.NoError(t, err)
		defer bh.D.Free(dKV)
		require.NoError(t, bh.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*fixtures.FULL_DECODE_CORRECTNESS_LAYERS*4)))
		outputRing, err := bh.D.Alloc(256 * 4)
		require.NoError(t, err)
		defer bh.D.Free(outputRing)
		require.NoError(t, bh.D.MemcpyH2D(outputRing, make([]byte, 256*4)))
		readyCount, err := bh.D.Alloc(4)
		require.NoError(t, err)
		defer bh.D.Free(readyCount)
		require.NoError(t, bh.D.MemcpyH2D(readyCount, make([]byte, 4)))

		st := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1, EOSTokenID: -1, MaxTokensToGen: 1, VocabSize: fixtures.PLE_LM_TEST_VOCAB_SIZE}
		dState, err := bh.D.Alloc(int64(unsafe.Sizeof(st)))
		require.NoError(t, err)
		defer bh.D.Free(dState)
		require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st)), int(unsafe.Sizeof(st)))))

		compiled, err := gcompile.CompileProgram(bh.D, bh.Me.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, Weights: wp.Buf, KV: dKV, State: dState,
			PLETokenEmbd: lp.Buf.Offset(lp.OffPLETokenEmbd, lp.SzPLETokenEmbd),
			PLEModelProj: lp.Buf.Offset(lp.OffPLEModelProj, lp.SzPLEModelProj),
			PLEProjNorm:  lp.Buf.Offset(lp.OffPLENorm, lp.SzPLENorm),
			PinnedRows:   lp.Buf.Offset(lp.OffLMHead, lp.SzLMHead),
			OutputRing:   outputRing, ReadyCount: readyCount,
		})
		require.NoError(t, err)
		require.NoError(t, compiled.SetTokenPos(uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN)))

		for tok := 0; tok < numTokens; tok++ {
			require.NoError(t, bh.D.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
		}
		require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(t, bh.D.SynchronizeDevice())
		chainedHidden := downloadFloatsTB(t, bh.D, actBuf.Offset(int64(o.HiddenIn)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)

		t.Logf("chained (no-sync) hiddenIn[:8]=%v finite=%v", chainedHidden[:8], allFinite(chainedHidden))

		bh2 := harness.NewRaw(t)
		defer bh2.Close()
		wp2 := fixtures.NewFusedLayerWeightPool(t, bh2)
		defer bh2.D.Free(wp2.Buf)
		lp2 := fixtures.NewPLELMWeightPool(t, bh2, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)
		defer bh2.D.Free(lp2.Buf)
		prog2 := fixtures.BuildFullDecodeStepProgram(o, wp2, lp2, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)

		actBuf2, err := bh2.D.Alloc(int64(o.Total) * 4)
		require.NoError(t, err)
		defer bh2.D.Free(actBuf2)
		require.NoError(t, bh2.D.MemcpyH2D(actBuf2, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))
		require.NoError(t, bh2.D.MemcpyH2D(actBuf2.Offset(int64(o.TokIds)*4, 4), unsafe.Slice((*byte)(unsafe.Pointer(&tokID)), 4)))

		dKV2, err := bh2.D.Alloc(2 * kPlane * fixtures.FULL_DECODE_CORRECTNESS_LAYERS * 4)
		require.NoError(t, err)
		defer bh2.D.Free(dKV2)
		require.NoError(t, bh2.D.MemcpyH2D(dKV2, make([]byte, 2*kPlane*fixtures.FULL_DECODE_CORRECTNESS_LAYERS*4)))
		outputRing2, err := bh2.D.Alloc(256 * 4)
		require.NoError(t, err)
		defer bh2.D.Free(outputRing2)
		require.NoError(t, bh2.D.MemcpyH2D(outputRing2, make([]byte, 256*4)))
		readyCount2, err := bh2.D.Alloc(4)
		require.NoError(t, err)
		defer bh2.D.Free(readyCount2)
		require.NoError(t, bh2.D.MemcpyH2D(readyCount2, make([]byte, 4)))

		dState2, err := bh2.D.Alloc(int64(unsafe.Sizeof(st)))
		require.NoError(t, err)
		defer bh2.D.Free(dState2)
		require.NoError(t, bh2.D.MemcpyH2D(dState2, unsafe.Slice((*byte)(unsafe.Pointer(&st)), int(unsafe.Sizeof(st)))))

		compiled2, err := gcompile.CompileProgram(bh2.D, bh2.Me.Module(), prog2, gcompile.PlannedBuffers{
			ActPool: actBuf2, Weights: wp2.Buf, KV: dKV2, State: dState2,
			PLETokenEmbd: lp2.Buf.Offset(lp2.OffPLETokenEmbd, lp2.SzPLETokenEmbd),
			PLEModelProj: lp2.Buf.Offset(lp2.OffPLEModelProj, lp2.SzPLEModelProj),
			PLEProjNorm:  lp2.Buf.Offset(lp2.OffPLENorm, lp2.SzPLENorm),
			PinnedRows:   lp2.Buf.Offset(lp2.OffLMHead, lp2.SzLMHead),
			OutputRing:   outputRing2, ReadyCount: readyCount2,
		})
		require.NoError(t, err)
		require.NoError(t, compiled2.SetTokenPos(uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN)))

		for tok := 0; tok < numTokens; tok++ {
			require.NoError(t, bh2.D.ExecutePlannedBulk(compiled2.ICB, compiled2.NumCommands, bh2.Ctx.Stream, compiled2.Resources))
			require.NoError(t, bh2.D.CommitDeferred(bh2.Ctx.Stream))
			require.NoError(t, bh2.D.SynchronizeDevice())
		}
		syncedHidden := downloadFloatsTB(t, bh2.D, actBuf2.Offset(int64(o.HiddenIn)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)

		t.Logf("synced-every-call hiddenIn[:8]=%v finite=%v", syncedHidden[:8], allFinite(syncedHidden))
		if allFinite(chainedHidden) && allFinite(syncedHidden) {
			harness.AssertCosineSimilarity(t, chainedHidden, syncedHidden, 0.999999)
		}
		mismatches := 0
		for i := range syncedHidden {
			a, b := chainedHidden[i], syncedHidden[i]
			bothNaN := math.IsNaN(float64(a)) && math.IsNaN(float64(b))
			if !bothNaN && math.Abs(float64(a-b)) > 1e-3 {
				mismatches++
				if mismatches <= 10 {
					t.Logf("mismatch elem %d: chained=%v synced=%v", i, a, b)
				}
			}
		}
		require.Zerof(t, mismatches, "%d/%d elements differ between chained (no-sync) and synced-every-call execution", mismatches, len(syncedHidden))
	})

	t.Run("NewPLELMWeightPool", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()

		for _, layers := range []int{1, 4, 42} {
			layers := layers
			t.Run("sized for layers", func(t *testing.T) {
				lp := fixtures.NewPLELMWeightPool(t, bh, layers)
				defer bh.D.Free(lp.Buf)
				require.Equal(t, layers, lp.NumLayers)
				cols := int64(layers * fixtures.FUSED_PLE_DIM)
				require.Equal(t, fixtures.Q4KBytes(fixtures.PLE_LM_TEST_VOCAB_SIZE, int(cols)), lp.SzPLETokenEmbd)
				require.Equal(t, cols*fixtures.ATTN_HIDDEN_DIM*4, lp.SzPLEModelProj)
			})
		}
	})

	t.Run("BuildFullDecodeStepProgram", func(t *testing.T) {
		t.Run("pool too small panics", func(t *testing.T) {
			o := fixtures.FullDecodeActLayout(fixtures.FULL_DECODE_NUM_LAYERS)
			require.Panics(t, func() {
				fixtures.BuildFullDecodeStepProgram(o, &fixtures.FusedLayerWeightPool{}, &fixtures.PleLMWeightPool{NumLayers: 4}, fixtures.FULL_DECODE_NUM_LAYERS)
			})
		})
		t.Run("matching pool builds", func(t *testing.T) {
			o := fixtures.FullDecodeActLayout(fixtures.FULL_DECODE_NUM_LAYERS)
			prog := fixtures.BuildFullDecodeStepProgram(o, &fixtures.FusedLayerWeightPool{}, &fixtures.PleLMWeightPool{NumLayers: fixtures.FULL_DECODE_NUM_LAYERS}, fixtures.FULL_DECODE_NUM_LAYERS)
			require.NotNil(t, prog)
		})
	})

	t.Run("VMRunner_ExecuteICB_MatchesExecute", func(t *testing.T) {
		build := func(t *testing.T, useICB bool, maxTok int32) (bh *harness.Raw, hidden []float32, sampled int32) {
			bh = harness.NewRaw(t)

			o := fixtures.FullDecodeActLayout(fixtures.FULL_DECODE_CORRECTNESS_LAYERS)
			wp := fixtures.NewFusedLayerWeightPool(t, bh)
			t.Cleanup(func() { bh.D.Free(wp.Buf) })
			lp := fixtures.NewPLELMWeightPool(t, bh, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)
			t.Cleanup(func() { bh.D.Free(lp.Buf) })
			prog := fixtures.BuildFullDecodeStepProgram(o, wp, lp, fixtures.FULL_DECODE_CORRECTNESS_LAYERS)

			kPlane := int64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM)
			dKV, err := bh.D.Alloc(2 * kPlane * fixtures.FULL_DECODE_CORRECTNESS_LAYERS * 4)
			require.NoError(t, err)
			t.Cleanup(func() { bh.D.Free(dKV) })
			require.NoError(t, bh.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*fixtures.FULL_DECODE_CORRECTNESS_LAYERS*4)))
			outputRing, err := bh.D.Alloc(256 * 4)
			require.NoError(t, err)
			t.Cleanup(func() { bh.D.Free(outputRing) })
			require.NoError(t, bh.D.MemcpyH2D(outputRing, make([]byte, 256*4)))
			readyCount, err := bh.D.Alloc(4)
			require.NoError(t, err)
			t.Cleanup(func() { bh.D.Free(readyCount) })
			require.NoError(t, bh.D.MemcpyH2D(readyCount, make([]byte, 4)))

			bh.RT.SetPLEBuffers(lp.Buf.Offset(lp.OffPLETokenEmbd, lp.SzPLETokenEmbd), lp.Buf.Offset(lp.OffPLEModelProj, lp.SzPLEModelProj), lp.Buf.Offset(lp.OffPLENorm, lp.SzPLENorm))
			twb := int(o.Total) + 64
			require.NoError(t, bh.RT.EnsureBuffers(twb))

			seed := make([]float32, o.Total)
			for i := range seed {
				seed[i] = 0.01 * float32(i%13-6)
			}
			require.NoError(t, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(o.Total)*4),
				unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))
			tokID := int32(fixtures.PLE_LM_TEST_TOK_ID)
			require.NoError(t, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(int64(o.TokIds)*4, 4), unsafe.Slice((*byte)(unsafe.Pointer(&tokID)), 4)))

			st := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1, EOSTokenID: -1, MaxTokensToGen: maxTok, VocabSize: fixtures.PLE_LM_TEST_VOCAB_SIZE}
			st.Pad[0] = uint32(o.Total)
			vmBufs := gengine.VMBuffers{
				Weights: wp.Buf, KV: dKV, OutputRing: outputRing, ReadyCount: readyCount,
				PinnedRows: lp.Buf.Offset(lp.OffLMHead, lp.SzLMHead),
			}

			if useICB {
				require.NoError(t, bh.RT.ExecutePlanned(bh.Ctx, prog, st, twb, vmBufs))
			} else {
				require.NoError(t, bh.RT.ExecutePlanned(bh.Ctx, prog, st, twb, vmBufs))
			}
			require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
			require.NoError(t, bh.D.SynchronizeDevice())

			hidden = downloadFloatsTB(t, bh.D, bh.RT.ActivationPool().Offset(int64(o.HiddenIn)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)
			var stOut gprogram.VMRuntimeState
			require.NoError(t, bh.RT.ReadState(&stOut))
			return bh, hidden, stOut.SampledToken
		}

		for _, maxTok := range []int32{1, 3, 5, 8, 10} {
			t.Run(fmt.Sprintf("MaxTokensToGen=%d", maxTok), func(t *testing.T) {
				bhMK, mkHidden, mkSampled := build(t, false, maxTok)
				defer bhMK.Close()
				bhICB, icbHidden, icbSampled := build(t, true, maxTok)
				defer bhICB.Close()

				t.Logf("mkHidden[:4]=%v icbHidden[:4]=%v finite(mk)=%v finite(icb)=%v", mkHidden[:4], icbHidden[:4], allFinite(mkHidden), allFinite(icbHidden))
				if allFinite(mkHidden) && allFinite(icbHidden) {
					harness.AssertCosineSimilarity(t, mkHidden, icbHidden, 0.999999)
					for i := range mkHidden {
						require.InDeltaf(t, mkHidden[i], icbHidden[i], 1e-2, "hiddenIn elem %d", i)
					}
				}
				require.Equal(t, mkSampled, icbSampled, "Execute and ExecutePlanned must sample the same token")
			})
		}
	})

	t.Run("ICBSingleLayerSWABoundary_Walk", func(t *testing.T) {
		const (
			hiddenDim  = fixtures.ATTN_HIDDEN_DIM
			nHeads     = fixtures.ATTN_N_HEADS
			nKVHeads   = fixtures.ATTN_NKV_HEADS
			headDim    = fixtures.ATTN_HEAD_DIM
			windowSize = 512
			maxSeqLen  = 2048
			theta      = fixtures.ATTN_THETA
			startPos   = 500
			endPos     = 525
		)

		bh := &harness.Raw{D: h.Driver, Me: h.MathEng, Ctx: h.Ctx}
		wp := fixtures.NewAttnWeightPool(t, bh)

		qDim := uint64(nHeads * headDim)
		kvDim := uint64(nKVHeads * headDim)
		kPlane := int64(nKVHeads) * int64(maxSeqLen) * int64(headDim)
		scratchFloats := uint64(nHeads * 16 * (headDim + 2))

		offHiddenIn := uint64(0)
		offNormIn := offHiddenIn + hiddenDim
		offActQ := offNormIn + hiddenDim
		offActK := offActQ + qDim
		offActV := offActK + kvDim
		offAttnOut := offActV + kvDim
		offPartials := offAttnOut + qDim
		offWoOut := offPartials + scratchFloats
		totalAct := int(offWoOut) + hiddenDim
		twb := totalAct + 64

		dKV := h.AllocDevice(t, 2*kPlane*4)
		defer h.Driver.Free(dKV)
		require.NoError(t, h.Driver.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

		scale := float32(1.0 / math.Sqrt(float64(headDim)))
		kb := gprogram.NewProgramBuilder()
		kb.RMSNormBatched(offHiddenIn, uint64(wp.OffNorm), offNormIn, hiddenDim, 1e-6, 0, 1).
			QuantizedGEMV(offNormIn, uint64(wp.OffQ), offActQ, hiddenDim, int(qDim), gprogram.QUANT_Q_4_K).
			QuantizedGEMV(offNormIn, uint64(wp.OffK), offActK, hiddenDim, int(kvDim), gprogram.QUANT_Q_4_K).
			QuantizedGEMV(offNormIn, uint64(wp.OffV), offActV, hiddenDim, int(kvDim), gprogram.QUANT_Q_4_K).
			QKVNorm(offActQ, offActK, offActV, uint64(wp.OffQNorm), uint64(wp.OffKNorm), nHeads, nKVHeads, headDim, 1e-6, 1).
			RoPEAdvanced(offActQ, offActK, nHeads, nKVHeads, headDim, gprogram.RoPEConfig{
				Mode: gprogram.RO_PE_NEO_X, RotaryDim: headDim, ThetaBase: theta,
			}).
			KVStore(offActK, offActV, 0, uint64(kPlane), nKVHeads, headDim, windowSize, true).
			FlashAttentionBatchedDecodeSplit(offActQ, 0, uint64(kPlane), offAttnOut, offPartials, 1, nHeads, nKVHeads, headDim, scale, 0.0, windowSize).
			QuantizedGEMV(offAttnOut, uint64(wp.OffWo), offWoOut, int(qDim), hiddenDim, gprogram.QUANT_Q_4_K).
			ResidualAdd(offHiddenIn, offWoOut, offHiddenIn, hiddenDim, 1.0)
		prog, err := kb.Build()
		require.NoError(t, err)

		r := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer r.Close()
		require.NoError(t, r.EnsureBuffers(twb))

		seed := make([]float32, totalAct)
		for i := range seed {
			seed[i] = 0.01 * float32(i%13-6)
		}
		uploadAct(t, h, r, 0, seed)

		for pos := int32(startPos); pos <= int32(endPos); pos++ {
			t.Logf("ExecutePlanned at tokenPos=%d (window=%d, crossed=%v)", pos, windowSize, pos >= windowSize)
			st := gprogram.VMRuntimeState{
				TokenPos: pos, MaxSeqLen: maxSeqLen, ActiveBatchSize: 1,
				MaxTokensToGen: 1, EmbeddingScale: 1.0,
			}
			err := r.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{
				Weights: wp.Buf, KV: dKV,
			})
			require.NoError(t, err)
			require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
			require.NoError(t, h.Driver.SynchronizeDevice())
			out := downloadAct(t, h, r, offHiddenIn, int(hiddenDim))
			require.Truef(t, allFinite(out), "tokenPos=%d produced non-finite hiddenIn: %v", pos, out[:8])
			t.Logf("  ok, tokenPos=%d hiddenIn[:4]=%v", pos, out[:4])
		}
	})

	t.Run("Metal_MixedQuantLayerFinite", func(t *testing.T) {
		const (
			hidden   = 256
			inter    = 512
			nHeads   = 4
			nKVHeads = 4
			headDim  = 64
			eps      = float32(1e-6)
		)
		qDim := nHeads * headDim
		kvDim := nKVHeads * headDim

		in := harness.GenerateRandomFloats(701, hidden, -1, 1)
		var n float64
		for _, v := range in {
			n += float64(v) * float64(v)
		}
		adj := float32(math.Sqrt(float64(hidden)) / math.Sqrt(n))
		for i := range in {
			in[i] *= adj
		}

		wInNorm := harness.GenerateRandomFloats(702, hidden, 0.5, 1.5)
		wQ := harness.GenerateRandomFloats(703, qDim*hidden, -0.08, 0.08)
		wK := harness.GenerateRandomFloats(704, kvDim*hidden, -0.08, 0.08)
		wV := harness.GenerateRandomFloats(705, kvDim*hidden, -0.08, 0.08)
		wO := harness.GenerateRandomFloats(706, hidden*kvDim, -0.08, 0.08)
		wPostNorm := harness.GenerateRandomFloats(707, hidden, 0.5, 1.5)
		wFFNNorm := harness.GenerateRandomFloats(708, hidden, 0.5, 1.5)
		wGate := harness.GenerateRandomFloats(709, inter*hidden, -0.08, 0.08)
		wUp := harness.GenerateRandomFloats(710, inter*hidden, -0.08, 0.08)
		wDown := harness.GenerateRandomFloats(711, hidden*inter, -0.08, 0.08)

		qBytes, qRef := packQ4KMatrix(t, wQ, qDim, hidden)
		kBytes, kRef := packQ4KMatrix(t, wK, kvDim, hidden)
		vBytes, vRef := packQ6KMatrix(t, wV, kvDim, hidden)
		oBytes, oRef := packQ4KMatrix(t, wO, hidden, kvDim)
		gateBytes, gateRef := packQ4KMatrix(t, wGate, inter, hidden)
		upBytes, upRef := packQ4KMatrix(t, wUp, inter, hidden)
		downBytes, downRef := packQ4KMatrix(t, wDown, hidden, inter)

		off := func(prev *uint64, n int) uint64 { o := *prev; *prev += uint64(n); return o }
		var cur uint64
		offHidden := off(&cur, hidden)
		offNormIn := off(&cur, hidden)
		offQ := off(&cur, qDim)
		offK := off(&cur, kvDim)
		offV := off(&cur, kvDim)
		offOproj := off(&cur, hidden)
		offFFNIn := off(&cur, hidden)
		offGate := off(&cur, inter)
		offUp := off(&cur, inter)
		offAct := off(&cur, inter)
		offDown := off(&cur, hidden)
		totalAct := int(cur)
		totalActWithBarrier := totalAct + 64

		var wpool []byte
		byteOff := func(b []byte) uint64 { o := uint64(len(wpool)); wpool = append(wpool, b...); return o }

		f32bytes := func(f []float32) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4) }
		offWInNorm := byteOff(f32bytes(wInNorm))
		offWPostNorm := byteOff(f32bytes(wPostNorm))
		offWFFNNorm := byteOff(f32bytes(wFFNNorm))
		offWQ := byteOff(qBytes)
		offWK := byteOff(kBytes)
		offWV := byteOff(vBytes)
		offWO := byteOff(oBytes)
		offWGate := byteOff(gateBytes)
		offWUp := byteOff(upBytes)
		offWDown := byteOff(downBytes)

		dW := h.AllocAndUploadBytes(t, wpool)
		defer h.Driver.Free(dW)

		build := func() *gprogram.KernelProgram {
			kb := gprogram.NewProgramBuilder()
			kb.
				RMSNorm(offHidden, offWInNorm, offNormIn, hidden, eps, 0).
				Q4KGEMV(offNormIn, offWQ, offQ, hidden, qDim).
				Q4KGEMV(offNormIn, offWK, offK, hidden, kvDim).
				Q6KGEMV(offNormIn, offWV, offV, hidden, kvDim).
				Q4KGEMV(offV, offWO, offOproj, kvDim, hidden).
				RMSNorm(offOproj, offWPostNorm, offOproj, hidden, eps, 0).
				ResidualAdd(offHidden, offOproj, offHidden, hidden, 1.0).
				RMSNorm(offHidden, offWFFNNorm, offFFNIn, hidden, eps, 0).
				Q4KGEMV(offFFNIn, offWGate, offGate, hidden, inter).
				Q4KGEMV(offFFNIn, offWUp, offUp, hidden, inter).
				GeGLU(offGate, offUp, offAct, inter).
				Q4KGEMV(offAct, offWDown, offDown, inter, hidden).
				ResidualAdd(offHidden, offDown, offHidden, hidden, 1.0)
			prog, err := kb.Build()
			require.NoError(t, err)
			return prog
		}

		runOnce := func(prog *gprogram.KernelProgram) []float32 {
			runner := gengine.NewVMRunner(h.Driver, h.MathEng)
			defer runner.Close()
			require.NoError(t, runner.EnsureBuffers(totalActWithBarrier))
			zeros := make([]float32, totalAct)
			uploadAct(t, h, runner, 0, zeros)
			uploadAct(t, h, runner, offHidden, in)
			st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 128, ActiveBatchSize: 1}
			st.Pad[0] = uint32(totalAct)
			require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, totalActWithBarrier, gengine.VMBuffers{Weights: dW}))
			_ = h.Driver.CommitDeferred(h.Ctx.Stream)
			h.Synchronize(t)
			normIn := downloadAct(t, h, runner, offNormIn, hidden)
			require.True(t, allFinite(normIn), "NormIn (layer RMSNorm output) is NaN/Inf - reproduces the test_paris symptom: %v", normIn[:8])
			out := downloadAct(t, h, runner, offHidden, hidden)
			require.True(t, allFinite(out), "quantized block output is NaN/Inf: %v", out[:8])
			return out
		}

		gotQuant := runOnce(build())

		var wpoolRef []byte
		byteOffRef := func(b []byte) uint64 { o := uint64(len(wpoolRef)); wpoolRef = append(wpoolRef, b...); return o }
		rOffWInNorm := byteOffRef(f32bytes(wInNorm))
		rOffWPostNorm := byteOffRef(f32bytes(wPostNorm))
		rOffWFFNNorm := byteOffRef(f32bytes(wFFNNorm))
		rOffWQ := byteOffRef(f32bytes(qRef))
		rOffWK := byteOffRef(f32bytes(kRef))
		rOffWV := byteOffRef(f32bytes(vRef))
		rOffWO := byteOffRef(f32bytes(oRef))
		rOffWGate := byteOffRef(f32bytes(gateRef))
		rOffWUp := byteOffRef(f32bytes(upRef))
		rOffWDown := byteOffRef(f32bytes(downRef))
		dWRef := h.AllocAndUploadBytes(t, wpoolRef)
		defer h.Driver.Free(dWRef)

		kbRef := gprogram.NewProgramBuilder()
		kbRef.
			RMSNorm(offHidden, rOffWInNorm, offNormIn, hidden, eps, 0).
			DenseGEMV(offNormIn, rOffWQ, offQ, hidden, qDim).
			DenseGEMV(offNormIn, rOffWK, offK, hidden, kvDim).
			DenseGEMV(offNormIn, rOffWV, offV, hidden, kvDim).
			DenseGEMV(offV, rOffWO, offOproj, kvDim, hidden).
			RMSNorm(offOproj, rOffWPostNorm, offOproj, hidden, eps, 0).
			ResidualAdd(offHidden, offOproj, offHidden, hidden, 1.0).
			RMSNorm(offHidden, rOffWFFNNorm, offFFNIn, hidden, eps, 0).
			DenseGEMV(offFFNIn, rOffWGate, offGate, hidden, inter).
			DenseGEMV(offFFNIn, rOffWUp, offUp, hidden, inter).
			GeGLU(offGate, offUp, offAct, inter).
			DenseGEMV(offAct, rOffWDown, offDown, inter, hidden).
			ResidualAdd(offHidden, offDown, offHidden, hidden, 1.0)
		progRef, err := kbRef.Build()
		require.NoError(t, err)

		runnerRef := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runnerRef.Close()
		require.NoError(t, runnerRef.EnsureBuffers(totalActWithBarrier))
		zeros := make([]float32, totalAct)
		uploadAct(t, h, runnerRef, 0, zeros)
		uploadAct(t, h, runnerRef, offHidden, in)
		stRef := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 128, ActiveBatchSize: 1}
		stRef.Pad[0] = uint32(totalAct)
		require.NoError(t, runnerRef.ExecutePlanned(h.Ctx, progRef, stRef, totalActWithBarrier, gengine.VMBuffers{Weights: dWRef}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)
		wantDense := downloadAct(t, h, runnerRef, offHidden, hidden)

		require.True(t, allFinite(wantDense), "FP32 reference block output is NaN/Inf")
		harness.AssertCosineSimilarity(t, gotQuant, wantDense, 0.98)
	})

	t.Run("Metal_MultiLayerNoNaN", func(t *testing.T) {
		const (
			hidden = 256
			inter  = 512
			eps    = float32(1e-6)
			nLayer = 4
		)

		in := harness.GenerateRandomFloats(801, hidden, -1, 1)
		sc := float32(math.Sqrt(float64(hidden)))
		var nn float64
		for _, v := range in {
			nn += float64(v) * float64(v)
		}
		adj := sc / float32(math.Sqrt(nn))
		for i := range in {
			in[i] *= adj
		}

		var wpool []byte
		f32bytes := func(f []float32) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4) }
		byteOff := func(b []byte) uint64 { o := uint64(len(wpool)); wpool = append(wpool, b...); return o }

		type layer struct {
			normA, normB   uint64
			gate, up, down uint64
		}
		layers := make([]layer, nLayer)
		for l := 0; l < nLayer; l++ {
			wa := harness.GenerateRandomFloats(int64(900+l*10+1), hidden, 0.5, 1.5)
			wb := harness.GenerateRandomFloats(int64(900+l*10+2), hidden, 0.5, 1.5)
			wg := harness.GenerateRandomFloats(int64(900+l*10+3), inter*hidden, -0.07, 0.07)
			wu := harness.GenerateRandomFloats(int64(900+l*10+4), inter*hidden, -0.07, 0.07)
			wd := harness.GenerateRandomFloats(int64(900+l*10+5), hidden*inter, -0.07, 0.07)
			gb, _ := packQ4KMatrix(t, wg, inter, hidden)
			ub, _ := packQ4KMatrix(t, wu, inter, hidden)
			db, _ := packQ4KMatrix(t, wd, hidden, inter)
			layers[l] = layer{
				normA: byteOff(f32bytes(wa)),
				normB: byteOff(f32bytes(wb)),
				gate:  byteOff(gb),
				up:    byteOff(ub),
				down:  byteOff(db),
			}
		}
		dW := h.AllocAndUploadBytes(t, wpool)
		defer h.Driver.Free(dW)

		offHidden := uint64(0)
		offNorm := uint64(hidden)
		offGate := uint64(hidden * 2)
		offUp := offGate + inter
		offAct := offUp + inter
		offDown := offAct + inter
		totalAct := int(offDown) + hidden
		totalActWithBarrier := totalAct + 64

		kb := gprogram.NewProgramBuilder()
		for _, ly := range layers {
			kb.
				RMSNorm(offHidden, ly.normA, offNorm, hidden, eps, 0).
				Q4KGEMV(offNorm, ly.gate, offGate, hidden, inter).
				Q4KGEMV(offNorm, ly.up, offUp, hidden, inter).
				GeGLU(offGate, offUp, offAct, inter).
				Q4KGEMV(offAct, ly.down, offDown, inter, hidden).
				RMSNorm(offDown, ly.normB, offDown, hidden, eps, 0).
				ResidualAdd(offHidden, offDown, offHidden, hidden, 1.0)
		}
		prog, err := kb.Build()
		require.NoError(t, err)

		runner := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runner.Close()
		require.NoError(t, runner.EnsureBuffers(totalActWithBarrier))
		uploadAct(t, h, runner, 0, make([]float32, totalAct))
		uploadAct(t, h, runner, offHidden, in)
		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 128, ActiveBatchSize: 1}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, totalActWithBarrier, gengine.VMBuffers{Weights: dW}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		out := downloadAct(t, h, runner, offHidden, hidden)
		require.True(t, allFinite(out), "hidden state diverged to NaN/Inf across %d layers: %v", nLayer, out[:8])
		var norm float64
		for _, v := range out {
			norm += float64(v) * float64(v)
		}
		norm = math.Sqrt(norm)

		assert.Less(t, norm, 20*float64(sc), "residual-stream norm %.1f exploded (input norm %.1f)", norm, sc)
		assert.Greater(t, norm, 0.1*float64(sc), "residual-stream norm collapsed to ~0")
	})

	t.Run("Metal_DegenerateProgram", func(t *testing.T) {
		const dim = 256
		dWeights := h.AllocAndUploadFloats(t, harness.GenerateRandomFloats(1401, dim, 0.5, 1.5))
		defer h.Driver.Free(dWeights)

		kb := gprogram.NewProgramBuilder()
		kb.RMSNorm(0, 0, uint64(dim), dim, 1e-5, 0)
		prog, err := kb.Build()
		require.NoError(t, err)
		require.Equal(t, 1, prog.Len())

		runner := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runner.Close()
		total := dim * 2
		require.NoError(t, runner.EnsureBuffers(total+64))
		uploadAct(t, h, runner, 0, make([]float32, dim))
		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
		st.Pad[0] = uint32(total)
		require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, total+64, gengine.VMBuffers{Weights: dWeights}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)
		out := downloadAct(t, h, runner, uint64(dim), dim)
		require.True(t, allFinite(out), "RMSNorm of zero vector must be finite (0), got %v", out[:4])
	})

	t.Run("Metal_GroupsOneVsMany", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const hidden, inter = 512, 1024
		in := harness.GenerateRandomFloats(1501, hidden, -1, 1)
		wg := harness.GenerateRandomFloats(1502, inter*hidden, -0.05, 0.05)
		wu := harness.GenerateRandomFloats(1503, inter*hidden, -0.05, 0.05)
		wd := harness.GenerateRandomFloats(1504, hidden*inter, -0.05, 0.05)
		gb, _ := packQ4KMatrix(t, wg, inter, hidden)
		ub, _ := packQ4KMatrix(t, wu, inter, hidden)
		db, _ := packQ4KMatrix(t, wd, hidden, inter)
		var wpool []byte
		og := uint64(len(wpool))
		wpool = append(wpool, gb...)
		ou := uint64(len(wpool))
		wpool = append(wpool, ub...)
		od := uint64(len(wpool))
		wpool = append(wpool, db...)
		dW := h.AllocAndUploadBytes(t, wpool)
		defer h.Driver.Free(dW)

		offH := uint64(0)
		offG := uint64(hidden)
		offU := offG + inter
		offA := offU + inter
		offD := offA + inter
		total := int(offD) + hidden

		runG := func(groups uint32) []float32 {
			r := gengine.NewVMRunner(h.Driver, h.MathEng)
			defer r.Close()
			kb := gprogram.NewProgramBuilder()
			kb.Q4KGEMV(offH, og, offG, hidden, inter).
				Q4KGEMV(offH, ou, offU, hidden, inter).
				GeGLU(offG, offU, offA, inter).
				Q4KGEMV(offA, od, offD, inter, hidden).
				Q4KGEMV(offD, og, offG, hidden, inter).
				Q4KGEMV(offD, ou, offU, hidden, inter).
				GeGLU(offG, offU, offA, inter).
				Q4KGEMV(offA, od, offD, inter, hidden)
			prog, err := kb.Build()
			require.NoError(t, err)
			require.NoError(t, r.EnsureBuffers(total+64))
			uploadAct(t, h, r, 0, make([]float32, total))
			uploadAct(t, h, r, offH, in)
			st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
			st.Pad[0] = uint32(total)
			require.NoError(t, r.ExecutePlanned(h.Ctx, prog, st, total+64, gengine.VMBuffers{Weights: dW}, groups))
			_ = h.Driver.CommitDeferred(h.Ctx.Stream)
			h.Synchronize(t)
			return downloadAct(t, h, r, offD, hidden)
		}

		base := runG(1)
		require.True(t, allFinite(base))
		for _, g := range []uint32{2, 3, 4, 8, 16} {
			multi := runG(g)
			require.Truef(t, allFinite(multi), "groups=%d produced NaN/Inf", g)
			harness.AssertCosineSimilarity(t, multi, base, 0.9995)
			for i := range base {
				assert.InDeltaf(t, base[i], multi[i], 5e-3+1e-2*math.Abs(float64(base[i])), "groups=%d elem %d", g, i)
			}
		}
	})

	t.Run("Metal_DecodeLoopPositionAdvance", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			nKVHeads  = 1
			headDim   = 32
			maxSeqLen = 32
			basePos   = 4
			iters     = 3
		)
		kvRow := nKVHeads * headDim
		kPlane := nKVHeads * maxSeqLen * headDim
		offK := uint64(0)
		offV := uint64(kvRow)
		offTokIds := offV + uint64(kvRow)
		totalAct := int(offTokIds) + 4
		twb := totalAct + 64

		dKV := h.AllocDevice(t, int64(2*kPlane*4))
		defer h.Driver.Free(dKV)
		require.NoError(t, h.Driver.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

		kMark := make([]float32, kvRow)
		vMark := make([]float32, kvRow)
		for i := range kMark {
			kMark[i], vMark[i] = 1.0, 2.0
		}

		r := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer r.Close()
		kb := gprogram.NewProgramBuilder()
		kb.KVStore(offK, offV, 0, uint64(kPlane), nKVHeads, headDim, 0, false)
		prog, err := kb.Build()
		require.NoError(t, err)
		require.NoError(t, r.EnsureBuffers(twb))
		uploadAct(t, h, r, 0, make([]float32, totalAct))
		uploadAct(t, h, r, offK, kMark)
		uploadAct(t, h, r, offV, vMark)

		st := gprogram.VMRuntimeState{
			TokenPos: basePos, MaxSeqLen: maxSeqLen, ActiveBatchSize: 1,
			MaxTokensToGen: iters,
		}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, r.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{KV: dKV}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		kCache := h.DownloadFloats(t, dKV, kPlane)
		slotWritten := func(slot int) bool {
			off := slot * headDim
			for d := 0; d < headDim; d++ {
				if kCache[off+d] != 1.0 {
					return false
				}
			}
			return true
		}
		for k := 0; k < iters; k++ {
			assert.Truef(t, slotWritten(basePos+k), "slot basePos+%d must be written", k)
		}

		assert.Falsef(t, slotWritten(basePos+2*iters), "slot basePos+%d written => tokenPos double-counted", 2*iters)
		assert.Falsef(t, slotWritten(basePos+3), "slot basePos+3 must be untouched after %d iters", iters)
	})

	t.Run("Metal_OversubscribedGroupsClamped", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const hidden, inter = 512, 1024
		in := harness.GenerateRandomFloats(9001, hidden, -1, 1)
		wf := harness.GenerateRandomFloats(9002, inter*hidden, -0.05, 0.05)
		wb, _ := packQ4KMatrix(t, wf, inter, hidden)
		dW := h.AllocAndUploadBytes(t, wb)
		defer h.Driver.Free(dW)

		offH := uint64(0)
		offO := uint64(hidden)
		total := int(offO) + inter

		runG := func(groups uint32) ([]float32, time.Duration) {
			r := gengine.NewVMRunner(h.Driver, h.MathEng)
			defer r.Close()
			kb := gprogram.NewProgramBuilder()
			kb.Q4KGEMV(offH, 0, offO, hidden, inter)
			prog, err := kb.Build()
			require.NoError(t, err)
			require.NoError(t, r.EnsureBuffers(total+64))
			uploadAct(t, h, r, 0, make([]float32, total))
			uploadAct(t, h, r, offH, in)
			st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
			st.Pad[0] = uint32(total)
			start := time.Now()
			require.NoError(t, r.ExecutePlanned(h.Ctx, prog, st, total+64, gengine.VMBuffers{Weights: dW}, groups))
			_ = h.Driver.CommitDeferred(h.Ctx.Stream)
			h.Synchronize(t)
			return downloadAct(t, h, r, offO, inter), time.Since(start)
		}

		base, _ := runG(1)
		require.True(t, allFinite(base))

		cores := h.Driver.CoreCount()
		require.Greater(t, cores, 0)
		over := uint32(cores*4 + 17)
		got, elapsed := runG(over)
		require.Truef(t, allFinite(got), "clamped over-subscribed run produced NaN/Inf")
		harness.AssertCosineSimilarity(t, got, base, 0.999)

		assert.Lessf(t, elapsed, 3*time.Second,
			"groups=%d took %v - clamp to core count (%d) not applied?", over, elapsed, cores)
	})

	t.Run("Gemma4_LayerBlock_SWA_and_Global", func(t *testing.T) {
		tests := []struct {
			name            string
			isGlobal        bool
			hiddenDim       int
			intermediateDim int
			nHeads          int
			nKVHeads        int
			headDim         int
			rotaryDim       int
			theta           float32
			scale           float32
			softcap         float32
			windowSize      int
			layerOutScale   float32
		}{
			{
				name:            "SWA_Block",
				isGlobal:        false,
				hiddenDim:       512,
				intermediateDim: 1024,
				nHeads:          8,
				nKVHeads:        2,
				headDim:         256,
				rotaryDim:       256,
				theta:           10000.0,
				scale:           float32(1.0 / math.Sqrt(256.0)),
				softcap:         50.0,
				windowSize:      512,
				layerOutScale:   0.605469,
			},
			{
				name:            "Global_Block",
				isGlobal:        true,
				hiddenDim:       512,
				intermediateDim: 1024,
				nHeads:          8,
				nKVHeads:        2,
				headDim:         512,
				rotaryDim:       128,
				theta:           1000000.0,
				scale:           float32(1.0 / math.Sqrt(512.0)),
				softcap:         50.0,
				windowSize:      0,
				layerOutScale:   0.519531,
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				maxSeqLen := 128
				// A circular SWA layer strides its heads by the ring length (the window), not by maxSeqLen.
				ringSlots := maxSeqLen
				if !tc.isGlobal {
					ringSlots = tc.windowSize
				}
				tokenPos := 5
				seqLen := tokenPos + 1
				eps := float32(1e-6)

				qDim := tc.nHeads * tc.headDim
				kvDim := tc.nKVHeads * tc.headDim

				in := harness.GenerateRandomFloats(501, tc.hiddenDim, -0.5, 0.5)
				wInputNorm := harness.GenerateRandomFloats(502, tc.hiddenDim, 0.8, 1.2)
				wQ := harness.GenerateRandomFloats(503, qDim*tc.hiddenDim, -0.05, 0.05)
				wK := harness.GenerateRandomFloats(504, kvDim*tc.hiddenDim, -0.05, 0.05)
				wV := harness.GenerateRandomFloats(505, kvDim*tc.hiddenDim, -0.05, 0.05)
				wQNorm := harness.GenerateRandomFloats(506, tc.headDim, 0.8, 1.2)
				wKNorm := harness.GenerateRandomFloats(507, tc.headDim, 0.8, 1.2)
				wOut := harness.GenerateRandomFloats(508, tc.hiddenDim*qDim, -0.05, 0.05)
				wPostAttnNorm := harness.GenerateRandomFloats(509, tc.hiddenDim, 0.8, 1.2)

				wFFNNorm := harness.GenerateRandomFloats(510, tc.hiddenDim, 0.8, 1.2)
				wGate := harness.GenerateRandomFloats(511, tc.intermediateDim*tc.hiddenDim, -0.05, 0.05)
				wUp := harness.GenerateRandomFloats(512, tc.intermediateDim*tc.hiddenDim, -0.05, 0.05)
				wDown := harness.GenerateRandomFloats(513, tc.hiddenDim*tc.intermediateDim, -0.05, 0.05)
				wPostFFWNorm := harness.GenerateRandomFloats(514, tc.hiddenDim, 0.8, 1.2)

				totalKVPerHead := ringSlots * tc.headDim
				totalKV := tc.nKVHeads * totalKVPerHead
				kCache := harness.GenerateRandomFloats(515, totalKV, -0.5, 0.5)
				vCache := harness.GenerateRandomFloats(516, totalKV, -0.5, 0.5)

				offHiddenIn := uint64(0)
				offNormIn := uint64(tc.hiddenDim)
				offActQ := offNormIn + uint64(tc.hiddenDim)
				offActK := offActQ + uint64(qDim)
				offActV := offActK + uint64(kvDim)
				offAttnOut := offActV + uint64(kvDim)
				offAttnProj := offAttnOut + uint64(qDim)
				offFFNIn := offAttnProj + uint64(tc.hiddenDim)
				offFFNGate := offFFNIn + uint64(tc.hiddenDim)
				offFFNUp := offFFNGate + uint64(tc.intermediateDim)
				offFFNActOut := offFFNUp + uint64(tc.intermediateDim)
				offFFNDownOut := offFFNActOut + uint64(tc.intermediateDim)
				offPartials := offFFNDownOut + uint64(tc.hiddenDim)
				totalActPool := offPartials + uint64(tc.nHeads*16*(tc.headDim+2))

				actInit := make([]float32, totalActPool)
				copy(actInit[offHiddenIn:offHiddenIn+uint64(tc.hiddenDim)], in)
				dActPool := h.AllocAndUploadFloats(t, actInit)
				dKVMemory := h.AllocAndUploadFloats(t, append(kCache, vCache...))

				allWeights := append([]float32{}, wInputNorm...)
				offWQ := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wQ...)
				offWK := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wK...)
				offWV := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wV...)
				offWQNorm := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wQNorm...)
				offWKNorm := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wKNorm...)
				offWOut := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wOut...)
				offWPostAttnNorm := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wPostAttnNorm...)
				offWFFNNorm := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wFFNNorm...)
				offWGate := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wGate...)
				offWUp := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wUp...)
				offWDown := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wDown...)
				offWPostFFWNorm := uint64(len(allWeights) * 4)
				allWeights = append(allWeights, wPostFFWNorm...)

				dWeightPool := h.AllocAndUploadFloats(t, allWeights)

				initState := gprogram.VMRuntimeState{
					TokenPos:        int32(tokenPos),
					MaxSeqLen:       int32(maxSeqLen),
					ActiveBatchSize: 1,
				}
				dStatePtr := h.AllocDevice(t, 64)
				_ = h.Driver.MemcpyH2D(dStatePtr, unsafe.Slice((*byte)(unsafe.Pointer(&initState)), 64))

				defer func() {
					_ = h.Driver.Free(dActPool)
					_ = h.Driver.Free(dKVMemory)
					_ = h.Driver.Free(dWeightPool)
					_ = h.Driver.Free(dStatePtr)
				}()

				pyScript := fmt.Sprintf(`
import math

H = %d
HKV = %d
D = %d
S = %d
maxS = %d
scale = %f
softcap = %f
W = %d
rotD = %d
theta = %f
hidden_dim = %d
inter_dim = %d
eps = %f
out_scale = %f
pos = %d

def gemma_rmsnorm(x, w):
    variance = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * (1.0 + w)

def apply_rope(vec, n_h, h_d, r_d, th, p):
    half_head = h_d // 2
    half_rot = r_d // 2
    v = vec.view(n_h, h_d)
    out_v = v.clone()
    for h in range(n_h):
        for i in range(half_rot):
            freq = 1.0 / (th ** (float(i) / float(half_rot)))
            angle = float(p) * freq
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            q1 = v[h, i].item()
            q2 = v[h, half_head + i].item()
            out_v[h, i] = q1 * cos_a - q2 * sin_a
            out_v[h, half_head + i] = q1 * sin_a + q2 * cos_a
    return out_v.view(-1)

cur_x = torch.tensor(in_vec, dtype=torch.float32)
w_in_norm = torch.tensor(w_in_norm_vec, dtype=torch.float32)
w_q = torch.tensor(w_q_mat, dtype=torch.float32).view(H * D, hidden_dim)
w_k = torch.tensor(w_k_mat, dtype=torch.float32).view(HKV * D, hidden_dim)
w_v = torch.tensor(w_v_mat, dtype=torch.float32).view(HKV * D, hidden_dim)
w_qn = torch.tensor(w_qn_vec, dtype=torch.float32)
w_kn = torch.tensor(w_kn_vec, dtype=torch.float32)
w_out = torch.tensor(w_out_mat, dtype=torch.float32).view(hidden_dim, H * D)
w_post_attn = torch.tensor(w_post_attn_vec, dtype=torch.float32)

w_ffn_norm = torch.tensor(w_ffn_norm_vec, dtype=torch.float32)
w_gate = torch.tensor(w_gate_mat, dtype=torch.float32).view(inter_dim, hidden_dim)
w_up = torch.tensor(w_up_mat, dtype=torch.float32).view(inter_dim, hidden_dim)
w_down = torch.tensor(w_down_mat, dtype=torch.float32).view(hidden_dim, inter_dim)
w_post_ffw = torch.tensor(w_post_ffw_vec, dtype=torch.float32)

K_cache = torch.tensor(k_cache_raw, dtype=torch.float32).view(HKV, maxS, D)
V_cache = torch.tensor(v_cache_raw, dtype=torch.float32).view(HKV, maxS, D)

# 1. Input Norm
x_norm = gemma_rmsnorm(cur_x, w_in_norm)

# 2. QKV MatMul
q = torch.matmul(w_q, x_norm)
k = torch.matmul(w_k, x_norm)
v = torch.matmul(w_v, x_norm)

# 3. QKNorm
q = gemma_rmsnorm(q.view(H, D), w_qn).view(-1)
k = gemma_rmsnorm(k.view(HKV, D), w_kn).view(-1)

# 4. RoPE
q = apply_rope(q, H, D, rotD, theta, pos)
k = apply_rope(k, HKV, D, rotD, theta, pos)

# 5. KVStore
slot = pos %% W if W > 0 else pos
K_cache[:, slot, :] = k.view(HKV, D)
V_cache[:, slot, :] = v.view(HKV, D)

# 6. Attention
s_start = max(0, S - W) if W > 0 else 0
K_valid = K_cache[:, s_start:S, :]
V_valid = V_cache[:, s_start:S, :]

gqa_ratio = H // HKV
K_att = K_valid.repeat_interleave(gqa_ratio, dim=0) # [H, activeS, D]
V_att = V_valid.repeat_interleave(gqa_ratio, dim=0) # [H, activeS, D]

scores = torch.matmul(q.view(H, 1, D), K_att.transpose(-2, -1)) * scale
if softcap > 0:
    scores = softcap * torch.tanh(scores / softcap)
attn = torch.softmax(scores, dim=-1)
attn_out = torch.matmul(attn, V_att).squeeze(1).view(-1)

# 7. Wo Proj + PostAttnNorm + Residual
proj = torch.matmul(w_out, attn_out)
proj_norm = gemma_rmsnorm(proj, w_post_attn)
h1 = cur_x + proj_norm

# 8. FFN
normed_mlp = gemma_rmsnorm(h1, w_ffn_norm)
gate = torch.matmul(w_gate, normed_mlp)
up = torch.matmul(w_up, normed_mlp)
swiglu = torch.nn.functional.gelu(gate, approximate='tanh') * up
down = torch.matmul(w_down, swiglu)
down_norm = gemma_rmsnorm(down, w_post_ffw)
h2 = h1 + down_norm

# 9. Output scale
if out_scale > 0:
    h2 = h2 * out_scale

result = h2.numpy()
`, tc.nHeads, tc.nKVHeads, tc.headDim, seqLen, ringSlots, tc.scale, tc.softcap, tc.windowSize,
					tc.rotaryDim, tc.theta, tc.hiddenDim, tc.intermediateDim, eps, tc.layerOutScale, tokenPos)

				refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{
					"in_vec":          in,
					"w_in_norm_vec":   wInputNorm,
					"w_q_mat":         wQ,
					"w_k_mat":         wK,
					"w_v_mat":         wV,
					"w_qn_vec":        wQNorm,
					"w_kn_vec":        wKNorm,
					"w_out_mat":       wOut,
					"w_post_attn_vec": wPostAttnNorm,
					"w_ffn_norm_vec":  wFFNNorm,
					"w_gate_mat":      wGate,
					"w_up_mat":        wUp,
					"w_down_mat":      wDown,
					"w_post_ffw_vec":  wPostFFWNorm,
					"k_cache_raw":     kCache,
					"v_cache_raw":     vCache,
				})

				builder := gprogram.NewProgramBuilder()

				builder.
					RMSNorm(offHiddenIn, 0, offNormIn, tc.hiddenDim, eps, 0).
					DenseGEMV(offNormIn, offWQ, offActQ, tc.hiddenDim, qDim).
					DenseGEMV(offNormIn, offWK, offActK, tc.hiddenDim, kvDim).
					DenseGEMV(offNormIn, offWV, offActV, tc.hiddenDim, kvDim).
					QKVNorm(offActQ, offActK, offActV, offWQNorm, offWKNorm, tc.nHeads, tc.nKVHeads, tc.headDim, eps, 0).
					RoPEAdvanced(offActQ, offActK, tc.nHeads, tc.nKVHeads, tc.headDim, gprogram.RoPEConfig{
						Mode:      gprogram.RO_PE_NEO_X,
						RotaryDim: tc.rotaryDim,
						ThetaBase: tc.theta,
					}).
					KVStore(offActK, offActV, 0, uint64(totalKV), tc.nKVHeads, tc.headDim, tc.windowSize, !tc.isGlobal).
					FlashAttentionBatchedDecodeSplitRing(offActQ, 0, uint64(totalKV), offAttnOut, offPartials, 1, tc.nHeads, tc.nKVHeads, tc.headDim, tc.scale, tc.softcap, tc.windowSize, ringSlots).
					DenseGEMV(offAttnOut, offWOut, offAttnProj, qDim, tc.hiddenDim).
					RMSNorm(offAttnProj, offWPostAttnNorm, offAttnProj, tc.hiddenDim, eps, 0).
					ResidualAdd(offHiddenIn, offAttnProj, offHiddenIn, tc.hiddenDim, 1.0).
					RMSNorm(offHiddenIn, offWFFNNorm, offFFNIn, tc.hiddenDim, eps, 0).
					DenseGEMV(offFFNIn, offWGate, offFFNGate, tc.hiddenDim, tc.intermediateDim).
					DenseGEMV(offFFNIn, offWUp, offFFNUp, tc.hiddenDim, tc.intermediateDim).
					GeGLU(offFFNGate, offFFNUp, offFFNActOut, tc.intermediateDim).
					DenseGEMV(offFFNActOut, offWDown, offFFNDownOut, tc.intermediateDim, tc.hiddenDim).
					RMSNorm(offFFNDownOut, offWPostFFWNorm, offFFNDownOut, tc.hiddenDim, eps, 0).
					ResidualAdd(offHiddenIn, offFFNDownOut, offHiddenIn, tc.hiddenDim, 1.0).
					Scale(offHiddenIn, offHiddenIn, tc.hiddenDim, tc.layerOutScale)

				prog, errProg := builder.Build()
				require.NoError(t, errProg)

				runner := gengine.NewVMRunner(h.Driver, h.MathEng)
				defer runner.Close()

				totalActPoolWithBarrier := totalActPool + 64
				initState.Pad[0] = uint32(totalActPool)

				require.NoError(t, runner.EnsureBuffers(int(totalActPoolWithBarrier)))
				_ = h.Driver.MemcpyD2D(runner.ActivationPool(), 0, dActPool, 0, int64(totalActPool*4))

				errExec := runner.ExecutePlanned(h.Ctx, prog, initState, int(totalActPoolWithBarrier), gengine.VMBuffers{Weights: dWeightPool, KV: dKVMemory})
				require.NoError(t, errExec)
				_ = h.Driver.CommitDeferred(h.Ctx.Stream)
				h.Synchronize(t)

				actualOut := h.DownloadFloats(t, runner.ActivationPool().Offset(int64(offHiddenIn*4), int64(tc.hiddenDim*4)), tc.hiddenDim)
				harness.AssertCosineSimilarity(t, actualOut, refOut, 0.99)
				for i := 0; i < tc.hiddenDim; i++ {
					assert.InDelta(t, refOut[i], actualOut[i], 1.0, fmt.Sprintf("drift at index %d", i))
				}
			})
		}
	})

	t.Run("ICBCompiledDecoderLayer_TorchReference", func(t *testing.T) {
		cases := []layerSpec{
			func() layerSpec { // sliding-window ring that has wrapped: pos 40 over 16 slots
				s := plGemma("gemma_swa_ring_wrapped_f32")
				s.window, s.pos0 = 16, 40
				return s
			}(),
			func() layerSpec { // window larger than the sequence: the ring is not full yet
				s := plGemma("gemma_swa_ring_not_full_f32")
				s.window, s.pos0 = 16, 5
				return s
			}(),
			func() layerSpec { // global layer: partial rotary (128 of 512), theta 1e6, attention softcap 8 (small so that a missing cap changes the output by ~3e-2 of its RMS, far above the tolerance)
				s := plGemma("gemma_global_partial_rotary_softcap_f32")
				s.headDim, s.rotaryDim, s.theta, s.softcap, s.pos0 = 512, 128, 1e6, 8, 20
				s.attnScale = float32(1 / math.Sqrt(512))
				s.outScale = 0.519531
				return s
			}(),
			func() layerSpec { // Q4_K weights, window truncates the 19-token context to 16
				s := plGemma("gemma_swa_q4K")
				s.fmt, s.window, s.pos0, s.tol = "q4_K", 16, 18, 3e-2
				return s
			}(),
			plLlama("llama_neox_gqa9x3_f32"),
			func() layerSpec { // adjacent-pair (GGUF / llama.cpp) rotation, short context
				s := plLlama("llama_interleaved_f32")
				s.ropeMode, s.theta, s.pos0 = gprogram.RO_PE_INTERLEAVED, 10000, 1
				return s
			}(),
			func() layerSpec { // the GGUF format of the SmolVLM backbone in .cache/
				s := plLlama("llama_q8_0")
				s.fmt, s.pos0, s.tol = "q8_0", 17, 3e-2
				return s
			}(),
			func() layerSpec { // first token: attention over a single position returns V
				s := plLlama("llama_first_token_f32")
				s.pos0 = 0
				return s
			}(),
			func() layerSpec { // LLaMA body with per-head QK norm only (Qwen3 / OLMo2 style): flags are independent
				s := plLlama("llama_with_qk_norm_f32")
				s.qkNorm = true
				return s
			}(),
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) { plCheck(t, c) })
		}
	})

	t.Run("ICBCompiledMultiTokenChain_TorchReference", func(t *testing.T) {
		cases := []layerSpec{
			func() layerSpec {
				s := plLlama("llama_chain_from_empty_cache_f32")
				s.pos0, s.steps = 0, 6
				return s
			}(),
			func() layerSpec { // ring of 4 wraps twice; a history of 2 positions is primed
				s := plGemma("gemma_swa_chain_across_window_f32")
				s.window, s.maxSeq, s.pos0, s.steps = 4, 32, 2, 8
				return s
			}(),
			func() layerSpec {
				s := plLlama("llama_q8_0_chain")
				s.fmt, s.pos0, s.steps, s.tol = "q8_0", 0, 4, 3e-2
				return s
			}(),
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) { plCheck(t, c) })
		}
	})
}

func TestWindowedAttention(t *testing.T) {
	t.Run("TorchWindowedAttention", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		wmma := denseAttentionWMMAActive(h)
		cases := []windowedCase{
			{"full_hd20", []int32{0, 53}, 3, 20, 0, 53, 0},
			{"windows_hd36", []int32{0, 16, 32, 45}, 2, 36, 0, 45, 0},
			{"single_token_segments_hd50", []int32{0, 1, 2, 37, 38, 70}, 2, 50, 0, 70, 0},
			{"query_slice_hd100", []int32{0, 40, 80}, 2, 100, 25, 40, 0},
			{"custom_scale_hd154", []int32{0, 21, 33}, 1, 154, 0, 33, 0.07},
			{"windows_hd64", []int32{0, 64, 128, 192, 200}, 4, 64, 0, 200, 0},
			{"full_hd80", []int32{0, 150}, 4, 80, 0, 150, 0},
			{"query_slice_hd80", []int32{0, 64, 128}, 2, 80, 40, 60, 0},
			{"single_query_hd50", []int32{0, 40, 80}, 2, 50, 47, 1, 0},
			{"empty_segment_hd26", []int32{0, 16, 16, 40}, 2, 26, 0, 40, 0},
		}
		runWindowedTorchCases(t, h, cases, 7100, func(c windowedCase) (float64, bool) {
			if wmma && c.hd%8 == 0 {
				return 1e-2, true
			}
			return 1e-4, false
		})
	})

	t.Run("TorchWindowedAttentionWMMA", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		// Shapes of the DenseAttentionWMMA kernel's head classes; without the capability WindowedAttention takes the
		// base kernel, which meets the reference exactly.
		wmma := denseAttentionWMMAActive(h)
		cases := []windowedCase{
			{"h48_hd16_n33", []int32{0, 33}, 2, 16, 0, 33, 0},
			{"h48_hd40_windows", []int32{0, 32, 65, 70}, 3, 40, 0, 70, 0},
			{"h48_hd48_single_token_segments", []int32{0, 1, 2, 50}, 2, 48, 0, 50, 0},
			{"h80_hd56_n31", []int32{0, 31}, 2, 56, 0, 31, 0},
			{"h80_hd64_windows", []int32{0, 16, 32, 64, 80}, 4, 64, 0, 80, 0},
			{"h80_hd72_slice", []int32{0, 40, 80}, 2, 72, 17, 50, 0},
			{"h80_hd80_n65_scale", []int32{0, 65}, 3, 80, 0, 65, 0.3},
			{"h128_hd96_n17", []int32{0, 17}, 2, 96, 0, 17, 0},
			{"h128_hd112_windows", []int32{0, 16, 48, 64}, 2, 112, 0, 64, 0},
			{"h128_hd128_n16_scale", []int32{0, 16}, 2, 128, 0, 16, 0.2},
			{"h128_hd128_slice", []int32{0, 48, 96}, 4, 128, 33, 47, 0},
			{"h256_hd136_n33", []int32{0, 33}, 1, 136, 0, 33, 0},
			{"h256_hd192_windows", []int32{0, 17, 50}, 2, 192, 0, 50, 0},
			{"h256_hd256_n49", []int32{0, 49}, 2, 256, 0, 49, 0},
			{"h512_hd264_n20", []int32{0, 20}, 1, 264, 0, 20, 0},
			{"h512_hd320_windows", []int32{0, 16, 40}, 1, 320, 0, 40, 0},
			{"h512_hd512_n33", []int32{0, 33}, 2, 512, 0, 33, 0},
			{"h80_hd64_single_query", []int32{0, 40, 80}, 2, 64, 41, 1, 0},
			{"h128_hd96_single_query_last", []int32{0, 16, 40}, 2, 96, 39, 1, 0},
			{"h48_hd24_empty_segment", []int32{0, 16, 16, 40}, 2, 24, 0, 40, 0},
		}
		runWindowedTorchCases(t, h, cases, 7300, func(windowedCase) (float64, bool) {
			if wmma {
				return 1e-2, true
			}
			return 1e-4, false
		})
	})

	t.Run("WindowedAttentionMatchesOracle", func(t *testing.T) {
		for _, c := range []struct {
			name                   string
			segs                   []int32
			heads, hd              int
			queryStart, queryCount int
		}{
			{"full_attention_hd80", []int32{0, 200}, 4, 80, 0, 200},
			{"windows_of_64_hd80", []int32{0, 64, 128, 192, 200}, 4, 80, 0, 200},
			{"ragged_windows_hd64", []int32{0, 37, 90, 91, 150}, 3, 64, 0, 150},
			{"query_slice", []int32{0, 64, 128}, 2, 80, 40, 60},
		} {
			t.Run(c.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				n := int(c.segs[len(c.segs)-1])
				e := c.heads * c.hd
				q := harness.GenerateRandomFloats(31, n*e, -1, 1)
				k := harness.GenerateRandomFloats(32, n*e, -1, 1)
				v := harness.GenerateRandomFloats(33, n*e, -1, 1)
				dQ, dK, dV := bh.AllocFloats(t, q), bh.AllocFloats(t, k), bh.AllocFloats(t, v)
				defer d.Free(dQ)
				defer d.Free(dK)
				defer d.Free(dV)
				out := make([]float32, n*e)
				dO := bh.AllocFloats(t, out)
				defer d.Free(dO)
				dS, err := d.Alloc(int64(len(c.segs)) * 4)
				require.NoError(t, err)
				defer d.Free(dS)
				require.NoError(t, d.MemcpyH2D(dS, fixtures.Int32Bytes(c.segs)))
				scale := float32(1.0 / math.Sqrt(float64(c.hd)))
				require.NoError(t, bh.Me.WindowedAttention(bh.Ctx, dQ, dK, dV, dS, dO, len(c.segs)-1, n, c.heads, c.hd, scale, c.queryStart, c.queryCount))
				require.NoError(t, d.SynchronizeDevice())
				require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dO))

				var ss float64
				cnt := 0
				want := make([]float64, len(out))
				for i := c.queryStart; i < c.queryStart+c.queryCount; i++ {
					lo, hi := 0, n
					for w := 0; w+1 < len(c.segs); w++ {
						if int32(i) >= c.segs[w] && int32(i) < c.segs[w+1] {
							lo, hi = int(c.segs[w]), int(c.segs[w+1])
							break
						}
					}
					for h := 0; h < c.heads; h++ {
						sc := make([]float64, hi-lo)
						mx := math.Inf(-1)
						for j := lo; j < hi; j++ {
							var dot float64
							for x := 0; x < c.hd; x++ {
								dot += float64(q[i*e+h*c.hd+x]) * float64(k[j*e+h*c.hd+x])
							}
							sc[j-lo] = dot * float64(scale)
							mx = math.Max(mx, sc[j-lo])
						}
						var den float64
						for j := range sc {
							sc[j] = math.Exp(sc[j] - mx)
							den += sc[j]
						}
						for x := 0; x < c.hd; x++ {
							var o float64
							for j := lo; j < hi; j++ {
								o += sc[j-lo] / den * float64(v[j*e+h*c.hd+x])
							}
							want[i*e+h*c.hd+x] = o
							ss += o * o
							cnt++
						}
					}
				}
				rms := math.Sqrt(ss / float64(cnt))
				bad := 0
				for i := c.queryStart; i < c.queryStart+c.queryCount; i++ {
					for x := 0; x < e; x++ {
						got := float64(out[i*e+x])
						if math.IsNaN(got) || math.Abs(got-want[i*e+x]) > 1e-2*rms+1e-4 {
							bad++
						}
					}
				}
				require.Zero(t, bad)
			})
		}
	})
}

type flashDecodeCase struct {
	nHeads, nKVHeads, headDim, maxSeqLen, tokenPos int
	scale, softcap                                 float32
	windowSize                                     int
	seed                                           int64
}

func runFlashDecodeVsPyTorch(t *testing.T, h *harness.Harness, tc flashDecodeCase) {
	scale := tc.scale
	if scale == 0 {
		scale = float32(1.0 / math.Sqrt(float64(tc.headDim)))
	}
	seqLen := tc.tokenPos + 1
	qDim := tc.nHeads * tc.headDim
	kvDim := tc.nKVHeads * tc.headDim
	kPlane := tc.nKVHeads * tc.maxSeqLen * tc.headDim

	offQ := uint64(0)
	offKIn := uint64(qDim)
	offVIn := offKIn + uint64(kvDim)
	offOut := offVIn + uint64(kvDim)
	offScratch := offOut + uint64(qDim)
	scratchFloats := tc.nHeads * 16 * (tc.headDim + 2)
	totalAct := int(offScratch) + scratchFloats
	twb := totalAct + 64

	dKV := h.AllocDevice(t, int64(2*kPlane*4))
	defer h.Driver.Free(dKV)
	require.NoError(t, h.Driver.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

	q := harness.GenerateRandomFloats(tc.seed+1, qDim, -0.5, 0.5)
	kHist := make([][]float32, seqLen)
	vHist := make([][]float32, seqLen)
	kFlat := make([]float32, 0, seqLen*kvDim)
	vFlat := make([]float32, 0, seqLen*kvDim)
	for p := 0; p < seqLen; p++ {
		kHist[p] = harness.GenerateRandomFloats(tc.seed+2+int64(p), kvDim, -0.5, 0.5)
		vHist[p] = harness.GenerateRandomFloats(tc.seed+2+int64(seqLen)+int64(p), kvDim, -0.5, 0.5)
		kFlat = append(kFlat, kHist[p]...)
		vFlat = append(vFlat, vHist[p]...)
	}

	pyScript := fmt.Sprintf(`
H = %d
HKV = %d
D = %d
S = %d
scale = %f
softcap = %f

Q = q_val.view(H, D) # [H, D]
K = k_val.view(S, HKV, D).permute(1, 0, 2) # [HKV, S, D]
V = v_val.view(S, HKV, D).permute(1, 0, 2) # [HKV, S, D]

gqa_ratio = H // HKV
K = K.repeat_interleave(gqa_ratio, dim=0) # [H, S, D]
V = V.repeat_interleave(gqa_ratio, dim=0) # [H, S, D]

scores = torch.matmul(Q.unsqueeze(1), K.transpose(-2, -1)) * scale
if softcap > 0:
    scores = softcap * torch.tanh(scores / softcap)
attn = torch.softmax(scores, dim=-1) # [H, 1, S]
out = torch.matmul(attn, V).squeeze(1).contiguous() # [H, D]
result = out.view(-1).numpy()
`, tc.nHeads, tc.nKVHeads, tc.headDim, seqLen, scale, tc.softcap)
	refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"q_val": q, "k_val": kFlat, "v_val": vFlat})

	r := gengine.NewVMRunner(h.Driver, h.MathEng)
	defer r.Close()

	kvBuilder := gprogram.NewProgramBuilder()
	// A window shorter than the cache is stored as a ring of exactly the window; a longer one is the plain linear cache.
	ring := 0
	if tc.windowSize > 0 && tc.windowSize < tc.maxSeqLen {
		ring = tc.windowSize
	}
	kvBuilder.KVStore(offKIn, offVIn, 0, uint64(kPlane), tc.nKVHeads, tc.headDim, ring, ring > 0)
	kvProg, err := kvBuilder.Build()
	require.NoError(t, err)

	faBuilder := gprogram.NewProgramBuilder()
	faBuilder.FlashAttentionBatchedDecodeSplitRing(offQ, 0, uint64(kPlane), offOut, offScratch, 1, tc.nHeads, tc.nKVHeads, tc.headDim, scale, tc.softcap, tc.windowSize, ring)
	faProg, err := faBuilder.Build()
	require.NoError(t, err)

	require.NoError(t, r.EnsureBuffers(twb))
	for p := 0; p < tc.tokenPos; p++ {
		uploadAct(t, h, r, offKIn, kHist[p])
		uploadAct(t, h, r, offVIn, vHist[p])
		st := gprogram.VMRuntimeState{TokenPos: int32(p), MaxSeqLen: int32(tc.maxSeqLen), ActiveBatchSize: 1}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, r.ExecutePlanned(h.Ctx, kvProg, st, twb, gengine.VMBuffers{KV: dKV}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)
	}

	uploadAct(t, h, r, offQ, q)
	uploadAct(t, h, r, offKIn, kHist[tc.tokenPos])
	uploadAct(t, h, r, offVIn, vHist[tc.tokenPos])
	st := gprogram.VMRuntimeState{TokenPos: int32(tc.tokenPos), MaxSeqLen: int32(tc.maxSeqLen), ActiveBatchSize: 1}
	st.Pad[0] = uint32(totalAct)
	require.NoError(t, r.ExecutePlanned(h.Ctx, kvProg, st, twb, gengine.VMBuffers{KV: dKV}))

	_ = h.Driver.CommitDeferred(h.Ctx.Stream)
	h.Synchronize(t)
	require.NoError(t, r.ExecutePlanned(h.Ctx, faProg, st, twb, gengine.VMBuffers{KV: dKV}))
	_ = h.Driver.CommitDeferred(h.Ctx.Stream)
	h.Synchronize(t)

	actualOut := downloadAct(t, h, r, offOut, qDim)
	harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
	for i := 0; i < qDim; i++ {
		assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
	}
}

func cachedAttnOracleF64(q, kC, vC []float32, nHeads, headDim, capacity, validLen, windowStart int, scale float32) []float64 {
	out := make([]float64, nHeads*headDim)
	first := windowStart
	if first < 0 {
		first = 0
	}
	if first > validLen {
		first = validLen
	}
	for h := 0; h < nHeads; h++ {
		qOff := h * headDim
		headOff := h * headDim
		posStride := nHeads * headDim
		if validLen-first <= 0 {
			continue
		}
		scores := make([]float64, 0, validLen-first)
		maxS := math.Inf(-1)
		for sk := first; sk < validLen; sk++ {
			var s float64
			for d := 0; d < headDim; d++ {
				s += float64(q[qOff+d]) * float64(kC[sk*posStride+headOff+d])
			}
			s *= float64(scale)
			scores = append(scores, s)
			if s > maxS {
				maxS = s
			}
		}
		var denom float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - maxS)
			denom += scores[i]
		}
		for d := 0; d < headDim; d++ {
			var acc float64
			for i, sk := 0, first; sk < validLen; i, sk = i+1, sk+1 {
				acc += scores[i] * float64(vC[sk*posStride+headOff+d])
			}
			out[qOff+d] = acc / denom
		}
	}
	return out
}

// runBatchedSplitB1 runs the production split (partial+merge) decode kernels at B=1.
func runBatchedSplit(t *testing.T, bh *harness.Raw, s fixtures.BatchedShape, B int, qData, kvData []byte) []float32 {
	t.Helper()
	qDim := s.QElems(B)
	scratch := s.Scratch(B)
	kFloats := int64(B) * s.KvSeq()

	actBuf, err := bh.D.Alloc((qDim + qDim + scratch) * 4)
	require.NoError(t, err)
	defer bh.D.Free(actBuf)
	require.NoError(t, bh.D.MemcpyH2D(actBuf.Offset(0, qDim*4), qData))

	dKV, err := bh.D.Alloc(2 * kFloats * 4)
	require.NoError(t, err)
	defer bh.D.Free(dKV)
	require.NoError(t, bh.D.MemcpyH2D(dKV, kvData))

	sw := make([]uint32, 16)
	sw[0] = s.TokenPos
	sw[1] = s.MaxSeqLen
	sw[3] = 1
	dState, err := bh.D.Alloc(int64(len(sw)) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dState)
	require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&sw[0])), len(sw)*4)))

	consts := []backend.DevicePtr{
		fixtures.MkC(t, bh, uint32(B)), fixtures.MkC(t, bh, s.NHeads), fixtures.MkC(t, bh, s.NKVHeads), fixtures.MkC(t, bh, s.HeadDim),
		fixtures.MkC(t, bh, s.WindowSize), fixtures.MkCF(t, bh, 1.0/16.0), fixtures.MkCF(t, bh, 0.0), fixtures.MkC(t, bh, 0),
	}
	defer func() {
		for _, p := range consts {
			bh.D.Free(p)
		}
	}()

	grid, tg := fixtures.FlashGridTG(bh)
	icb, err := bh.D.NewPlannedCommandBuffer(2)
	require.NoError(t, err)
	encodeBatchedPMPair(t, bh, icb, 0, actBuf, dKV, dState, qDim, scratch, 0, kFloats, kFloats*4, consts, grid, tg)

	res := append([]backend.DevicePtr{actBuf, dKV, dState}, consts...)
	require.NoError(t, bh.D.ExecutePlannedBulk(icb, 2, bh.Ctx.Stream, res))
	require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, bh.D.SynchronizeDevice())
	return downloadFloatsTB(t, bh.D, actBuf.Offset(qDim*4, qDim*4), int(qDim))
}

// runBatchedSplitB1 runs the production split (partial+merge) decode kernels at B=1.
func runBatchedSplitB1(t *testing.T, bh *harness.Raw, s fixtures.BatchedShape, qData, kvData []byte) []float32 {
	t.Helper()
	return runBatchedSplit(t, bh, s, 1, qData, kvData)
}

const (
	gemma4VisionNumHeads = 12
	gemma4VisionHeadDim  = 64
	gemma4VisionHidden   = gemma4VisionNumHeads * gemma4VisionHeadDim
)

func gemma4VisionPermuteHeads(t *testing.T, h *harness.Harness, src backend.DevicePtr, seqLen int, perm []int) backend.DevicePtr {
	t.Helper()
	dst := h.AllocDevice(t, int64(seqLen*gemma4VisionHidden*4))
	require.NoError(t, gengine.EagerTransposePermute(h.Ctx, h.MathEng, src, dst,
		[]int{seqLen, gemma4VisionNumHeads, gemma4VisionHeadDim}, perm))
	return dst
}

func buildPLEUpdateProgram(o fixtures.FullDecodeOffsets, numLayers int) *gprogram.KernelProgram {
	kb := gprogram.NewProgramBuilder()
	kb.PLEUpdateWithScale(o.HiddenIn, o.PleScratch, o.TokIds, numLayers, fixtures.FUSED_PLE_DIM, fixtures.ATTN_HIDDEN_DIM, 0.0, gprogram.QUANT_Q_4_K)
	prog, err := kb.Build()
	if err != nil {
		panic(err)
	}
	return prog
}

func buildDecodeLayersProgram(o fixtures.FullDecodeOffsets, wp *fixtures.FusedLayerWeightPool, lp *fixtures.PleLMWeightPool, numLayers int) *gprogram.KernelProgram {
	qDim := fixtures.ATTN_N_HEADS * fixtures.ATTN_HEAD_DIM
	kvDim := fixtures.ATTN_NKV_HEADS * fixtures.ATTN_HEAD_DIM
	kPlane := fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM
	scale := float32(1.0 / math.Sqrt(float64(fixtures.ATTN_HEAD_DIM)))
	const circular = true

	kb := gprogram.NewProgramBuilder()

	for l := 0; l < numLayers; l++ {
		kCacheOffset := uint64(int64(l) * int64(kPlane) * 2)
		vCacheOffset := kCacheOffset + uint64(kPlane)
		pleVecOff := o.PleScratch + uint64(l)*fixtures.FUSED_PLE_DIM
		kb.RMSNormBatched(o.HiddenIn, uint64(wp.OffAttnNorm), o.NormIn, fixtures.ATTN_HIDDEN_DIM, 1e-6, 0, 1).
			QuantizedGEMV(o.NormIn, uint64(wp.OffQ), o.ActQ, fixtures.ATTN_HIDDEN_DIM, qDim, gprogram.QUANT_Q_4_K).
			QuantizedGEMV(o.NormIn, uint64(wp.OffK), o.ActK, fixtures.ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K).
			QuantizedGEMV(o.NormIn, uint64(wp.OffV), o.ActV, fixtures.ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K).
			QKVNormWithVCacheFusion(o.ActQ, o.ActK, o.ActV, uint64(wp.OffQNorm), uint64(wp.OffKNorm),
				fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, 1e-6, 0x100|1, vCacheOffset, fixtures.ATTN_WINDOW_SIZE, circular).
			RoPEAdvanced(o.ActQ, o.ActK, fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, gprogram.RoPEConfig{
				Mode: gprogram.RO_PE_NEO_X, RotaryDim: fixtures.ATTN_HEAD_DIM, ThetaBase: fixtures.ATTN_THETA,
				FuseKCache: true, KCacheOffset: kCacheOffset, WindowSize: fixtures.ATTN_WINDOW_SIZE, Circular: circular,
			}).
			FlashAttentionBatchedDecodeSplitRing(o.ActQ, kCacheOffset, vCacheOffset, o.AttnOut, o.Partials, 1, fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, scale, 0.0, fixtures.ATTN_WINDOW_SIZE, fixtures.ATTN_WINDOW_SIZE).
			QuantizedGEMV(o.AttnOut, uint64(wp.OffWo), o.WoOut, qDim, fixtures.ATTN_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
			RMSNormBatchedWithResidualAdd(o.WoOut, uint64(wp.OffPostAttnNorm), o.HiddenIn, o.HiddenIn, fixtures.ATTN_HIDDEN_DIM, 1e-6, 0, 1).
			RMSNormBatched(o.HiddenIn, uint64(wp.OffMLPNorm), o.FfnIn, fixtures.ATTN_HIDDEN_DIM, 1e-6, 0, 1).
			QuantizedGEMV(o.FfnIn, uint64(wp.OffGate), o.FfnGate, fixtures.ATTN_HIDDEN_DIM, fixtures.MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
			QuantizedGEMV(o.FfnIn, uint64(wp.OffUp), o.FfnUp, fixtures.ATTN_HIDDEN_DIM, fixtures.MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
			SwiGLU(o.FfnGate, o.FfnUp, o.FfnActOut, fixtures.MLP_INTER_DIM).
			Q4KGEMVWithResidualAdd(o.FfnActOut, uint64(wp.OffDown), o.HiddenIn, o.HiddenIn, fixtures.MLP_INTER_DIM, fixtures.ATTN_HIDDEN_DIM).
			QuantizedGEMV(o.HiddenIn, uint64(wp.OffInpGate), o.PleGate, fixtures.ATTN_HIDDEN_DIM, fixtures.FUSED_PLE_DIM, gprogram.QUANT_Q_4_K).
			GELU(o.PleGate, o.PleGate, fixtures.FUSED_PLE_DIM).
			ElementwiseMul(o.PleGate, pleVecOff, o.PleGate, fixtures.FUSED_PLE_DIM).
			QuantizedGEMV(o.PleGate, uint64(wp.OffProj), o.HighwayOut, fixtures.FUSED_PLE_DIM, fixtures.ATTN_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
			ResidualAdd(o.HiddenIn, o.HighwayOut, o.HiddenIn, fixtures.ATTN_HIDDEN_DIM, 1.0).
			Scale(o.HiddenIn, o.HiddenIn, fixtures.ATTN_HIDDEN_DIM, 0.9)
	}

	kb.RMSNormBatched(o.HiddenIn, uint64(wp.OffAttnNorm), o.FinalNormOut, fixtures.ATTN_HIDDEN_DIM, 1e-6, 0, 1)

	prog, err := kb.Build()
	if err != nil {
		panic(err)
	}
	return prog
}

func buildFusedLayerProgram(o fusedLayerOffsets, wp *fixtures.FusedLayerWeightPool) *gprogram.KernelProgram {
	qDim := fixtures.ATTN_N_HEADS * fixtures.ATTN_HEAD_DIM
	kvDim := fixtures.ATTN_NKV_HEADS * fixtures.ATTN_HEAD_DIM
	kPlane := fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM
	scale := float32(1.0 / math.Sqrt(float64(fixtures.ATTN_HEAD_DIM)))
	const kCacheOffset = uint64(0)
	vCacheOffset := uint64(kPlane)
	const circular = true

	kb := gprogram.NewProgramBuilder()
	kb.RMSNormBatched(o.hiddenIn, uint64(wp.OffAttnNorm), o.normIn, fixtures.ATTN_HIDDEN_DIM, 1e-6, 0, 1).
		QuantizedGEMV(o.normIn, uint64(wp.OffQ), o.actQ, fixtures.ATTN_HIDDEN_DIM, qDim, gprogram.QUANT_Q_4_K).
		QuantizedGEMV(o.normIn, uint64(wp.OffK), o.actK, fixtures.ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K).
		QuantizedGEMV(o.normIn, uint64(wp.OffV), o.actV, fixtures.ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K).
		QKVNormWithVCacheFusion(o.actQ, o.actK, o.actV, uint64(wp.OffQNorm), uint64(wp.OffKNorm),
			fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, 1e-6, 0x100|1, vCacheOffset, fixtures.ATTN_WINDOW_SIZE, circular).
		RoPEAdvanced(o.actQ, o.actK, fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, gprogram.RoPEConfig{
			Mode: gprogram.RO_PE_NEO_X, RotaryDim: fixtures.ATTN_HEAD_DIM, ThetaBase: fixtures.ATTN_THETA,
			FuseKCache: true, KCacheOffset: kCacheOffset, WindowSize: fixtures.ATTN_WINDOW_SIZE, Circular: circular,
		}).
		FlashAttentionBatchedDecodeSplitRing(o.actQ, kCacheOffset, vCacheOffset, o.attnOut, o.partials, 1, fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, scale, 0.0, fixtures.ATTN_WINDOW_SIZE, fixtures.ATTN_WINDOW_SIZE).
		QuantizedGEMV(o.attnOut, uint64(wp.OffWo), o.woOut, qDim, fixtures.ATTN_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
		RMSNormBatchedWithResidualAdd(o.woOut, uint64(wp.OffPostAttnNorm), o.hiddenIn, o.hiddenIn, fixtures.ATTN_HIDDEN_DIM, 1e-6, 0, 1).
		RMSNormBatched(o.hiddenIn, uint64(wp.OffMLPNorm), o.ffnIn, fixtures.ATTN_HIDDEN_DIM, 1e-6, 0, 1).
		QuantizedGEMV(o.ffnIn, uint64(wp.OffGate), o.ffnGate, fixtures.ATTN_HIDDEN_DIM, fixtures.MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
		QuantizedGEMV(o.ffnIn, uint64(wp.OffUp), o.ffnUp, fixtures.ATTN_HIDDEN_DIM, fixtures.MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
		SwiGLU(o.ffnGate, o.ffnUp, o.ffnActOut, fixtures.MLP_INTER_DIM).
		Q4KGEMVWithResidualAdd(o.ffnActOut, uint64(wp.OffDown), o.hiddenIn, o.hiddenIn, fixtures.MLP_INTER_DIM, fixtures.ATTN_HIDDEN_DIM).
		QuantizedGEMV(o.hiddenIn, uint64(wp.OffInpGate), o.pleGate, fixtures.ATTN_HIDDEN_DIM, fixtures.FUSED_PLE_DIM, gprogram.QUANT_Q_4_K).
		GELU(o.pleGate, o.pleGate, fixtures.FUSED_PLE_DIM).
		ElementwiseMul(o.pleGate, o.pleVec, o.pleGate, fixtures.FUSED_PLE_DIM).
		QuantizedGEMV(o.pleGate, uint64(wp.OffProj), o.highwayOut, fixtures.FUSED_PLE_DIM, fixtures.ATTN_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
		ResidualAdd(o.hiddenIn, o.highwayOut, o.hiddenIn, fixtures.ATTN_HIDDEN_DIM, 1.0).
		Scale(o.hiddenIn, o.hiddenIn, fixtures.ATTN_HIDDEN_DIM, 0.9)
	prog, err := kb.Build()
	if err != nil {
		panic(err)
	}
	return prog
}

func testICBCompilerFusedLayer(t *testing.T, useBulk bool) {
	o := fusedLayerActOffsets()
	kPlane := int64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM)

	bhICB := harness.NewRaw(t)
	defer bhICB.Close()
	wpICB := fixtures.NewFusedLayerWeightPool(t, bhICB)
	defer bhICB.D.Free(wpICB.Buf)
	prog := buildFusedLayerProgram(o, wpICB)

	actBuf, err := bhICB.D.Alloc(int64(o.total) * 4)
	require.NoError(t, err)
	defer bhICB.D.Free(actBuf)
	seed := seedFusedLayerActivations(o)
	require.NoError(t, bhICB.D.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))

	dKV, err := bhICB.D.Alloc(2 * kPlane * 4)
	require.NoError(t, err)
	defer bhICB.D.Free(dKV)
	require.NoError(t, bhICB.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

	stateWords := []uint32{uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN), 0, 1}
	dState, err := bhICB.D.Alloc(16)
	require.NoError(t, err)
	defer bhICB.D.Free(dState)
	require.NoError(t, bhICB.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&stateWords[0])), 16)))

	compiled, err := gcompile.CompileProgram(bhICB.D, bhICB.Me.Module(), prog, gcompile.PlannedBuffers{
		ActPool: actBuf, Weights: wpICB.Buf, KV: dKV, State: dState,
	})
	require.NoError(t, err)
	require.NoError(t, compiled.SetTokenPos(uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN)))

	if useBulk {
		require.NoError(t, bhICB.D.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bhICB.Ctx.Stream, compiled.Resources))
	} else {
		require.NoError(t, bhICB.D.ExecutePlanned(compiled.ICB, compiled.NumCommands, bhICB.Ctx.Stream, compiled.Resources))
	}
	require.NoError(t, bhICB.D.CommitDeferred(bhICB.Ctx.Stream))
	require.NoError(t, bhICB.D.SynchronizeDevice())

	icbOut := downloadFloatsTB(t, bhICB.D, actBuf.Offset(int64(o.hiddenIn)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)

	bhMK := harness.NewRaw(t)
	defer bhMK.Close()
	groups := harness.Groups(bhMK.D)
	wpMK := fixtures.NewFusedLayerWeightPool(t, bhMK)
	defer bhMK.D.Free(wpMK.Buf)
	progMK := buildFusedLayerProgram(o, wpMK)

	dKVMK, err := bhMK.D.Alloc(2 * kPlane * 4)
	require.NoError(t, err)
	defer bhMK.D.Free(dKVMK)
	require.NoError(t, bhMK.D.MemcpyH2D(dKVMK, make([]byte, 2*kPlane*4)))

	twb := int(o.total) + 64
	require.NoError(t, bhMK.RT.EnsureBuffers(twb))
	require.NoError(t, bhMK.D.MemcpyH2D(bhMK.RT.ActivationPool().Offset(0, int64(o.total)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))

	st := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1}
	st.Pad[0] = uint32(o.total)
	require.NoError(t, bhMK.RT.ExecutePlanned(bhMK.Ctx, progMK, st, twb, gengine.VMBuffers{Weights: wpMK.Buf, KV: dKVMK}, groups))
	require.NoError(t, bhMK.D.SynchronizeDevice())

	mkOut := downloadFloatsTB(t, bhMK.D, bhMK.RT.ActivationPool().Offset(int64(o.hiddenIn)*4, fixtures.ATTN_HIDDEN_DIM*4), fixtures.ATTN_HIDDEN_DIM)

	require.True(t, allFinite(icbOut), "ICB path produced NaN/Inf: %v", icbOut[:8])
	require.True(t, allFinite(mkOut), "VMRunner.ExecutePlanned path produced NaN/Inf: %v", mkOut[:8])
	harness.AssertCosineSimilarity(t, icbOut, mkOut, 0.999999)
	for i := range mkOut {
		assert.InDeltaf(t, mkOut[i], icbOut[i], 1e-3, "elem %d", i)
	}
}

type cachedAttnSingleCase struct {
	name                                             string
	nHeads, headDim, capacity, validLen, windowStart int
	scale                                            float32
}

type cachedAttnBatchedCase struct {
	name                                                 string
	nHeads, headDim, capacity, queryStart, numQ, context int
	scale                                                float32
}

const cachedAttnPyScript = `
import torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
q_all, k_all, v_all = [torch.tensor(ins[n], dtype=torch.float32) for n in ("q", "k", "v")]
qo = ko = 0
outs = []
for c in p["cases"]:
    H, D, cap, scale = c["nHeads"], c["headDim"], c["capacity"], c["scale"]
    nq = c["numQ"] if p["batched"] else 1
    q = q_all[qo:qo + nq * H * D].reshape(nq, H, D); qo += nq * H * D
    k = k_all[ko:ko + cap * H * D].reshape(cap, H, D)
    v = v_all[ko:ko + cap * H * D].reshape(cap, H, D); ko += cap * H * D
    for r in range(nq):
        if p["batched"]:
            valid = c["queryStart"] + r + 1
            ctx = c["context"]
            ws = max(0, valid - ctx) if ctx > 0 else 0
        else:
            valid = c["validLen"]
            ws = min(max(c["windowStart"], 0), valid)
        if valid - ws <= 0:
            outs.append(torch.zeros(H * D))  # empty window: kernel defines 0
            continue
        qh = q[r].reshape(H, 1, D)
        kh = k[ws:valid].permute(1, 0, 2)
        vh = v[ws:valid].permute(1, 0, 2)
        o = F.scaled_dot_product_attention(qh, kh, vh, scale=scale)
        outs.append(o.reshape(H * D))
protocol.save(y=torch.cat(outs))
`

func cachedAttnBuffers(seedBase int64, geoms [][4]int) (q, k, v []float32) {
	for i, g := range geoms {
		qRows, capacity, nHeads, headDim := g[0], g[1], g[2], g[3]
		seed := seedBase + int64(10*i)
		q = append(q, harness.GenerateRandomFloats(seed, qRows*nHeads*headDim, -2, 2)...)
		k = append(k, harness.GenerateRandomFloats(seed+1, capacity*nHeads*headDim, -2, 2)...)
		v = append(v, harness.GenerateRandomFloats(seed+2, capacity*nHeads*headDim, -2, 2)...)
	}
	return q, k, v
}

func float32sToBytesLocal(data []float32) []byte {
	if len(data) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)
}

type tfsCase struct {
	name             string
	nHeads, nKVHeads int
	headDim          int
	B, T             int
	rowPos           []int
	window           int     // attention span (0 means global)
	softcap          float32 // 0 = off
	scale            float32 // 0 = 1/sqrt(headDim)
	qRange           float32 // |q| bound (0 = 1)
	ring             int     // circular KV length R (0 = linear cache)
	gridX            uint32  // 0 = default grid
}

const tfsPoison = 50.0

func tfsMaxInt(xs []int) int {
	m := xs[0]
	for _, x := range xs {
		if x > m {
			m = x
		}
	}
	return m
}

func tfsU32Bytes(v []uint32) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4) }

func tfsScale(c tfsCase) float32 {
	if c.scale != 0 {
		return c.scale
	}
	return float32(1.0 / math.Sqrt(float64(c.headDim)))
}

// tfsReferenceScript computes per-row GQA attention in float64.
const tfsReferenceScript = `
import torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
H, KVH, D = int(p["H"]), int(p["KVH"]), int(p["D"])
T = int(p["T"])
window = int(p["window"])
softcap = float(p["softcap"])
scale = float(p["scale"])
rowPos = [int(x) for x in p["rowPos"]]
R = len(rowPos)
q = torch.tensor(ins["q"], dtype=torch.float64).reshape(R, H, D)
k = torch.tensor(ins["k"], dtype=torch.float64)
v = torch.tensor(ins["v"], dtype=torch.float64)
out = torch.zeros(R, H, D, dtype=torch.float64)
for r in range(R):
    b = r // T
    pos = rowPos[r]
    lo = max(0, pos + 1 - window) if window > 0 else 0
    kk = k[b, :, lo:pos + 1]
    vv = v[b, :, lo:pos + 1]
    if softcap == 0.0:
        o = F.scaled_dot_product_attention(q[r][None, :, None, :], kk[None], vv[None],
                                           scale=scale, enable_gqa=True)
        out[r] = o[0, :, 0, :]
    else:
        ratio = H // KVH
        kk = kk.repeat_interleave(ratio, dim=0)
        vv = vv.repeat_interleave(ratio, dim=0)
        s = torch.einsum("hd,hnd->hn", q[r], kk) * scale
        s = softcap * torch.tanh(s / softcap)
        out[r] = torch.einsum("hn,hnd->hd", torch.softmax(s, dim=-1), vv)
protocol.save(y=out.reshape(-1))
`

func tfsDeviceKV(c tfsCase, kLog, vLog []float32, S int) (kDev, vDev []float32, slots, plane int) {
	slots = S + 5
	if c.ring > 0 {
		slots = c.ring
	}
	nKV, hd := c.nKVHeads, c.headDim
	plane = nKV * slots * hd
	kDev = make([]float32, c.B*plane)
	vDev = make([]float32, c.B*plane)
	for i := range kDev {
		kDev[i], vDev[i] = tfsPoison, -tfsPoison
	}
	for b := 0; b < c.B; b++ {
		// A sequence only holds tokens up to its own newest query position, later ones would overwrite live ring slots.
		seqLen := 0
		for t := 0; t < c.T; t++ {
			seqLen = max(seqLen, c.rowPos[b*c.T+t]+1)
		}
		for h := 0; h < nKV; h++ {
			for s := 0; s < seqLen; s++ {
				slot := s
				if c.ring > 0 {
					slot = s % c.ring // later tokens overwrite older ones
				}
				src := ((b*nKV+h)*S + s) * hd
				dst := b*plane + (h*slots+slot)*hd
				copy(kDev[dst:dst+hd], kLog[src:src+hd])
				copy(vDev[dst:dst+hd], vLog[src:src+hd])
			}
		}
	}
	return kDev, vDev, slots, plane
}

func tfsRun(t *testing.T, bh *harness.Raw, c tfsCase, qData, kLog, vLog []float32, S int) []float32 {
	t.Helper()
	rows := c.B * c.T
	nH, nKV, hd := c.nHeads, c.nKVHeads, c.headDim
	require.Equal(t, rows, len(c.rowPos))
	if c.ring > 0 {
		require.GreaterOrEqual(t, c.ring, c.window, "ring must hold the whole attention window")
	}
	kDev, vDev, slots, plane := tfsDeviceKV(c, kLog, vLog, S)

	qN := rows * nH * hd
	dq, err := bh.D.Alloc(int64(qN) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dq)
	require.NoError(t, bh.D.MemcpyH2D(dq, float32sToBytesLocal(qData)))
	dKV, err := bh.D.Alloc(int64(2*c.B*plane) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dKV)
	require.NoError(t, bh.D.MemcpyH2D(dKV, append(float32sToBytesLocal(kDev), float32sToBytesLocal(vDev)...)))
	dOut, err := bh.D.Alloc(int64(qN) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dOut)
	scratchN := rows * nH * 16 * (hd + 2)
	dScratch, err := bh.D.Alloc(int64(scratchN) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dScratch)

	seqPos := make([]int32, rows)
	for i, p := range c.rowPos {
		seqPos[i] = int32(p)
	}
	dSeqPos, err := bh.D.Alloc(int64(rows) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dSeqPos)
	require.NoError(t, bh.D.MemcpyH2D(dSeqPos, unsafe.Slice((*byte)(unsafe.Pointer(&seqPos[0])), rows*4)))

	sw := make([]uint32, 16)
	sw[0] = uint32(tfsMaxInt(c.rowPos))
	sw[1] = uint32(slots)
	sw[3] = uint32(rows)
	sw[12] = uint32(plane)
	sw[13] = uint32(c.T)
	dState, err := bh.D.Alloc(64)
	require.NoError(t, err)
	defer bh.D.Free(dState)
	require.NoError(t, bh.D.MemcpyH2D(dState, tfsU32Bytes(sw)))

	win := c.window
	if win <= 0 {
		win = 1 << 20
	}
	consts := []backend.DevicePtr{
		fixtures.MkC(t, bh, uint32(rows)), fixtures.MkC(t, bh, uint32(nH)), fixtures.MkC(t, bh, uint32(nKV)), fixtures.MkC(t, bh, uint32(hd)),
		fixtures.MkC(t, bh, uint32(win)), fixtures.MkCF(t, bh, tfsScale(c)), fixtures.MkCF(t, bh, c.softcap), fixtures.MkC(t, bh, uint32(c.ring)),
	}
	defer func() {
		for _, p := range consts {
			bh.D.Free(p)
		}
	}()

	grid, tg := fixtures.FlashGridTG(bh)
	if c.gridX != 0 {
		grid = [3]uint32{c.gridX, 1, 1}
	}
	fnP, err := bh.ICBKernel("flash_decode_partial_kernel")
	require.NoError(t, err)
	fnM, err := bh.ICBKernel("flash_decode_merge_kernel")
	require.NoError(t, err)
	icb, err := bh.D.NewPlannedCommandBuffer(2)
	require.NoError(t, err)
	cmd := icb.CommandAtIndex(0)
	cmd.SetComputePipelineState(fnP)
	cmd.SetKernelBuffer(dq, 0, 0)
	cmd.SetKernelBuffer(dKV, 0, 1)
	cmd.SetKernelBuffer(dKV.Offset(int64(c.B*plane)*4, int64(c.B*plane)*4), 0, 2)
	cmd.SetKernelBuffer(dScratch, 0, 3)
	cmd.SetKernelBuffer(dState, 0, 4)
	for i, cb := range consts {
		cmd.SetKernelBuffer(cb, 0, 5+i)
	}
	cmd.SetKernelBuffer(dSeqPos, 0, 13)
	cmd.ConcurrentDispatchThreadgroups(grid, tg)
	cmd = icb.CommandAtIndex(1)
	cmd.SetComputePipelineState(fnM)
	cmd.SetKernelBuffer(dScratch, 0, 0)
	cmd.SetKernelBuffer(dOut, 0, 1)
	cmd.SetKernelBuffer(dState, 0, 2)
	cmd.SetKernelBuffer(consts[0], 0, 3)
	cmd.SetKernelBuffer(consts[1], 0, 4)
	cmd.SetKernelBuffer(consts[3], 0, 5)
	cmd.SetKernelBuffer(consts[4], 0, 6)
	cmd.ConcurrentDispatchThreadgroups(grid, tg)
	cmd.SetBarrier()

	res := append([]backend.DevicePtr{dq, dKV, dOut, dScratch, dSeqPos, dState}, consts...)
	require.NoError(t, bh.D.ExecutePlannedBulk(icb, 2, bh.Ctx.Stream, res))
	require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, bh.D.SynchronizeDevice())
	return downloadFloatsTB(t, bh.D, dOut, qN)
}

type fpwCase struct {
	name            string
	nHeads, nKV, hd int
	window          int
	softcap         float32
	ring            bool
	seqs, T         int
	scatter         bool // per-row positions random in [0, base+T) instead of base+r
	base            int
	validRows       int // rows >= validRows repeat the last valid position (ragged tail tile)
}

func fpwCases() []fpwCase {
	return []fpwCase{
		{name: "h48_mha_T16_from_zero", nHeads: 4, nKV: 4, hd: 48, seqs: 1, T: 16, base: 0, validRows: 16},
		{name: "h48_gqa3_window24", nHeads: 6, nKV: 2, hd: 48, window: 24, seqs: 1, T: 32, base: 50, validRows: 32},
		{name: "h80_hd64_gqa3_ragged_tail", nHeads: 9, nKV: 3, hd: 64, seqs: 1, T: 48, base: 0, validRows: 41},
		{name: "h80_hd80_gqa4", nHeads: 8, nKV: 2, hd: 80, seqs: 1, T: 32, base: 70, validRows: 32},
		{name: "h128_olmocr_gqa7_ragged_tail", nHeads: 28, nKV: 4, hd: 128, seqs: 1, T: 64, base: 130, validRows: 37},
		{name: "h128_hd96_softcap", nHeads: 4, nKV: 2, hd: 96, softcap: 20, seqs: 1, T: 16, base: 30, validRows: 16},
		{name: "h128_window1_attends_self", nHeads: 4, nKV: 2, hd: 128, window: 1, seqs: 1, T: 16, base: 20, validRows: 16},
		{name: "h128_window_longer_than_context", nHeads: 4, nKV: 2, hd: 128, window: 1000, seqs: 1, T: 16, base: 40, validRows: 16},
		{name: "h128_tile_plus_one_row", nHeads: 8, nKV: 2, hd: 128, seqs: 1, T: 48, base: 0, validRows: 17},
		{name: "h128_two_sequences_different_lengths", nHeads: 8, nKV: 2, hd: 128, seqs: 2, T: 32, base: 40, validRows: 32},
		{name: "h128_three_sequences_short_tail", nHeads: 8, nKV: 2, hd: 128, seqs: 3, T: 16, base: 9, validRows: 5},
		{name: "h128_scattered_positions", nHeads: 8, nKV: 2, hd: 128, seqs: 1, T: 32, base: 150, validRows: 32, scatter: true},
		{name: "h256_gemma_swa128_softcap30", nHeads: 8, nKV: 2, hd: 256, window: 128, softcap: 30, seqs: 1, T: 64, base: 200, validRows: 64},
		{name: "h256_gemma_swa_ring", nHeads: 8, nKV: 2, hd: 256, window: 128, softcap: 30, ring: true, seqs: 1, T: 32, base: 200, validRows: 32},
		{name: "h256_global_mqa", nHeads: 8, nKV: 1, hd: 256, seqs: 1, T: 16, base: 100, validRows: 16},
		{name: "h512_global_gqa4", nHeads: 8, nKV: 2, hd: 512, seqs: 1, T: 32, base: 100, validRows: 32},
		{name: "h512_swa64_ring", nHeads: 4, nKV: 1, hd: 512, window: 64, ring: true, seqs: 1, T: 16, base: 100, validRows: 16},
	}
}

func fpwRowPositions(c fpwCase) ([]int32, int) {
	rows := c.seqs * c.T
	pos := make([]int32, rows)
	maxPos := 0
	rng := harness.GenerateRandomFloats(int64(900+c.hd+c.T), rows, 0, 1)
	for s := 0; s < c.seqs; s++ {
		for r := 0; r < c.T; r++ {
			var p int
			switch {
			case c.scatter:
				p = int(rng[s*c.T+r] * float32(c.base+c.T))
			case r >= c.validRows:
				p = c.base + 7*s + c.validRows - 1
			default:
				p = c.base + 7*s + r
			}
			pos[s*c.T+r] = int32(p)
			if p > maxPos {
				maxPos = p
			}
		}
	}
	return pos, maxPos + 1
}

// fpwReferenceScript computes, for every case i, y<i> [rows, nHeads, hd] with torch.
const fpwReferenceScript = `
import torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
res = {}
for i in range(int(p["ncases"])):
    nH, nKV, hd = int(p[f"nh{i}"]), int(p[f"nkv{i}"]), int(p[f"hd{i}"])
    seqs, T = int(p[f"seqs{i}"]), int(p[f"T{i}"])
    window, softcap, scale = int(p[f"win{i}"]), float(p[f"cap{i}"]), float(p[f"scale{i}"])
    q = torch.tensor(ins[f"q{i}"], dtype=torch.float64).reshape(seqs, T, nH, hd)
    k = torch.tensor(ins[f"k{i}"], dtype=torch.float64).reshape(seqs, nKV, -1, hd)
    v = torch.tensor(ins[f"v{i}"], dtype=torch.float64).reshape(seqs, nKV, -1, hd)
    pos = torch.tensor(ins[f"pos{i}"], dtype=torch.float64).round().long().reshape(seqs, T)
    L = k.shape[2]
    ratio = nH // nKV
    keys = torch.arange(L)
    outs = []
    for s in range(seqs):
        pp = pos[s].reshape(T, 1)
        mask = keys.reshape(1, L) <= pp
        if window > 0:
            mask = mask & (keys.reshape(1, L) > pp - window)
        qs = q[s].permute(1, 0, 2).unsqueeze(0)            # 1,nH,T,hd
        ks, vs = k[s].unsqueeze(0), v[s].unsqueeze(0)      # 1,nKV,L,hd
        kr, vr = ks.repeat_interleave(ratio, dim=1), vs.repeat_interleave(ratio, dim=1)
        sc = torch.matmul(qs, kr.transpose(-1, -2)) * scale
        if softcap > 0:
            sc = softcap * torch.tanh(sc / softcap)
        sc = sc.masked_fill(~mask.reshape(1, 1, T, L), float("-inf"))
        manual = torch.matmul(torch.softmax(sc, dim=-1), vr)
        if softcap > 0:
            o = manual
        else:
            o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask.reshape(1, 1, T, L), scale=scale, enable_gqa=True)
            assert torch.allclose(o, manual, atol=1e-9, rtol=1e-9)
        outs.append(o.squeeze(0).permute(1, 0, 2))         # T,nH,hd
    res[f"y{i}"] = torch.cat(outs, dim=0).reshape(-1)
protocol.save(**res)
`

const plLayerScript = `
import numpy as np, torch, torch.nn.functional as F, protocol, dequant
ins, p, blobs = protocol.load()
f64 = torch.float64
fmt = p["fmt"]
eps = float(p["eps"])
H, HKV, D, RD = int(p["H"]), int(p["HKV"]), int(p["D"]), int(p["RD"])
hidden, inter = int(p["hidden"]), int(p["inter"])
theta, neox = float(p["theta"]), bool(p["neox"])
gemma_norm, qk_norm, v_norm = bool(p["gemma_norm"]), bool(p["qk_norm"]), bool(p["v_norm"])
post_norms, geglu = bool(p["post_norms"]), bool(p["geglu"])
softcap, window, scale = float(p["softcap"]), int(p["window"]), float(p["scale"])
out_scale = float(p["out_scale"])
pos0, steps = int(p["pos0"]), int(p["steps"])

def halfs(a):
    return np.ascontiguousarray(a).view("<f2").astype(np.float64)[..., 0]

def fast_dequant(fmt, blob, rows, cols):
    if fmt == "f32":
        return np.frombuffer(blob.tobytes(), dtype="<f4").astype(np.float64).reshape(rows, cols)
    if fmt == "q8_0":
        a = blob.reshape(rows, cols // 32, 34)
        d = halfs(a[:, :, 0:2])
        q = np.ascontiguousarray(a[:, :, 2:]).view(np.int8).astype(np.float64)
        return (d[..., None] * q).reshape(rows, cols)
    if fmt == "q4_K":
        ns = cols // 256
        a = blob.reshape(rows, ns, 144)
        d, dmin = halfs(a[:, :, 0:2]), halfs(a[:, :, 2:4])
        s = a[:, :, 4:16].astype(np.int64)
        sc = np.zeros((rows, ns, 8)); mn = np.zeros((rows, ns, 8))
        for j in range(8):
            if j < 4:
                sc[..., j] = s[..., j] & 63
                mn[..., j] = s[..., j + 4] & 63
            else:
                sc[..., j] = (s[..., j + 4] & 0x0F) | ((s[..., j - 4] >> 6) << 4)
                mn[..., j] = (s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)
        qs = a[:, :, 16:144].astype(np.int64).reshape(rows, ns, 4, 32)
        q = np.stack([qs & 15, qs >> 4], axis=3).reshape(rows, ns, 8, 32)
        w = d[..., None, None] * sc[..., None] * q - dmin[..., None, None] * mn[..., None]
        return w.reshape(rows, cols)
    raise ValueError(fmt)

def load_w(name, rows, cols):
    blob = blobs[name]
    W = fast_dequant(fmt, blob, rows, cols)
    if fmt != "f32":
        # the vectorised decoder above must agree with the per-element ggml transcription
        bs, be = {"q8_0": (34, 32), "q4_K": (144, 256)}[fmt]
        rb = ((cols + be - 1) // be) * bs
        for r in (0, rows // 2, rows - 1):
            ref = dequant.dequant_row(fmt, blob[r * rb:(r + 1) * rb], cols)
            assert np.allclose(W[r], ref, rtol=0, atol=1e-12), "dequant mismatch " + name
    return torch.from_numpy(W).to(f64)

qDim, kvDim = H * D, HKV * D
Wq, Wk, Wv = load_w("wq", qDim, hidden), load_w("wk", kvDim, hidden), load_w("wv", kvDim, hidden)
Wo = load_w("wo", hidden, qDim)
Wg, Wu, Wd = load_w("wgate", inter, hidden), load_w("wup", inter, hidden), load_w("wdown", hidden, inter)
t64 = lambda n: torch.from_numpy(np.asarray(ins[n], dtype=np.float64))
n_in, n_ffn = t64("n_in"), t64("n_ffn")
qn, kn = t64("qn"), t64("kn")
pan, pfn = t64("pan"), t64("pfn")

def norm(x, w):
    # Gemma stores (gamma - 1); LLaMA stores gamma
    return F.rms_norm(x, (x.shape[-1],), weight=(1.0 + w) if gemma_norm else w, eps=eps)

def rope(x, pos):
    half_rot, half_head = RD // 2, D // 2
    inv = theta ** (-torch.arange(0, half_rot, dtype=f64) * 2.0 / RD)
    ang = pos * inv
    c, s = torch.cos(ang), torch.sin(ang)
    y = x.clone()
    if neox:
        a, b = x[:, :half_rot], x[:, half_head:half_head + half_rot]
        y[:, :half_rot] = a * c - b * s
        y[:, half_head:half_head + half_rot] = a * s + b * c
    else:
        a, b = x[:, 0:RD:2], x[:, 1:RD:2]
        y[:, 0:RD:2] = a * c - b * s
        y[:, 1:RD:2] = a * s + b * c
    return y

hk = torch.from_numpy(np.asarray(ins["hist_k"], dtype=np.float64))
hv = torch.from_numpy(np.asarray(ins["hist_v"], dtype=np.float64))
Kc = [hk[i] for i in range(pos0)]   # [HKV, D] per absolute position, post-RoPE
Vc = [hv[i] for i in range(pos0)]
xs = torch.from_numpy(np.asarray(ins["x"], dtype=np.float64))
outs = []
for st in range(steps):
    pos = pos0 + st
    x = xs[st]
    xn = norm(x, n_in)
    q = (Wq @ xn).view(H, D)
    k = (Wk @ xn).view(HKV, D)
    v = (Wv @ xn).view(HKV, D)
    if qk_norm:
        q, k = norm(q, qn), norm(k, kn)
    if v_norm:
        v = F.rms_norm(v, (D,), eps=eps)   # weightless
    q, k = rope(q, pos), rope(k, pos)
    Kc.append(k); Vc.append(v)
    lo = max(0, pos + 1 - window) if window > 0 else 0
    Ks = torch.stack(Kc[lo:pos + 1]).permute(1, 0, 2).repeat_interleave(H // HKV, 0)   # [H, S, D]
    Vs = torch.stack(Vc[lo:pos + 1]).permute(1, 0, 2).repeat_interleave(H // HKV, 0)
    if softcap > 0:
        sc = (q.unsqueeze(1) @ Ks.transpose(-1, -2)) * scale
        sc = softcap * torch.tanh(sc / softcap)
        o = (torch.softmax(sc, dim=-1) @ Vs).reshape(-1)
    else:
        o = F.scaled_dot_product_attention(q[None, :, None, :], Ks[None], Vs[None], scale=scale).reshape(-1)
    proj = Wo @ o
    if post_norms:
        proj = norm(proj, pan)
    h1 = x + proj
    hn = norm(h1, n_ffn)
    gate, up = Wg @ hn, Wu @ hn
    act = (F.gelu(gate, approximate="tanh") if geglu else F.silu(gate)) * up
    down = Wd @ act
    if post_norms:
        down = norm(down, pfn)
    h2 = h1 + down
    if out_scale > 0:
        h2 = h2 * out_scale
    outs.append(h2)
protocol.save(y=torch.stack(outs))
`

// layerSpec fully describes one decoder layer; every architecture behaviour is a flag.
type layerSpec struct {
	name                        string
	hidden, inter               int
	nH, nKV, headDim, rotaryDim int // rotaryDim 0 = full head
	theta                       float32
	ropeMode                    gprogram.RoPEMode
	eps                         float32
	normGemma                   bool    // RMSNorm multiplies by (1+w) instead of w
	qkNorm, vNorm, postNorms    bool    // per-head Q/K norm, weightless V norm, sandwich norms
	geglu                       bool    // GeGLU (gelu tanh) instead of SwiGLU
	softcap                     float32 // attention logit softcap, 0 = off
	attnScale                   float32
	window                      int // sliding window / ring length, 0 = global
	maxSeq                      int
	pos0, steps                 int // first token position, tokens decoded
	outScale                    float32
	fmt                         string // "f32" | "q8_0" | "q4_K"
	tol                         float64
}

// plWeights is the device weight pool plus the byte blobs handed to the reference.
type plWeights struct {
	pool  []byte
	off   map[string]uint64
	blobs map[string][]byte
	vecs  map[string][]float32
}

func plAlign(n uint64, a uint64) uint64 { return (n + a - 1) / a * a }

func plF16Bits(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23)&0xff - 127 + 15
	mant := b & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7bff
	}
	h := uint16(exp<<10) | uint16(mant>>13)
	if mant&0x1000 != 0 {
		h++
	}
	return sign | h
}

func plPutHalf(buf []byte, off int, f float32) {
	h := plF16Bits(f)
	buf[off], buf[off+1] = byte(h), byte(h>>8)
}

func plEncodeWeight(fmtName string, rows, cols int, seed int64) []byte {
	std := 1.0 / math.Sqrt(float64(cols))
	switch fmtName {
	case "f32":
		a := float32(math.Sqrt(3) * std)
		return harness.FloatBytes(harness.GenerateRandomFloats(seed, rows*cols, -a, a))
	case "q8_0":
		a := float32(math.Sqrt(3) * std)
		vals := harness.GenerateRandomFloats(seed, rows*cols, -a, a)
		nb := cols / 32
		out := make([]byte, rows*nb*34)
		for r := 0; r < rows; r++ {
			for b := 0; b < nb; b++ {
				blk := vals[r*cols+b*32 : r*cols+b*32+32]
				var amax float32
				for _, v := range blk {
					if av := float32(math.Abs(float64(v))); av > amax {
						amax = av
					}
				}
				d := amax / 127
				o := (r*nb + b) * 34
				plPutHalf(out, o, d)
				for j, v := range blk {
					out[o+2+j] = byte(int8(math.Round(float64(v / d))))
				}
			}
		}
		return out
	case "q4_K":
		// Random packed scales/mins/nibbles with small controlled d/dmin so decoded weights have std ~ std and zero mean.
		ns := cols / 256
		out := make([]byte, rows*ns*144)
		rand.New(rand.NewSource(seed)).Read(out)
		d := float32(std / 249)
		for blk := 0; blk < rows*ns; blk++ {
			plPutHalf(out, blk*144, d)
			plPutHalf(out, blk*144+2, 7.5*d)
		}
		return out
	}
	panic("unknown weight format " + fmtName)
}

type plWeightSpec struct {
	name       string
	rows, cols int
}

func plWeightSpecs(s layerSpec) []plWeightSpec {
	qDim, kvDim := s.nH*s.headDim, s.nKV*s.headDim
	return []plWeightSpec{
		{"wq", qDim, s.hidden}, {"wk", kvDim, s.hidden}, {"wv", kvDim, s.hidden},
		{"wo", s.hidden, qDim},
		{"wgate", s.inter, s.hidden}, {"wup", s.inter, s.hidden}, {"wdown", s.hidden, s.inter},
	}
}

func plBuildWeights(s layerSpec) *plWeights {
	w := &plWeights{off: map[string]uint64{}, blobs: map[string][]byte{}, vecs: map[string][]float32{}}
	put := func(name string, b []byte) {
		o := plAlign(uint64(len(w.pool)), 256)
		w.pool = append(w.pool, make([]byte, o-uint64(len(w.pool)))...)
		w.off[name] = o
		w.pool = append(w.pool, b...)
	}
	vec := func(name string, n int, seed int64) {
		// Gemma stores (gamma-1) so keep it near 0; LLaMA gamma near 1.
		lo, hi := float32(0.8), float32(1.2)
		if s.normGemma {
			lo, hi = -0.2, 0.2
		}
		v := harness.GenerateRandomFloats(seed, n, lo, hi)
		w.vecs[name] = v
		put(name, harness.FloatBytes(v))
	}
	vec("n_in", s.hidden, 9101)
	vec("n_ffn", s.hidden, 9102)
	vec("qn", s.headDim, 9103)
	vec("kn", s.headDim, 9104)
	vec("pan", s.hidden, 9105)
	vec("pfn", s.hidden, 9106)
	for i, ws := range plWeightSpecs(s) {
		b := plEncodeWeight(s.fmt, ws.rows, ws.cols, int64(9200+i))
		w.blobs[ws.name] = b
		put(ws.name, b)
	}
	// tail pad: an over-read by a kernel hits zeros instead of faulting the device
	w.pool = append(w.pool, make([]byte, 4096)...)
	return w
}

type plActLayout struct {
	hid, normIn, q, k, v, attnOut, partials, proj, ffnIn, gate, up, act, down, total uint64
}

func plActOffsets(s layerSpec) plActLayout {
	var o plActLayout
	cur := uint64(0)
	alloc := func(n int) uint64 {
		r := cur
		cur = plAlign(cur+uint64(n), 64)
		return r
	}
	qDim, kvDim := s.nH*s.headDim, s.nKV*s.headDim
	o.hid = alloc(s.hidden)
	o.normIn = alloc(s.hidden)
	o.q = alloc(qDim)
	o.k = alloc(kvDim)
	o.v = alloc(kvDim) // must be > 0: QKVNorm treats a V offset of 0 as "no V norm"
	o.attnOut = alloc(qDim)
	o.partials = alloc(s.nH * 16 * (s.headDim + 2))
	o.proj = alloc(s.hidden)
	o.ffnIn = alloc(s.hidden)
	o.gate = alloc(s.inter)
	o.up = alloc(s.inter)
	o.act = alloc(s.inter)
	o.down = alloc(s.hidden)
	o.total = cur + 1024 // tail pad
	return o
}

func plKVSlots(s layerSpec) int {
	if s.window > 0 {
		return s.window
	}
	return s.maxSeq
}

func plBuildProgram(s layerSpec, w *plWeights, a plActLayout) *gprogram.KernelProgram {
	qDim, kvDim := s.nH*s.headDim, s.nKV*s.headDim
	kPlane := uint64(s.nKV * plKVSlots(s) * s.headDim)
	normType, qkNormType := uint32(1), 1 // 1 = multiply by w
	if s.normGemma {
		normType, qkNormType = 0, 0 // 0 = multiply by 1+w
	}
	ringSlots := 0
	if s.window > 0 {
		ringSlots = s.window
	}
	gemv := func(kb *gprogram.ProgramBuilder, in uint64, name string, out uint64, inDim, outDim int) {
		switch s.fmt {
		case "f32":
			kb.DenseGEMV(in, w.off[name], out, inDim, outDim)
		case "q8_0":
			kb.QuantizedGEMV(in, w.off[name], out, inDim, outDim, gprogram.QUANT_Q_8_0)
		case "q4_K":
			kb.QuantizedGEMV(in, w.off[name], out, inDim, outDim, gprogram.QUANT_Q_4_K)
		default:
			panic("unknown weight format " + s.fmt)
		}
	}

	kb := gprogram.NewProgramBuilder()
	kb.RMSNorm(a.hid, w.off["n_in"], a.normIn, s.hidden, s.eps, normType)
	gemv(kb, a.normIn, "wq", a.q, s.hidden, qDim)
	gemv(kb, a.normIn, "wk", a.k, s.hidden, kvDim)
	gemv(kb, a.normIn, "wv", a.v, s.hidden, kvDim)
	if s.qkNorm {
		vOff := uint64(0)
		if s.vNorm {
			vOff = a.v
		}
		kb.QKVNorm(a.q, a.k, vOff, w.off["qn"], w.off["kn"], s.nH, s.nKV, s.headDim, s.eps, qkNormType)
	}
	kb.RoPEAdvanced(a.q, a.k, s.nH, s.nKV, s.headDim, gprogram.RoPEConfig{
		Mode: s.ropeMode, RotaryDim: s.rotaryDim, ThetaBase: s.theta,
	})
	kb.KVStore(a.k, a.v, 0, kPlane, s.nKV, s.headDim, s.window, s.window > 0)
	kb.FlashAttentionBatchedDecodeSplitRing(a.q, 0, kPlane, a.attnOut, a.partials, 1, s.nH, s.nKV, s.headDim,
		s.attnScale, s.softcap, s.window, ringSlots)
	gemv(kb, a.attnOut, "wo", a.proj, qDim, s.hidden)
	if s.postNorms {
		kb.RMSNorm(a.proj, w.off["pan"], a.proj, s.hidden, s.eps, normType)
	}
	kb.ResidualAdd(a.hid, a.proj, a.hid, s.hidden, 1.0)
	kb.RMSNorm(a.hid, w.off["n_ffn"], a.ffnIn, s.hidden, s.eps, normType)
	gemv(kb, a.ffnIn, "wgate", a.gate, s.hidden, s.inter)
	gemv(kb, a.ffnIn, "wup", a.up, s.hidden, s.inter)
	if s.geglu {
		kb.GeGLU(a.gate, a.up, a.act, s.inter)
	} else {
		kb.SwiGLU(a.gate, a.up, a.act, s.inter)
	}
	gemv(kb, a.act, "wdown", a.down, s.inter, s.hidden)
	if s.postNorms {
		kb.RMSNorm(a.down, w.off["pfn"], a.down, s.hidden, s.eps, normType)
	}
	kb.ResidualAdd(a.hid, a.down, a.hid, s.hidden, 1.0)
	if s.outScale > 0 {
		kb.Scale(a.hid, a.hid, s.hidden, s.outScale)
	}
	prog, err := kb.Build()
	if err != nil {
		panic(err)
	}
	return prog
}

func plRunReference(t *testing.T, s layerSpec, w *plWeights) (y, x, histK, histV []float32) {
	t.Helper()
	env := torchref.Shared(t)
	x = harness.GenerateRandomFloats(9301, s.steps*s.hidden, -1, 1)
	hn := s.pos0 * s.nKV * s.headDim
	histK = harness.GenerateRandomFloats(9302, hn, -1, 1)
	histV = harness.GenerateRandomFloats(9303, hn, -1, 1)
	hkIn, hvIn := histK, histV
	if hn == 0 { // a zero-element file cannot carry a shape; the script slices it away
		hkIn, hvIn = make([]float32, s.nKV*s.headDim), make([]float32, s.nKV*s.headDim)
	}
	histRows := max(1, s.pos0)
	rd := s.rotaryDim
	if rd == 0 {
		rd = s.headDim
	}
	params := map[string]any{
		"fmt": s.fmt, "eps": float64(s.eps), "H": s.nH, "HKV": s.nKV, "D": s.headDim, "RD": rd,
		"hidden": s.hidden, "inter": s.inter, "theta": float64(s.theta), "neox": s.ropeMode == gprogram.RO_PE_NEO_X,
		"gemma_norm": s.normGemma, "qk_norm": s.qkNorm, "v_norm": s.vNorm, "post_norms": s.postNorms,
		"geglu": s.geglu, "softcap": float64(s.softcap), "window": s.window, "scale": float64(s.attnScale),
		"out_scale": float64(s.outScale), "pos0": s.pos0, "steps": s.steps,
	}
	ins := map[string]torchref.Tensor{
		"x":      torchref.T(x, s.steps, s.hidden),
		"hist_k": torchref.T(hkIn, histRows, s.nKV, s.headDim),
		"hist_v": torchref.T(hvIn, histRows, s.nKV, s.headDim),
	}
	for name, v := range w.vecs {
		ins[name] = torchref.T(v, len(v))
	}
	res := env.RunWithBlobs(t, plLayerScript, params, ins, w.blobs)
	out, ok := res["y"]
	require.True(t, ok, "reference output y missing")
	require.Equal(t, s.steps*s.hidden, len(out.Data), "reference output size")
	return out.Data, x, histK, histV
}

func plRunCompiled(t *testing.T, s layerSpec, w *plWeights, x, histK, histV []float32) []float32 {
	t.Helper()
	// Size guards: a spec that does not fit must fail here and not on the device.
	require.LessOrEqual(t, s.pos0+s.steps, s.maxSeq, "positions must fit the KV cache")
	require.Zero(t, s.nH%s.nKV, "GQA ratio")
	require.Zero(t, s.headDim%4, "head dim")

	a := plActOffsets(s)
	bh := harness.NewRaw(t)
	defer bh.Close()

	dW, err := bh.D.Alloc(int64(len(w.pool)))
	require.NoError(t, err)
	defer bh.D.Free(dW)
	require.NoError(t, bh.D.MemcpyH2D(dW, w.pool))

	dAct, err := bh.D.Alloc(int64(a.total) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dAct)
	require.NoError(t, bh.D.MemcpyH2D(dAct, make([]byte, a.total*4)))

	// KV pool: K plane then V plane, heads strided by the slot count (ring length for SWA, maxSeq otherwise).
	slots := plKVSlots(s)
	kPlane := s.nKV * slots * s.headDim
	kv := make([]float32, 2*kPlane+1024)
	for p := 0; p < s.pos0; p++ {
		slot := p
		if s.window > 0 {
			slot = p % s.window
		}
		for h := 0; h < s.nKV; h++ {
			src := (p*s.nKV + h) * s.headDim
			dst := (h*slots + slot) * s.headDim
			copy(kv[dst:dst+s.headDim], histK[src:src+s.headDim])
			copy(kv[kPlane+dst:kPlane+dst+s.headDim], histV[src:src+s.headDim])
		}
	}
	dKV, err := bh.D.Alloc(int64(len(kv)) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dKV)
	require.NoError(t, bh.D.MemcpyH2D(dKV, harness.FloatBytes(kv)))

	state := []uint32{uint32(s.pos0), uint32(s.maxSeq), 0, 1}
	dState, err := bh.D.Alloc(16)
	require.NoError(t, err)
	defer bh.D.Free(dState)
	require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&state[0])), 16)))

	prog := plBuildProgram(s, w, a)
	compiled, err := gcompile.CompileProgram(bh.D, bh.Me.Module(), prog, gcompile.PlannedBuffers{
		ActPool: dAct, Weights: dW, KV: dKV, State: dState,
	})
	require.NoError(t, err)

	got := make([]float32, 0, s.steps*s.hidden)
	for st := 0; st < s.steps; st++ {
		require.NoError(t, bh.D.MemcpyH2D(dAct.Offset(int64(a.hid)*4, int64(s.hidden)*4),
			harness.FloatBytes(x[st*s.hidden:(st+1)*s.hidden])))
		require.NoError(t, compiled.SetTokenPos(uint32(s.pos0+st), uint32(s.maxSeq)))
		require.NoError(t, bh.D.ExecutePlanned(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
		require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(t, bh.D.SynchronizeDevice())
		out := downloadFloatsTB(t, bh.D, dAct.Offset(int64(a.hid)*4, int64(s.hidden)*4), s.hidden)
		require.True(t, allFinite(out), "step %d: compiled layer produced NaN/Inf", st)
		got = append(got, out...)
	}
	return got
}

// plCheck runs the torch reference first (CPU only) and then the compiled layer.
func plCheck(t *testing.T, s layerSpec) {
	t.Helper()
	if s.fmt == "q4_K" {
		require.Zero(t, s.hidden%256, "Q4_K needs K multiple of 256")
		require.Zero(t, (s.nH*s.headDim)%256, "Q4_K needs K multiple of 256")
		require.Zero(t, s.inter%256, "Q4_K needs K multiple of 256")
	} else {
		require.Zero(t, s.hidden%32, "hidden dim must be a block multiple")
	}
	w := plBuildWeights(s)
	ref, x, hk, hv := plRunReference(t, s, w)
	got := plRunCompiled(t, s, w, x, hk, hv)
	require.Equal(t, len(ref), len(got))
	for st := 0; st < s.steps; st++ {
		lo, hi := st*s.hidden, (st+1)*s.hidden
		assertCloseRMS(t, got[lo:hi], ref[lo:hi], s.tol, fmt.Sprintf("%s step %d (pos %d)", s.name, st, s.pos0+st))
	}
}

func plGemma(name string) layerSpec {
	return layerSpec{
		name: name, hidden: 512, inter: 1024, nH: 8, nKV: 2, headDim: 256, theta: 10000,
		ropeMode: gprogram.RO_PE_NEO_X, eps: 1e-6, normGemma: true, qkNorm: true, vNorm: true,
		postNorms: true, geglu: true, attnScale: float32(1 / math.Sqrt(256)), maxSeq: 64,
		pos0: 5, steps: 1, outScale: 0.605469, fmt: "f32", tol: 5e-4,
	}
}

func plLlama(name string) layerSpec {
	return layerSpec{
		name: name, hidden: 576, inter: 1536, nH: 9, nKV: 3, headDim: 64, theta: 100000,
		ropeMode: gprogram.RO_PE_NEO_X, eps: 1e-5, attnScale: float32(1 / math.Sqrt(64)), maxSeq: 64,
		pos0: 33, steps: 1, fmt: "f32", tol: 5e-4,
	}
}

// Row layout q/k/v/out: [token][head][headDim]. Rows outside the query slice stay zero.
const windowedTorchRef = `
import numpy as np, torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
outs = {}
for ci, c in enumerate(p["cases"]):
    n, H, D = int(c["n"]), int(c["heads"]), int(c["hd"])
    qs, qc = int(c["qs"]), int(c["qc"])
    q = torch.tensor(ins["q%d" % ci], dtype=torch.float32).reshape(n, H, D)
    k = torch.tensor(ins["k%d" % ci], dtype=torch.float32).reshape(n, H, D)
    v = torch.tensor(ins["v%d" % ci], dtype=torch.float32).reshape(n, H, D)
    segs = [int(s) for s in c["segs"]]
    out = torch.zeros(n, H, D, dtype=torch.float32)
    for lo, hi in zip(segs[:-1], segs[1:]):
        a, b = max(lo, qs), min(hi, qs + qc)
        if hi <= lo or a >= b:
            continue
        qq = q[a:b].transpose(0, 1)
        kk = k[lo:hi].transpose(0, 1)
        vv = v[lo:hi].transpose(0, 1)
        o = F.scaled_dot_product_attention(qq, kk, vv, scale=float(c["scale"]))
        out[a:b] = o.transpose(0, 1)
    outs["y%d" % ci] = out.reshape(-1)
protocol.save(**outs)
`

func windowedTorchReference(t *testing.T, env *torchref.Env, seed int64, cases []windowedCase) (map[string]torchref.Tensor, [][3][]float32) {
	t.Helper()
	params := make([]map[string]any, len(cases))
	inputs := map[string]torchref.Tensor{}
	qkv := make([][3][]float32, len(cases))
	for i, c := range cases {
		n := c.tokens()
		e := c.heads * c.hd
		q := harness.GenerateRandomFloats(seed+int64(3*i), n*e, -2, 2)
		k := harness.GenerateRandomFloats(seed+int64(3*i)+1, n*e, -1, 1)
		v := harness.GenerateRandomFloats(seed+int64(3*i)+2, n*e, -1, 1)
		qkv[i] = [3][]float32{q, k, v}
		inputs[fmt.Sprintf("q%d", i)] = torchref.T(q, n*e)
		inputs[fmt.Sprintf("k%d", i)] = torchref.T(k, n*e)
		inputs[fmt.Sprintf("v%d", i)] = torchref.T(v, n*e)
		params[i] = map[string]any{"n": n, "heads": c.heads, "hd": c.hd, "qs": c.queryStart,
			"qc": c.queryCount, "segs": c.segs, "scale": float64(c.attnScale())}
	}
	return env.Run(t, windowedTorchRef, map[string]any{"cases": params}, inputs), qkv
}

func runWindowedGPU(t *testing.T, h *harness.Harness, c windowedCase, q, k, v []float32) []float32 {
	t.Helper()
	n := c.tokens()
	e := c.heads * c.hd
	// Size guards: a fixture/kernel size mismatch is a GPU fault (driver-timeout popup).
	require.Len(t, q, n*e)
	require.Len(t, k, n*e)
	require.Len(t, v, n*e)
	require.GreaterOrEqual(t, c.queryStart, 0)
	require.LessOrEqual(t, c.queryStart+c.queryCount, n)
	dQ := h.AllocAndUploadFloats(t, q)
	dK := h.AllocAndUploadFloats(t, k)
	dV := h.AllocAndUploadFloats(t, v)
	dO := h.AllocAndUploadFloats(t, make([]float32, n*e))
	dS := h.AllocAndUploadBytes(t, fixtures.Int32Bytes(c.segs))
	defer func() {
		_ = h.Driver.Free(dQ)
		_ = h.Driver.Free(dK)
		_ = h.Driver.Free(dV)
		_ = h.Driver.Free(dO)
		_ = h.Driver.Free(dS)
	}()
	require.NoError(t, h.MathEng.WindowedAttention(h.Ctx, dQ, dK, dV, dS, dO,
		len(c.segs)-1, n, c.heads, c.hd, c.attnScale(), c.queryStart, c.queryCount))
	h.Synchronize(t)
	return h.DownloadFloats(t, dO, n*e)
}

func assertCloseToRMS(t *testing.T, got, want []float32, qlo, qhi int, relRMS float64, what string) {
	t.Helper()
	require.Len(t, got, len(want), what)
	var ss float64
	for _, x := range want[qlo:qhi] {
		ss += float64(x) * float64(x)
	}
	rms := math.Sqrt(ss / float64(qhi-qlo))
	tol := relRMS*rms + 1e-4
	worst, at := 0.0, 0
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if math.IsNaN(float64(got[i])) {
			d = math.Inf(1)
		}
		if d > worst {
			worst, at = d, i
		}
	}
	assert.LessOrEqualf(t, worst, tol, "%s: worst diff %.3e at %d (got %v want %v), tol %.3e (rms %.3e)",
		what, worst, at, got[at], want[at], tol, rms)
}

func denseAttentionWMMAActive(h *harness.Harness) bool {
	d, ok := h.Driver.(interface{ DenseAttentionWMMA() bool })
	return ok && d.DenseAttentionWMMA()
}

func runWindowedTorchCases(t *testing.T, h *harness.Harness, cases []windowedCase, seed int64, tol func(c windowedCase) (float64, bool)) {
	env := torchref.Shared(t)
	ref, qkv := windowedTorchReference(t, env, seed, cases)
	for i, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			e := c.heads * c.hd
			want := ref[fmt.Sprintf("y%d", i)].Data
			require.Len(t, want, c.tokens()*e)
			got := runWindowedGPU(t, h, c, qkv[i][0], qkv[i][1], qkv[i][2])
			rel, rms := tol(c)
			if rms {
				assertCloseToRMS(t, got, want, c.queryStart*e, (c.queryStart+c.queryCount)*e, rel, "WindowedAttention "+c.name)
			} else {
				assertClose(t, got, want, rel, "WindowedAttention "+c.name)
			}
		})
	}
}

func TestCachedSelfAttentionDev(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name                                   string
		nHeads, headDim, capacity, pos, window int
	}{
		{"FirstPosition", 4, 64, 64, 0, 0},
		{"MidCacheUnbounded", 8, 64, 128, 70, 0},
		{"SlidingWindow", 4, 32, 96, 80, 16},
		{"WindowLargerThanHistory", 2, 64, 64, 9, 32},
		{"LastSlot", 4, 16, 32, 31, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			q := harness.GenerateRandomFloats(2101, tc.nHeads*tc.headDim, -1, 1)
			kC := harness.GenerateRandomFloats(2102, tc.capacity*tc.nHeads*tc.headDim, -1, 1)
			vC := harness.GenerateRandomFloats(2103, tc.capacity*tc.nHeads*tc.headDim, -1, 1)
			scale := float32(1 / math.Sqrt(float64(tc.headDim)))
			state := newStateBlockAt(t, h, tc.pos)
			dQ, dK, dV := h.AllocAndUploadFloats(t, q), h.AllocAndUploadFloats(t, kC), h.AllocAndUploadFloats(t, vC)
			dOut := h.AllocDevice(t, int64(tc.nHeads*tc.headDim*4))
			defer func() {
				for _, p := range []backend.DevicePtr{dQ, dK, dV, dOut} {
					_ = h.Driver.Free(p)
				}
			}()

			require.NoError(t, h.MathEng.CachedSelfAttentionDev(h.Ctx, dQ, dK, dV, dOut, state.Ptr(), tc.nHeads, tc.headDim, tc.capacity, tc.window, scale))
			h.Synchronize(t)

			validLen := tc.pos + 1
			windowStart := 0
			if tc.window > 0 {
				windowStart = max(0, validLen-tc.window)
			}
			want := cachedAttnOracleF64(q, kC, vC, tc.nHeads, tc.headDim, tc.capacity, validLen, windowStart, scale)
			assertCloseF64(t, h.DownloadFloats(t, dOut, tc.nHeads*tc.headDim), want, 1e-4, tc.name)
		})
	}
}

func TestCachedSelfAttentionBatchedDev(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name                                                       string
		nHeads, headDim, capacity, queryStart, numQueries, context int
	}{
		{"FromEmptyCache", 4, 32, 64, 0, 5, 0},
		{"AppendAfterPrefix", 3, 64, 96, 40, 4, 0},
		{"SlidingContext", 2, 32, 128, 60, 6, 16},
		{"SingleQuery", 4, 16, 32, 20, 1, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rowQ := tc.nHeads * tc.headDim
			q := harness.GenerateRandomFloats(2111, tc.numQueries*rowQ, -1, 1)
			kC := harness.GenerateRandomFloats(2112, tc.capacity*rowQ, -1, 1)
			vC := harness.GenerateRandomFloats(2113, tc.capacity*rowQ, -1, 1)
			scale := float32(1 / math.Sqrt(float64(tc.headDim)))
			state := newStateBlockAt(t, h, tc.queryStart)
			dQ, dK, dV := h.AllocAndUploadFloats(t, q), h.AllocAndUploadFloats(t, kC), h.AllocAndUploadFloats(t, vC)
			dOut := h.AllocDevice(t, int64(tc.numQueries*rowQ*4))
			defer func() {
				for _, p := range []backend.DevicePtr{dQ, dK, dV, dOut} {
					_ = h.Driver.Free(p)
				}
			}()

			require.NoError(t, h.MathEng.CachedSelfAttentionBatchedDev(h.Ctx, dQ, dK, dV, dOut, state.Ptr(), tc.nHeads, tc.headDim, tc.capacity, tc.numQueries, tc.context, scale))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.numQueries*rowQ)
			for r := 0; r < tc.numQueries; r++ {
				validLen := tc.queryStart + r + 1
				windowStart := 0
				if tc.context > 0 {
					windowStart = max(0, validLen-tc.context)
				}
				want := cachedAttnOracleF64(q[r*rowQ:(r+1)*rowQ], kC, vC, tc.nHeads, tc.headDim, tc.capacity, validLen, windowStart, scale)
				assertCloseF64(t, got[r*rowQ:(r+1)*rowQ], want, 1e-4, fmt.Sprintf("%s row %d", tc.name, r))
			}
		})
	}
}

func TestWriteRowsDev(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name                          string
		rows, rowElems, capacity, pos int
	}{
		{"SingleRowAtStart", 1, 64, 8, 0},
		{"SeveralRowsMidCache", 4, 96, 16, 5},
		{"RowsFillTail", 3, 300, 10, 7},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			src := harness.GenerateRandomFloats(2121, tc.rows*tc.rowElems, -1, 1)
			sentinel := make([]float32, tc.capacity*tc.rowElems)
			for i := range sentinel {
				sentinel[i] = -7
			}
			state := newStateBlockAt(t, h, tc.pos)
			dSrc, dDst := h.AllocAndUploadFloats(t, src), h.AllocAndUploadFloats(t, sentinel)
			defer func() {
				_ = h.Driver.Free(dSrc)
				_ = h.Driver.Free(dDst)
			}()

			require.NoError(t, h.MathEng.WriteRowsDev(h.Ctx, dSrc, dDst, state.Ptr(), tc.rows, tc.rowElems))
			h.Synchronize(t)

			want := append([]float32(nil), sentinel...)
			copy(want[tc.pos*tc.rowElems:], src)
			assert.Equal(t, want, h.DownloadFloats(t, dDst, len(want)))
		})
	}
}

// newStateBlockAt returns a state block whose token position word is pos, freed at test end.
func newStateBlockAt(t *testing.T, h *harness.Harness, pos int) *backend.StateBlock {
	s, err := backend.NewStateBlock(h.Driver)
	require.NoError(t, err)
	t.Cleanup(s.Free)
	s.Set(backend.StateTokenPos, int32(pos))
	require.NoError(t, s.Upload(h.Ctx.Stream))
	h.Synchronize(t)
	return s
}

type flashQuantCase struct {
	name    string
	s       fixtures.BatchedShape
	pos     []int // per-sequence decode position (T = 1); nil with tree
	tree    bool  // TreeAttention: testTree tiles at bases {900, 600}
	ring    int   // ring length R (0 = linear cache)
	softcap float32
}

func flashQuantCases() []flashQuantCase {
	return []flashQuantCase{
		{name: "SWA_hd256_ragged", s: fixtures.BatchedSWA, pos: []int{900, 37, 600}},
		{name: "Global_hd512_softcap", s: fixtures.BatchedGlobal, pos: []int{1000, 5}, softcap: 30},
		{name: "Ring_hd128_window48", s: fixtures.BatchedShape{Name: "ring_hd128", NHeads: 4, NKVHeads: 1, HeadDim: 128, MaxSeqLen: 1024, WindowSize: 48}, pos: []int{200, 20}, ring: 64},
		{name: "TreeAttention", s: fixtures.BatchedSWA, tree: true},
	}
}

// runFlashDecodeQuantCase runs the quantized partial kernel and the shared merge kernel and compares against attention over the dequantized cache.
func runFlashDecodeQuantCase(t *testing.T, format string, c flashQuantCase) {
	bh := harness.NewRaw(t)
	defer bh.Close()
	s := c.s
	nH, nKV, hd := int(s.NHeads), int(s.NKVHeads), int(s.HeadDim)
	headSlots := int(s.MaxSeqLen)
	if c.ring > 0 {
		headSlots = c.ring
	}
	perSeq := nKV * headSlots * hd
	B, T := len(c.pos), 1
	var bases []int
	var sp []int32
	tokenPos := 0
	if c.tree {
		requireTreeAttention(t, bh)
		B, T = 2, testTree.slots()
		bases = []int{900, 600}
		sp = treeSeqPos(testTree, bases)
		tokenPos = bases[0] + 3
	} else {
		for _, p := range c.pos {
			sp = append(sp, int32(p))
			tokenPos = max(tokenPos, p)
		}
	}
	BT := B * T
	q := randF32(BT*nH*hd, 1, 0.5)
	kvRaw := randF32(2*B*perSeq, 2, 0.5)
	kBytes, kDeq := quantizeKV(format, kvRaw[:B*perSeq])
	vBytes, vDeq := quantizeKV(format, kvRaw[B*perSeq:])
	kv := append(append([]float32(nil), kDeq...), vDeq...)

	dq := bh.AllocFloats(t, q)
	defer bh.D.Free(dq)
	dK, err := bh.D.Alloc(int64(len(kBytes)))
	require.NoError(t, err)
	defer bh.D.Free(dK)
	dV, err := bh.D.Alloc(int64(len(vBytes)))
	require.NoError(t, err)
	defer bh.D.Free(dV)
	require.NoError(t, bh.D.MemcpyH2D(dK, kBytes))
	require.NoError(t, bh.D.MemcpyH2D(dV, vBytes))
	dOut, err := bh.D.Alloc(int64(len(q)) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dOut)
	dScratch, err := bh.D.Alloc(int64(BT) * int64(nH) * 16 * int64(hd+2) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dScratch)
	dSeqPos, err := bh.D.Alloc(int64(len(sp)) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dSeqPos)
	require.NoError(t, bh.D.MemcpyH2D(dSeqPos, i32Bytes(sp)))
	sw := make([]uint32, 16)
	sw[0], sw[1], sw[3], sw[12], sw[13] = uint32(tokenPos), s.MaxSeqLen, uint32(BT), uint32(perSeq), uint32(T)
	if c.tree {
		sw[14] = 1
	}
	dState, err := bh.D.Alloc(64)
	require.NoError(t, err)
	defer bh.D.Free(dState)
	require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&sw[0])), 64)))
	consts := []backend.DevicePtr{
		fixtures.MkC(t, bh, uint32(BT)), fixtures.MkC(t, bh, s.NHeads), fixtures.MkC(t, bh, s.NKVHeads), fixtures.MkC(t, bh, s.HeadDim),
		fixtures.MkC(t, bh, s.WindowSize), fixtures.MkCF(t, bh, 1.0/16.0), fixtures.MkCF(t, bh, c.softcap), fixtures.MkC(t, bh, uint32(c.ring)),
	}
	for _, cb := range consts {
		defer bh.D.Free(cb)
	}
	grid, tg := fixtures.FlashGridTG(bh)
	fnP, err := bh.ICBKernel(backend.FlashDecodePartialQuantKernel(format))
	require.NoError(t, err)
	fnM, err := bh.ICBKernel("flash_decode_merge_kernel")
	require.NoError(t, err)
	icb, err := bh.D.NewPlannedCommandBuffer(2)
	require.NoError(t, err)
	cmd := icb.CommandAtIndex(0)
	cmd.SetComputePipelineState(fnP)
	cmd.SetKernelBuffer(dq, 0, 0)
	cmd.SetKernelBuffer(dK, 0, 1)
	cmd.SetKernelBuffer(dV, 0, 2)
	cmd.SetKernelBuffer(dScratch, 0, 3)
	cmd.SetKernelBuffer(dState, 0, 4)
	for i, cb := range consts {
		cmd.SetKernelBuffer(cb, 0, 5+i)
	}
	cmd.SetKernelBuffer(dSeqPos, 0, 13)
	cmd.ConcurrentDispatchThreadgroups(grid, tg)
	cmd = icb.CommandAtIndex(1)
	cmd.SetComputePipelineState(fnM)
	cmd.SetKernelBuffer(dScratch, 0, 0)
	cmd.SetKernelBuffer(dOut, 0, 1)
	cmd.SetKernelBuffer(dState, 0, 2)
	cmd.SetKernelBuffer(consts[0], 0, 3)
	cmd.SetKernelBuffer(consts[1], 0, 4)
	cmd.SetKernelBuffer(consts[3], 0, 5)
	cmd.SetKernelBuffer(consts[4], 0, 6)
	cmd.ConcurrentDispatchThreadgroups(grid, tg)
	cmd.SetBarrier()
	res := append([]backend.DevicePtr{dq, dK, dV, dOut, dScratch, dSeqPos, dState}, consts...)
	require.NoError(t, bh.D.ExecutePlannedBulk(icb, 2, bh.Ctx.Stream, res))
	require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, bh.D.SynchronizeDevice())
	got := downloadFloatsTB(t, bh.D, dOut, len(q))

	var want []float32
	if c.tree {
		want = hostTreeAttention(s, testTree, bases, q, kv, B)
	} else {
		want = hostFlashDecodeRows(q, kv, c.pos, nH, nKV, hd, headSlots, c.ring, int(s.WindowSize), 1.0/16.0, float64(c.softcap))
	}
	for i := range want {
		assert.InDeltaf(t, want[i], got[i], 2e-4, "elem %d (row %d)", i, i/(nH*hd))
	}
}

// hostFlashDecodeRows is softmax attention of one query row per sequence over its K/V planes (kv = K planes then V planes, perSeq floats each).
func hostFlashDecodeRows(q, kv []float32, pos []int, nH, nKV, hd, headSlots, ring, window int, scale, softcap float64) []float32 {
	B := len(pos)
	perSeq := nKV * headSlots * hd
	out := make([]float32, B*nH*hd)
	for b, p := range pos {
		lo := 0
		if window > 0 && p+1 > window {
			lo = p + 1 - window
		}
		for h := 0; h < nH; h++ {
			kvh := h / (nH / nKV)
			qv := q[(b*nH+h)*hd:]
			sc := make([]float64, p+1-lo)
			mx := math.Inf(-1)
			off := func(s int) int {
				if ring > 0 {
					s %= ring
				}
				return b*perSeq + (kvh*headSlots+s)*hd
			}
			for s := lo; s <= p; s++ {
				var dot float64
				for d := 0; d < hd; d++ {
					dot += float64(qv[d]) * float64(kv[off(s)+d])
				}
				v := dot * scale
				if softcap > 0 {
					v = softcap * math.Tanh(v/softcap)
				}
				sc[s-lo] = v
				mx = math.Max(mx, v)
			}
			var sum float64
			acc := make([]float64, hd)
			for s := lo; s <= p; s++ {
				w := math.Exp(sc[s-lo] - mx)
				sum += w
				for d := 0; d < hd; d++ {
					acc[d] += w * float64(kv[B*perSeq+off(s)+d])
				}
			}
			for d := 0; d < hd; d++ {
				out[(b*nH+h)*hd+d] = float32(acc[d] / sum)
			}
		}
	}
	return out
}

type kvStoreQuantCase struct {
	name     string
	rows     int
	tokenPos int
	flags    uint32  // 1 = ring (window = ring length), 2 = batched decode via seqPos
	T        int     // rows per sequence in batched mode
	seqPos   []int32 // batched mode positions
	window   int
}

func kvStoreQuantCases() []kvStoreQuantCase {
	return []kvStoreQuantCase{
		{name: "SingleToken", rows: 1, tokenPos: 13, T: 1},
		{name: "ConsecutiveRows", rows: 5, tokenPos: 20, T: 1},
		{name: "BatchedDecode", rows: 3, flags: 2, T: 1, seqPos: []int32{7, 63, 0}},
		{name: "BatchedTiles", rows: 4, flags: 2, T: 2, seqPos: []int32{10, 11, 30, 31}},
		{name: "RingBatched", rows: 2, flags: 3, T: 1, seqPos: []int32{37, 5}, window: 16},
	}
}

// runKVStoreQuantCase stores rows of K/V into a zeroed quantized pool and checks every block: written blocks against the host quantizer, all others untouched.
func runKVStoreQuantCase(t *testing.T, format string, c kvStoreQuantCase) {
	bh := harness.NewRaw(t)
	defer bh.Close()
	const nKV, hd, msl = 2, 64, 64
	bb := map[string]int{"q8_0": 36, "q4_1": 24}[format]
	bph := hd / 32
	row := nKV * hd
	headSlots := msl
	if c.flags&1 != 0 && c.window > 0 {
		headSlots = c.window
	}
	perSeq := nKV * headSlots * hd
	nSeq := 1
	if c.flags&2 != 0 {
		nSeq = c.rows / c.T
	}
	planeBytes := nSeq * perSeq / 32 * bb
	kv := randF32(2*c.rows*row, 11, 1)

	act := bh.AllocFloats(t, kv)
	defer bh.D.Free(act)
	pool, err := bh.D.Alloc(int64(2 * planeBytes))
	require.NoError(t, err)
	defer bh.D.Free(pool)
	require.NoError(t, bh.D.MemcpyH2D(pool, make([]byte, 2*planeBytes)))
	sp := c.seqPos
	if sp == nil {
		sp = []int32{0}
	}
	dSeqPos, err := bh.D.Alloc(int64(len(sp)) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dSeqPos)
	require.NoError(t, bh.D.MemcpyH2D(dSeqPos, i32Bytes(sp)))
	st := make([]uint32, 16)
	st[0], st[1], st[3], st[12], st[13] = uint32(c.tokenPos), msl, uint32(c.rows), uint32(perSeq), uint32(c.T)
	dState, err := bh.D.Alloc(64)
	require.NoError(t, err)
	defer bh.D.Free(dState)
	require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
	cN, cHD, cW, cF := fixtures.MkC(t, bh, nKV), fixtures.MkC(t, bh, hd), fixtures.MkC(t, bh, uint32(c.window)), fixtures.MkC(t, bh, c.flags)
	for _, cb := range []backend.DevicePtr{cN, cHD, cW, cF} {
		defer bh.D.Free(cb)
	}

	fn, err := bh.ICBKernel(backend.KVStoreQuantKernel(format))
	require.NoError(t, err)
	icb, err := bh.D.NewPlannedCommandBuffer(1)
	require.NoError(t, err)
	cmd := icb.CommandAtIndex(0)
	cmd.SetComputePipelineState(fn)
	cmd.SetKernelBuffer(act.Offset(0, int64(c.rows*row)*4), 0, 0)
	cmd.SetKernelBuffer(act.Offset(int64(c.rows*row)*4, int64(c.rows*row)*4), 0, 1)
	cmd.SetKernelBuffer(pool.Offset(0, int64(planeBytes)), 0, 2)
	cmd.SetKernelBuffer(pool.Offset(int64(planeBytes), int64(planeBytes)), 0, 3)
	cmd.SetKernelBuffer(dState, 0, 4)
	cmd.SetKernelBuffer(cN, 0, 5)
	cmd.SetKernelBuffer(cHD, 0, 6)
	cmd.SetKernelBuffer(cW, 0, 7)
	cmd.SetKernelBuffer(cF, 0, 8)
	cmd.SetKernelBuffer(dSeqPos, 0, 9)
	cmd.ConcurrentDispatchThreadgroups([3]uint32{uint32(nKV * bph), 16, 1}, [3]uint32{32, 1, 1})
	res := []backend.DevicePtr{act, pool, dState, cN, cHD, cW, cF, dSeqPos}
	require.NoError(t, bh.D.ExecutePlannedBulk(icb, 1, bh.Ctx.Stream, res))
	require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, bh.D.SynchronizeDevice())
	got := make([]byte, 2*planeBytes)
	require.NoError(t, bh.D.MemcpyD2H(got, pool))

	written := map[int]bool{}
	for r := 0; r < c.rows; r++ {
		seq, pos := 0, c.tokenPos+r
		if c.flags&2 != 0 {
			seq, pos = r/c.T, int(c.seqPos[r])
		}
		slot := pos
		if c.flags&1 != 0 && c.window > 0 {
			slot = pos % c.window
		}
		for plane := 0; plane < 2; plane++ {
			for h := 0; h < nKV; h++ {
				for blk := 0; blk < bph; blk++ {
					src := kv[plane*c.rows*row+r*row+h*hd+blk*32:][:32]
					wantBytes, wantDeq := quantizeKV(format, src)
					o := plane*planeBytes + (seq*perSeq/32+(h*headSlots+slot)*bph+blk)*bb
					written[o] = true
					step := float64(math.Float32frombits(binary.LittleEndian.Uint32(wantBytes)))
					gotStep := float64(math.Float32frombits(binary.LittleEndian.Uint32(got[o:])))
					assert.InDeltaf(t, step, gotStep, 1e-6*step+1e-12, "row %d plane %d head %d block %d scale", r, plane, h, blk)
					gotDeq := dequantKV(format, got[o:o+bb])
					for i := range wantDeq {
						assert.InDeltaf(t, wantDeq[i], gotDeq[i], 1.01*step+1e-6, "row %d plane %d head %d block %d elem %d", r, plane, h, blk, i)
					}
				}
			}
		}
	}
	zero := make([]byte, bb)
	for o := 0; o < 2*planeBytes; o += bb {
		if !written[o] {
			assert.Equalf(t, zero, got[o:o+bb], "unwritten block at byte %d changed", o)
		}
	}
}
