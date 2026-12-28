package shaders

import (
	"fmt"
	"math"
	"testing"
	"time"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRoPEInterleaved(t *testing.T) {
	t.Run("RoPEInterleaved_MatchesPocketTTS", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			nHeads  = 4
			headDim = 8
			pos     = 37
			theta   = float32(10000)
		)
		q := seqTTS(nHeads*headDim, 21)
		k := seqTTS(nHeads*headDim, 22)
		wantQ := []float32{
			-1.31973517, -0.215551019, 0.292586267, 1.715626, 0.777278781, 1.51196611, 0.953860998, 0.878743291,
			0.894332528, -0.0240316987, -0.20754312, -0.449702114, 0.125036597, 0.0331744552, -0.145937845, -0.305607647,
			-0.715898514, -0.163318485, 0.156187296, 1.12508202, -0.527205586, -1.44561732, -1.34614229, 1.22246933,
			1.49816918, 0.0282008052, -0.343942046, -1.04024613, 0.369627416, 0.587721348, 0.266486734, 0.138523996,
		}
		wantK := []float32{
			0.894332528, -0.0240316987, -0.20754312, -0.449702114, 0.125036597, 0.0331744552, -0.145937845, -0.305607647,
			-0.715898514, -0.163318485, 0.156187296, 1.12508202, -0.527205586, -1.44561732, -1.34614229, 1.22246933,
			1.49816918, 0.0282008052, -0.343942046, -1.04024613, 0.369627416, 0.587721348, 0.266486734, 0.138523996,
			-0.11206191, -0.111085951, 0.0197883993, 0.534538031, -0.282614738, -0.891070366, -0.833312094, -1.04582691,
		}

		dQ := h.AllocAndUploadFloats(t, q)
		defer h.Driver.Free(dQ)
		dK := h.AllocAndUploadFloats(t, k)
		defer h.Driver.Free(dK)

		require.NoError(t, h.MathEng.RoPEInterleaved(h.Ctx, dQ, dK, nHeads, nHeads, headDim, pos, theta))
		h.Synchronize(t)

		assertCloseF32(t, h.DownloadFloats(t, dQ, len(q)), wantQ, 1e-5, "rope q")
		assertCloseF32(t, h.DownloadFloats(t, dK, len(k)), wantK, 1e-5, "rope k")
	})

	t.Run("RoPEInterleaved_MatchesReferenceRotation", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			numHeads   = 4
			numKVHeads = 2
			headDim    = 16
			pos        = 7
			theta      = float32(10000.0)
		)
		qTotal := numHeads * headDim
		kTotal := numKVHeads * headDim
		q := harness.GenerateRandomFloats(4701, qTotal, -2.0, 2.0)
		k := harness.GenerateRandomFloats(4702, kTotal, -2.0, 2.0)

		pyScript := fmt.Sprintf(`
import math

numHeads, numKVHeads, headDim, pos, theta = %d, %d, %d, %d, %f
half = headDim // 2

def rotate(x, nHeads):
    x = x.reshape(nHeads, headDim).clone()
    for hh in range(nHeads):
        for i in range(half):
            freq = pos / (theta ** (2 * i / headDim))
            c, s = math.cos(freq), math.sin(freq)
            x0, x1 = x[hh, 2 * i].item(), x[hh, 2 * i + 1].item()
            x[hh, 2 * i] = x0 * c - x1 * s
            x[hh, 2 * i + 1] = x0 * s + x1 * c
    return x

qr = rotate(q_in, numHeads)
kr = rotate(k_in, numKVHeads)
result = torch.cat([qr.reshape(-1), kr.reshape(-1)]).numpy()
`, numHeads, numKVHeads, headDim, pos, theta)

		want := harness.RunPyTorchReference(t, pyScript, map[string]any{"q_in": q, "k_in": k})
		if len(want) != qTotal+kTotal {
			require.Failf(t, "failed", "reference output length = %d, want %d", len(want), qTotal+kTotal)
		}
		wantQ, wantK := want[:qTotal], want[qTotal:]

		dQ := h.AllocAndUploadFloats(t, q)
		defer func() { _ = h.Driver.Free(dQ) }()
		dK := h.AllocAndUploadFloats(t, k)
		defer func() { _ = h.Driver.Free(dK) }()

		if err := h.MathEng.RoPEInterleaved(h.Ctx, dQ, dK, numHeads, numKVHeads, headDim, pos, theta); err != nil {
			require.Failf(t, "failed", "RoPEInterleaved: %v", err)
		}
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, dQ, qTotal)
		gotK := h.DownloadFloats(t, dK, kTotal)
		harness.AssertCosineSimilarity(t, gotQ, wantQ, harness.DefaultCosineSimilarity)
		harness.AssertCosineSimilarity(t, gotK, wantK, harness.DefaultCosineSimilarity)
		for i := range gotQ {
			if diff := abs64(float64(gotQ[i]) - float64(wantQ[i])); diff > 1e-4 {
				assert.Failf(t, "failed", "Q drift at index %d: got %v want %v (diff %v)", i, gotQ[i], wantQ[i], diff)
			}
		}
		for i := range gotK {
			if diff := abs64(float64(gotK[i]) - float64(wantK[i])); diff > 1e-4 {
				assert.Failf(t, "failed", "K drift at index %d: got %v want %v (diff %v)", i, gotK[i], wantK[i], diff)
			}
		}
	})

	t.Run("TorchRoPEInterleavedEager", func(t *testing.T) {
		env := torchref.Shared(t)

		t.Run("single", func(t *testing.T) {
			for i, c := range []struct {
				name     string
				H, KV, D int
				pos      int
				base     float32
			}{
				{"h4_kv2_d16_pos7", 4, 2, 16, 7, 10000},
				{"h8_kv2_d64_pos100", 8, 2, 64, 100, 10000},
				{"h2_kv2_d128_pos0_theta1e6", 2, 2, 128, 0, 1000000},
			} {
				t.Run(c.name, func(t *testing.T) {
					h := harness.New(t)
					defer h.Close()
					q := harness.GenerateRandomFloats(int64(8431+i), c.H*c.D, -2, 2)
					k := harness.GenerateRandomFloats(int64(8441+i), c.KV*c.D, -2, 2)
					wantQ, wantK := ropeTorchRef(t, env, 1, c.H, c.KV, c.D, c.D, c.base, false, []int{c.pos}, q, k)

					dQ := h.AllocAndUploadFloats(t, q)
					defer func() { _ = h.Driver.Free(dQ) }()
					dK := h.AllocAndUploadFloats(t, k)
					defer func() { _ = h.Driver.Free(dK) }()
					require.NoError(t, h.MathEng.RoPEInterleaved(h.Ctx, dQ, dK, c.H, c.KV, c.D, c.pos, c.base))
					h.Synchronize(t)
					assertClose(t, h.DownloadFloats(t, dQ, len(q)), wantQ, 1e-4, "Q")
					assertClose(t, h.DownloadFloats(t, dK, len(k)), wantK, 1e-4, "K")
				})
			}
		})

		t.Run("batched", func(t *testing.T) {
			for _, c := range []struct {
				name        string
				rows, H, KV int
				D, startPos int
				base        float32
			}{
				{"rows1_h4_kv2_d16", 1, 4, 2, 16, 5, 10000},
				{"rows4_h3_kv3_d8", 4, 3, 3, 8, 5, 10000},
				{"rows16_h8_kv2_d64", 16, 8, 2, 64, 0, 10000},
				{"rows17_h8_kv2_d64_start31", 17, 8, 2, 64, 31, 10000},
				{"rows9_h4_kv1_d128_theta1e6", 9, 4, 1, 128, 150, 1000000},
			} {
				t.Run(c.name, func(t *testing.T) {
					h := harness.New(t)
					defer h.Close()
					q := harness.GenerateRandomFloats(8451, c.rows*c.H*c.D, -2, 2)
					k := harness.GenerateRandomFloats(8452, c.rows*c.KV*c.D, -2, 2)
					positions := make([]int, c.rows)
					for r := range positions {
						positions[r] = c.startPos + r
					}
					wantQ, wantK := ropeTorchRef(t, env, c.rows, c.H, c.KV, c.D, c.D, c.base, false, positions, q, k)

					dQ := h.AllocAndUploadFloats(t, q)
					defer func() { _ = h.Driver.Free(dQ) }()
					dK := h.AllocAndUploadFloats(t, k)
					defer func() { _ = h.Driver.Free(dK) }()
					require.NoError(t, h.MathEng.RoPEInterleavedBatched(h.Ctx, dQ, dK, c.rows, c.H, c.KV, c.D, c.startPos, c.base))
					h.Synchronize(t)
					assertClose(t, h.DownloadFloats(t, dQ, len(q)), wantQ, 1e-4, "Q")
					assertClose(t, h.DownloadFloats(t, dK, len(k)), wantK, 1e-4, "K")
				})
			}
		})
	})
}

func TestRoPEInterleavedBatched(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("RoPEInterleavedBatched_MatchesSingle", func(t *testing.T) {
		const (
			nHeads   = 16
			headDim  = 64
			numRows  = 9
			startPos = 76
			theta    = float32(10000)
		)
		rowFloats := nHeads * headDim
		q := harness.GenerateRandomFloats(1400, numRows*rowFloats, -1, 1)
		k := harness.GenerateRandomFloats(1500, numRows*rowFloats, -1, 1)

		dQ := h.AllocAndUploadFloats(t, q)
		defer h.Driver.Free(dQ)
		dK := h.AllocAndUploadFloats(t, k)
		defer h.Driver.Free(dK)
		require.NoError(t, h.MathEng.RoPEInterleavedBatched(h.Ctx, dQ, dK, numRows, nHeads, nHeads, headDim, startPos, theta))
		h.Synchronize(t)
		gotQ := h.DownloadFloats(t, dQ, numRows*rowFloats)
		gotK := h.DownloadFloats(t, dK, numRows*rowFloats)

		for r := 0; r < numRows; r++ {
			dq := h.AllocAndUploadFloats(t, q[r*rowFloats:(r+1)*rowFloats])
			dk := h.AllocAndUploadFloats(t, k[r*rowFloats:(r+1)*rowFloats])
			require.NoError(t, h.MathEng.RoPEInterleaved(h.Ctx, dq, dk, nHeads, nHeads, headDim, startPos+r, theta))
			h.Synchronize(t)
			assertCloseF32(t, gotQ[r*rowFloats:(r+1)*rowFloats], h.DownloadFloats(t, dq, rowFloats), 1e-6, "rope batched q row "+itoaTTS(r))
			assertCloseF32(t, gotK[r*rowFloats:(r+1)*rowFloats], h.DownloadFloats(t, dk, rowFloats), 1e-6, "rope batched k row "+itoaTTS(r))
			h.Driver.Free(dq)
			h.Driver.Free(dk)
		}
	})

	t.Run("RoPEInterleavedBatched_RowRAtStartPosPlusR", func(t *testing.T) {
		const (
			numRows    = 4
			numHeads   = 3
			numKVHeads = 3
			headDim    = 8
			startPos   = 5
			theta      = float32(10000.0)
		)
		qTotal := numRows * numHeads * headDim
		kTotal := numRows * numKVHeads * headDim
		q := harness.GenerateRandomFloats(4801, qTotal, -2.0, 2.0)
		k := harness.GenerateRandomFloats(4802, kTotal, -2.0, 2.0)

		dQRef := h.AllocAndUploadFloats(t, q)
		defer func() { _ = h.Driver.Free(dQRef) }()
		dKRef := h.AllocAndUploadFloats(t, k)
		defer func() { _ = h.Driver.Free(dKRef) }()
		for r := 0; r < numRows; r++ {
			qRow := dQRef.Offset(int64(r*numHeads*headDim)*4, int64(numHeads*headDim)*4)
			kRow := dKRef.Offset(int64(r*numKVHeads*headDim)*4, int64(numKVHeads*headDim)*4)
			if err := h.MathEng.RoPEInterleaved(h.Ctx, qRow, kRow, numHeads, numKVHeads, headDim, startPos+r, theta); err != nil {
				require.Failf(t, "failed", "reference RoPEInterleaved row %d: %v", r, err)
			}
		}
		h.Synchronize(t)
		wantQ := h.DownloadFloats(t, dQRef, qTotal)
		wantK := h.DownloadFloats(t, dKRef, kTotal)

		dQ := h.AllocAndUploadFloats(t, q)
		defer func() { _ = h.Driver.Free(dQ) }()
		dK := h.AllocAndUploadFloats(t, k)
		defer func() { _ = h.Driver.Free(dK) }()

		if err := h.MathEng.RoPEInterleavedBatched(h.Ctx, dQ, dK, numRows, numHeads, numKVHeads, headDim, startPos, theta); err != nil {
			require.Failf(t, "failed", "RoPEInterleavedBatched: %v", err)
		}
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, dQ, qTotal)
		gotK := h.DownloadFloats(t, dK, kTotal)
		for i := range gotQ {
			if diff := abs64(float64(gotQ[i]) - float64(wantQ[i])); diff > 1e-5 {
				assert.Failf(t, "failed", "Q drift at index %d: got %v want %v (diff %v)", i, gotQ[i], wantQ[i], diff)
			}
		}
		for i := range gotK {
			if diff := abs64(float64(gotK[i]) - float64(wantK[i])); diff > 1e-5 {
				assert.Failf(t, "failed", "K drift at index %d: got %v want %v (diff %v)", i, gotK[i], wantK[i], diff)
			}
		}
	})
}

func TestGemma4VisionRoPE(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("Gemma4VisionRoPE_MatchesReferenceAxialRotation", func(t *testing.T) {
		const (
			seqLen  = 5
			nHeads  = 3
			headDim = 16
			theta   = float32(10000.0)
		)
		xPos := []int32{0, 1, 1, 2, 3}
		yPos := []int32{0, 0, 1, 1, 2}

		total := seqLen * nHeads * headDim
		q := harness.GenerateRandomFloats(5101, total, -2.0, 2.0)
		k := harness.GenerateRandomFloats(5102, total, -2.0, 2.0)

		pyScript := fmt.Sprintf(`
import math

seqLen, nHeads, headDim, theta = %d, %d, %d, %f
half = headDim // 2
quarter = half // 2

def rotate(x, xp, yp):
    x = x.reshape(seqLen, nHeads, headDim).clone()
    for tok in range(seqLen):
        for hh in range(nHeads):
            for m in range(quarter):
                invFreq = 1.0 / (theta ** (2 * m / half))
                ax = xp[tok] * invFreq
                ay = yp[tok] * invFreq
                cx, sx = math.cos(ax), math.sin(ax)
                cy, sy = math.cos(ay), math.sin(ay)

                q1, q2 = x[tok, hh, m].item(), x[tok, hh, quarter + m].item()
                x[tok, hh, m] = q1 * cx - q2 * sx
                x[tok, hh, quarter + m] = q2 * cx + q1 * sx

                q3, q4 = x[tok, hh, half + m].item(), x[tok, hh, half + quarter + m].item()
                x[tok, hh, half + m] = q3 * cy - q4 * sy
                x[tok, hh, half + quarter + m] = q4 * cy + q3 * sy
    return x

qr = rotate(q_in, x_pos, y_pos)
kr = rotate(k_in, x_pos, y_pos)
result = torch.cat([qr.reshape(-1), kr.reshape(-1)]).numpy()
`, seqLen, nHeads, headDim, theta)

		want := harness.RunPyTorchReference(t, pyScript, map[string]any{
			"q_in": q, "k_in": k, "x_pos": xPos, "y_pos": yPos,
		})
		if len(want) != 2*total {
			require.Failf(t, "failed", "reference output length = %d, want %d", len(want), 2*total)
		}
		wantQ, wantK := want[:total], want[total:]

		dQ := h.AllocAndUploadFloats(t, q)
		defer func() { _ = h.Driver.Free(dQ) }()
		dK := h.AllocAndUploadFloats(t, k)
		defer func() { _ = h.Driver.Free(dK) }()
		dXPos := h.AllocAndUploadBytes(t, int32SliceToBytes(xPos))
		defer func() { _ = h.Driver.Free(dXPos) }()
		dYPos := h.AllocAndUploadBytes(t, int32SliceToBytes(yPos))
		defer func() { _ = h.Driver.Free(dYPos) }()

		if err := h.MathEng.Gemma4VisionRoPE(h.Ctx, dQ, dK, dXPos, dYPos, seqLen, nHeads, headDim, theta); err != nil {
			require.Failf(t, "failed", "Gemma4VisionRoPE: %v", err)
		}
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, dQ, total)
		gotK := h.DownloadFloats(t, dK, total)
		harness.AssertCosineSimilarity(t, gotQ, wantQ, harness.DefaultCosineSimilarity)
		harness.AssertCosineSimilarity(t, gotK, wantK, harness.DefaultCosineSimilarity)
		for i := 0; i < total; i++ {
			if diff := abs64(float64(gotQ[i]) - float64(wantQ[i])); diff > 1e-4 {
				assert.Failf(t, "failed", "Q drift at index %d: got %v want %v (diff %v)", i, gotQ[i], wantQ[i], diff)
			}
			if diff := abs64(float64(gotK[i]) - float64(wantK[i])); diff > 1e-4 {
				assert.Failf(t, "failed", "K drift at index %d: got %v want %v (diff %v)", i, gotK[i], wantK[i], diff)
			}
		}
	})
}

func TestMRoPERotate(t *testing.T) {
	t.Run("ICBCompiler_MRoPERotate_MatchesTransformers", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			headDim  = 16
			nHeads   = 4
			nKVHeads = 2
			seqLen   = 6
			sec0     = 2
			sec1     = 3

			theta = float32(1_000_000.0)
		)

		tPos := []int32{0, 1, 2, 2, 2, 3}
		hPos := []int32{0, 1, 5, 5, 6, 2}
		wPos := []int32{0, 1, 7, 8, 7, 4}

		totalQ := nHeads * headDim * seqLen
		totalK := nKVHeads * headDim * seqLen
		inQ := harness.GenerateRandomFloats(51001, totalQ, -2.0, 2.0)
		inK := harness.GenerateRandomFloats(51002, totalK, -2.0, 2.0)

		pyScript := fmt.Sprintf(`
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

head_dim, n_heads, n_kv_heads, seq_len = %d, %d, %d, %d
mrope_section = [%d, %d, %d]
theta = %f

position_ids = torch.stack([t_pos.long(), h_pos.long(), w_pos.long()], dim=0).unsqueeze(1)  # (3,1,seq_len)
inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
inv_freq_expanded = inv_freq[None, None, :, None].float().expand(3, 1, -1, 1)
position_ids_expanded = position_ids[:, :, None, :].float()
freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
emb = torch.cat((freqs, freqs), dim=-1)
cos = emb.cos()
sin = emb.sin()

# q_in/k_in arrive token-major [seq,heads,dim] (this codebase's own layout);
# apply_multimodal_rotary_pos_emb wants head-major [1,heads,seq,dim].
q = q_in.view(seq_len, n_heads, head_dim).permute(1, 0, 2).unsqueeze(0).contiguous()
k = k_in.view(seq_len, n_kv_heads, head_dim).permute(1, 0, 2).unsqueeze(0).contiguous()
q_out, k_out = apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1)

# back to token-major for comparison against the Go/Metal kernel's own layout.
q_out = q_out.squeeze(0).permute(1, 0, 2).contiguous()
k_out = k_out.squeeze(0).permute(1, 0, 2).contiguous()

result = torch.cat([q_out.reshape(-1), k_out.reshape(-1)]).numpy()
`, headDim, nHeads, nKVHeads, seqLen, sec0, sec1, headDim/2-sec0-sec1, theta)

		refOut := harness.RunPyTorchReferenceWithTimeout(t, pyScript, map[string]any{
			"q_in": inQ, "k_in": inK, "t_pos": tPos, "h_pos": hPos, "w_pos": wPos,
		}, 30*time.Second)
		require.Len(t, refOut, totalQ+totalK)
		wantQ, wantK := refOut[:totalQ], refOut[totalQ:]

		actBuf, err := h.Driver.Alloc(int64(totalQ+totalK) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		uploadF := func(off uint64, data []float32) {
			require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4), unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
		}
		uploadF(0, inQ)
		uploadF(uint64(totalQ), inK)

		positions := make([]int32, 0, 3*seqLen)
		positions = append(positions, tPos...)
		positions = append(positions, hPos...)
		positions = append(positions, wPos...)
		dPositions := h.AllocAndUploadBytes(t, int32SliceToBytes(positions))
		defer func() { _ = h.Driver.Free(dPositions) }()

		stateBuf, err := h.Driver.Alloc(64)
		require.NoError(t, err)
		defer h.Driver.Free(stateBuf)

		kb := gprogram.NewProgramBuilder()
		kb.MRoPE(0, uint64(totalQ), nHeads, nKVHeads, headDim, seqLen, [2]int{sec0, sec1}, theta, gprogram.RO_PE_NEO_X)
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, State: stateBuf, MRoPEPositions: dPositions,
		})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, actBuf.Offset(0, int64(totalQ)*4), totalQ)
		gotK := h.DownloadFloats(t, actBuf.Offset(int64(totalQ)*4, int64(totalK)*4), totalK)

		harness.AssertCosineSimilarity(t, gotQ, wantQ, harness.DefaultCosineSimilarity)
		harness.AssertCosineSimilarity(t, gotK, wantK, harness.DefaultCosineSimilarity)
		for i := range wantQ {
			assert.InDelta(t, wantQ[i], gotQ[i], 1e-4, "Q[%d]", i)
		}
		for i := range wantK {
			assert.InDelta(t, wantK[i], gotK[i], 1e-4, "K[%d]", i)
		}
	})

	t.Run("ICBCompiler_MRoPERotate_TextOnlyMatchesPlainRoPE", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			headDim  = 32
			nHeads   = 2
			nKVHeads = 2
			seqLen   = 5
			sec0     = 4
			sec1     = 6
			theta    = float32(10000.0)
		)
		positions := []int32{0, 3, 7, 12, 20}

		totalQ := nHeads * headDim * seqLen
		totalK := nKVHeads * headDim * seqLen
		inQ := harness.GenerateRandomFloats(51101, totalQ, -1.5, 1.5)
		inK := harness.GenerateRandomFloats(51102, totalK, -1.5, 1.5)

		wantQ := append([]float32(nil), inQ...)
		for tok, pos := range positions {
			for hd := 0; hd < nHeads; hd++ {
				off := (tok*nHeads + hd) * headDim
				ropeNeoxRef(wantQ[off:off+headDim], headDim, headDim, int(pos), float64(theta))
			}
		}
		wantK := append([]float32(nil), inK...)
		for tok, pos := range positions {
			for hd := 0; hd < nKVHeads; hd++ {
				off := (tok*nKVHeads + hd) * headDim
				ropeNeoxRef(wantK[off:off+headDim], headDim, headDim, int(pos), float64(theta))
			}
		}

		actBuf, err := h.Driver.Alloc(int64(totalQ+totalK) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		uploadF := func(off uint64, data []float32) {
			require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4), unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
		}
		uploadF(0, inQ)
		uploadF(uint64(totalQ), inK)

		mropePositions := make([]int32, 0, 3*seqLen)
		mropePositions = append(mropePositions, positions...)
		mropePositions = append(mropePositions, positions...)
		mropePositions = append(mropePositions, positions...)
		dPositions := h.AllocAndUploadBytes(t, int32SliceToBytes(mropePositions))
		defer func() { _ = h.Driver.Free(dPositions) }()

		stateBuf, err := h.Driver.Alloc(64)
		require.NoError(t, err)
		defer h.Driver.Free(stateBuf)

		kb := gprogram.NewProgramBuilder()
		kb.MRoPE(0, uint64(totalQ), nHeads, nKVHeads, headDim, seqLen, [2]int{sec0, sec1}, theta, gprogram.RO_PE_NEO_X)
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, State: stateBuf, MRoPEPositions: dPositions,
		})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, actBuf.Offset(0, int64(totalQ)*4), totalQ)
		gotK := h.DownloadFloats(t, actBuf.Offset(int64(totalQ)*4, int64(totalK)*4), totalK)

		harness.AssertCosineSimilarity(t, gotQ, wantQ, harness.DefaultCosineSimilarity)
		harness.AssertCosineSimilarity(t, gotK, wantK, harness.DefaultCosineSimilarity)
		for i := range wantQ {
			assert.InDelta(t, wantQ[i], gotQ[i], 1e-3, "Q[%d]", i)
		}
		for i := range wantK {
			assert.InDelta(t, wantK[i], gotK[i], 1e-3, "K[%d]", i)
		}
	})

	t.Run("ICBCompiler_MRoPERotate_InterleavedMode_TextOnlyMatchesPlainRoPE", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			headDim  = 32
			nHeads   = 2
			nKVHeads = 2
			seqLen   = 5
			sec0     = 4
			sec1     = 6
			theta    = float32(1_000_000.0)
		)
		positions := []int32{0, 3, 7, 12, 20}

		totalQ := nHeads * headDim * seqLen
		totalK := nKVHeads * headDim * seqLen
		inQ := harness.GenerateRandomFloats(51201, totalQ, -1.5, 1.5)
		inK := harness.GenerateRandomFloats(51202, totalK, -1.5, 1.5)

		wantQ := append([]float32(nil), inQ...)
		for tok, pos := range positions {
			for hd := 0; hd < nHeads; hd++ {
				off := (tok*nHeads + hd) * headDim
				ropeInterleavedRef(wantQ[off:off+headDim], headDim, int(pos), float64(theta))
			}
		}
		wantK := append([]float32(nil), inK...)
		for tok, pos := range positions {
			for hd := 0; hd < nKVHeads; hd++ {
				off := (tok*nKVHeads + hd) * headDim
				ropeInterleavedRef(wantK[off:off+headDim], headDim, int(pos), float64(theta))
			}
		}

		actBuf, err := h.Driver.Alloc(int64(totalQ+totalK) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		uploadF := func(off uint64, data []float32) {
			require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4), unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
		}
		uploadF(0, inQ)
		uploadF(uint64(totalQ), inK)

		mropePositions := make([]int32, 0, 3*seqLen)
		mropePositions = append(mropePositions, positions...)
		mropePositions = append(mropePositions, positions...)
		mropePositions = append(mropePositions, positions...)
		dPositions := h.AllocAndUploadBytes(t, int32SliceToBytes(mropePositions))
		defer func() { _ = h.Driver.Free(dPositions) }()

		stateBuf, err := h.Driver.Alloc(64)
		require.NoError(t, err)
		defer h.Driver.Free(stateBuf)

		kb := gprogram.NewProgramBuilder()
		kb.MRoPE(0, uint64(totalQ), nHeads, nKVHeads, headDim, seqLen, [2]int{sec0, sec1}, theta, gprogram.RO_PE_INTERLEAVED)
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, State: stateBuf, MRoPEPositions: dPositions,
		})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, actBuf.Offset(0, int64(totalQ)*4), totalQ)
		gotK := h.DownloadFloats(t, actBuf.Offset(int64(totalQ)*4, int64(totalK)*4), totalK)

		harness.AssertCosineSimilarity(t, gotQ, wantQ, harness.DefaultCosineSimilarity)
		harness.AssertCosineSimilarity(t, gotK, wantK, harness.DefaultCosineSimilarity)
		for i := range wantQ {
			assert.InDelta(t, wantQ[i], gotQ[i], 1e-3, "Q[%d]", i)
		}
		for i := range wantK {
			assert.InDelta(t, wantK[i], gotK[i], 1e-3, "K[%d]", i)
		}
	})

	t.Run("ICBCompiler_MRoPERotate_InterleavedMode_NonDegenerate", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			headDim  = 16
			nHeads   = 4
			nKVHeads = 2
			seqLen   = 6
			sec0     = 2
			sec1     = 3
			theta    = float32(1_000_000.0)
		)
		tPos := []int32{0, 1, 2, 2, 2, 3}
		hPos := []int32{0, 1, 5, 5, 6, 2}
		wPos := []int32{0, 1, 7, 8, 7, 4}

		totalQ := nHeads * headDim * seqLen
		totalK := nKVHeads * headDim * seqLen
		inQ := harness.GenerateRandomFloats(51301, totalQ, -2.0, 2.0)
		inK := harness.GenerateRandomFloats(51302, totalK, -2.0, 2.0)

		wantQ := append([]float32(nil), inQ...)
		for tok := 0; tok < seqLen; tok++ {
			for hd := 0; hd < nHeads; hd++ {
				off := (tok*nHeads + hd) * headDim
				mropeInterleavedRefSectioned(wantQ[off:off+headDim], headDim, sec0, sec1, tPos[tok], hPos[tok], wPos[tok], float64(theta))
			}
		}
		wantK := append([]float32(nil), inK...)
		for tok := 0; tok < seqLen; tok++ {
			for hd := 0; hd < nKVHeads; hd++ {
				off := (tok*nKVHeads + hd) * headDim
				mropeInterleavedRefSectioned(wantK[off:off+headDim], headDim, sec0, sec1, tPos[tok], hPos[tok], wPos[tok], float64(theta))
			}
		}

		actBuf, err := h.Driver.Alloc(int64(totalQ+totalK) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		uploadF := func(off uint64, data []float32) {
			require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4), unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
		}
		uploadF(0, inQ)
		uploadF(uint64(totalQ), inK)

		positions := make([]int32, 0, 3*seqLen)
		positions = append(positions, tPos...)
		positions = append(positions, hPos...)
		positions = append(positions, wPos...)
		dPositions := h.AllocAndUploadBytes(t, int32SliceToBytes(positions))
		defer func() { _ = h.Driver.Free(dPositions) }()

		stateBuf, err := h.Driver.Alloc(64)
		require.NoError(t, err)
		defer h.Driver.Free(stateBuf)

		kb := gprogram.NewProgramBuilder()
		kb.MRoPE(0, uint64(totalQ), nHeads, nKVHeads, headDim, seqLen, [2]int{sec0, sec1}, theta, gprogram.RO_PE_INTERLEAVED)
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, State: stateBuf, MRoPEPositions: dPositions,
		})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, actBuf.Offset(0, int64(totalQ)*4), totalQ)
		gotK := h.DownloadFloats(t, actBuf.Offset(int64(totalQ)*4, int64(totalK)*4), totalK)

		harness.AssertCosineSimilarity(t, gotQ, wantQ, harness.DefaultCosineSimilarity)
		harness.AssertCosineSimilarity(t, gotK, wantK, harness.DefaultCosineSimilarity)
		for i := range wantQ {
			assert.InDelta(t, wantQ[i], gotQ[i], 1e-4, "Q[%d]", i)
		}
		for i := range wantK {
			assert.InDelta(t, wantK[i], gotK[i], 1e-4, "K[%d]", i)
		}
	})

	t.Run("ICBCompiler_MRoPERotate_InterleavedMode_RealScale", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			headDim  = 128
			nHeads   = 28
			nKVHeads = 4
			sec0     = 16
			sec1     = 24
			theta    = float32(1_000_000.0)
		)

		tPos := []int32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 15, 15, 15, 17, 18, 19, 20}
		hPos := []int32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 15, 16, 16, 17, 18, 19, 20}
		wPos := []int32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 15, 16, 17, 18, 19, 20}
		seqLen := len(tPos)

		totalQ := nHeads * headDim * seqLen
		totalK := nKVHeads * headDim * seqLen
		inQ := harness.GenerateRandomFloats(51401, totalQ, -2.0, 2.0)
		inK := harness.GenerateRandomFloats(51402, totalK, -2.0, 2.0)

		wantQ := append([]float32(nil), inQ...)
		for tok := 0; tok < seqLen; tok++ {
			for hd := 0; hd < nHeads; hd++ {
				off := (tok*nHeads + hd) * headDim
				mropeInterleavedRefSectioned(wantQ[off:off+headDim], headDim, sec0, sec1, tPos[tok], hPos[tok], wPos[tok], float64(theta))
			}
		}
		wantK := append([]float32(nil), inK...)
		for tok := 0; tok < seqLen; tok++ {
			for hd := 0; hd < nKVHeads; hd++ {
				off := (tok*nKVHeads + hd) * headDim
				mropeInterleavedRefSectioned(wantK[off:off+headDim], headDim, sec0, sec1, tPos[tok], hPos[tok], wPos[tok], float64(theta))
			}
		}

		actBuf, err := h.Driver.Alloc(int64(totalQ+totalK) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		uploadF := func(off uint64, data []float32) {
			require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4), unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
		}
		uploadF(0, inQ)
		uploadF(uint64(totalQ), inK)

		positions := make([]int32, 0, 3*seqLen)
		positions = append(positions, tPos...)
		positions = append(positions, hPos...)
		positions = append(positions, wPos...)
		dPositions := h.AllocAndUploadBytes(t, int32SliceToBytes(positions))
		defer func() { _ = h.Driver.Free(dPositions) }()

		stateBuf, err := h.Driver.Alloc(64)
		require.NoError(t, err)
		defer h.Driver.Free(stateBuf)

		kb := gprogram.NewProgramBuilder()
		kb.MRoPE(0, uint64(totalQ), nHeads, nKVHeads, headDim, seqLen, [2]int{sec0, sec1}, theta, gprogram.RO_PE_INTERLEAVED)
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, State: stateBuf, MRoPEPositions: dPositions,
		})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, actBuf.Offset(0, int64(totalQ)*4), totalQ)
		gotK := h.DownloadFloats(t, actBuf.Offset(int64(totalQ)*4, int64(totalK)*4), totalK)

		harness.AssertCosineSimilarity(t, gotQ, wantQ, harness.DefaultCosineSimilarity)
		harness.AssertCosineSimilarity(t, gotK, wantK, harness.DefaultCosineSimilarity)
		for i := range wantQ {
			assert.InDelta(t, wantQ[i], gotQ[i], 1e-4, "Q[%d]", i)
		}
		for i := range wantK {
			assert.InDelta(t, wantK[i], gotK[i], 1e-4, "K[%d]", i)
		}
	})

	t.Run("TorchMRoPE", func(t *testing.T) {
		env := torchref.Shared(t)
		for _, c := range []struct {
			name        string
			mode        gprogram.RoPEMode
			rows, H, KV int
			D, s0, s1   int
			base        float32
		}{
			{"neox_qwen2vl_16_24_24_d128", gprogram.RO_PE_NEO_X, 9, 4, 2, 128, 16, 24, 1000000},
			{"neox_d64_8_12_12_rows17", gprogram.RO_PE_NEO_X, 17, 4, 2, 64, 8, 12, 1000000},
			{"neox_uneven_10_11_11", gprogram.RO_PE_NEO_X, 6, 2, 2, 64, 10, 11, 10000},
			{"neox_zero_first_section", gprogram.RO_PE_NEO_X, 5, 2, 1, 32, 0, 8, 10000},
			{"neox_single_row", gprogram.RO_PE_NEO_X, 1, 4, 4, 64, 8, 12, 1000000},
			{"interleaved_d128_16_24_24", gprogram.RO_PE_INTERLEAVED, 9, 4, 2, 128, 16, 24, 1000000},
			{"interleaved_d64_8_12_12_rows16", gprogram.RO_PE_INTERLEAVED, 16, 2, 2, 64, 8, 12, 10000},
			{"interleaved_uneven_4_2_10", gprogram.RO_PE_INTERLEAVED, 7, 2, 1, 32, 4, 2, 10000},
		} {
			t.Run(c.name, func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()

				nq, nk := c.rows*c.H*c.D, c.rows*c.KV*c.D
				q := harness.GenerateRandomFloats(8461, nq, -2, 2)
				k := harness.GenerateRandomFloats(8462, nk, -2, 2)

				// Positions [axis][row]: temporal grows, height/width are random grid coordinates so the three streams differ.
				pr := harness.GenerateRandomFloats(8463, 3*c.rows, 0, 40)
				positions := make([]int32, 3*c.rows)
				posInt := make([]int, 3*c.rows)
				for i := range positions {
					v := int32(pr[i])
					if i < c.rows {
						v = int32(i)
					}
					positions[i] = v
					posInt[i] = int(v)
				}

				ref := env.Run(t, ropeMRoPEScript, map[string]any{
					"rows": c.rows, "H": c.H, "KV": c.KV, "D": c.D, "s0": c.s0, "s1": c.s1,
					"base": float64(c.base), "neox": c.mode == gprogram.RO_PE_NEO_X, "positions": posInt,
				}, map[string]torchref.Tensor{
					"q": torchref.T(q, c.rows, c.H, c.D),
					"k": torchref.T(k, c.rows, c.KV, c.D),
				})
				want := ref["y"].Data
				require.Len(t, want, nq+nk)

				actBuf, err := h.Driver.Alloc(int64(nq+nk) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(actBuf)
				up := func(off int, data []float32) {
					require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4),
						unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
				}
				up(0, q)
				up(nq, k)

				dPos := h.AllocAndUploadBytes(t, int32SliceToBytes(positions))
				defer func() { _ = h.Driver.Free(dPos) }()
				stateBuf, err := h.Driver.Alloc(64)
				require.NoError(t, err)
				defer h.Driver.Free(stateBuf)

				kb := gprogram.NewProgramBuilder()
				kb.MRoPE(0, uint64(nq), c.H, c.KV, c.D, c.rows, [2]int{c.s0, c.s1}, c.base, c.mode)
				prog, err := kb.Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
					ActPool: actBuf, State: stateBuf, MRoPEPositions: dPos,
				})
				require.NoError(t, err)
				require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
				require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
				h.Synchronize(t)

				gotQ := h.DownloadFloats(t, actBuf.Offset(0, int64(nq)*4), nq)
				gotK := h.DownloadFloats(t, actBuf.Offset(int64(nq)*4, int64(nk)*4), nk)
				assertClose(t, gotQ, want[:nq], 1e-4, "Q mrope "+c.name)
				assertClose(t, gotK, want[nq:], 1e-4, "K mrope "+c.name)
			})
		}
	})
}

func TestRoPEPairwise(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("ICBCompiler_RoPENeoX_PartialRotary_MatchesOracle", func(t *testing.T) {
		const (
			nHeads    = 8
			nKVHeads  = 4
			headDim   = 256
			rotaryDim = 64
			pos       = 15
			theta     = float32(10_000_000.0)
		)

		h := harness.New(t)
		defer h.Close()

		totalQ := nHeads * headDim
		totalK := nKVHeads * headDim

		inQ := harness.GenerateRandomFloats(37001, totalQ, -2.0, 2.0)
		inK := harness.GenerateRandomFloats(37002, totalK, -2.0, 2.0)

		wantQ := append([]float32(nil), inQ...)
		for hd := 0; hd < nHeads; hd++ {
			ropeNeoxRef(wantQ[hd*headDim:(hd+1)*headDim], headDim, rotaryDim, pos, float64(theta))
		}
		wantK := append([]float32(nil), inK...)
		for hd := 0; hd < nKVHeads; hd++ {
			ropeNeoxRef(wantK[hd*headDim:(hd+1)*headDim], headDim, rotaryDim, pos, float64(theta))
		}

		actBuf, err := h.Driver.Alloc(int64(totalQ+totalK) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		uploadF := func(off uint64, data []float32) {
			require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4), unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
		}
		uploadF(0, inQ)
		uploadF(uint64(totalQ), inK)

		stateBuf, err := h.Driver.Alloc(64)
		require.NoError(t, err)
		defer h.Driver.Free(stateBuf)
		stateWords := make([]uint32, 16)
		stateWords[0] = uint32(pos)
		stateWords[1] = 4096
		require.NoError(t, h.Driver.MemcpyH2D(stateBuf, unsafe.Slice((*byte)(unsafe.Pointer(&stateWords[0])), len(stateWords)*4)))

		kb := gprogram.NewProgramBuilder()
		kb.RoPEAdvanced(0, uint64(totalQ), nHeads, nKVHeads, headDim, gprogram.RoPEConfig{
			Mode: gprogram.RO_PE_NEO_X, RotaryDim: rotaryDim, ThetaBase: theta,
		})
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, State: stateBuf,
		})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, actBuf.Offset(0, int64(totalQ)*4), totalQ)
		gotK := h.DownloadFloats(t, actBuf.Offset(int64(totalQ)*4, int64(totalK)*4), totalK)
		require.True(t, allFinite(gotQ), "Q NaN/Inf")
		require.True(t, allFinite(gotK), "K NaN/Inf")

		for i := range wantQ {
			assert.InDeltaf(t, wantQ[i], gotQ[i], 1e-3, "Q[%d] (head %d, dim %d)", i, i/headDim, i%headDim)
		}
		for i := range wantK {
			assert.InDeltaf(t, wantK[i], gotK[i], 1e-3, "K[%d] (head %d, dim %d)", i, i/headDim, i%headDim)
		}
	})

	t.Run("Metal_BatchedRoPEPerPosition", func(t *testing.T) {
		const (
			nHeads   = 4
			nKVHeads = 2
			headDim  = 64
			N        = 6
			basePos  = 3
			theta    = 10000.0
		)
		qRow := nHeads * headDim
		kRow := nKVHeads * headDim
		offQ := uint64(0)
		offK := uint64(N * qRow)
		totalAct := int(offK) + N*kRow
		twb := totalAct + 64

		qSeed := harness.GenerateRandomFloats(7001, qRow, -1, 1)
		kSeed := harness.GenerateRandomFloats(7002, kRow, -1, 1)
		qIn := make([]float32, N*qRow)
		kIn := make([]float32, N*kRow)
		for p := 0; p < N; p++ {
			copy(qIn[p*qRow:], qSeed)
			copy(kIn[p*kRow:], kSeed)
		}

		r := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer r.Close()
		kb := gprogram.NewProgramBuilder()
		kb.RoPEAdvanced(offQ, offK, nHeads, nKVHeads, headDim, gprogram.RoPEConfig{
			Mode: gprogram.RO_PE_NEO_X, RotaryDim: headDim, ThetaBase: theta,
		})
		prog, err := kb.Build()
		require.NoError(t, err)
		require.NoError(t, r.EnsureBuffers(twb))
		uploadAct(t, h, r, offQ, qIn)
		uploadAct(t, h, r, offK, kIn)

		st := gprogram.VMRuntimeState{TokenPos: basePos, MaxSeqLen: 64, ActiveBatchSize: N}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, r.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		gotQ := downloadAct(t, h, r, offQ, N*qRow)
		gotK := downloadAct(t, h, r, offK, N*kRow)
		require.True(t, allFinite(gotQ) && allFinite(gotK))

		for p := 0; p < N; p++ {
			for head := 0; head < nHeads; head++ {
				want := append([]float32(nil), qSeed[head*headDim:head*headDim+headDim]...)
				ropeNeoxRef(want, headDim, headDim, basePos+p, theta)
				got := gotQ[p*qRow+head*headDim : p*qRow+head*headDim+headDim]
				for i := range want {
					assert.InDeltaf(t, want[i], got[i], 2e-3, "Q pos %d head %d elem %d", p, head, i)
				}
			}
			for head := 0; head < nKVHeads; head++ {
				want := append([]float32(nil), kSeed[head*headDim:head*headDim+headDim]...)
				ropeNeoxRef(want, headDim, headDim, basePos+p, theta)
				got := gotK[p*kRow+head*headDim : p*kRow+head*headDim+headDim]
				for i := range want {
					assert.InDeltaf(t, want[i], got[i], 2e-3, "K pos %d head %d elem %d", p, head, i)
				}
			}
		}

		assert.False(t, floatsClose(gotQ[0:headDim], gotQ[qRow:qRow+headDim], 1e-4),
			"pos 0 and pos 1 Q must differ after per-position RoPE")
	})

	t.Run("RoPEBatchedDecode", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()

		const nH, nKV, hd, pos = 4, 2, 64, 37
		const neox = uint32(1)
		const batchedDecode = neox | 0x100

		qRow, kRow := nH*hd, nKV*hd
		mkInputs := func(B int) []byte {
			n := B*qRow + B*kRow
			buf := make([]byte, n*4)
			f := unsafe.Slice((*float32)(unsafe.Pointer(&buf[0])), n)
			for i := range f {
				f[i] = float32(0.2 * math.Sin(float64(i%19)*0.31))
			}
			return buf
		}

		t.Run("B1_matches_plain", func(t *testing.T) {
			in := mkInputs(1)
			qb, kb := ropeBatchedRun(t, bh, 1, nH, nKV, hd, pos, batchedDecode, in)
			qp, kp := ropeBatchedRun(t, bh, 1, nH, nKV, hd, pos, neox, append([]byte(nil), in...))
			for i := range qp {
				require.InDeltaf(t, qp[i], qb[i], 1e-5, "q %d", i)
			}
			for i := range kp {
				require.InDeltaf(t, kp[i], kb[i], 1e-5, "k %d", i)
			}
		})

		t.Run("B3_same_position", func(t *testing.T) {
			const B = 3
			inB := mkInputs(B)
			qB, kB := ropeBatchedRun(t, bh, B, nH, nKV, hd, pos, batchedDecode, inB)
			fB := unsafe.Slice((*float32)(unsafe.Pointer(&inB[0])), B*qRow+B*kRow)

			for b := 0; b < B; b++ {
				in1 := make([]byte, (qRow+kRow)*4)
				f1 := unsafe.Slice((*float32)(unsafe.Pointer(&in1[0])), qRow+kRow)
				copy(f1[:qRow], fB[b*qRow:(b+1)*qRow])
				copy(f1[qRow:], fB[B*qRow+b*kRow:B*qRow+(b+1)*kRow])
				q1, k1 := ropeBatchedRun(t, bh, 1, nH, nKV, hd, pos, neox, in1)
				for i := 0; i < qRow; i++ {
					require.InDeltaf(t, q1[i], qB[b*qRow+i], 1e-5, "b%d q %d", b, i)
				}
				for i := 0; i < kRow; i++ {
					require.InDeltaf(t, k1[i], kB[b*kRow+i], 1e-5, "b%d k %d", b, i)
				}
			}
		})
	})

	t.Run("Gemma4NeoX_GlobalAndSWA", func(t *testing.T) {
		tests := []struct {
			name      string
			nHeads    int
			nKVHeads  int
			headDim   int
			rotaryDim int
			pos       int
			theta     float32
		}{
			{
				name:      "SWA_FullRotary",
				nHeads:    8,
				nKVHeads:  2,
				headDim:   256,
				rotaryDim: 256,
				pos:       15,
				theta:     10000.0,
			},
			{
				name:      "Global_PartialRotary_0.25",
				nHeads:    8,
				nKVHeads:  2,
				headDim:   512,
				rotaryDim: 128,
				pos:       15,
				theta:     1000000.0,
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				totalQ := tc.nHeads * tc.headDim
				totalK := tc.nKVHeads * tc.headDim
				totalAct := totalQ + totalK
				twb := totalAct + 64

				inQ := harness.GenerateRandomFloats(5001, totalQ, -2.0, 2.0)
				inK := harness.GenerateRandomFloats(5002, totalK, -2.0, 2.0)

				wantQ := append([]float32(nil), inQ...)
				for hd := 0; hd < tc.nHeads; hd++ {
					ropeNeoxRef(wantQ[hd*tc.headDim:(hd+1)*tc.headDim], tc.headDim, tc.rotaryDim, tc.pos, float64(tc.theta))
				}
				wantK := append([]float32(nil), inK...)
				for hd := 0; hd < tc.nKVHeads; hd++ {
					ropeNeoxRef(wantK[hd*tc.headDim:(hd+1)*tc.headDim], tc.headDim, tc.rotaryDim, tc.pos, float64(tc.theta))
				}
				refOut := append(append([]float32{}, wantQ...), wantK...)

				runner := gengine.NewVMRunner(h.Driver, h.MathEng)
				defer runner.Close()
				builder := gprogram.NewProgramBuilder()
				builder.RoPEAdvanced(0, uint64(totalQ), tc.nHeads, tc.nKVHeads, tc.headDim, gprogram.RoPEConfig{
					Mode:      gprogram.RO_PE_NEO_X,
					RotaryDim: tc.rotaryDim,
					ThetaBase: tc.theta,
				})
				prog, errProg := builder.Build()
				require.NoError(t, errProg)
				require.NoError(t, runner.EnsureBuffers(twb))
				uploadAct(t, h, runner, 0, inQ)
				uploadAct(t, h, runner, uint64(totalQ), inK)

				st := gprogram.VMRuntimeState{TokenPos: int32(tc.pos), MaxSeqLen: 64, ActiveBatchSize: 1}
				st.Pad[0] = uint32(totalAct)
				require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{}))
				_ = h.Driver.CommitDeferred(h.Ctx.Stream)
				h.Synchronize(t)

				actualMerged := downloadAct(t, h, runner, 0, totalAct)
				harness.AssertCosineSimilarity(t, actualMerged, refOut, 0.999999)
				for i := 0; i < len(refOut); i++ {
					assert.InDelta(t, refOut[i], actualMerged[i], 1e-4, fmt.Sprintf("drift at index %d", i))
				}
			})
		}
	})

	t.Run("TorchRoPE", func(t *testing.T) {
		const ropeScript = `
import torch, protocol
ins, p, blobs = protocol.load()
H, D, RD = int(p["H"]), int(p["D"]), int(p["RD"])
pos, base, neox = int(p["pos"]), float(p["base"]), bool(p["neox"])
x = torch.tensor(ins["x"], dtype=torch.float64).reshape(H, D).clone()
# The kernel pairs q[i] with q[i + headDim/2] - HALF THE HEAD, not half the
# rotary span - while only i < rotaryDim/2 is rotated. For full rotary the two
# coincide; for partial rotary they do not, and using rotaryDim/2 here would
# silently rotate the wrong partner.
halfRot  = RD // 2
halfHead = D // 2
inv = base ** (-torch.arange(0, halfRot, dtype=torch.float64) * 2.0 / RD)
ang = pos * inv
cos, sin = torch.cos(ang), torch.sin(ang)
y = x.clone()
for h in range(H):
    if neox:
        a = x[h, :halfRot].clone()
        b = x[h, halfHead:halfHead + halfRot].clone()
        y[h, :halfRot] = a * cos - b * sin
        y[h, halfHead:halfHead + halfRot] = a * sin + b * cos
    else:
        # interleaved: adjacent pairs (x_{2i}, x_{2i+1})
        a = x[h, 0:RD:2].clone()
        b = x[h, 1:RD:2].clone()
        y[h, 0:RD:2] = a * cos - b * sin
        y[h, 1:RD:2] = a * sin + b * cos
    # dims >= RD pass through untouched
protocol.save(y=y.reshape(-1))
`
		env := torchref.Shared(t)

		for _, c := range []struct {
			name      string
			mode      gprogram.RoPEMode
			heads     int
			headDim   int
			rotaryDim int
			pos       int
			base      float32
		}{
			{"neox_full", gprogram.RO_PE_NEO_X, 4, 64, 0, 7, 10000},
			{"neox_theta1e6", gprogram.RO_PE_NEO_X, 2, 128, 0, 31, 1000000},
			{"interleaved_full", gprogram.RO_PE_INTERLEAVED, 4, 64, 0, 7, 10000},

			{"neox_partial", gprogram.RO_PE_NEO_X, 2, 128, 64, 13, 10000},

			{"interleaved_theta1e6_pos152", gprogram.RO_PE_INTERLEAVED, 2, 128, 0, 152, 1000000},
		} {
			t.Run(c.name, func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()

				rd := c.rotaryDim
				if rd == 0 {
					rd = c.headDim
				}
				n := c.heads * c.headDim
				x := harness.GenerateRandomFloats(8301, n, -2, 2)

				ref := env.Run(t, ropeScript, map[string]any{
					"H": c.heads, "D": c.headDim, "RD": rd,
					"pos": c.pos, "base": float64(c.base), "neox": c.mode == gprogram.RO_PE_NEO_X,
				}, map[string]torchref.Tensor{"x": torchref.T(x, c.heads, c.headDim)})

				qOff := uint64(0)
				kOff := qOff + uint64(n)
				total := kOff + uint64(n)
				actBuf, err := h.Driver.Alloc(int64(total) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(actBuf)
				require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(0, int64(n)*4),
					unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), n*4)))
				require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(kOff)*4, int64(n)*4),
					unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), n*4)))

				seqPos := []int32{int32(c.pos)}
				dSeq, err := h.Driver.Alloc(4)
				require.NoError(t, err)
				defer h.Driver.Free(dSeq)
				require.NoError(t, h.Driver.MemcpyH2D(dSeq,
					unsafe.Slice((*byte)(unsafe.Pointer(&seqPos[0])), 4)))

				kb := gprogram.NewProgramBuilder()
				kb.RoPEAdvanced(qOff, kOff, c.heads, c.heads, c.headDim, gprogram.RoPEConfig{
					Mode: c.mode, ThetaBase: c.base, RotaryDim: c.rotaryDim, Scale: 1.0,
				})
				prog, err := kb.Build()
				require.NoError(t, err)

				rt := gengine.NewVMRunner(h.Driver, h.MathEng)
				require.NoError(t, rt.EnsureBuffers(int(total)+64))
				require.NoError(t, h.Driver.MemcpyH2D(rt.ActivationPool().Offset(0, int64(n)*4),
					unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), n*4)))
				require.NoError(t, h.Driver.MemcpyH2D(rt.ActivationPool().Offset(int64(kOff)*4, int64(n)*4),
					unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), n*4)))
				st := gprogram.VMRuntimeState{TokenPos: int32(c.pos), MaxSeqLen: 4096, ActiveBatchSize: 1}
				require.NoError(t, rt.ExecutePlanned(h.Ctx, prog, st, int(total),
					gengine.VMBuffers{SeqPos: dSeq}))
				h.Synchronize(t)
				actBuf = rt.ActivationPool()

				got := h.DownloadFloats(t, actBuf.Offset(0, int64(n)*4), n)
				assertClose(t, got, ref["y"].Data, 5e-5, fmt.Sprintf("RoPE %s", c.name))
			})
		}
	})

	t.Run("TorchRoPE_BatchedDecode", func(t *testing.T) {
		const ropeBatchedScript = `
import torch, protocol
ins, p, blobs = protocol.load()
H, D, RD, rows = int(p["H"]), int(p["D"]), int(p["RD"]), int(p["rows"])
base, neox = float(p["base"]), bool(p["neox"])
positions = [int(p[f"pos{r}"]) for r in range(rows)]
x = torch.tensor(ins["x"], dtype=torch.float64).reshape(rows, H, D).clone()
halfRot  = RD // 2
halfHead = D // 2
inv = base ** (-torch.arange(0, halfRot, dtype=torch.float64) * 2.0 / RD)
y = x.clone()
for r in range(rows):
    ang = positions[r] * inv
    cos, sin = torch.cos(ang), torch.sin(ang)
    for h in range(H):
        if neox:
            a = x[r, h, :halfRot].clone()
            b = x[r, h, halfHead:halfHead + halfRot].clone()
            y[r, h, :halfRot] = a * cos - b * sin
            y[r, h, halfHead:halfHead + halfRot] = a * sin + b * cos
        else:
            a = x[r, h, 0:RD:2].clone()
            b = x[r, h, 1:RD:2].clone()
            y[r, h, 0:RD:2] = a * cos - b * sin
            y[r, h, 1:RD:2] = a * sin + b * cos
protocol.save(y=y.reshape(-1))
`
		env := torchref.Shared(t)

		for _, c := range []struct {
			name      string
			mode      gprogram.RoPEMode
			heads     int
			headDim   int
			rotaryDim int
			base      float32
			positions []int32
		}{
			{"interleaved_theta1e6_headdim128", gprogram.RO_PE_INTERLEAVED, 2, 128, 0, 1000000, []int32{10, 80, 152}},
			{"neox_theta10000_headdim64", gprogram.RO_PE_NEO_X, 2, 64, 0, 10000, []int32{3, 40, 100}},
		} {
			t.Run(c.name, func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()

				rd := c.rotaryDim
				if rd == 0 {
					rd = c.headDim
				}
				rows := len(c.positions)
				n := rows * c.heads * c.headDim
				x := harness.GenerateRandomFloats(8302, n, -2, 2)

				params := map[string]any{
					"H": c.heads, "D": c.headDim, "RD": rd, "rows": rows,
					"base": float64(c.base), "neox": c.mode == gprogram.RO_PE_NEO_X,
				}
				for r, pos := range c.positions {
					params[fmt.Sprintf("pos%d", r)] = int(pos)
				}
				ref := env.Run(t, ropeBatchedScript, params, map[string]torchref.Tensor{"x": torchref.T(x, rows, c.heads, c.headDim)})

				qOff := uint64(0)
				kOff := qOff + uint64(n)
				total := kOff + uint64(n)

				seqPos := make([]int32, rows)
				copy(seqPos, c.positions)
				dSeq, err := h.Driver.Alloc(int64(rows) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(dSeq)
				require.NoError(t, h.Driver.MemcpyH2D(dSeq,
					unsafe.Slice((*byte)(unsafe.Pointer(&seqPos[0])), rows*4)))

				kb := gprogram.NewProgramBuilder()
				kb.RoPEAdvanced(qOff, kOff, c.heads, c.heads, c.headDim, gprogram.RoPEConfig{
					Mode: c.mode, ThetaBase: c.base, RotaryDim: c.rotaryDim, Scale: 1.0, BatchedDecode: true,
				})
				prog, err := kb.Build()
				require.NoError(t, err)

				rt := gengine.NewVMRunner(h.Driver, h.MathEng)
				require.NoError(t, rt.EnsureBuffers(int(total)+64))
				require.NoError(t, h.Driver.MemcpyH2D(rt.ActivationPool().Offset(0, int64(n)*4),
					unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), n*4)))
				require.NoError(t, h.Driver.MemcpyH2D(rt.ActivationPool().Offset(int64(kOff)*4, int64(n)*4),
					unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), n*4)))

				st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 4096, ActiveBatchSize: int32(rows)}
				require.NoError(t, rt.ExecutePlanned(h.Ctx, prog, st, int(total),
					gengine.VMBuffers{SeqPos: dSeq}))
				h.Synchronize(t)
				actBuf := rt.ActivationPool()

				got := h.DownloadFloats(t, actBuf.Offset(0, int64(n)*4), n)
				assertClose(t, got, ref["y"].Data, 5e-5, fmt.Sprintf("RoPE batched-decode %s", c.name))
			})
		}
	})

	t.Run("TorchRoPE_PrefillBatch", func(t *testing.T) {
		env := torchref.Shared(t)
		for _, c := range []struct {
			name         string
			mode         gprogram.RoPEMode
			rows, H, KV  int
			D, RD, start int
			base         float32
		}{
			{"neox_rows16_gqa", gprogram.RO_PE_NEO_X, 16, 8, 2, 64, 64, 0, 10000},
			{"neox_rows17_gqa_start40", gprogram.RO_PE_NEO_X, 17, 8, 2, 64, 64, 40, 10000},
			{"neox_rows5_mha_theta1e6", gprogram.RO_PE_NEO_X, 5, 4, 4, 128, 128, 100, 1000000},
			{"neox_rows9_partial64of128", gprogram.RO_PE_NEO_X, 9, 4, 2, 128, 64, 7, 1000000},
			{"interleaved_rows17_gqa", gprogram.RO_PE_INTERLEAVED, 17, 8, 2, 64, 64, 3, 10000},
			{"interleaved_rows4_partial32of64", gprogram.RO_PE_INTERLEAVED, 4, 4, 2, 64, 32, 50, 10000},
		} {
			t.Run(c.name, func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()

				q := harness.GenerateRandomFloats(8401, c.rows*c.H*c.D, -2, 2)
				k := harness.GenerateRandomFloats(8402, c.rows*c.KV*c.D, -2, 2)
				positions := make([]int, c.rows)
				seq := make([]int32, c.rows)
				for r := range positions {
					positions[r] = c.start + r
					seq[r] = int32(c.start + r)
				}
				wantQ, wantK := ropeTorchRef(t, env, c.rows, c.H, c.KV, c.D, c.RD, c.base,
					c.mode == gprogram.RO_PE_NEO_X, positions, q, k)
				gotQ, gotK := ropeRunVM(t, h, c.mode, c.H, c.KV, c.D, c.RD, c.base, c.rows, c.start, seq, false, q, k)
				assertClose(t, gotQ, wantQ, 1e-4, "Q prefill "+c.name)
				assertClose(t, gotK, wantK, 1e-4, "K prefill "+c.name)
			})
		}
	})

	t.Run("TorchRoPE_BatchedDecodeGQA", func(t *testing.T) {
		env := torchref.Shared(t)
		for _, c := range []struct {
			name      string
			mode      gprogram.RoPEMode
			H, KV     int
			D, RD     int
			base      float32
			positions []int32
		}{
			{"neox_gqa_rows3", gprogram.RO_PE_NEO_X, 8, 2, 64, 64, 10000, []int32{0, 17, 211}},
			{"neox_partial_rows4", gprogram.RO_PE_NEO_X, 4, 2, 128, 64, 1000000, []int32{5, 5, 90, 3}},
			{"interleaved_gqa_rows2", gprogram.RO_PE_INTERLEAVED, 8, 2, 64, 64, 10000, []int32{9, 130}},
		} {
			t.Run(c.name, func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()
				rows := len(c.positions)
				q := harness.GenerateRandomFloats(8411, rows*c.H*c.D, -2, 2)
				k := harness.GenerateRandomFloats(8412, rows*c.KV*c.D, -2, 2)
				pos := make([]int, rows)
				for i, v := range c.positions {
					pos[i] = int(v)
				}
				wantQ, wantK := ropeTorchRef(t, env, rows, c.H, c.KV, c.D, c.RD, c.base,
					c.mode == gprogram.RO_PE_NEO_X, pos, q, k)
				gotQ, gotK := ropeRunVM(t, h, c.mode, c.H, c.KV, c.D, c.RD, c.base, rows, 0, c.positions, true, q, k)
				assertClose(t, gotQ, wantQ, 1e-4, "Q batched-decode "+c.name)
				assertClose(t, gotK, wantK, 1e-4, "K batched-decode "+c.name)
			})
		}
	})

	t.Run("TorchRoPE_Gemma4Geometry", func(t *testing.T) {
		env := torchref.Shared(t)
		for _, c := range []struct {
			name         string
			H, KV, D, RD int
			pos          int
			base         float32
		}{
			{"swa_full_rotary_256", 8, 2, 256, 256, 15, 10000},
			{"global_partial_0.25_512", 8, 2, 512, 128, 15, 1000000},
			{"global_partial_pos200", 4, 1, 512, 128, 200, 1000000},
		} {
			t.Run(c.name, func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()
				q := harness.GenerateRandomFloats(8421, c.H*c.D, -2, 2)
				k := harness.GenerateRandomFloats(8422, c.KV*c.D, -2, 2)
				wantQ, wantK := ropeTorchRef(t, env, 1, c.H, c.KV, c.D, c.RD, c.base, true, []int{c.pos}, q, k)
				gotQ, gotK := ropeRunVM(t, h, gprogram.RO_PE_NEO_X, c.H, c.KV, c.D, c.RD, c.base, 1, c.pos,
					[]int32{int32(c.pos)}, false, q, k)
				assertClose(t, gotQ, wantQ, 1e-4, "Q "+c.name)
				assertClose(t, gotK, wantK, 1e-4, "K "+c.name)
			})
		}
	})
}

func TestRoPE2D3D(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("RoPE2D3D", func(t *testing.T) {
		batchSize := 1
		seqLen := 4
		numHeads := 4
		headDim := 64
		dims := 2
		theta := float32(10000.0)
		total := batchSize * seqLen * numHeads * headDim

		in := harness.GenerateRandomFloats(4201, total, -2.0, 2.0)

		dIn := h.AllocAndUploadFloats(t, in)
		defer func() {
			_ = h.Driver.Free(dIn)
		}()

		pyScript := fmt.Sprintf(`
import math
x = in_data.view(%d, %d, %d, %d).clone()
batch, seq, heads, hdim = x.shape
dims = %d
dim_per_axis = hdim // dims
half_dim_axis = dim_per_axis // 2

freqs = %f ** (torch.arange(0, half_dim_axis, dtype=torch.float32) * 2.0 / dim_per_axis)
for _ in range(%d):
    for b in range(batch):
        for s in range(seq):
            pos = float(s)
            for hd in range(heads):
                for d in range(dims):
                    d_off = d * dim_per_axis
                    for i in range(0, dim_per_axis, 2):
                        freq = pos / pow(%f, float(i) / float(dim_per_axis))
                        cos_val = math.cos(freq)
                        sin_val = math.sin(freq)
                        q0 = x[b, s, hd, d_off + i].item()
                        q1 = x[b, s, hd, d_off + i + 1].item()
                        x[b, s, hd, d_off + i] = q0 * cos_val - q1 * sin_val
                        x[b, s, hd, d_off + i + 1] = q0 * sin_val + q1 * cos_val
result = x.view(-1).numpy()
`, batchSize, seqLen, numHeads, headDim, dims, theta, numIters, theta)

		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_data": in})

		for iter := 0; iter < numIters; iter++ {
			err := h.MathEng.RoPE2D3D(h.Ctx, dIn, nil, batchSize, seqLen, numHeads, headDim, dims, theta)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dIn, total)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < total; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})
}

func TestRoPENeoXKCacheFuse(t *testing.T) {
	t.Run("TorchRoPEKCacheFuse", func(t *testing.T) {
		const script = kvtRefPrelude + `
out = {}
for ci, c in enumerate(p["cases"]):
    nH, nKV, hd, S = c["nH"], c["nKV"], c["hd"], c["S"]
    q = torch.tensor(ins["q%d" % ci]); k = torch.tensor(ins["k%d" % ci])
    pos = c["tokenPos"]
    kc = torch.full((nKV, S, hd), SENT, dtype=torch.float32)
    if writes(c):
        kc[:, slot_of(c), :] = rope_any(k, c).float()
    out["q%d" % ci] = rope_any(q, c).float().reshape(-1)
    out["k%d" % ci] = k.reshape(-1)   # scratch K is left untouched when the cache write is fused
    out["kc%d" % ci] = kc.reshape(-1)
protocol.save(**out)
`
		cases := []kvtFuseCase{
			{name: "full_rotary_hd128_theta1e4", nH: 8, nKV: 2, hd: 128, theta: 10000, tokenPos: 17, maxSeq: 64},
			{name: "full_rotary_hd256_ring_theta1e4", nH: 8, nKV: 2, hd: 256, theta: 10000, tokenPos: 700, maxSeq: 2048, window: 512, circular: true},
			{name: "partial_rotary_hd512_rot128_theta1e6", nH: 8, nKV: 1, hd: 512, rot: 128, theta: 1000000, tokenPos: 150, maxSeq: 256},
			{name: "partial_rotary_hd256_rot64_ring", nH: 4, nKV: 2, hd: 256, rot: 64, theta: 10000, tokenPos: 100, maxSeq: 256, window: 32, circular: true},
			{name: "pos0_identity_rotation", nH: 4, nKV: 2, hd: 64, theta: 10000, tokenPos: 0, maxSeq: 32},
			{name: "gqa_hd64_nkv1", nH: 16, nKV: 1, hd: 64, theta: 10000, tokenPos: 9, maxSeq: 32},
			{name: "ring_wrap_slot0", nH: 4, nKV: 2, hd: 64, theta: 10000, tokenPos: 64, maxSeq: 128, window: 16, circular: true},
			{name: "beyond_capacity_not_written", nH: 4, nKV: 2, hd: 64, theta: 10000, tokenPos: 32, maxSeq: 32},
			// Gemma-4 global layer contract: kernel theta = base^(rot/hd) vs HF proportional RoPE.
			{name: "hf_proportional_rope_hd512_rot128", nH: 8, nKV: 1, hd: 512, rot: 128, hfBase: 1e6, tokenPos: 120, maxSeq: 256},
			{name: "hf_proportional_rope_hd256_rot64_ring", nH: 4, nKV: 2, hd: 256, rot: 64, hfBase: 1e6, tokenPos: 90, maxSeq: 256, window: 32, circular: true},
		}
		env := torchref.Shared(t)
		params := make([]map[string]any, len(cases))
		for i, c := range cases {
			params[i] = c.params()
		}
		inputs := kvtFuseInputs(cases, 9300)
		ref := env.Run(t, script, map[string]any{"cases": params, "sent": float64(kvtSentinel)}, inputs)

		bh := harness.NewRaw(t)
		defer bh.Close()
		for ci, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				f := newKvtFused(t, bh, c, func(n string) []float32 { return inputs[fmt.Sprintf("%s%d", n, ci)].Data })
				defer f.Close()
				f.rope(c.thetaF(), c.rot, c.window, c.circular)

				plane := c.nKV * c.slots() * c.hd
				r := func(n string) []float32 { return ref[fmt.Sprintf("%s%d", n, ci)].Data }
				assertClose(t, f.get(f.q, c.nH*c.hd), r("q"), 1e-4, "rotated Q (in place)")
				assertClose(t, f.get(f.k, c.nKV*c.hd), r("k"), 1e-7, "scratch K untouched")
				assertClose(t, f.get(f.kc, plane), r("kc"), 1e-4, "K cache plane")
			})
		}
	})
}

func TestVisionRoPE2D(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("VisionRoPE2D_MatchesTransformers", func(t *testing.T) {
		const (
			seqLen  = 11
			nHeads  = 4
			headDim = 16
			theta   = float32(10000.0)
		)

		hPos := []int32{0, 0, 1, 1, 2, 3, 3, 5, 5, 5, 7}
		wPos := []int32{0, 1, 0, 1, 2, 0, 2, 4, 3, 1, 6}
		if len(hPos) != seqLen || len(wPos) != seqLen {
			require.Failf(t, "failed", "test setup bug: position arrays must have length seqLen=%d", seqLen)
		}

		totalQK := seqLen * nHeads * headDim
		q := harness.GenerateRandomFloats(9001, totalQK, -2.0, 2.0)
		k := harness.GenerateRandomFloats(9002, totalQK, -2.0, 2.0)

		pyScript := fmt.Sprintf(`
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_rotary_pos_emb_vision,
)

seq_len, n_heads, head_dim = %d, %d, %d
# Qwen2_5_VisionRotaryEmbedding.forward differs across transformers releases; its math is
# positions * inv_freq, computed directly.
inv_freq = 1.0 / (%f ** (torch.arange(0, head_dim // 2, 2, dtype=torch.float) / (head_dim // 2)))

position_ids = torch.stack([h_pos.long(), w_pos.long()], dim=-1)  # (seq_len, 2)
rotary = (position_ids.float().unsqueeze(-1) * inv_freq).flatten(1)  # (seq_len, head_dim//2)
emb = torch.cat((rotary, rotary), dim=-1)                          # (seq_len, head_dim)
cos, sin = emb.cos(), emb.sin()

q = q_in.view(seq_len, n_heads, head_dim).clone()
k = k_in.view(seq_len, n_heads, head_dim).clone()
q_out, k_out = apply_rotary_pos_emb_vision(q, k, cos, sin)

result = torch.cat([q_out.reshape(-1), k_out.reshape(-1)]).numpy()
`, seqLen, nHeads, headDim, theta)

		refOut := harness.RunPyTorchReferenceWithTimeout(t, pyScript, map[string]any{
			"q_in": q, "k_in": k, "h_pos": hPos, "w_pos": wPos,
		}, 30*time.Second)
		if len(refOut) != 2*totalQK {
			require.Failf(t, "failed", "reference output length = %d, want %d", len(refOut), 2*totalQK)
		}
		wantQ, wantK := refOut[:totalQK], refOut[totalQK:]

		dQ := h.AllocAndUploadFloats(t, q)
		defer func() { _ = h.Driver.Free(dQ) }()
		dK := h.AllocAndUploadFloats(t, k)
		defer func() { _ = h.Driver.Free(dK) }()
		dHPos := h.AllocAndUploadBytes(t, int32SliceToBytes(hPos))
		defer func() { _ = h.Driver.Free(dHPos) }()
		dWPos := h.AllocAndUploadBytes(t, int32SliceToBytes(wPos))
		defer func() { _ = h.Driver.Free(dWPos) }()

		if err := h.MathEng.VisionRoPE2D(h.Ctx, dQ, dK, dHPos, dWPos, seqLen, nHeads, headDim, theta); err != nil {
			require.Failf(t, "failed", "VisionRoPE2D: %v", err)
		}
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, dQ, totalQK)
		gotK := h.DownloadFloats(t, dK, totalQK)

		harness.AssertCosineSimilarity(t, gotQ, wantQ, harness.DefaultCosineSimilarity)
		harness.AssertCosineSimilarity(t, gotK, wantK, harness.DefaultCosineSimilarity)
		for i := 0; i < totalQK; i++ {
			if diff := abs64(float64(gotQ[i]) - float64(wantQ[i])); diff > 1e-4 {
				assert.Failf(t, "failed", "Q drift at index %d: got %v want %v (diff %v)", i, gotQ[i], wantQ[i], diff)
			}
			if diff := abs64(float64(gotK[i]) - float64(wantK[i])); diff > 1e-4 {
				assert.Failf(t, "failed", "K drift at index %d: got %v want %v (diff %v)", i, gotK[i], wantK[i], diff)
			}
		}
	})

	t.Run("VisionRoPE2D_NilKOnlyRotatesQ", func(t *testing.T) {
		const (
			seqLen  = 3
			nHeads  = 2
			headDim = 8
			theta   = float32(10000.0)
		)
		hPos := []int32{0, 1, 2}
		wPos := []int32{2, 1, 0}

		total := seqLen * nHeads * headDim
		q := harness.GenerateRandomFloats(9003, total, -1.0, 1.0)

		dQ := h.AllocAndUploadFloats(t, q)
		defer func() { _ = h.Driver.Free(dQ) }()
		dHPos := h.AllocAndUploadBytes(t, int32SliceToBytes(hPos))
		defer func() { _ = h.Driver.Free(dHPos) }()
		dWPos := h.AllocAndUploadBytes(t, int32SliceToBytes(wPos))
		defer func() { _ = h.Driver.Free(dWPos) }()

		if err := h.MathEng.VisionRoPE2D(h.Ctx, dQ, nil, dHPos, dWPos, seqLen, nHeads, headDim, theta); err != nil {
			require.Failf(t, "failed", "VisionRoPE2D with nil k: %v", err)
		}
		h.Synchronize(t)

		got := h.DownloadFloats(t, dQ, total)
		same := true
		for i := range got {
			if got[i] == q[i] {
				continue
			}
			same = false
			break
		}
		if same {
			assert.Fail(t, "expected Q to actually be rotated (some values should differ from the input)")
		}
	})
}

func mropeInterleavedRefSectioned(q []float32, headDim, sec0, sec1 int, tPos, hPos, wPos int32, theta float64) {
	half := headDim / 2
	for i := 0; i < half; i++ {
		var pos int32
		switch {
		case i < sec0:
			pos = tPos
		case i < sec0+sec1:
			pos = hPos
		default:
			pos = wPos
		}
		freq := float64(pos) / math.Pow(theta, float64(2*i)/float64(headDim))
		c, s := math.Cos(freq), math.Sin(freq)
		a, b := float64(q[2*i]), float64(q[2*i+1])
		q[2*i] = float32(a*c - b*s)
		q[2*i+1] = float32(a*s + b*c)
	}
}

func ropeNeoxRef(vec []float32, headDim, rotaryDim, pos int, theta float64) {
	half := headDim / 2
	halfRot := rotaryDim / 2
	for i := 0; i < halfRot; i++ {
		freq := float64(pos) / math.Pow(theta, float64(2*i)/float64(rotaryDim))
		c, s := math.Cos(freq), math.Sin(freq)
		a, b := float64(vec[i]), float64(vec[i+half])
		vec[i] = float32(a*c - b*s)
		vec[i+half] = float32(a*s + b*c)
	}
}

func ropeInterleavedRef(vec []float32, headDim, pos int, theta float64) {
	half := headDim / 2
	for i := 0; i < half; i++ {
		freq := float64(pos) / math.Pow(theta, float64(2*i)/float64(headDim))
		c, s := math.Cos(freq), math.Sin(freq)
		a, b := float64(vec[2*i]), float64(vec[2*i+1])
		vec[2*i] = float32(a*c - b*s)
		vec[2*i+1] = float32(a*s + b*c)
	}
}

func floatsClose(a, b []float32, tol float32) bool {
	for i := range a {
		d := a[i] - b[i]
		if d < 0 {
			d = -d
		}
		if d > tol {
			return false
		}
	}
	return true
}

func ropeBatchedRun(t *testing.T, bh *harness.Raw, B, nHeads, nKVHeads, headDim, tokenPos int, modeArg uint32, qkData []byte) (q, k []float32) {
	t.Helper()
	qRow := nHeads * headDim
	kRow := nKVHeads * headDim
	qN := int64(B * qRow)
	kN := int64(B * kRow)

	actBuf, err := bh.D.Alloc((qN + kN) * 4)
	require.NoError(t, err)
	defer bh.D.Free(actBuf)
	require.NoError(t, bh.D.MemcpyH2D(actBuf, qkData))

	state := make([]uint32, 16)
	state[0] = uint32(tokenPos)
	state[1] = 4096
	state[3] = uint32(B)
	dState, err := bh.D.Alloc(int64(len(state)) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dState)
	require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&state[0])), len(state)*4)))

	mkc := func(v uint32) backend.DevicePtr {
		p, e := bh.D.Alloc(4)
		require.NoError(t, e)
		require.NoError(t, bh.D.MemcpyH2D(p, unsafe.Slice((*byte)(unsafe.Pointer(&v)), 4)))
		return p
	}
	mkcf := func(v float32) backend.DevicePtr {
		p, e := bh.D.Alloc(4)
		require.NoError(t, e)
		require.NoError(t, bh.D.MemcpyH2D(p, unsafe.Slice((*byte)(unsafe.Pointer(&v)), 4)))
		return p
	}
	cH, cKV, cHD := mkc(uint32(nHeads)), mkc(uint32(nKVHeads)), mkc(uint32(headDim))
	cTheta, cRot, cMode := mkcf(10000.0), mkcf(float32(headDim)), mkc(modeArg)
	defer func() {
		for _, p := range []backend.DevicePtr{cH, cKV, cHD, cTheta, cRot, cMode} {
			bh.D.Free(p)
		}
	}()

	fn, err := bh.ICBKernel("rope_pairwise_kernel")
	require.NoError(t, err)
	totalThreads := nHeads * (headDim / 2)
	icb, err := bh.D.NewPlannedCommandBuffer(1)
	require.NoError(t, err)
	cmd := icb.CommandAtIndex(0)
	cmd.SetComputePipelineState(fn)
	cmd.SetKernelBuffer(actBuf.Offset(0, qN*4), 0, 0)
	cmd.SetKernelBuffer(actBuf.Offset(qN*4, kN*4), 0, 1)
	cmd.SetKernelBuffer(dState, 0, 2)
	cmd.SetKernelBuffer(cH, 0, 3)
	cmd.SetKernelBuffer(cKV, 0, 4)
	cmd.SetKernelBuffer(cHD, 0, 5)
	cmd.SetKernelBuffer(cTheta, 0, 6)
	cmd.SetKernelBuffer(cRot, 0, 7)
	cmd.SetKernelBuffer(cMode, 0, 8)
	cmd.ConcurrentDispatchThreadgroups([3]uint32{uint32((totalThreads + 127) / 128), 1, 1}, [3]uint32{128, 1, 1})

	res := []backend.DevicePtr{actBuf, dState, cH, cKV, cHD, cTheta, cRot, cMode}
	require.NoError(t, bh.D.ExecutePlannedBulk(icb, 1, bh.Ctx.Stream, res))
	require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, bh.D.SynchronizeDevice())

	out := make([]float32, qN+kN)
	require.NoError(t, bh.D.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), actBuf))
	return out[:qN], out[qN:]
}

const ropeGeneralScript = `
import torch, protocol
ins, p, blobs = protocol.load()
rows, H, KV, D, RD = [int(p[k]) for k in ("rows", "H", "KV", "D", "RD")]
base, neox = float(p["base"]), bool(p["neox"])
f64 = torch.float64
pos = torch.tensor([float(v) for v in p["positions"]], dtype=f64)
q = torch.tensor(ins["q"], dtype=f64).reshape(rows, H, D)
k = torch.tensor(ins["k"], dtype=f64).reshape(rows, KV, D)
half, nrot = D // 2, RD // 2
inv = base ** (-torch.arange(0, nrot, dtype=f64) * 2.0 / RD)
if neox:
    inv = torch.cat([inv, torch.zeros(half - nrot, dtype=f64)])
    ang = torch.outer(pos, inv)
    emb = torch.cat([ang, ang], dim=-1)
    cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
    def rot_half(x):
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    def f(x):
        return x * cos + rot_half(x) * sin
else:
    ang = torch.outer(pos, inv)
    z = torch.polar(torch.ones_like(ang), ang)[:, None, :]
    def f(x):
        xr = x[..., :RD].reshape(x.shape[0], x.shape[1], nrot, 2).contiguous()
        yr = torch.view_as_real(torch.view_as_complex(xr) * z).reshape(x.shape[0], x.shape[1], RD)
        return torch.cat([yr, x[..., RD:]], dim=-1)
protocol.save(y=torch.cat([f(q).reshape(-1), f(k).reshape(-1)]))
`

// ropeTorchRef runs ropeGeneralScript and returns (q_ref, k_ref).
func ropeTorchRef(t *testing.T, env *torchref.Env, rows, H, KV, D, RD int, base float32, neox bool,
	positions []int, q, k []float32) ([]float32, []float32) {
	t.Helper()
	ref := env.Run(t, ropeGeneralScript, map[string]any{
		"rows": rows, "H": H, "KV": KV, "D": D, "RD": RD,
		"base": float64(base), "neox": neox, "positions": positions,
	}, map[string]torchref.Tensor{
		"q": torchref.T(q, rows, H, D),
		"k": torchref.T(k, rows, KV, D),
	})
	y := ref["y"].Data
	require.Len(t, y, len(q)+len(k))
	return y[:len(q)], y[len(q):]
}

func ropeRunVM(t *testing.T, h *harness.Harness, mode gprogram.RoPEMode, H, KV, D, RD int,
	base float32, rows, tokenPos int, seqPos []int32, batchedDecode bool, q, k []float32) ([]float32, []float32) {
	t.Helper()
	nq, nk := len(q), len(k)
	require.Equal(t, rows*H*D, nq)
	require.Equal(t, rows*KV*D, nk)
	kOff := uint64(nq)
	total := nq + nk

	ps := make([]int32, rows)
	copy(ps, seqPos)
	dSeq, err := h.Driver.Alloc(int64(rows) * 4)
	require.NoError(t, err)
	defer h.Driver.Free(dSeq)
	require.NoError(t, h.Driver.MemcpyH2D(dSeq, unsafe.Slice((*byte)(unsafe.Pointer(&ps[0])), rows*4)))

	rd := RD
	if rd == D {
		rd = 0
	}
	kb := gprogram.NewProgramBuilder()
	kb.RoPEAdvanced(0, kOff, H, KV, D, gprogram.RoPEConfig{
		Mode: mode, ThetaBase: base, RotaryDim: rd, Scale: 1.0, BatchedDecode: batchedDecode,
	})
	prog, err := kb.Build()
	require.NoError(t, err)

	rt := gengine.NewVMRunner(h.Driver, h.MathEng)
	defer rt.Close()
	require.NoError(t, rt.EnsureBuffers(total+64))
	uploadAct(t, h, rt, 0, q)
	uploadAct(t, h, rt, kOff, k)
	st := gprogram.VMRuntimeState{TokenPos: int32(tokenPos), MaxSeqLen: 4096, ActiveBatchSize: int32(rows)}
	require.NoError(t, rt.ExecutePlanned(h.Ctx, prog, st, total, gengine.VMBuffers{SeqPos: dSeq}))
	h.Synchronize(t)
	return downloadAct(t, h, rt, 0, nq), downloadAct(t, h, rt, kOff, nk)
}

const ropeMRoPEScript = `
import torch, protocol
ins, p, blobs = protocol.load()
rows, H, KV, D = [int(p[k]) for k in ("rows", "H", "KV", "D")]
s0, s1 = int(p["s0"]), int(p["s1"])
base, neox = float(p["base"]), bool(p["neox"])
f64 = torch.float64
half = D // 2
s2 = half - s0 - s1
secs = [s0, s1, s2]
pos = torch.tensor([float(v) for v in p["positions"]], dtype=f64).reshape(3, rows)  # [axis, row]
q = torch.tensor(ins["q"], dtype=f64).reshape(rows, H, D)
k = torch.tensor(ins["k"], dtype=f64).reshape(rows, KV, D)
inv = base ** (-torch.arange(0, half, dtype=f64) * 2.0 / D)
freqs = pos[:, :, None] * inv[None, None, :]            # [3, rows, half]
if neox:
    emb = torch.cat([freqs, freqs], dim=-1)             # [3, rows, D]
    cos3, sin3 = emb.cos(), emb.sin()
    msec = secs * 2
    def pick(t3):
        chunks = torch.split(t3, msec, dim=-1)
        return torch.cat([c[i % 3] for i, c in enumerate(chunks)], dim=-1)  # [rows, D]
    cos, sin = pick(cos3)[:, None, :], pick(sin3)[:, None, :]
    def rot_half(x):
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    def f(x):
        return x * cos + rot_half(x) * sin
else:
    axis = [0] * s0 + [1] * s1 + [2] * s2
    ang = torch.stack([freqs[axis[j], :, j] for j in range(half)], dim=-1)  # [rows, half]
    z = torch.polar(torch.ones_like(ang), ang)[:, None, :]
    def f(x):
        xr = x.reshape(x.shape[0], x.shape[1], half, 2).contiguous()
        return torch.view_as_real(torch.view_as_complex(xr) * z).reshape(x.shape)
protocol.save(y=torch.cat([f(q).reshape(-1), f(k).reshape(-1)]))
`

func int32SliceToBytes(v []int32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

func TestRoPEInterleavedDev(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name                      string
		nHeads, nKV, headDim, pos int
	}{
		{"PositionZeroIsIdentity", 4, 4, 8, 0},
		{"MHA", 4, 4, 64, 37},
		{"GQAFewerKVHeads", 8, 2, 32, 120},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			q := harness.GenerateRandomFloats(2201, tc.nHeads*tc.headDim, -2, 2)
			k := harness.GenerateRandomFloats(2202, tc.nKV*tc.headDim, -2, 2)
			state := newStateBlockAt(t, h, tc.pos)
			dQ, dK := h.AllocAndUploadFloats(t, q), h.AllocAndUploadFloats(t, k)
			defer func() {
				_ = h.Driver.Free(dQ)
				_ = h.Driver.Free(dK)
			}()

			require.NoError(t, h.MathEng.RoPEInterleavedDev(h.Ctx, dQ, dK, state.Ptr(), tc.nHeads, tc.nKV, tc.headDim, 10000))
			h.Synchronize(t)

			assertCloseF32(t, h.DownloadFloats(t, dQ, len(q)), ropeInterleavedOracle(q, tc.nHeads, tc.headDim, tc.pos, 10000), 2e-5, "rope q")
			assertCloseF32(t, h.DownloadFloats(t, dK, len(k)), ropeInterleavedOracle(k, tc.nKV, tc.headDim, tc.pos, 10000), 2e-5, "rope k")
		})
	}
}

func TestRoPEInterleavedBatchedDev(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name                                 string
		rows, nHeads, nKV, headDim, startPos int
	}{
		{"SingleRow", 1, 4, 4, 16, 9},
		{"Rows", 5, 4, 4, 64, 76},
		{"GQA", 3, 8, 2, 32, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			q := harness.GenerateRandomFloats(2211, tc.rows*tc.nHeads*tc.headDim, -2, 2)
			k := harness.GenerateRandomFloats(2212, tc.rows*tc.nKV*tc.headDim, -2, 2)
			state := newStateBlockAt(t, h, tc.startPos)
			dQ, dK := h.AllocAndUploadFloats(t, q), h.AllocAndUploadFloats(t, k)
			defer func() {
				_ = h.Driver.Free(dQ)
				_ = h.Driver.Free(dK)
			}()

			require.NoError(t, h.MathEng.RoPEInterleavedBatchedDev(h.Ctx, dQ, dK, state.Ptr(), tc.rows, tc.nHeads, tc.nKV, tc.headDim, 10000))
			h.Synchronize(t)

			gotQ, gotK := h.DownloadFloats(t, dQ, len(q)), h.DownloadFloats(t, dK, len(k))
			qr, kr := tc.nHeads*tc.headDim, tc.nKV*tc.headDim
			for r := 0; r < tc.rows; r++ {
				assertCloseF32(t, gotQ[r*qr:(r+1)*qr], ropeInterleavedOracle(q[r*qr:(r+1)*qr], tc.nHeads, tc.headDim, tc.startPos+r, 10000), 2e-5, fmt.Sprintf("rope q row %d", r))
				assertCloseF32(t, gotK[r*kr:(r+1)*kr], ropeInterleavedOracle(k[r*kr:(r+1)*kr], tc.nKV, tc.headDim, tc.startPos+r, 10000), 2e-5, fmt.Sprintf("rope k row %d", r))
			}
		})
	}
}

// ropeInterleavedOracle rotates adjacent pairs (2i, 2i+1) of every head by pos * theta^(-2i/headDim).
func ropeInterleavedOracle(x []float32, heads, headDim, pos int, theta float64) []float32 {
	out := make([]float32, len(x))
	for h := 0; h < heads; h++ {
		for i := 0; i < headDim/2; i++ {
			s, c := math.Sincos(float64(pos) * math.Pow(theta, -float64(2*i)/float64(headDim)))
			a, b := float64(x[h*headDim+2*i]), float64(x[h*headDim+2*i+1])
			out[h*headDim+2*i] = float32(a*c - b*s)
			out[h*headDim+2*i+1] = float32(a*s + b*c)
		}
	}
	return out
}

func TestRoPELeading(t *testing.T) {
	p := newInklingPair(t)
	const heads, kv, d, theta = 8, 2, 64, 10000.0
	state := make([]int32, 16)
	state[0] = 40
	padded := make([]int32, 70) // positions nobody asks for
	for i := range padded {
		padded[i] = -1
	}
	three := []int32{1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 100, 200, 300, 400, 500}
	for _, tc := range []struct {
		name                       string
		rows, rot, batched, stride int
		pairsH, pairsW             int
		positions                  []int32
	}{
		{"one row, part of the head", 1, 24, 0, 0, 0, 0, padded},
		{"consecutive rows, whole head", 5, 64, 0, 0, 0, 0, padded},
		{"own positions, padding stays", 5, 24, 1, 0, 0, 0, []int32{7, 900, -1, 0, 3}},
		{"three axes", 5, 24, 0, 5, 4, 3, three},
	} {
		state := append([]int32(nil), state...)
		state[3] = int32(tc.rows)
		b := []buf{bf(harness.GenerateRandomFloats(9020, tc.rows*heads*d, -2, 2)), bf(harness.GenerateRandomFloats(9021, tc.rows*kv*d, -2, 2)), bi(state)}
		a := []any{uint32(heads), uint32(kv), uint32(d), uint32(tc.rot), float32(theta), uint32(tc.batched), uint32(tc.stride), uint32(tc.pairsH), uint32(tc.pairsW), bi(tc.positions)}
		for out, what := range []string{"q", "k"} {
			t.Run(tc.name+", "+what, func(t *testing.T) {
				g, c := p.run(t, backend.KERNEL_ROPE_LEADING, [3]uint32{uint32(heads*tc.rot/2+127) / 128, 1, 1}, [3]uint32{128, 1, 1}, b, a, out)
				requireClose(t, g, c, 1e-4)
			})
		}
	}
	t.Run("rows spread over the grid", func(t *testing.T) {
		wide, ok := p.gpu.Driver.(interface{ WideBatchGrid() int })
		if !ok || wide.WideBatchGrid() <= 1 {
			t.Logf("%s runs one block for all rows", p.gpu.Driver.Name())
			return
		}
		const rows = 70
		state := append([]int32(nil), state...)
		state[3] = rows
		b := []buf{bf(harness.GenerateRandomFloats(9022, rows*heads*d, -2, 2)), bf(harness.GenerateRandomFloats(9023, rows*kv*d, -2, 2)), bi(state)}
		a := []any{uint32(heads), uint32(kv), uint32(d), uint32(24), float32(theta), uint32(0), uint32(0), uint32(0), uint32(0), bi(padded)}
		g, c := p.run(t, backend.KERNEL_ROPE_LEADING, [3]uint32{1, uint32(wide.WideBatchGrid()), 1}, [3]uint32{128, 1, 1}, b, a, 0)
		requireClose(t, g, c, 1e-4)
	})
}

func TestRoPEAxial(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("pairs of neighbours, rows on the even and columns on the odd frequencies", func(t *testing.T) {
		const rows, heads, dim, theta = 7, 3, 16, 10000.0
		hPos, wPos := []int32{0, 0, 1, 2, 5, 40, 109}, []int32{0, 1, 0, 3, 5, 109, 40}
		in := harness.GenerateRandomFloats(9010, rows*heads*dim, -2, 2)
		want := make([]float64, len(in))
		for i := 0; i < len(in); i += 2 {
			pair, pos := i%dim/2, hPos[i/(heads*dim)]
			exponent := 4 * pair // of theta^(-1/dim)
			if pair >= dim/4 {
				pos, exponent = wPos[i/(heads*dim)], 4*(pair-dim/4)+2
			}
			sin, cos := math.Sincos(float64(pos) * math.Pow(theta, -float64(exponent)/dim))
			a, b := float64(in[i]), float64(in[i+1])
			want[i], want[i+1] = a*cos-b*sin, a*sin+b*cos
		}
		dX, dH, dW := h.AllocAndUploadFloats(t, in), h.AllocAndUploadBytes(t, int32SliceToBytes(hPos)), h.AllocAndUploadBytes(t, int32SliceToBytes(wPos))
		for _, p := range []backend.DevicePtr{dX, dH, dW} {
			defer func() { _ = h.Driver.Free(p) }()
		}
		groups := uint32(rows*heads*dim/2+255) / 256
		require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, backend.KERNEL_ROPE_AXIAL, [3]uint32{groups, 1, 1}, [3]uint32{256, 1, 1},
			[]backend.DevicePtr{dX, dH, dW}, []any{int32(rows), int32(heads), int32(dim), float32(theta)}))
		h.Synchronize(t)
		for i, got := range h.DownloadFloats(t, dX, len(in)) {
			assert.InDelta(t, want[i], got, 2e-4, "value %d", i)
		}
	})
}
