package shaders

// Qwen4 QSA indexer parity: every qsa_* kernel and the QSA-restricted attention partial of the GPU backend against
// the CPU backend's own implementation (platform/cpu/math/kernels_qsa.go), which its unit tests pin to a float64
// reference and to a stable sort for the selection. Every case covers the fp32 pool and both quantized KV formats,
// two sequences of several rows each, and rows that do and do not end a compression group.

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

// qsaFormats are the KV pool formats every QSA kernel is defined for ("" = fp32).
var qsaFormats = []string{"", backend.KV_QUANT_Q_8_0, backend.KV_QUANT_Q_4_1}

// qsaPack stores vals in format f ("" = fp32, else through hostBlocks) and returns the bytes as 32-bit words, the
// unit the parity harness uploads.
func qsaPack(f string, vals []float32) []float32 {
	if f == "" {
		return append([]float32(nil), vals...)
	}
	raw := hostBlocks(f).quantizePool(vals)
	words := make([]float32, len(raw)/4)
	for i := range words {
		words[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return words
}

// qsaUnpack decodes the floats of format f from the words qsaPack produced (or a kernel wrote).
func qsaUnpack(f string, words []float32) []float32 {
	if f == "" {
		return words
	}
	raw := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(w))
	}
	return hostBlocks(f).dequantizePool(raw)
}

// qsaState is the state block of a dispatch of rowsPerSeq rows per sequence over sequences of perSeq floats.
func qsaState(slots, perSeq, rowsPerSeq int) []int32 {
	s := make([]int32, 16)
	s[1], s[12], s[13] = int32(slots), int32(perSeq), int32(rowsPerSeq)
	return s
}

func TestQSAGroupKeyParity(t *testing.T) {
	p := newInklingPair(t)
	const hd, G, rot, slots = 128, 4, 64, 64
	raw := harness.GenerateRandomFloats(60001, 2*slots*hd, -1, 1)
	gain := harness.GenerateRandomFloats(60002, hd, -0.5, 0.5)
	// Two sequences of five rows: the rows ending a group (3, 7, 11, 39) write a key, the others nothing.
	pos := []int32{3, 4, 5, 6, 7, 8, 9, 10, 11, 39}
	blockPos := make([]int32, 3*len(pos)) // T, H, W of the first token of every row's group; that of position 39 lies in an earlier tile
	for i := range blockPos {
		blockPos[i] = int32(i * 37 % 101)
	}
	for _, f := range qsaFormats {
		for name, axes := range map[string][3]uint32{"": {}, ", three axes": {uint32(len(pos)), 11, 10}} {
			t.Run("format_"+f+name, func(t *testing.T) {
				in := qsaPack(f, raw)
				b := []buf{bf(in), bf(make([]float32, len(in))), bf(gain), bi(qsaState(slots, slots*hd, 5))}
				a := []any{uint32(len(pos)), uint32(hd), uint32(G), uint32(rot), float32(1e7), float32(1e-6), uint32(0), axes[0], axes[1], axes[2], bi(pos), bi(blockPos)}
				g, c := p.run(t, string(backend.QSAGroupKeyKernel(f)), [3]uint32{uint32(len(pos)), 1, 1}, [3]uint32{32, 1, 1}, b, a, 1)
				tol := 2e-2
				if f == "" {
					tol = 1e-4
				}
				requireClose(t, qsaUnpack(f, g), qsaUnpack(f, c), tol)
			})
		}
	}
}

func TestQSAScoreParity(t *testing.T) {
	p := newInklingPair(t)
	const heads, hd, G, stride, slots = 4, 128, 4, 300, 1200
	q := harness.GenerateRandomFloats(60003, 6*heads*hd, -1, 1)
	keys := harness.GenerateRandomFloats(60004, 2*slots*hd, -1, 1)
	pos := []int32{2, 600, 1199, 3, 17, 1001}
	for _, f := range qsaFormats {
		t.Run("format_"+f, func(t *testing.T) {
			b := []buf{bf(q), bf(qsaPack(f, keys)), bf(make([]float32, 6*stride)), bi(qsaState(slots, slots*hd, 3))}
			a := []any{uint32(6), uint32(heads), uint32(hd), uint32(G), uint32(stride), float32(1 / math.Sqrt(hd)), bi(pos)}
			g, c := p.run(t, string(backend.QSAScoreKernel(f)), [3]uint32{64, 1, 1}, [3]uint32{256, 1, 1}, b, a, 2)
			requireClose(t, g, c, 1e-4)
		})
	}
}

func TestQSASelectParity(t *testing.T) {
	p := newInklingPair(t)
	const G, stride, budget = 4, 4096, 512
	scores := harness.GenerateRandomFloats(60005, 3*stride, 0, 4)
	// Ties at the threshold and a run of zero scores, the two cases where the tie index decides.
	for g := 0; g < stride; g += 7 {
		scores[stride+g] = 3.5
	}
	for g := 0; g < 1000; g++ {
		scores[2*stride+g] = 0
	}
	pos := []int32{16383, 16383, 2600}
	sel, cSel := p.run(t, string(backend.KERNEL_QSA_SELECT), [3]uint32{3, 1, 1}, [3]uint32{256, 1, 1},
		[]buf{bf(scores), bo(6), bi(qsaState(0, 0, 1))}, []any{uint32(3), uint32(G), uint32(stride), uint32(budget), bi(pos)}, 1)
	for i := range sel {
		require.Equal(t, math.Float32bits(cSel[i]), math.Float32bits(sel[i]), "word %d", i)
	}
}

func TestFlashDecodePartialQSAParity(t *testing.T) {
	p := newInklingPair(t)
	const nHeads, nKV, hd, G, stride, budget, maxSeq = 16, 2, 256, 4, 1024, 16, 4096
	for _, tc := range []struct {
		name string
		pos  []int32
	}{
		{"decode_long", []int32{3000}},
		{"prefill_8rows", []int32{2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007}},
		{"dense_short", []int32{40}},
	} {
		for _, f := range qsaFormats {
			t.Run(tc.name+"_format_"+f, func(t *testing.T) {
				rows := len(tc.pos)
				bh := rows * nHeads
				q := harness.GenerateRandomFloats(60006, bh*hd, -1, 1)
				k := harness.GenerateRandomFloats(60007, nKV*maxSeq*hd, -1, 1)
				v := harness.GenerateRandomFloats(60008, nKV*maxSeq*hd, -1, 1)
				scores := harness.GenerateRandomFloats(60009, rows*stride, 0, 1)
				selB := []buf{bf(scores), bo(2 * rows), bi(qsaState(0, 0, rows))}
				selA := []any{uint32(rows), uint32(G), uint32(stride), uint32(budget), bi(tc.pos)}
				_, sel := p.run(t, string(backend.KERNEL_QSA_SELECT), [3]uint32{uint32(rows), 1, 1}, [3]uint32{256, 1, 1}, selB, selA, 1)

				state := qsaState(maxSeq, 0, rows)
				state[0] = tc.pos[rows-1]
				grid, tg := [3]uint32{uint32(bh * 16 / 8), 1, 1}, [3]uint32{256, 1, 1}
				pb := []buf{bf(q), bf(qsaPack(f, k)), bf(qsaPack(f, v)), bo(bh * 16 * (hd + 2)), bi(state), bf(scores), bf(sel)}
				pa := []any{uint32(rows), uint32(nHeads), uint32(nKV), uint32(hd), uint32(0), float32(1 / math.Sqrt(hd)), float32(0), uint32(0),
					uint32(stride), uint32(G), bi(tc.pos)}
				gp, cp := p.run(t, string(backend.FlashDecodePartialQSAKernel(f)), grid, tg, pb, pa, 3)

				ma := []any{uint32(rows), uint32(nHeads), uint32(hd), uint32(0)}
				gm, _ := p.run(t, string(backend.KERNEL_FLASH_DECODE_MERGE), grid, tg, []buf{bf(gp), bo(bh * hd), bi(state)}, ma, 1)
				_, cm := p.run(t, string(backend.KERNEL_FLASH_DECODE_MERGE), grid, tg, []buf{bf(cp), bo(bh * hd), bi(state)}, ma, 1)
				requireClose(t, gm, cm, 1e-4)
			})
		}
	}
}
