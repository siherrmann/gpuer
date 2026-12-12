package math

import (
	binenc "encoding/binary"
	stdmath "math"
	"math/rand"
	"runtime"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// tritByte packs trits d (0..2, digit 0 most significant) as ggml-common.h states it: ceil(256 q / 3^n),
// q = sum d_j 3^(n-1-j).
func tritByte(d ...int) byte {
	q, p := 0, 1
	for _, v := range d {
		q = 3*q + v
		p *= 3
	}
	return byte((256*q + p - 1) / p)
}

// packTritPart is the spec's layout of 128 trits t (weight order) into 24 five-trit bytes and 2 four-trit bytes.
func packTritPart(t []int) (qs [24]byte, qh [2]byte) {
	for c := 0; c < 4; c++ {
		w := t[32*c:]
		for l := 0; l < 4; l++ {
			qs[4*c+l] = tritByte(w[l], w[4+l], w[8+l], w[12+l], w[16+l])
		}
		qs[16+2*c] = tritByte(w[20], w[21], w[22], w[23], w[28])
		qs[17+2*c] = tritByte(w[24], w[25], w[26], w[27], w[29])
	}
	for h := 0; h < 2; h++ {
		a, b := t[32*2*h:], t[32*(2*h+1):]
		qh[h] = tritByte(a[30], a[31], b[30], b[31])
	}
	return qs, qh
}

// encodeT3_2 packs 512 codes (-1..1) and four scale codes into one block_t3_2.
func encodeT3_2(codes []int, k [4]byte) []byte {
	blk := make([]byte, 108)
	copy(blk, k[:])
	for s := 0; s < 4; s++ {
		t := make([]int, 128)
		for i := range t {
			t[i] = codes[128*s+i] + 1
		}
		qs, qh := packTritPart(t)
		copy(blk[4+2*s:], qh[:])
		copy(blk[12+24*s:], qs[:])
	}
	return blk
}

// encodeP5_1 packs 128 codes (-2..2) and an fp16 scale into one block_p5_1, as ggml-common.h states it.
func encodeP5_1(codes []int, d uint16) []byte {
	blk := make([]byte, 40)
	frac := func(q, den, scale int) int { return (q*scale + den - 1) / den }
	var h uint64
	for c := 0; c < 4; c++ {
		u := func(i int) int { return codes[32*c+i] + 2 }
		for j := 0; j < 4; j++ {
			p := frac(5*u(24+j)+u(28+j), 25, 32)
			blk[8*c+j] = byte(frac(25*u(j)+5*u(4+j)+u(8+j), 125, 128)<<1 | p&1)
			blk[8*c+4+j] = byte(frac(25*u(12+j)+5*u(16+j)+u(20+j), 125, 128)<<1 | p>>1&1)
			h |= uint64(p>>2) << (12*c + 3*j)
		}
	}
	for i := 0; i < 6; i++ {
		blk[32+i] = byte(h >> (8 * i))
	}
	binenc.LittleEndian.PutUint16(blk[38:], d)
	return blk
}

// randCodes are n codes drawn from -lim..lim.
func randCodes(r *rand.Rand, n, lim int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = r.Intn(2*lim+1) - lim
	}
	return out
}

func TestTritDigit(t *testing.T) {
	t.Run("reads every digit of every packed byte back", func(t *testing.T) {
		for v := 0; v < 243; v++ {
			d := []int{v / 81, v / 27 % 3, v / 9 % 3, v / 3 % 3, v % 3}
			b := tritByte(d...)
			for n := range d {
				assert.Equal(t, d[n], tritDigit(b, n), "value %d digit %d", v, n)
			}
		}
	})
}

func TestTritChunk(t *testing.T) {
	t.Run("places every trit of a part at its weight", func(t *testing.T) {
		trits := randCodes(rand.New(rand.NewSource(1)), 128, 1)
		for i := range trits {
			trits[i]++
		}
		qs, qh := packTritPart(trits)
		for c := 0; c < 4; c++ {
			var got [32]int
			tritChunk(qs[:], qh[:], c, &got)
			assert.Equal(t, trits[32*c:32*c+32], got[:], "chunk %d", c)
		}
	})
}

func TestDequantT3_2(t *testing.T) {
	t.Run("each code times its sub-block's grid scale", func(t *testing.T) {
		r := rand.New(rand.NewSource(2))
		codes := randCodes(r, 1024, 1)
		ks := [][4]byte{{1, 90, 200, 255}, {0, 7, 128, 33}}
		row := append(encodeT3_2(codes[:512], ks[0]), encodeT3_2(codes[512:], ks[1])...)
		out := make([]float32, 1024)
		dequantT3_2(row, out, 1024)
		for i, c := range codes {
			assert.Equal(t, float32(c)*backend.T3_2Grid(ks[i/512][i%512/128]), out[i], "weight %d", i)
		}
	})
}

func TestDequantP5_1(t *testing.T) {
	t.Run("each code times the block scale", func(t *testing.T) {
		r := rand.New(rand.NewSource(3))
		codes := randCodes(r, 256, 2)
		row := append(encodeP5_1(codes[:128], 0x3c00), encodeP5_1(codes[128:], 0xb800)...) // 1, -0.5
		out := make([]float32, 256)
		dequantP5_1(row, out, 256)
		for i, c := range codes {
			d := float32(1)
			if i >= 128 {
				d = -0.5
			}
			assert.Equal(t, float32(c)*d, out[i], "weight %d", i)
		}
	})
}

func TestMoeTierDequant(t *testing.T) {
	t.Run("picks the decoder of the format", func(t *testing.T) {
		codes := randCodes(rand.New(rand.NewSource(4)), 512, 1)
		out := make([]float32, 512)
		moeTierDequant(backend.QUANT_P_5_1, append(append(append(encodeP5_1(codes[:128], 0x3c00), encodeP5_1(codes[128:256], 0x3c00)...),
			encodeP5_1(codes[256:384], 0x3c00)...), encodeP5_1(codes[384:], 0x3c00)...), out, 512)
		assert.Equal(t, float32(codes[5]), out[5])
		moeTierDequant(backend.QUANT_T_3_2, encodeT3_2(codes, [4]byte{8, 8, 8, 8}), out, 512)
		assert.Equal(t, float32(codes[5])/1024, out[5])
	})
}

// tierMat is a rows x cols matrix of codes in format qt, its packed bytes and its values.
func tierMat(r *rand.Rand, qt backend.QuantType, rows, cols int) ([]byte, []float64) {
	var raw []byte
	var vals []float64
	for i := 0; i < rows*cols/128; i++ {
		if qt == backend.QUANT_P_5_1 {
			c := randCodes(r, 128, 2)
			raw = append(raw, encodeP5_1(c, 0x2c00)...) // 1/16
			for _, v := range c {
				vals = append(vals, float64(v)/16)
			}
			continue
		}
		if i%4 == 0 {
			k := [4]byte{28, 250, 201, 222}
			c := randCodes(r, 512, 1)
			raw = append(raw, encodeT3_2(c, k)...)
			for j, v := range c {
				vals = append(vals, float64(v)*float64(backend.T3_2Grid(k[j/128])))
			}
		}
	}
	return raw, vals
}

func TestMoeTierExpertGEMV(t *testing.T) {
	const nTok, H, I, topK = 3, 512, 512, 2
	r := rand.New(rand.NewSource(5))
	type unit struct {
		bytes          []byte
		gate, up, down []float64
	}
	formats := [][2]backend.QuantType{{backend.QUANT_T_3_2, backend.QUANT_P_5_1}, {backend.QUANT_P_5_1, backend.QUANT_T_3_2}}
	units := make([]unit, len(formats))
	table := make([]byte, 8*len(formats))
	for e, f := range formats {
		hdr, size, err := backend.MoETierUnit(f[0], f[1], H, I)
		require.NoError(t, err)
		g, gv := tierMat(r, f[0], I, H)
		u, uv := tierMat(r, f[0], I, H)
		d, dv := tierMat(r, f[1], H, I)
		b := append(append(append(hdr[:], g...), u...), d...)
		require.Len(t, b, int(size))
		units[e] = unit{b, gv, uv, dv}
		*(*unsafe.Pointer)(unsafe.Pointer(&table[8*e])) = unsafe.Pointer(&units[e].bytes[0])
	}
	// token t goes to experts 0 and 1: pair 2t to expert 0, pair 2t+1 to expert 1
	counts := make([]int32, moeMaxExperts)
	pairs := make([]int32, moeMaxExperts*nTok)
	for tok := 0; tok < nTok; tok++ {
		for e := 0; e < 2; e++ {
			pairs[e*nTok+int(counts[e])] = int32(tok*topK + e)
			counts[e]++
		}
	}
	active := []int32{0, 1}
	x := make([]float32, nTok*topK*I)
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	dot := func(w []float64, row, k int, xr []float32) float64 {
		var s float64
		for j := 0; j < k; j++ {
			s += w[row*k+j] * float64(xr[j])
		}
		return s
	}
	hidden := x[:nTok*H] // gate/up reads one hidden row per token, exactly nTok of them
	run := func(gateUp bool, out []float32) {
		in, inDim, outDim := x, I, H
		if gateUp {
			in, inDim, outDim = hidden, H, I
		}
		for _, qt := range backend.MoETierFormats {
			require.NoError(t, moeTierExpertGEMV(qt, in, table, counts, pairs, active, 2, out, nTok, inDim, outDim, topK, gateUp))
		}
	}

	t.Run("gate up is up times silu of gate for every pair", func(t *testing.T) {
		out := make([]float32, nTok*topK*I)
		run(true, out)
		for p := 0; p < nTok*topK; p++ {
			e, xr := p%2, hidden[p/topK*H:(p/topK+1)*H]
			for row := 0; row < I; row += 37 {
				a, b := dot(units[e].gate, row, H, xr), dot(units[e].up, row, H, xr)
				assert.InDelta(t, b*a/(1+stdmath.Exp(-a)), out[p*I+row], 2e-3, "pair %d row %d", p, row)
			}
		}
	})

	t.Run("down projects each pair row", func(t *testing.T) {
		out := make([]float32, nTok*topK*H)
		run(false, out)
		for p := 0; p < nTok*topK; p++ {
			for row := 0; row < H; row += 41 {
				assert.InDelta(t, dot(units[p%2].down, row, I, x[p*I:(p+1)*I]), out[p*H+row], 1e-3, "pair %d row %d", p, row)
			}
		}
	})

	t.Run("a format's kernel leaves the other format's experts alone", func(t *testing.T) {
		out := make([]float32, nTok*topK*H)
		require.NoError(t, moeTierExpertGEMV(backend.QUANT_T_3_2, x, table, counts, pairs, active, 2, out, nTok, I, H, topK, false))
		assert.Zero(t, out[0*H+5], "expert 0 stores down in p5_1")
		assert.NotZero(t, out[1*H+5], "expert 1 stores down in t3_2")
	})

	t.Run("a width that is no whole block is an error", func(t *testing.T) {
		require.Error(t, moeTierExpertGEMV(backend.QUANT_T_3_2, x, table, counts, pairs, active, 2, make([]float32, 8), nTok, 256, 1, topK, false))
	})
	runtime.KeepAlive(units)
}
