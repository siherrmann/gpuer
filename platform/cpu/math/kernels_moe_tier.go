package math

import (
	binenc "encoding/binary"
	"fmt"
	stdmath "math"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
)

// Tiered expert units (backend.MoETierUnit): the CPU mirror of the moe_gate_up_<fmt> and moe_down_<fmt> kernels of
// quantization_moe.metal for the t3_2 and p5_1 formats.
//
//	moe_gate_up_t3_2, moe_gate_up_p5_1   x, table, counts, pairs, active, nActive, out | nTok, inDim, outDim, topK
//	moe_down_t3_2, moe_down_p5_1         (same signature; x rows are indexed by pair)
//
// Each kernel computes only the experts whose unit stores the projection in its format.

// tritDigit is digit n (0 most significant) of a byte holding trits as ceil(256 q / 3^m): ((b * 3^n) & 255) * 3 >> 8.
func tritDigit(b byte, n int) int {
	pw := [5]int{1, 3, 9, 27, 81}
	return ((int(b) * pw[n]) & 0xFF) * 3 >> 8
}

// tritChunk decodes the 32 trits (0..2) of chunk c of a 128-trit part stored as 24 five-trit bytes qs and two
// four-trit bytes qh: weight 4i + l is qs[4c+l] digit i for i <= 4, qs[16+2c] / qs[17+2c] digit l for i = 5, 6, and
// for i = 7 qs[16+2c+l] digit 4 (l < 2) or qh[c/2] digit 2(c%2)+l-2.
func tritChunk(qs, qh []byte, c int, t *[32]int) {
	x0, x1, sh, p := qs[16+2*c], qs[17+2*c], qh[c>>1], 2*(c&1)
	for i := 0; i < 5; i++ {
		for l := 0; l < 4; l++ {
			t[4*i+l] = tritDigit(qs[4*c+l], i)
		}
	}
	for l := 0; l < 4; l++ {
		t[20+l] = tritDigit(x0, l)
		t[24+l] = tritDigit(x1, l)
	}
	t[28], t[29] = tritDigit(x0, 4), tritDigit(x1, 4)
	t[30], t[31] = tritDigit(sh, p), tritDigit(sh, p+1)
}

// dequantT3_2 decodes k values (a multiple of 512) of block_t3_2 rows: k[4] scale codes, qh[4][2], qs[4][24]; weight
// 128s + 32c + r is (trit - 1) * T3_2Grid(k[s]).
func dequantT3_2(row []byte, out []float32, k int) {
	var t [32]int
	for b := 0; b < k/512; b++ {
		blk := row[b*108:]
		for s := 0; s < 4; s++ {
			d := backend.T3_2Grid(blk[s])
			qh, qs := blk[4+2*s:6+2*s], blk[12+24*s:36+24*s]
			for c := 0; c < 4; c++ {
				tritChunk(qs, qh, c, &t)
				o := out[b*512+128*s+32*c:]
				for r := 0; r < 32; r++ {
					o[r] = float32(t[r]-1) * d
				}
			}
		}
	}
}

// dequantP5_1 decodes k values (a multiple of 128) of block_p5_1 rows: 38 code bytes then the fp16 scale. Chunk c
// (weights 32c..32c+31) owns code bytes A = qs[8c..8c+3], B = qs[8c+4..8c+7] and bits 12c..12c+11 of the 48-bit field
// qs[32..37]; each byte is a base-5 fraction read digit by digit (t = 5f, digit = t >> 8, f = t & 255).
func dequantP5_1(row []byte, out []float32, k int) {
	for b := 0; b < k/128; b++ {
		blk := row[b*40:]
		d := blockScaleHalf(blk, 38)
		var h uint64
		for i := 0; i < 6; i++ {
			h |= uint64(blk[32+i]) << (8 * i)
		}
		o := out[b*128:]
		digits := func(f, n, at int) {
			for i := 0; i < n; i++ {
				t := 5 * f
				o[at+4*i] = float32((t>>8)-2) * d
				f = t & 0xFF
			}
		}
		for c := 0; c < 4; c++ {
			for j := 0; j < 4; j++ {
				a, bb := int(blk[8*c+j]), int(blk[8*c+4+j])
				digits(a&0xFE, 3, 32*c+j)
				digits(bb&0xFE, 3, 32*c+12+j)
				digits(((a&1)|(bb&1)<<1|int((h>>(12*c+3*j))&7)<<2)<<3, 2, 32*c+24+j)
			}
		}
	}
}

// moeTierDequant decodes one row of k values of format qt.
func moeTierDequant(qt backend.QuantType, row []byte, out []float32, k int) {
	if qt == backend.QUANT_T_3_2 {
		dequantT3_2(row, out, k)
		return
	}
	dequantP5_1(row, out, k)
}

// moeTierExpertGEMV runs the gate/up (gateUp, SwiGLU) or down products of every active expert whose unit stores that
// projection in format qt.
func moeTierExpertGEMV(qt backend.QuantType, x []float32, table []byte, counts, pairs, active []int32, nActive int, out []float32,
	nTok, inDim, outDim, topK int, gateUp bool) error {
	elems, bytes, _ := backend.QuantBlock(qt)
	if inDim%elems != 0 {
		return fmt.Errorf("moe tier: inDim %d is not a whole number of %d-weight blocks", inDim, elems)
	}
	rowBytes := inDim / elems * bytes
	parallelFor(nActive*outDim, 16, func(lo, hi int) {
		wg := make([]float32, inDim)
		wu := make([]float32, inDim)
		for idx := lo; idx < hi; idx++ {
			e, row := int(active[idx/outDim]), idx%outDim
			n := int(counts[e])
			if n == 0 {
				continue
			}
			unit := unsafe.Slice((*byte)(*(*unsafe.Pointer)(unsafe.Pointer(&table[e*8]))), backend.MOE_TIER_HEADER_BYTES) // #nosec G103 -- the table holds the addresses of the expert blocks, which stay pinned while a kernel runs
			hdr := func(i int) int { return int(binenc.LittleEndian.Uint32(unit[4*i:])) }
			fmtIdx, off := 0, backend.MOE_TIER_HEADER_BYTES
			if !gateUp {
				fmtIdx, off = 1, hdr(3)
			}
			if backend.QuantType(hdr(fmtIdx)) != qt {
				continue
			}
			base := unsafe.Pointer(unsafe.SliceData(unit))                            // #nosec G103 -- the row lies inside the expert block whose layout the header states
			w0 := unsafe.Slice((*byte)(unsafe.Add(base, off+row*rowBytes)), rowBytes) // #nosec G103 -- the row lies inside the expert block whose layout the header states
			moeTierDequant(qt, w0, wg, inDim)
			if gateUp {
				moeTierDequant(qt, unsafe.Slice((*byte)(unsafe.Add(base, hdr(2)+row*rowBytes)), rowBytes), wu, inDim) // #nosec G103 -- the row lies inside the expert block whose layout the header states
			}
			for i := 0; i < n; i++ {
				pair := int(pairs[e*nTok+i])
				src := pair // down reads the pair's activation row, gate/up the token's hidden row
				if gateUp {
					src = pair / topK
				}
				xr := x[src*inDim : (src+1)*inDim]
				a := dotF32(wg[:inDim], xr)
				if gateUp {
					b := dotF32(wu[:inDim], xr)
					a = b * (a / (1 + float32(stdmath.Exp(float64(-a)))))
				}
				out[pair*outDim+row] = a
			}
		}
	})
	return nil
}

func init() {
	for _, qt := range backend.MoETierFormats {
		for _, gateUp := range []bool{true, false} {
			qt, gateUp := qt, gateUp
			regKernel(backend.MoETierExpertKernel(gateUp, false, qt), func(a *kargs) error {
				x, table, counts, pairs, active, nActive, out := a.f32(0), a.bytes(1), a.i32(2), a.i32(3), a.i32(4), a.i32(5), a.f32(6)
				nTok, inDim, outDim, topK := a.n(7), a.n(8), a.n(9), a.n(10)
				if a.err != nil {
					return a.err
				}
				return moeTierExpertGEMV(qt, x, table, counts, pairs, active, int(nActive[0]), out, nTok, inDim, outDim, topK, gateUp)
			})
		}
	}
}
