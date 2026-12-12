package shaders

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/require"
)

// tierTrit is digit n (0 most significant) of a byte holding trits as ceil(256 q / 3^m), the T3_2 spec.
func tierTrit(b byte, n int) int {
	return ((int(b) * []int{1, 3, 9, 27, 81}[n]) & 0xFF) * 3 >> 8
}

// tierT3_2Weight is weight i of a T3_2 row: block i/512 = k[4] scale codes, qh[4][2], qs[4][24]; within sub-block s and
// chunk c of 32, weight 4j+l is qs[4c+l] digit j for j <= 4, qs[16+2c] / qs[17+2c] digit l for j = 5 / 6, and for j = 7
// qs[16+2c+l] digit 4 (l < 2) or qh[c/2] digit 2(c%2)+l-2.
func tierT3_2Weight(row []byte, i int) float64 {
	blk := row[i/512*108:]
	s, c, w := i%512/128, i%128/32, i%32
	qs, qh := blk[12+24*s:], blk[4+2*s:]
	j, l := w/4, w%4
	var t int
	switch {
	case j <= 4:
		t = tierTrit(qs[4*c+l], j)
	case j == 5:
		t = tierTrit(qs[16+2*c], l)
	case j == 6:
		t = tierTrit(qs[17+2*c], l)
	case l < 2:
		t = tierTrit(qs[16+2*c+l], 4)
	default:
		t = tierTrit(qh[c/2], 2*(c%2)+l-2)
	}
	return float64(t-1) * float64(backend.T3_2Grid(blk[s]))
}

// tierP5_1Weight is weight i of a P5_1 row: block i/128 = 38 code bytes and the fp16 scale; chunk c, lane j: byte
// A = qs[8c+j] holds weights j, 4+j, 8+j and B = qs[8c+4+j] weights 12+j, 16+j, 20+j as base-5 fractions in their top 7
// bits; weights 24+j, 28+j are a 5-bit fraction of the low bits of A and B and 3 bits of the 48-bit field qs[32..37].
func tierP5_1Weight(row []byte, i int) float64 {
	blk := row[i/128*40:]
	c, w := i%128/32, i%32
	digit := func(f, n int) int {
		for ; n > 0; n-- {
			f = (5 * f) & 0xFF
		}
		return (5*f)>>8 - 2
	}
	var h uint64
	for k := 0; k < 6; k++ {
		h |= uint64(blk[32+k]) << (8 * k)
	}
	j := w % 4
	a, b := int(blk[8*c+j]), int(blk[8*c+4+j])
	var v int
	switch {
	case w < 12:
		v = digit(a&0xFE, w/4)
	case w < 24:
		v = digit(b&0xFE, w/4-3)
	default:
		v = digit((a&1|(b&1)<<1|int(h>>(12*c+3*j))&7<<2)<<3, w/4-6)
	}
	return float64(v) * float64(halfToFloat(binary.LittleEndian.Uint16(blk[38:])))
}

// halfToFloat decodes an IEEE fp16 value.
func halfToFloat(h uint16) float32 {
	sign, exp, frac := uint32(h>>15), uint32(h>>10)&0x1F, uint32(h&0x3FF)
	switch {
	case exp == 0:
		v := float32(frac) / 1024 * float32(math.Exp2(-14))
		if sign == 1 {
			return -v
		}
		return v
	case exp == 31:
		return float32(math.Inf(1))
	}
	return math.Float32frombits(sign<<31 | (exp+112)<<23 | frac<<13)
}

// tierMatrix is a random rows x cols matrix of format qt with every scale in a sane range.
func tierMatrix(r *rand.Rand, qt backend.QuantType, rows, cols int) []byte {
	n, _ := backend.MoETierMatBytes(qt, rows, cols)
	b := make([]byte, n)
	r.Read(b)
	if qt == backend.QUANT_P_5_1 {
		for o := 0; o < len(b); o += 40 {
			binary.LittleEndian.PutUint16(b[o+38:], 0x2C00+uint16(r.Intn(0x400))) // 0.0625 .. 0.125
		}
		return b
	}
	for o := 0; o < len(b); o += 108 {
		for s := 0; s < 4; s++ {
			b[o+s] = byte(200 + r.Intn(56)) // grid 2^-4 .. 2^-2.3
		}
	}
	return b
}

// tierWeight is weight i of a row of format qt.
func tierWeight(qt backend.QuantType, row []byte, i int) float64 {
	if qt == backend.QUANT_T_3_2 {
		return tierT3_2Weight(row, i)
	}
	return tierP5_1Weight(row, i)
}

func TestMoETier(t *testing.T) {
	t.Run("routed experts of mixed tier formats match the reference", func(t *testing.T) {
		for _, tc := range []struct {
			name       string
			B, E, K, H int
			I          int
		}{
			{"decode", 1, 8, 4, 1024, 512},
			{"batch", 7, 8, 2, 512, 512},
			{"wide", 3, 16, 4, 2048, 512},
			{"prefill", 64, 8, 2, 512, 512},
		} {
			t.Run(tc.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				B, E, K, H, I := tc.B, tc.E, tc.K, tc.H, tc.I
				r := rand.New(rand.NewSource(int64(B*E + H)))
				type unit struct {
					gu, dn         backend.QuantType
					gate, up, down []byte
					guRow, downRow int
				}
				units := make([]unit, E)
				ptrs := make([]uint64, 2*E) // layer 0 is a decoy so the layer offset is exercised
				var bufs []backend.DevicePtr
				for e := range units {
					u := &units[e]
					u.gu, u.dn = backend.MoETierFormats[e%2], backend.MoETierFormats[e/2%2]
					u.gate, u.up, u.down = tierMatrix(r, u.gu, I, H), tierMatrix(r, u.gu, I, H), tierMatrix(r, u.dn, H, I)
					u.guRow, u.downRow = len(u.gate)/I, len(u.down)/H
					hdr, size, err := backend.MoETierUnit(u.gu, u.dn, H, I)
					require.NoError(t, err)
					blob := append(append(append(append([]byte(nil), hdr[:]...), u.gate...), u.up...), u.down...)
					require.Equal(t, int(size), len(blob))
					buf, err := d.Alloc(int64(len(blob)))
					require.NoError(t, err)
					defer d.Free(buf)
					require.NoError(t, d.MemcpyH2D(buf, blob))
					ptrs[E+e], ptrs[e] = uint64(gpuAddrOf(buf)), 0xdead0000
					bufs = append(bufs, buf)
				}
				declareUnits(t, d, bufs...)
				dTable, err := d.Alloc(int64(len(ptrs) * 8))
				require.NoError(t, err)
				defer d.Free(dTable)
				require.NoError(t, d.MemcpyH2D(dTable, u64Bytes(ptrs)))

				logits := harness.GenerateRandomFloats(int64(B*E+5), B*E, -3, 3)
				x := harness.GenerateRandomFloats(int64(B*H+9), B*H, -1, 1)
				hidden := harness.GenerateRandomFloats(int64(B*H+17), B*H, -1, 1)
				sc := gprogram.MoEScratchLayout(B, K)
				offLogits := uint64(0)
				offX := offLogits + uint64(B*E)
				offHidden := offX + uint64(B*H)
				offAct := offHidden + uint64(B*H)
				offY := offAct + uint64(B*K*I)
				offOut := offY + uint64(B*K*H)
				offScratch := offOut + uint64(B*H)
				act := make([]float32, offScratch+sc.Floats)
				copy(act[offLogits:], logits)
				copy(act[offX:], x)
				copy(act[offHidden:], hidden)
				dAct := bh.AllocFloats(t, act)
				defer d.Free(dAct)
				dW, err := d.Alloc(256)
				require.NoError(t, err)
				defer d.Free(dW)
				dUsage, err := d.Alloc(int64(2 * E * 4))
				require.NoError(t, err)
				defer d.Free(dUsage)
				require.NoError(t, d.MemcpyH2D(dUsage, make([]byte, 2*E*4)))

				prog, err := gprogram.NewProgramBuilder().
					MoERoute(offLogits, offScratch, B, E, K, gprogram.MOE_ROUTE_RENORM, 1, 1).
					MoEGateUp(offX, offAct, offScratch, B, H, I, K, 1, 1, E, gprogram.QUANT_MOE_TIER).
					MoEDown(offAct, offY, offScratch, B, I, H, K, 1, 1, E, gprogram.QUANT_MOE_TIER).
					MoECombine(offY, 0, offHidden, offOut, offScratch, B, H, K, false).Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dAct, Weights: dW, MoETable: dTable, MoEUsage: dUsage})
				require.NoError(t, err)
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				out := make([]float32, B*H)
				require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dAct.Offset(int64(offOut)*4, int64(B*H)*4)))

				ids, wts := moeRefRoute(logits, B, E, K, false, true, 1)
				dot := func(qt backend.QuantType, m []byte, rowBytes, row, k int, v []float64) float64 {
					var s float64
					for c := 0; c < k; c++ {
						s += tierWeight(qt, m[row*rowBytes:(row+1)*rowBytes], c) * v[c]
					}
					return s
				}
				var maxAbs float64
				want := make([]float64, B*H)
				for tk := 0; tk < B; tk++ {
					xv := make([]float64, H)
					for c := range xv {
						xv[c] = float64(x[tk*H+c])
						want[tk*H+c] = float64(hidden[tk*H+c])
					}
					for k := 0; k < K; k++ {
						u := units[ids[tk*K+k]]
						a := make([]float64, I)
						for row := range a {
							g, up := dot(u.gu, u.gate, u.guRow, row, H, xv), dot(u.gu, u.up, u.guRow, row, H, xv)
							a[row] = up * g / (1 + math.Exp(-g))
						}
						for row := 0; row < H; row++ {
							want[tk*H+row] += wts[tk*K+k] * dot(u.dn, u.down, u.downRow, row, I, a)
						}
					}
				}
				for _, v := range want {
					maxAbs = math.Max(maxAbs, math.Abs(v))
				}
				tol := maxAbs*2e-4 + 1e-4
				if moeTierGroupedForm(d, B, E, K) {
					// fp16 operands with fp32 accumulate, the bound moe_test.go's grouped q4_1 form takes too
					tol = maxAbs*2e-3 + 1e-3
				}
				for i := range want {
					require.InDelta(t, want[i], float64(out[i]), tol, "out %d (token %d col %d)", i, i/H, i%H)
				}
			})
		}
	})
}

// moeTierGroupedForm reports whether core/engine/compile compiles a tiered projection of this geometry to the grouped
// matrix-unit kernels for some format -- compileMoETier's own condition, repeated because the choice is made from the
// geometry and the driver's capability, not from what a case is called.
func moeTierGroupedForm(d backend.GPUDriver, B, E, K int) bool {
	g, ok := d.(interface{ MoEGroupedTier() bool })
	if !ok || !g.MoEGroupedTier() || E <= 0 {
		return false
	}
	for _, gateUp := range []bool{true, false} {
		for _, qt := range backend.MoETierFormats {
			if B*K/E >= backend.MoETierGroupedMinPairs(gateUp, qt) {
				return true
			}
		}
	}
	return false
}
