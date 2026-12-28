package backend

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/core/intconv"
)

// moeTier.go: the tiered expert unit, how a model whose routed experts are stored in more than one format (TernaryNet's
// T-Qwen4: most experts ternary, some five-level) lays out an expert for the moe_gate_up_<fmt> and moe_down_<fmt> kernels.
//
// A unit starts with a header of four little-endian uint32: the QuantType of gate and up, the QuantType of down, the byte
// offset of up and the byte offset of down from the unit start. Gate follows the header at MOE_TIER_HEADER_BYTES. Each
// format's kernel reads the header and computes only the experts stored in its format, so the kernels of all formats
// together cover every expert, each exactly once.

// MOE_TIER_HEADER_BYTES is the size of the header in front of a tiered unit's gate matrix.
const MOE_TIER_HEADER_BYTES = 16

// MoETierFormats are the formats a tiered unit's matrices may have, in the order their kernels run.
var MoETierFormats = []QuantType{QUANT_T_3_2, QUANT_P_5_1}

// MoETierMatBytes is the size of a rows x cols matrix of format qt (cols a whole number of its blocks).
func MoETierMatBytes(qt QuantType, rows, cols int) (int64, error) {
	elems, bytes, ok := QuantBlock(qt)
	if !ok || (qt != QUANT_T_3_2 && qt != QUANT_P_5_1) {
		return 0, fmt.Errorf("moe tier: quant type %d is not a tiered expert format", qt)
	}
	if cols%elems != 0 || rows < 1 {
		return 0, fmt.Errorf("moe tier: a %dx%d matrix is not a whole number of %d-weight blocks a row", rows, cols, elems)
	}
	return int64(rows) * int64(cols/elems) * int64(bytes), nil
}

// MoETierUnit lays out the unit of one expert of hidden width hidden and expert width inter: gate and up [inter, hidden]
// in guQ, down [hidden, inter] in downQ. It returns the header to write at the unit start and the unit's size.
func MoETierUnit(guQ, downQ QuantType, hidden, inter int) (header [MOE_TIER_HEADER_BYTES]byte, size int64, err error) {
	gu, err := MoETierMatBytes(guQ, inter, hidden)
	if err != nil {
		return header, 0, err
	}
	dn, err := MoETierMatBytes(downQ, hidden, inter)
	if err != nil {
		return header, 0, err
	}
	upOff := int64(MOE_TIER_HEADER_BYTES) + gu
	downOff := upOff + gu
	for i, v := range []uint32{intconv.To[uint32](guQ), intconv.To[uint32](downQ), intconv.To[uint32](upOff), intconv.To[uint32](downOff)} {
		binary.LittleEndian.PutUint32(header[4*i:], v)
	}
	return header, downOff + dn, nil
}

// t3_2Grid is the scale of every T3_2 code: 0 for code 0, else fp32(2^((k - 328) / 32)), the fixed table of the format.
var t3_2Grid = func() (g [256]float32) {
	for k := 1; k < 256; k++ {
		g[k] = float32(math.Exp2(float64(k-328) / 32))
	}
	return g
}()

// T3_2Grid is the scale a T3_2 sub-block of scale code k multiplies its trits by.
func T3_2Grid(k byte) float32 { return t3_2Grid[k] }
