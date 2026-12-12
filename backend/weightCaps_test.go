package backend

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestQuantBlock(t *testing.T) {
	t.Run("a dense type stores one value per element", func(t *testing.T) {
		for qt, want := range map[QuantType]int{QUANT_FP_32: 4, QUANT_FP_16: 2, QUANT_BF_16: 2, QUANT_FP_8: 1} {
			elems, bytes, ok := QuantBlock(qt)
			require.Truef(t, ok, "%v", qt)
			require.Equalf(t, 1, elems, "%v", qt)
			require.Equalf(t, want, bytes, "%v", qt)
		}
	})

	t.Run("a block type stores a whole block", func(t *testing.T) {
		for qt, want := range map[QuantType][2]int{
			QUANT_Q_4_0:  {32, 18},
			QUANT_Q_4_1:  {32, 20},
			QUANT_Q_8_0:  {32, 34},
			QUANT_Q_4_K:  {256, 144},
			QUANT_Q_5_K:  {256, 176},
			QUANT_Q_6_K:  {256, 210},
			QUANT_PQ_2_0: {128, 34},
			QUANT_T_3_2:  {512, 108},
			QUANT_P_5_1:  {128, 40},
		} {
			elems, bytes, ok := QuantBlock(qt)
			require.Truef(t, ok, "%v", qt)
			require.Equalf(t, want[0], elems, "%v", qt)
			require.Equalf(t, want[1], bytes, "%v", qt)
		}
	})

	t.Run("a block never costs more than four bytes a value", func(t *testing.T) {
		// A quantisation that did would be bigger than fp32, which is the point
		// of none of them.
		for _, qt := range []QuantType{QUANT_Q_4_0, QUANT_Q_4_1, QUANT_Q_8_0, QUANT_Q_4_K, QUANT_Q_5_K, QUANT_Q_6_K, QUANT_PQ_2_0} {
			elems, bytes, ok := QuantBlock(qt)
			require.True(t, ok)
			require.LessOrEqualf(t, bytes, elems*4, "%v", qt)
		}
	})

	t.Run("a type without a fixed layout has none", func(t *testing.T) {
		elems, bytes, ok := QuantBlock(QUANT_UNKNOWN)
		assert.False(t, ok)
		assert.Zero(t, elems)
		assert.Zero(t, bytes)
	})
}
