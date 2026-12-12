package backend

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestGemmMMAQuantCode(t *testing.T) {
	t.Run("every format gemm_mma reads has its kernel code", func(t *testing.T) {
		want := map[QuantType]uint32{QUANT_FP_32: 0, QUANT_FP_16: 1, QUANT_Q_4_K: 2, QUANT_Q_8_0: 3, QUANT_BF_16: 5,
			QUANT_Q_4_0: 7, QUANT_PQ_2_0: 8, QUANT_Q_4_1: 9, QUANT_Q_5_K: 13, QUANT_Q_6_K: 14}
		for q, code := range want {
			got, ok := GemmMMAQuantCode(q)
			assert.True(t, ok, "%v", q)
			assert.Equal(t, code, got, "%v", q)
		}
	})
	t.Run("a format it does not read is not ok", func(t *testing.T) {
		_, ok := GemmMMAQuantCode(QUANT_FP_8)
		assert.False(t, ok)
	})
}
