package backend

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestMoEExpertKernel(t *testing.T) {
	t.Run("names the product, the form and the format", func(t *testing.T) {
		assert.Equal(t, KERNEL_MOE_GATE_UP_Q4_1, MoEExpertKernel(MOE_GATE_UP, false, QUANT_Q_4_1))
		assert.Equal(t, KERNEL_MOE_GATE_UP_SITU_WMMA_FP8B, MoEExpertKernel(MOE_GATE_UP_SITU, true, QUANT_FP_8_B))
		assert.Equal(t, KERNEL_MOE_UP_MXFP4, MoEExpertKernel(MOE_UP, false, QUANT_MX_FP_4))
		assert.Equal(t, KERNEL_MOE_DOWN_WMMA_F16, MoEExpertKernel(MOE_DOWN, true, QUANT_FP_16))
	})

	t.Run("a plain p5_1 unit does not take the kernel of the tiered units", func(t *testing.T) {
		assert.Equal(t, KERNEL_MOE_DOWN_PLAIN_P5_1, MoEExpertKernel(MOE_DOWN, false, QUANT_P_5_1))
		assert.NotEqual(t, MoETierExpertKernel(false, false, QUANT_P_5_1), MoEExpertKernel(MOE_DOWN, false, QUANT_P_5_1))
	})
}

func TestMoEExpertKernels(t *testing.T) {
	t.Run("every kernel of both forms is a backend kernel and none is listed twice", func(t *testing.T) {
		names, seen := KernelNames(), map[KernelName]bool{}
		for _, wmma := range []bool{false, true} {
			got := MoEExpertKernels(wmma)
			assert.Len(t, got, 4*len(MoEFormats))
			for _, n := range got {
				assert.Contains(t, names, n)
				assert.Falsef(t, seen[n], "%s", n)
				seen[n] = true
			}
		}
	})
}
