package backend

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMoEGroupedTierKernels(t *testing.T) {
	t.Run("lists the grouped form of every tier format and projection", func(t *testing.T) {
		var want []KernelName
		for _, gateUp := range []bool{true, false} {
			for _, qt := range MoETierFormats {
				want = append(want, MoETierExpertKernel(gateUp, true, qt))
			}
		}
		assert.Equal(t, want, MoEGroupedTierKernels())
	})
}

func TestMoETierGroupedMinPairs(t *testing.T) {
	t.Run("t3_2 gate/up crosses over where the decode form takes its 16-pair chunk", func(t *testing.T) {
		assert.Equal(t, 5, MoETierGroupedMinPairs(true, QUANT_T_3_2))
	})

	t.Run("every other projection takes the grouped form from 2 pairs", func(t *testing.T) {
		assert.Equal(t, 2, MoETierGroupedMinPairs(true, QUANT_P_5_1))
		assert.Equal(t, 2, MoETierGroupedMinPairs(false, QUANT_T_3_2))
		assert.Equal(t, 2, MoETierGroupedMinPairs(false, QUANT_P_5_1))
	})
}

func TestMoEGroupedKernels(t *testing.T) {
	t.Run("lists the whole grouped family", func(t *testing.T) {
		assert.Equal(t, []KernelName{
			KERNEL_MOE_GATE_UP_GROUPED_Q4_1,
			KERNEL_MOE_GATE_UP_SITU_GROUPED_Q4_1,
			KERNEL_MOE_DOWN_GROUPED_Q4_1,
		}, MoEGroupedKernels())
	})

	t.Run("every name is a grouped q4_1 kernel", func(t *testing.T) {
		for _, n := range MoEGroupedKernels() {
			require.Truef(t, strings.Contains(string(n), "_grouped_"), "%s", n)
			require.Truef(t, strings.HasSuffix(string(n), "_q4_1_kernel"), "%s", n)
		}
	})

	t.Run("none of them is a moe_wmma kernel: another family entirely", func(t *testing.T) {
		for _, n := range MoEGroupedKernels() {
			require.NotContainsf(t, string(n), "wmma", "%s", n)
		}
	})

	t.Run("the launch geometry is what the shader requires", func(t *testing.T) {
		assert.Equal(t, 64, MoEGroupedRowsPerBlock)
		assert.Equal(t, 256, MoEGroupedThreads)
	})

	t.Run("down crosses over at three pairs and gate up at five", func(t *testing.T) {
		assert.Equal(t, 3, MOE_GROUPED_MIN_PAIRS_DOWN)
		assert.Equal(t, 5, MOE_GROUPED_MIN_PAIRS_GATE_UP)
	})
}
