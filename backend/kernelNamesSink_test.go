package backend

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSinkPrefillSupported(t *testing.T) {
	t.Run("every head width of the h128 class carries them", func(t *testing.T) {
		for _, hd := range []int{96, 112, 128} {
			require.Truef(t, SinkPrefillSupported(hd), "head dim %d", hd)
		}
	})

	t.Run("no other class does", func(t *testing.T) {
		for _, hd := range []int{48, 64, 80, 256, 512} {
			require.Falsef(t, SinkPrefillSupported(hd), "head dim %d", hd)
		}
	})
}

func TestFlashPrefillWMMASinkKernel(t *testing.T) {
	t.Run("is the fp32 kernel without a KV format", func(t *testing.T) {
		assert.Equal(t, KernelName("flash_prefill_wmma_h128_sink_kernel"), FlashPrefillWMMASinkKernel(128, ""))
	})

	t.Run("names the KV format when there is one", func(t *testing.T) {
		assert.Equal(t, KernelName("flash_prefill_wmma_h128_sink_q8_0_kernel"),
			FlashPrefillWMMASinkKernel(128, KV_QUANT_Q_8_0))
	})

	t.Run("is the plain prefill kernel's name with the sink marker", func(t *testing.T) {
		plain := string(FlashPrefillWMMAKernel(128))
		sink := string(FlashPrefillWMMASinkKernel(128, ""))
		assert.Equal(t, strings.Replace(plain, "_kernel", "_sink_kernel", 1), sink)
	})
}
