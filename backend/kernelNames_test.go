package backend

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type fakeKernelEngine struct{ have map[string]bool }

func (f fakeKernelEngine) HasKernel(name string) bool { return f.have[name] }

func TestKernelNames(t *testing.T) {
	names := KernelNames()
	t.Run("every name is unique, ends in _kernel and is never an _icb twin", func(t *testing.T) {
		seen := map[KernelName]bool{}
		for _, n := range names {
			require.Falsef(t, seen[n], "duplicate %q", n)
			seen[n] = true
			assert.Truef(t, strings.HasSuffix(n, "_kernel"), "%q", n)
			assert.NotContainsf(t, n, "_icb", "%q", n)
		}
	})
	t.Run("every name a family helper builds is listed", func(t *testing.T) {
		for _, hd := range []int{48, 80, 128, 256, 512} {
			w, _ := WindowedAttentionWMMAKernel(hd)
			assert.Contains(t, names, w)
			assert.Contains(t, names, FlashPrefillWMMAKernel(hd))
			for _, f := range KVQuantFormats {
				assert.Contains(t, names, FlashPrefillWMMAQuantKernel(hd, f))
			}
		}
		for _, f := range append([]string{""}, KVQuantFormats...) {
			assert.Contains(t, names, FlashPrefillWMMASinkKernel(128, f))
			assert.Contains(t, names, FlashDecodePartialRelBKernel(f))
			assert.Contains(t, names, AttnMassKernel(f))
		}
		for _, f := range KVQuantFormats {
			assert.Contains(t, names, KVStoreQuantKernel(f))
			assert.Contains(t, names, FlashDecodePartialQuantKernel(f))
		}
	})
}

func TestWmmaAttnClass(t *testing.T) {
	tests := []struct {
		name    string
		headDim int
		want    int
	}{
		{"tiny pads to 16 and uses h48", 1, 0},
		{"48 exactly", 48, 0},
		{"49 pads to 64 uses h80", 49, 1},
		{"80", 80, 1},
		{"96 uses h128", 96, 2},
		{"128", 128, 2},
		{"129 uses h256", 129, 3},
		{"256", 256, 3},
		{"300 uses h512", 300, 4},
		{"512", 512, 4},
		{"oversized clamps to last", 4096, 4},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, wmmaAttnClass(tt.headDim))
		})
	}
}

func TestFlashPrefillWMMAKernel(t *testing.T) {
	t.Run("class 48", func(t *testing.T) {
		assert.Equal(t, KernelName("flash_prefill_wmma_h48_kernel"), FlashPrefillWMMAKernel(40))
	})
	t.Run("class 256", func(t *testing.T) {
		assert.Equal(t, KernelName("flash_prefill_wmma_h256_kernel"), FlashPrefillWMMAKernel(256))
	})
	t.Run("oversized head clamps", func(t *testing.T) {
		assert.Equal(t, KernelName("flash_prefill_wmma_h512_kernel"), FlashPrefillWMMAKernel(10000))
	})
}

func TestWindowedAttentionWMMAKernel(t *testing.T) {
	tests := []struct {
		headDim  int
		wantName KernelName
		wantRows int
	}{
		{48, "windowed_attention_wmma_h48_kernel", 32},
		{80, "windowed_attention_wmma_h80_kernel", 32},
		{128, "windowed_attention_wmma_h128_kernel", 16},
		{512, "windowed_attention_wmma_h512_kernel", 16},
	}
	for _, tt := range tests {
		t.Run(string(tt.wantName), func(t *testing.T) {
			name, rows := WindowedAttentionWMMAKernel(tt.headDim)
			assert.Equal(t, tt.wantName, name)
			assert.Equal(t, tt.wantRows, rows)
		})
	}
}

func TestKVStoreQuantKernel(t *testing.T) {
	t.Run("q8_0", func(t *testing.T) {
		assert.Equal(t, KernelName("kv_store_q8_0_kernel"), KVStoreQuantKernel(KV_QUANT_Q_8_0))
	})
	t.Run("q4_1", func(t *testing.T) {
		assert.Equal(t, KernelName("kv_store_q4_1_kernel"), KVStoreQuantKernel(KV_QUANT_Q_4_1))
	})
}

func TestFlashDecodePartialQuantKernel(t *testing.T) {
	t.Run("q8_0", func(t *testing.T) {
		assert.Equal(t, KernelName("flash_decode_partial_q8_0_kernel"), FlashDecodePartialQuantKernel(KV_QUANT_Q_8_0))
	})
	t.Run("q4_1", func(t *testing.T) {
		assert.Equal(t, KernelName("flash_decode_partial_q4_1_kernel"), FlashDecodePartialQuantKernel(KV_QUANT_Q_4_1))
	})
}

func TestFlashPrefillWMMAQuantKernel(t *testing.T) {
	t.Run("class and format in name", func(t *testing.T) {
		assert.Equal(t, KernelName("flash_prefill_wmma_h128_q8_0_kernel"), FlashPrefillWMMAQuantKernel(100, KV_QUANT_Q_8_0))
	})
	t.Run("other format", func(t *testing.T) {
		assert.Equal(t, KernelName("flash_prefill_wmma_h48_q4_1_kernel"), FlashPrefillWMMAQuantKernel(32, KV_QUANT_Q_4_1))
	})
}

func TestSupportsKVQuant(t *testing.T) {
	store := string(KVStoreQuantKernel(KV_QUANT_Q_8_0))
	dec := string(FlashDecodePartialQuantKernel(KV_QUANT_Q_8_0))
	t.Run("engine without KernelSupport", func(t *testing.T) {
		assert.False(t, SupportsKVQuant(struct{}{}, KV_QUANT_Q_8_0))
	})
	t.Run("nil engine", func(t *testing.T) {
		assert.False(t, SupportsKVQuant(nil, KV_QUANT_Q_8_0))
	})
	t.Run("both kernels present", func(t *testing.T) {
		assert.True(t, SupportsKVQuant(fakeKernelEngine{map[string]bool{store: true, dec: true}}, KV_QUANT_Q_8_0))
	})
	t.Run("only store present", func(t *testing.T) {
		assert.False(t, SupportsKVQuant(fakeKernelEngine{map[string]bool{store: true}}, KV_QUANT_Q_8_0))
	})
	t.Run("only decode present", func(t *testing.T) {
		assert.False(t, SupportsKVQuant(fakeKernelEngine{map[string]bool{dec: true}}, KV_QUANT_Q_8_0))
	})
	t.Run("other format not supported", func(t *testing.T) {
		assert.False(t, SupportsKVQuant(fakeKernelEngine{map[string]bool{store: true, dec: true}}, KV_QUANT_Q_4_1))
	})
}

func TestFlashDecodePartialRelBKernel(t *testing.T) {
	t.Run("is the fp32 kernel without a KV format", func(t *testing.T) {
		assert.Equal(t, KERNEL_FLASH_DECODE_PARTIAL_RELB, FlashDecodePartialRelBKernel(""))
	})

	t.Run("names the KV format when there is one", func(t *testing.T) {
		assert.Equal(t, KERNEL_FLASH_DECODE_PARTIAL_RELB_Q8_0, FlashDecodePartialRelBKernel(KV_QUANT_Q_8_0))
		assert.Equal(t, KERNEL_FLASH_DECODE_PARTIAL_RELB_Q4_1, FlashDecodePartialRelBKernel(KV_QUANT_Q_4_1))
	})

	t.Run("every KV format has a constant of its own", func(t *testing.T) {
		named := map[KernelName]bool{
			KERNEL_FLASH_DECODE_PARTIAL_RELB_Q8_0: true,
			KERNEL_FLASH_DECODE_PARTIAL_RELB_Q4_1: true,
		}
		for _, f := range KVQuantFormats {
			require.Truef(t, named[FlashDecodePartialRelBKernel(f)], "format %s", f)
		}
	})
}

func TestFlashDecodePartialQSAKernel(t *testing.T) {
	t.Run("is the fp32 kernel without a KV format", func(t *testing.T) {
		assert.Equal(t, KERNEL_FLASH_DECODE_PARTIAL_QSA, FlashDecodePartialQSAKernel(""))
	})

	t.Run("names the KV format when there is one", func(t *testing.T) {
		assert.Equal(t, KERNEL_FLASH_DECODE_PARTIAL_QSA_Q8_0, FlashDecodePartialQSAKernel(KV_QUANT_Q_8_0))
		assert.Equal(t, KERNEL_FLASH_DECODE_PARTIAL_QSA_Q4_1, FlashDecodePartialQSAKernel(KV_QUANT_Q_4_1))
	})
}

func TestFlashAttentionMaskedKernel(t *testing.T) {
	t.Run("is the fp32 kernel without a KV format", func(t *testing.T) {
		assert.Equal(t, KERNEL_FLASH_ATTENTION_MASKED, FlashAttentionMaskedKernel(""))
	})

	t.Run("names the KV format when there is one", func(t *testing.T) {
		assert.Equal(t, KERNEL_FLASH_ATTENTION_MASKED_Q8_0, FlashAttentionMaskedKernel(KV_QUANT_Q_8_0))
		assert.Equal(t, KERNEL_FLASH_ATTENTION_MASKED_Q4_1, FlashAttentionMaskedKernel(KV_QUANT_Q_4_1))
	})
}

func TestTokenSelectKernel(t *testing.T) {
	t.Run("is the fp32 kernel without a KV format", func(t *testing.T) {
		assert.Equal(t, KERNEL_TOKEN_SELECT, TokenSelectKernel(""))
	})

	t.Run("names the KV format when there is one", func(t *testing.T) {
		assert.Equal(t, KERNEL_TOKEN_SELECT_Q8_0, TokenSelectKernel(KV_QUANT_Q_8_0))
		assert.Equal(t, KERNEL_TOKEN_SELECT_Q4_1, TokenSelectKernel(KV_QUANT_Q_4_1))
	})
}

func TestQSAGroupKeyKernel(t *testing.T) {
	t.Run("is the fp32 kernel without a KV format", func(t *testing.T) {
		assert.Equal(t, KERNEL_QSA_GROUP_KEY, QSAGroupKeyKernel(""))
	})

	t.Run("names the KV format when there is one", func(t *testing.T) {
		assert.Equal(t, KERNEL_QSA_GROUP_KEY_Q8_0, QSAGroupKeyKernel(KV_QUANT_Q_8_0))
		assert.Equal(t, KERNEL_QSA_GROUP_KEY_Q4_1, QSAGroupKeyKernel(KV_QUANT_Q_4_1))
	})
}

func TestQSAScoreKernel(t *testing.T) {
	t.Run("is the fp32 kernel without a KV format", func(t *testing.T) {
		assert.Equal(t, KERNEL_QSA_SCORE, QSAScoreKernel(""))
	})

	t.Run("names the KV format when there is one", func(t *testing.T) {
		assert.Equal(t, KERNEL_QSA_SCORE_Q8_0, QSAScoreKernel(KV_QUANT_Q_8_0))
		assert.Equal(t, KERNEL_QSA_SCORE_Q4_1, QSAScoreKernel(KV_QUANT_Q_4_1))
	})
}

func TestMoETierExpertKernel(t *testing.T) {
	t.Run("names the projection and the format", func(t *testing.T) {
		assert.Equal(t, KERNEL_MOE_GATE_UP_T3_2, MoETierExpertKernel(true, false, QUANT_T_3_2))
		assert.Equal(t, KERNEL_MOE_GATE_UP_P5_1, MoETierExpertKernel(true, false, QUANT_P_5_1))
		assert.Equal(t, KERNEL_MOE_DOWN_T3_2, MoETierExpertKernel(false, false, QUANT_T_3_2))
		assert.Equal(t, KERNEL_MOE_DOWN_P5_1, MoETierExpertKernel(false, false, QUANT_P_5_1))
	})

	t.Run("names the grouped form of the projection and the format", func(t *testing.T) {
		assert.Equal(t, KERNEL_MOE_GATE_UP_GROUPED_T3_2, MoETierExpertKernel(true, true, QUANT_T_3_2))
		assert.Equal(t, KERNEL_MOE_GATE_UP_GROUPED_P5_1, MoETierExpertKernel(true, true, QUANT_P_5_1))
		assert.Equal(t, KERNEL_MOE_DOWN_GROUPED_T3_2, MoETierExpertKernel(false, true, QUANT_T_3_2))
		assert.Equal(t, KERNEL_MOE_DOWN_GROUPED_P5_1, MoETierExpertKernel(false, true, QUANT_P_5_1))
	})
}
