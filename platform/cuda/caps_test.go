package cuda

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/gpuer/backend"
)

func TestDriver_SetModuleKernels(t *testing.T) {
	t.Run("records the capabilities of the loaded PTX", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries))
		assert.True(t, d.caps.attn)
		d.SetModuleKernels(nil)
		assert.Equal(t, moduleCaps{}, d.caps)
	})
}

func TestPtxSM(t *testing.T) {
	for _, c := range []struct {
		name string
		ptx  string
		want int
	}{
		{"sm_80", ".version 8.0\n.target sm_80\n.address_size 64\n", 80},
		{"sm_50", ".target sm_50\n", 50},
		{"arch suffix", ".target   sm_90a\n", 90},
		{"no target", "no target here", 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, ptxSM([]byte(c.ptx)))
		})
	}
}

func TestHasEntry(t *testing.T) {
	t.Run("finds an entry only by its whole name", func(t *testing.T) {
		ptx := []byte(".visible .entry rmsnorm(\n.visible .entry gelu_tanh(\n")
		assert.True(t, hasEntry(ptx, "rmsnorm"))
		assert.False(t, hasEntry(ptx, "gelu"), "a name prefix is not an entry")
		assert.False(t, hasEntry(ptx, "missing"))
	})
}

func TestCapsFromPTX(t *testing.T) {
	t.Run("stale PTX enables nothing", func(t *testing.T) {
		assert.Equal(t, moduleCaps{}, capsFromPTX([]byte(".visible .entry rmsnorm(\n.visible .entry gelu(\n")))
	})
	t.Run("sm_80 module with attention and WMMA kernels enables everything", func(t *testing.T) {
		c := capsFromPTX([]byte(".target sm_80\n" + attnEntries + wmmaEntries))
		assert.True(t, c.attn)
		assert.True(t, c.wmma)
	})
	t.Run("a pre-sm_80 target disables the matrix-unit kernels", func(t *testing.T) {
		c := capsFromPTX([]byte(".target sm_75\n" + attnEntries + wmmaEntries))
		assert.True(t, c.attn)
		assert.False(t, c.wmma)
	})
}

func TestDriver_PLEProjGEMV(t *testing.T) {
	t.Run("stale PTX does not enable it", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".visible .entry rmsnorm(\n"))
		assert.False(t, d.PLEProjGEMV())
	})
	t.Run("fresh PTX enables it", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".visible .entry ple_proj_gemv_icb_kernel(\n"))
		assert.True(t, d.PLEProjGEMV())
	})
}

func TestDriver_computeMajorAtLeast(t *testing.T) {
	t.Run("without the attribute query the module target decides", func(t *testing.T) {
		keepAttribute(t)
		CuDeviceGetAttribute = nil
		assert.True(t, NewDriver().computeMajorAtLeast(8))
	})
	t.Run("a cc 7.x device is below 8", func(t *testing.T) {
		keepAttribute(t)
		CuDeviceGetAttribute = func(v *int32, attr int32, dev int32) int { *v = 7; return 0 }
		assert.False(t, NewDriver().computeMajorAtLeast(8))
	})
	t.Run("a cc 8.x device qualifies", func(t *testing.T) {
		keepAttribute(t)
		CuDeviceGetAttribute = func(v *int32, attr int32, dev int32) int { *v = 8; return 0 }
		assert.True(t, NewDriver().computeMajorAtLeast(8))
	})
	t.Run("a failing query is treated as satisfied", func(t *testing.T) {
		keepAttribute(t)
		CuDeviceGetAttribute = func(v *int32, attr int32, dev int32) int { return 1 }
		assert.True(t, NewDriver().computeMajorAtLeast(8))
	})
}

func TestDriver_matrixUnits(t *testing.T) {
	t.Run("needs the WMMA module and a cc 8+ device", func(t *testing.T) {
		keepAttribute(t)
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries + wmmaEntries))
		CuDeviceGetAttribute = func(v *int32, attr int32, dev int32) int { *v = 8; return 0 }
		assert.True(t, d.matrixUnits())
		CuDeviceGetAttribute = func(v *int32, attr int32, dev int32) int { *v = 7; return 0 }
		assert.False(t, d.matrixUnits())
	})
	t.Run("a module without the WMMA kernels", func(t *testing.T) {
		keepAttribute(t)
		CuDeviceGetAttribute = nil
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries))
		assert.False(t, d.matrixUnits())
	})
}

func TestDriver_GEMMRowsPerBlock(t *testing.T) {
	t.Run("64 without the matrix-unit kernels", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n"))
		assert.Equal(t, 64, d.GEMMRowsPerBlock())
	})
	t.Run("64 for attention alone", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries))
		assert.Equal(t, 64, d.GEMMRowsPerBlock())
	})
	t.Run("256 for an sm_80 module with the WMMA kernels", func(t *testing.T) {
		keepAttribute(t)
		CuDeviceGetAttribute = nil
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries + wmmaEntries))
		assert.Equal(t, 256, d.GEMMRowsPerBlock())
	})
	t.Run("64 for an sm_80 module on a cc 7.x device", func(t *testing.T) {
		keepAttribute(t)
		CuDeviceGetAttribute = func(v *int32, attr int32, dev int32) int { *v = 7; return 0 }
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries + wmmaEntries))
		assert.Equal(t, 64, d.GEMMRowsPerBlock())
	})
}

func TestDriver_DenseAttentionWMMA(t *testing.T) {
	matrixUnitCases(t, func(d *Driver) bool { return d.DenseAttentionWMMA() })
}

func TestDriver_PLEProjWMMA(t *testing.T) {
	matrixUnitCases(t, func(d *Driver) bool { return d.PLEProjWMMA() })
}

func TestDriver_FlashPrefillWMMA(t *testing.T) {
	matrixUnitCases(t, func(d *Driver) bool { return d.FlashPrefillWMMA() })
}

func TestDriver_MoEWMMA(t *testing.T) {
	matrixUnitCases(t, func(d *Driver) bool { return d.MoEWMMA() })
}

func TestDriver_MoECaps(t *testing.T) {
	t.Run("a module without the expert family has the base", func(t *testing.T) {
		assert.Equal(t, backend.MoEBaseCaps(), NewDriver().MoECaps())
	})
	t.Run("a module with it has every expert kernel", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".visible .entry moe_up_bf16_icb_kernel(\n"))
		assert.Equal(t, backend.MoEAllCaps(), backend.MoECapsOf(d))
	})
}

func TestDriver_Conv2DWMMA(t *testing.T) {
	matrixUnitCases(t, func(d *Driver) bool { return d.Conv2DWMMA() })
}

func TestDriver_StreamKernels(t *testing.T) {
	t.Run("follows the loaded module", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries))
		assert.False(t, d.StreamKernels())
		d.SetModuleKernels([]byte(".target sm_80\n.visible .entry stream_read_kernel(\n"))
		assert.True(t, d.StreamKernels())
	})
}

func TestDriver_PadRowSkip(t *testing.T) {
	attentionCases(t, func(d *Driver) bool { return d.PadRowSkip() })
}

func TestDriver_TreeAttention(t *testing.T) {
	attentionCases(t, func(d *Driver) bool { return d.TreeAttention() })
}

func TestDriver_WideBatchGrid(t *testing.T) {
	t.Run("1 without the attention kernels", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n"))
		assert.Equal(t, 1, d.WideBatchGrid())
	})
	t.Run("64 with the attention kernels", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries))
		assert.Equal(t, 64, d.WideBatchGrid())
	})
}
