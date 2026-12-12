//go:build metal || darwin

package metal

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

var (
	treeKernels = []string{"kv_tree_compact_kernel", "kv_tree_compact_quant_kernel"}
	pleGVKernel = []string{"ple_proj_gemv_kernel", "ple_finish_kernel"}
	pleWMKernel = []string{"ple_proj_wmma_kernel", "ple_finish_kernel"}
	moeGKernels = kernelStrings(backend.MoEGroupedKernels())
	moeTKernels = kernelStrings(backend.MoEGroupedTierKernels())
)

func TestKernelStrings(t *testing.T) {
	t.Run("keeps names and order", func(t *testing.T) {
		assert.Equal(t, []string{"a_kernel", "b_kernel"}, kernelStrings([]backend.KernelName{"a_kernel", "b_kernel"}))
	})

	t.Run("no names gives an empty list", func(t *testing.T) {
		assert.Empty(t, kernelStrings(nil))
	})
}

func TestDriver_hasKernels(t *testing.T) {
	t.Run("nil driver has none", func(t *testing.T) {
		var d *Driver
		assert.False(t, d.hasKernels("a"))
	})

	t.Run("driver without engine has none", func(t *testing.T) {
		assert.False(t, NewDriver().hasKernels("a"))
	})

	t.Run("all names present", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed("a", "b"))
		assert.True(t, d.hasKernels("a", "b"))
	})

	t.Run("one missing name fails", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed("a"))
		assert.False(t, d.hasKernels("a", "b"))
	})

	t.Run("no names is trivially true", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed())
		assert.True(t, d.hasKernels())
	})
}

func TestDriver_probeCaps(t *testing.T) {
	t.Run("nil driver is ignored", func(t *testing.T) {
		var d *Driver
		assert.NotPanics(t, d.probeCaps)
	})

	t.Run("without engine nothing is probed yet", func(t *testing.T) {
		d := NewDriver()
		d.probeCaps()
		d.SetEngine(kernelsNamed(treeKernels...))
		assert.True(t, d.TreeAttention())
	})

	t.Run("probes once", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed(treeKernels...))
		assert.True(t, d.TreeAttention())
		d.SetEngine(kernelsNamed())
		assert.True(t, d.TreeAttention())
	})
}

func TestDriver_PadRowSkip(t *testing.T) {
	t.Run("reports the padding marker without an engine", func(t *testing.T) {
		assert.True(t, NewDriver().PadRowSkip())
	})
}

func TestDriver_TreeAttention(t *testing.T) {
	t.Run("reports the tree compaction kernels", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed(treeKernels...))
		assert.True(t, d.TreeAttention())
	})

	t.Run("false when a kernel is missing", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed(treeKernels[0]))
		assert.False(t, d.TreeAttention())
	})
}

func TestDriver_PLEProjGEMV(t *testing.T) {
	t.Run("reports the gemv projection kernels", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed(pleGVKernel...))
		assert.True(t, d.PLEProjGEMV())
		assert.False(t, d.PLEProjWMMA())
	})

	t.Run("false when a kernel is missing", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed(pleGVKernel[0]))
		assert.False(t, d.PLEProjGEMV())
	})
}

func TestDriver_PLEProjWMMA(t *testing.T) {
	t.Run("reports the wmma projection kernels", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed(pleWMKernel...))
		assert.True(t, d.PLEProjWMMA())
		assert.False(t, d.PLEProjGEMV())
	})

	t.Run("false when a kernel is missing", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed(pleWMKernel[0]))
		assert.False(t, d.PLEProjWMMA())
	})
}

func TestDriver_MoEGroupedQ41(t *testing.T) {
	t.Run("reports the grouped-GEMM expert family", func(t *testing.T) {
		require.NotEmpty(t, moeGKernels)
		d := NewDriver()
		d.SetEngine(kernelsNamed(moeGKernels...))
		assert.True(t, d.MoEGroupedQ41())
	})

	t.Run("false when a kernel of the family is missing", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed(moeGKernels[1:]...))
		assert.False(t, d.MoEGroupedQ41())
	})

	t.Run("false without the family", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed())
		assert.False(t, d.MoEGroupedQ41())
	})
}

func TestDriver_MoEGroupedTier(t *testing.T) {
	t.Run("reports the grouped tier expert family", func(t *testing.T) {
		require.NotEmpty(t, moeTKernels)
		d := NewDriver()
		d.SetEngine(kernelsNamed(moeTKernels...))
		assert.True(t, d.MoEGroupedTier())
		assert.False(t, d.MoEGroupedQ41())
	})

	t.Run("false when a kernel of the family is missing", func(t *testing.T) {
		d := NewDriver()
		d.SetEngine(kernelsNamed(moeTKernels[1:]...))
		assert.False(t, d.MoEGroupedTier())
	})
}
