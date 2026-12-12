package chunkstore

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestQuantBlockBytes(t *testing.T) {
	t.Run("is the stored size of 32 values", func(t *testing.T) {
		assert.Equal(t, 24, QuantBlockBytes(QuantQ4_1))
		assert.Equal(t, 36, QuantBlockBytes(QuantQ8_0))
		assert.Equal(t, 128, QuantBlockBytes(QuantFP32), "32 float32")
	})

	t.Run("an unknown format is treated as fp32", func(t *testing.T) {
		assert.Equal(t, 128, QuantBlockBytes("q2_k"))
	})
}

func TestGeometry_Validate(t *testing.T) {
	t.Run("accepts a geometry the store can use", func(t *testing.T) {
		assert.NoError(t, testGeom(QuantFP32, 0, 2, 2, 64, 1024, 0, 0).Validate())
		assert.NoError(t, testGeom(QuantQ8_0, 2, 2, 2, 64, 1024, 256, 128).Validate())
	})

	t.Run("refuses a geometry with no layer", func(t *testing.T) {
		var g *Geometry
		assert.ErrorContains(t, g.Validate(), "empty geometry")
		assert.ErrorContains(t, (&Geometry{}).Validate(), "empty geometry")
	})

	t.Run("refuses a geometry where no layer stores KV", func(t *testing.T) {
		g := &Geometry{Layers: []LayerGeom{{}, {}}, Slots: 16}
		assert.ErrorContains(t, g.Validate(), "no layer stores KV")
	})

	t.Run("refuses a layer without a shape", func(t *testing.T) {
		for _, bad := range []LayerGeom{
			{Has: true, Heads: 0, HeadDim: 64, Stride: 16},
			{Has: true, Heads: 2, HeadDim: 0, Stride: 16},
			{Has: true, Heads: 2, HeadDim: 64, Stride: 0},
		} {
			g := &Geometry{Layers: []LayerGeom{bad}, Slots: 16}
			require.ErrorContainsf(t, g.Validate(), "bad shape", "%+v", bad)
		}
	})

	t.Run("a quantised layer needs whole 32-value blocks", func(t *testing.T) {
		g := &Geometry{Quant: QuantQ8_0, Slots: 16,
			Layers: []LayerGeom{{Has: true, Heads: 2, HeadDim: 40, Stride: 16}}}
		assert.ErrorContains(t, g.Validate(), "whole number of 32-value blocks")
	})

	t.Run("a ring layer needs a window", func(t *testing.T) {
		g := &Geometry{Slots: 16,
			Layers: []LayerGeom{{Has: true, Heads: 2, HeadDim: 64, Stride: 16, Ring: true}}}
		assert.ErrorContains(t, g.Validate(), "no window")
	})

	t.Run("a layer without KV is not checked", func(t *testing.T) {
		g := &Geometry{Slots: 16, Layers: []LayerGeom{
			{Has: false, Heads: -1},
			{Has: true, Heads: 2, HeadDim: 64, Stride: 16},
		}}
		assert.NoError(t, g.Validate())
	})
}

func TestGeometry_NumKVLayers(t *testing.T) {
	t.Run("counts the layers that store KV", func(t *testing.T) {
		g := testGeom(QuantFP32, 2, 3, 2, 64, 1024, 256, 128)
		assert.Equal(t, 5, g.NumKVLayers())
	})

	t.Run("a layer without KV is not counted", func(t *testing.T) {
		g := &Geometry{Layers: []LayerGeom{{Has: true, Heads: 1, HeadDim: 32, Stride: 4}, {}}}
		assert.Equal(t, 1, g.NumKVLayers())
	})
}

func TestGeometry_HasRing(t *testing.T) {
	t.Run("is true when a layer keeps only a ring", func(t *testing.T) {
		assert.True(t, testGeom(QuantFP32, 2, 2, 2, 64, 1024, 256, 128).HasRing())
	})

	t.Run("is false for a model of linear layers only", func(t *testing.T) {
		assert.False(t, testGeom(QuantFP32, 0, 2, 2, 64, 1024, 0, 0).HasRing())
	})
}

func TestGeometry_MaxWindow(t *testing.T) {
	t.Run("is the widest window of any ring layer", func(t *testing.T) {
		g := testGeom(QuantFP32, 2, 1, 2, 64, 1024, 256, 128)
		g.Layers[1].Window = 200
		assert.Equal(t, 200, g.MaxWindow())
	})

	t.Run("is nothing without a ring", func(t *testing.T) {
		assert.Zero(t, testGeom(QuantFP32, 0, 2, 2, 64, 1024, 0, 0).MaxWindow())
	})
}

func TestGeometry_MinRing(t *testing.T) {
	t.Run("is the shortest ring of any ring layer", func(t *testing.T) {
		g := testGeom(QuantFP32, 2, 1, 2, 64, 1024, 256, 128)
		g.Layers[1].Stride = 128
		assert.Equal(t, 128, g.MinRing())
	})

	t.Run("is nothing without a ring", func(t *testing.T) {
		assert.Zero(t, testGeom(QuantFP32, 0, 2, 2, 64, 1024, 0, 0).MinRing())
	})
}

func TestGeometry_VecBytes(t *testing.T) {
	t.Run("an fp32 vector is four bytes a value", func(t *testing.T) {
		assert.Equal(t, 64*4, testGeom(QuantFP32, 0, 1, 2, 64, 16, 0, 0).VecBytes(0))
	})

	t.Run("a quantised vector is its blocks", func(t *testing.T) {
		assert.Equal(t, 2*36, testGeom(QuantQ8_0, 0, 1, 2, 64, 16, 0, 0).VecBytes(0))
		assert.Equal(t, 2*24, testGeom(QuantQ4_1, 0, 1, 2, 64, 16, 0, 0).VecBytes(0))
	})
}

func TestGeometry_elemBytes(t *testing.T) {
	t.Run("an fp32 element offset is four bytes an element", func(t *testing.T) {
		assert.Equal(t, int64(400), testGeom(QuantFP32, 0, 1, 2, 64, 16, 0, 0).elemBytes(100))
	})

	t.Run("a quantised offset is counted in blocks", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 0, 1, 2, 64, 16, 0, 0)
		assert.Equal(t, int64(36), g.elemBytes(32))
		assert.Equal(t, int64(0), g.elemBytes(31), "an offset inside a block rounds down to it")
	})
}

func TestGeometry_BytesPerToken(t *testing.T) {
	t.Run("is K and V of every KV layer", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 64, 16, 0, 0)
		assert.Equal(t, int64(2*2*2*64*4), g.BytesPerToken())
	})

	t.Run("a ring layer counts in full, as the admission bound", func(t *testing.T) {
		lin := testGeom(QuantFP32, 0, 2, 2, 64, 1024, 0, 0)
		ring := testGeom(QuantFP32, 2, 0, 2, 64, 1024, 256, 128)
		assert.Equal(t, lin.BytesPerToken(), ring.BytesPerToken())
	})

	t.Run("a quantised pool stores fewer bytes a token", func(t *testing.T) {
		assert.Less(t,
			testGeom(QuantQ4_1, 0, 2, 2, 64, 16, 0, 0).BytesPerToken(),
			testGeom(QuantFP32, 0, 2, 2, 64, 16, 0, 0).BytesPerToken())
	})
}

func TestGeometry_Runs(t *testing.T) {
	t.Run("a linear layer is one run", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 1, 2, 64, 1024, 0, 0)
		runs := g.Runs(0, PlaneK, 0, 10, 20)
		require.Len(t, runs, 1)
		assert.Equal(t, 10, runs[0].Pos)
		assert.Equal(t, 10, runs[0].N)
	})

	t.Run("the K and the V plane are different ranges", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 1, 2, 64, 1024, 0, 0)
		k := g.Runs(0, PlaneK, 0, 0, 4)
		v := g.Runs(0, PlaneV, 0, 0, 4)
		assert.NotEqual(t, k[0].Off, v[0].Off)
	})

	t.Run("each head has its own range", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 1, 2, 64, 1024, 0, 0)
		a := g.Runs(0, PlaneK, 0, 0, 4)
		b := g.Runs(0, PlaneK, 1, 0, 4)
		assert.NotEqual(t, a[0].Off, b[0].Off)
	})

	t.Run("a ring maps a position to its slot", func(t *testing.T) {
		g := testGeom(QuantFP32, 1, 0, 2, 64, 1024, 256, 128)
		at0 := g.Runs(0, PlaneK, 0, 0, 1)
		at256 := g.Runs(0, PlaneK, 0, 256, 257)
		assert.Equal(t, at0[0].Off, at256[0].Off, "position 256 lives in slot 0 of a 256-slot ring")
	})

	t.Run("a span that wraps the ring is two runs", func(t *testing.T) {
		g := testGeom(QuantFP32, 1, 0, 2, 64, 1024, 256, 128)
		runs := g.Runs(0, PlaneK, 0, 250, 260)
		require.Len(t, runs, 2)
		assert.Equal(t, 250, runs[0].Pos)
		assert.Equal(t, 6, runs[0].N)
		assert.Equal(t, 256, runs[1].Pos)
		assert.Equal(t, 4, runs[1].N)
	})

	t.Run("an empty span is no run", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 1, 2, 64, 1024, 0, 0)
		assert.Empty(t, g.Runs(0, PlaneK, 0, 5, 5))
	})
}

func TestNewRegionBuffer(t *testing.T) {
	t.Run("allocates the region size the geometry names", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 1, 2, 64, 16, 0, 0)
		g.RegionBytes = 4096
		assert.Len(t, NewRegionBuffer(g).Data, 4096)
	})

	t.Run("without one it allocates what the layers need", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 64, 16, 0, 0)
		g.RegionBytes = 0
		rb := NewRegionBuffer(g)
		require.NotEmpty(t, rb.Data)
		assert.NoError(t, rb.WriteKV(1, PlaneV, 1, 15, 16, make([]byte, g.VecBytes(1))),
			"the last vector of the last plane fits")
	})

	t.Run("starts zeroed", func(t *testing.T) {
		rb := NewRegionBuffer(testGeom(QuantFP32, 0, 1, 1, 32, 8, 0, 0))
		for i, b := range rb.Data {
			require.Zerof(t, b, "byte %d", i)
		}
	})
}

func TestRegionBuffer_ReadKV(t *testing.T) {
	g := testGeom(QuantFP32, 0, 1, 2, 64, 1024, 0, 0)

	t.Run("reads back what WriteKV wrote", func(t *testing.T) {
		rb := NewRegionBuffer(g)
		vb := g.VecBytes(0)
		src := make([]byte, 4*vb)
		for i := range src {
			src[i] = byte(i)
		}
		require.NoError(t, rb.WriteKV(0, PlaneK, 1, 10, 14, src))
		dst := make([]byte, 4*vb)
		require.NoError(t, rb.ReadKV(0, PlaneK, 1, 10, 14, dst))
		assert.Equal(t, src, dst)
	})

	t.Run("refuses a buffer of the wrong size", func(t *testing.T) {
		rb := NewRegionBuffer(g)
		assert.ErrorContains(t, rb.ReadKV(0, PlaneK, 0, 0, 2, make([]byte, 1)), "want")
	})

	t.Run("a span that wraps a ring is read in position order", func(t *testing.T) {
		rg := testGeom(QuantFP32, 1, 0, 1, 32, 1024, 16, 8)
		rb := NewRegionBuffer(rg)
		vb := rg.VecBytes(0)
		src := make([]byte, 4*vb)
		for p := 0; p < 4; p++ {
			src[p*vb] = byte(14 + p)
		}
		require.NoError(t, rb.WriteKV(0, PlaneK, 0, 14, 18, src))
		dst := make([]byte, 4*vb)
		require.NoError(t, rb.ReadKV(0, PlaneK, 0, 14, 18, dst))
		assert.Equal(t, src, dst)
	})
}

func TestRegionBuffer_WriteKV(t *testing.T) {
	g := testGeom(QuantFP32, 0, 1, 2, 64, 1024, 0, 0)

	t.Run("writes only the positions it was given", func(t *testing.T) {
		rb := NewRegionBuffer(g)
		vb := g.VecBytes(0)
		src := make([]byte, vb)
		src[0] = 0xff
		require.NoError(t, rb.WriteKV(0, PlaneK, 0, 5, 6, src))
		dst := make([]byte, vb)
		require.NoError(t, rb.ReadKV(0, PlaneK, 0, 4, 5, dst))
		assert.Zero(t, dst[0], "the position before it is untouched")
	})

	t.Run("refuses a buffer of the wrong size", func(t *testing.T) {
		rb := NewRegionBuffer(g)
		assert.ErrorContains(t, rb.WriteKV(0, PlaneK, 0, 0, 2, make([]byte, 1)), "want")
	})
}

func TestRegionBuffer_WriteKVPieces(t *testing.T) {
	g := testGeom(QuantFP32, 0, 1, 1, 32, 1024, 0, 0)

	t.Run("the pieces concatenate to the run", func(t *testing.T) {
		rb := NewRegionBuffer(g)
		vb := g.VecBytes(0)
		a, b := make([]byte, vb), make([]byte, vb)
		a[0], b[0] = 1, 2
		require.NoError(t, rb.WriteKVPieces(0, PlaneK, 0, 3, 5, [][]byte{a, b}))
		dst := make([]byte, 2*vb)
		require.NoError(t, rb.ReadKV(0, PlaneK, 0, 3, 5, dst))
		assert.Equal(t, byte(1), dst[0])
		assert.Equal(t, byte(2), dst[vb])
	})

	t.Run("refuses pieces that do not fill the run", func(t *testing.T) {
		rb := NewRegionBuffer(g)
		assert.Error(t, rb.WriteKVPieces(0, PlaneK, 0, 0, 2, [][]byte{make([]byte, g.VecBytes(0))}))
	})
}

func TestRegionBuffer_ShiftK(t *testing.T) {
	g := testGeom(QuantFP32, 0, 1, 1, 32, 1024, 0, 0)

	t.Run("refuses a region without a rotation hook", func(t *testing.T) {
		rb := NewRegionBuffer(g)
		assert.ErrorContains(t, rb.ShiftK(0, 0, 4, 1), "no RoPE shift")
	})

	t.Run("hands the call to the hook", func(t *testing.T) {
		rb := NewRegionBuffer(g)
		var got [4]int
		rb.Shift = func(layer, pos0, pos1, delta int) error {
			got = [4]int{layer, pos0, pos1, delta}
			return nil
		}
		require.NoError(t, rb.ShiftK(0, 1, 5, 7))
		assert.Equal(t, [4]int{0, 1, 5, 7}, got)
	})

	t.Run("reports what the hook reports", func(t *testing.T) {
		rb := NewRegionBuffer(g)
		rb.Shift = func(int, int, int, int) error { return assert.AnError }
		assert.ErrorIs(t, rb.ShiftK(0, 0, 1, 1), assert.AnError)
	})
}
