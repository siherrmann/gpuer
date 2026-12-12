package backend

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// massCfg is a measurement over three blocks that Validate accepts, for a test
// to vary one field of.
func massCfg() AttnMassConfig {
	return AttnMassConfig{
		SegStart:  []int{0, 10, 20, 30, 40},
		SegBucket: []int{3, 0, 1, 2, 4},
		NBlocks:   3,
		QStart:    40, QEnd: 48, NLast: 4,
		NSlots: 2, MaxHeads: 8,
	}
}

func TestAttnMassKernel(t *testing.T) {
	t.Run("an fp32 K cache uses the plain kernel", func(t *testing.T) {
		assert.Equal(t, KERNEL_ATTN_BLOCK_MASS, AttnMassKernel(""))
		assert.Equal(t, KERNEL_ATTN_BLOCK_MASS, AttnMassKernel("fp32"))
	})

	t.Run("a quantised cache names its format", func(t *testing.T) {
		assert.Equal(t, KernelName("attn_block_mass_q8_0_kernel"), AttnMassKernel("q8_0"))
		assert.Equal(t, KernelName("attn_block_mass_q4_1_kernel"), AttnMassKernel("q4_1"))
	})

	t.Run("covers every KV quant format", func(t *testing.T) {
		for _, f := range KVQuantFormats {
			require.Containsf(t, KernelNames(), AttnMassKernel(f), "format %s", f)
		}
	})
}

func TestAttnMassConfig_Buckets(t *testing.T) {
	t.Run("is the blocks plus other and question", func(t *testing.T) {
		assert.Equal(t, 5, massCfg().Buckets())
		assert.Equal(t, 3, AttnMassConfig{NBlocks: 1}.Buckets())
	})
}

func TestAttnMassConfig_DetailIndex(t *testing.T) {
	c := massCfg()

	t.Run("the bucket is the innermost axis", func(t *testing.T) {
		assert.Equal(t, 0, c.DetailIndex(0, 0, 0, 0))
		assert.Equal(t, 1, c.DetailIndex(0, 0, 0, 1))
	})

	t.Run("the head strides by the bucket count", func(t *testing.T) {
		assert.Equal(t, c.Buckets(), c.DetailIndex(0, 0, 1, 0))
	})

	t.Run("the slot strides by the heads", func(t *testing.T) {
		assert.Equal(t, c.MaxHeads*c.Buckets(), c.DetailIndex(0, 1, 0, 0))
	})

	t.Run("the group strides by the slots", func(t *testing.T) {
		assert.Equal(t, c.NSlots*c.MaxHeads*c.Buckets(), c.DetailIndex(1, 0, 0, 0))
	})

	t.Run("every index of the tensor is inside it, and distinct", func(t *testing.T) {
		seen := map[int]bool{}
		for g := 0; g < AttnMassDetailGroups; g++ {
			for s := 0; s < c.NSlots; s++ {
				for h := 0; h < c.MaxHeads; h++ {
					for k := 0; k < c.Buckets(); k++ {
						i := c.DetailIndex(g, s, h, k)
						require.Lessf(t, i, c.DetailFloats(), "[%d][%d][%d][%d]", g, s, h, k)
						require.Falsef(t, seen[i], "[%d][%d][%d][%d] collides", g, s, h, k)
						seen[i] = true
					}
				}
			}
		}
	})
}

func TestAttnMassConfig_DetailFloats(t *testing.T) {
	t.Run("is one float per group, slot, head and bucket", func(t *testing.T) {
		c := massCfg()
		assert.Equal(t, AttnMassDetailGroups*c.NSlots*c.MaxHeads*c.Buckets(), c.DetailFloats())
	})
}

func TestAttnMassConfig_Bytes(t *testing.T) {
	t.Run("is the header, the tables and the detail tensor", func(t *testing.T) {
		c := massCfg()
		assert.Equal(t, (AttnMassDetail+c.DetailFloats())*4, c.Bytes())
	})

	t.Run("the fixed region holds every table the kernel reads", func(t *testing.T) {
		assert.Less(t, AttnMassReduced+AttnMassGroups*AttnMassMaxBuckets, AttnMassDetail)
	})
}

func TestAttnMassConfig_Validate(t *testing.T) {
	t.Run("accepts a measurement the kernel can run", func(t *testing.T) {
		assert.NoError(t, massCfg().Validate())
	})

	t.Run("refuses segment tables that do not pair up", func(t *testing.T) {
		c := massCfg()
		c.SegBucket = c.SegBucket[:2]
		assert.ErrorContains(t, c.Validate(), "segment starts for")
		c = massCfg()
		c.SegStart, c.SegBucket = nil, nil
		assert.ErrorContains(t, c.Validate(), "segment starts for")
	})

	t.Run("refuses more segments than the buffer holds", func(t *testing.T) {
		c := massCfg()
		c.SegStart = make([]int, AttnMassMaxSeg+1)
		c.SegBucket = make([]int, AttnMassMaxSeg+1)
		for i := range c.SegStart {
			c.SegStart[i] = i
		}
		assert.ErrorContains(t, c.Validate(), "at most")
	})

	t.Run("the segments must partition the sequence from position 0", func(t *testing.T) {
		c := massCfg()
		c.SegStart[0] = 1
		assert.ErrorContains(t, c.Validate(), "must start at position 0")
	})

	t.Run("refuses segment starts that do not ascend", func(t *testing.T) {
		c := massCfg()
		c.SegStart = []int{0, 20, 10, 30, 40}
		assert.ErrorContains(t, c.Validate(), "not ascending")
	})

	t.Run("refuses a segment in a bucket that does not exist", func(t *testing.T) {
		c := massCfg()
		c.SegBucket[1] = c.Buckets()
		assert.ErrorContains(t, c.Validate(), "of 5")
		c = massCfg()
		c.SegBucket[1] = -1
		assert.ErrorContains(t, c.Validate(), "bucket -1")
	})

	t.Run("refuses a block count the buffer cannot hold", func(t *testing.T) {
		c := massCfg()
		c.NBlocks = 0
		assert.ErrorContains(t, c.Validate(), "blocks, 1..")
		c = massCfg()
		c.NBlocks = AttnMassMaxBuckets
		assert.ErrorContains(t, c.Validate(), "blocks, 1..")
	})

	t.Run("refuses a slot count outside what the kernel indexes", func(t *testing.T) {
		for _, n := range []int{0, AttnMassMaxSlots + 1} {
			c := massCfg()
			c.NSlots = n
			require.ErrorContainsf(t, c.Validate(), "layer slots", "slots %d", n)
		}
	})

	t.Run("refuses a head stride outside what the kernel indexes", func(t *testing.T) {
		for _, n := range []int{0, AttnMassMaxHeads + 1} {
			c := massCfg()
			c.MaxHeads = n
			require.ErrorContainsf(t, c.Validate(), "MaxHeads", "heads %d", n)
		}
	})

	t.Run("refuses an empty or negative query range", func(t *testing.T) {
		c := massCfg()
		c.QEnd = c.QStart
		assert.ErrorContains(t, c.Validate(), "query range")
		c = massCfg()
		c.QStart = -1
		assert.ErrorContains(t, c.Validate(), "query range")
	})

	t.Run("a weight table must have a row per slot and fit the heads", func(t *testing.T) {
		c := massCfg()
		c.Weight = [][]float32{{1}}
		assert.ErrorContains(t, c.Validate(), "weight rows for")
		c = massCfg()
		c.Weight = [][]float32{make([]float32, c.MaxHeads+1), {1}}
		assert.ErrorContains(t, c.Validate(), "head weights")
	})
}

func TestAttnMassConfig_Encode(t *testing.T) {
	word := func(b []byte, w int) uint32 { return binary.LittleEndian.Uint32(b[w*4:]) }
	flt := func(b []byte, w int) float32 { return math.Float32frombits(word(b, w)) }

	t.Run("writes the header the kernel reads", func(t *testing.T) {
		c := massCfg()
		c.LenExp = 0.5
		b, err := c.Encode()
		require.NoError(t, err)
		require.Len(t, b, c.Bytes())
		assert.Equal(t, uint32(len(c.SegStart)), word(b, 0))
		assert.Equal(t, uint32(c.Buckets()), word(b, 1))
		assert.Equal(t, uint32(c.QStart), word(b, 2))
		assert.Equal(t, uint32(c.QEnd), word(b, 3))
		assert.Equal(t, uint32(c.NLast), word(b, 4))
		assert.Equal(t, uint32(c.NSlots), word(b, 5))
		assert.Equal(t, uint32(c.MaxHeads), word(b, 6))
		assert.Zero(t, word(b, 7), "neither flag was asked for")
		assert.Equal(t, float32(0.5), flt(b, 8))
	})

	t.Run("sets the flags that were asked for", func(t *testing.T) {
		c := massCfg()
		c.Renorm, c.Detail = true, true
		b, err := c.Encode()
		require.NoError(t, err)
		assert.Equal(t, uint32(AttnMassFlagRenorm|AttnMassFlagDetail), word(b, 7))
	})

	t.Run("writes the segment tables", func(t *testing.T) {
		c := massCfg()
		b, err := c.Encode()
		require.NoError(t, err)
		for i := range c.SegStart {
			require.Equalf(t, uint32(c.SegStart[i]), word(b, AttnMassSegStart+i), "segment %d", i)
			require.Equalf(t, uint32(c.SegBucket[i]), word(b, AttnMassSegBucket+i), "segment %d", i)
		}
	})

	t.Run("a bucket without a scale is unscaled", func(t *testing.T) {
		c := massCfg()
		c.Scale = []float32{2}
		b, err := c.Encode()
		require.NoError(t, err)
		assert.Equal(t, float32(2), flt(b, AttnMassScale))
		for k := 1; k < c.Buckets(); k++ {
			require.Equalf(t, float32(1), flt(b, AttnMassScale+k), "bucket %d", k)
		}
	})

	t.Run("without a weight table every head counts equally", func(t *testing.T) {
		c := massCfg()
		b, err := c.Encode()
		require.NoError(t, err)
		for s := 0; s < c.NSlots; s++ {
			for h := 0; h < c.MaxHeads; h++ {
				require.InDeltaf(t, 1/float32(c.MaxHeads), flt(b, AttnMassWeight+s*AttnMassMaxHeads+h), 1e-9, "[%d][%d]", s, h)
			}
		}
	})

	t.Run("a weight table leaves the heads it does not mention at zero", func(t *testing.T) {
		c := massCfg()
		c.Weight = [][]float32{{0.5, 0.25}, {1}}
		b, err := c.Encode()
		require.NoError(t, err)
		assert.Equal(t, float32(0.5), flt(b, AttnMassWeight))
		assert.Equal(t, float32(0.25), flt(b, AttnMassWeight+1))
		assert.Zero(t, flt(b, AttnMassWeight+2))
		assert.Equal(t, float32(1), flt(b, AttnMassWeight+AttnMassMaxHeads))
	})

	t.Run("every accumulator starts at zero", func(t *testing.T) {
		c := massCfg()
		b, err := c.Encode()
		require.NoError(t, err)
		for w := AttnMassReduced; w < AttnMassReduced+AttnMassGroups*AttnMassMaxBuckets; w++ {
			require.Zerof(t, word(b, w), "reduced word %d", w)
		}
		for i := 0; i < c.DetailFloats(); i++ {
			require.Zerof(t, word(b, AttnMassDetail+i), "detail float %d", i)
		}
	})

	t.Run("refuses a measurement Validate refuses", func(t *testing.T) {
		c := massCfg()
		c.NBlocks = 0
		_, err := c.Encode()
		assert.Error(t, err)
	})
}

func TestAttnMassConfig_Decode(t *testing.T) {
	put := func(b []byte, w int, v float32) { binary.LittleEndian.PutUint32(b[w*4:], math.Float32bits(v)) }

	t.Run("reads the reduced vector of every group", func(t *testing.T) {
		c := massCfg()
		b, err := c.Encode()
		require.NoError(t, err)
		for g := 0; g < AttnMassGroups; g++ {
			for k := 0; k < c.Buckets(); k++ {
				put(b, AttnMassReduced+g*AttnMassMaxBuckets+k, float32(g*100+k))
			}
		}
		r := c.Decode(b, false)
		assert.Equal(t, c, r.Cfg)
		assert.Nil(t, r.Detail, "the detail tensor was not asked for")
		for g := 0; g < AttnMassGroups; g++ {
			require.Lenf(t, r.Reduced[g], c.Buckets(), "group %d", g)
			for k := range r.Reduced[g] {
				require.Equalf(t, float32(g*100+k), r.Reduced[g][k], "group %d bucket %d", g, k)
			}
		}
	})

	t.Run("reads the detail tensor when it is asked for", func(t *testing.T) {
		c := massCfg()
		c.Detail = true
		b, err := c.Encode()
		require.NoError(t, err)
		i := c.DetailIndex(1, 1, 3, 2)
		put(b, AttnMassDetail+i, 7)
		r := c.Decode(b, true)
		require.Len(t, r.Detail, c.DetailFloats())
		assert.Equal(t, float32(7), r.Detail[i])
	})

	t.Run("a buffer nothing wrote decodes to zeros", func(t *testing.T) {
		c := massCfg()
		b, err := c.Encode()
		require.NoError(t, err)
		r := c.Decode(b, true)
		for g := 0; g < AttnMassGroups; g++ {
			for _, v := range r.Reduced[g] {
				require.Zerof(t, v, "group %d", g)
			}
		}
		for i, v := range r.Detail {
			require.Zerof(t, v, "detail %d", i)
		}
	})
}
