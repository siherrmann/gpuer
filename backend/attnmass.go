package backend

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/core/intconv"
)

// attn_block_mass_kernel (program.OP_ATTN_BLOCK_MASS): the measurement tap of the promptless attention selection (baseline/Attn-report.md).
//
// For the QUESTION rows of a prefill (query positions [QStart, QEnd) of sequence 0) it computes, per layer slot and head, the complete softmax over ALL
// visible keys (denominator over every key including BOS / separators / the question itself, causal, optional sliding window, optional softcap) and
// adds up the probability mass that falls on each KEY SEGMENT. A segment is a contiguous run of key positions that the caller assigned to a bucket: a
// candidate block (bucket 0..NBlocks-1), "other" (BOS, separators, bucket NBlocks) or "question" (the question's own tokens, bucket NBlocks+1). The
// segments partition the sequence from position 0; the last segment extends to the end.
//
// Everything is on the device: scores, softmax, segment sums, the layer/head mean and the optional block-length normalisation. The host uploads this
// buffer (header + tables) before the prefill and reads back the reduced vector (Groups x Buckets floats) -- or, for analysis only, the detail tensor.
//
// Buffer layout (uint32 words, floats stored as their bit pattern):
//
//	[0]   nSeg        number of segments
//	[1]   nBuckets    NBlocks + 2
//	[2]   qStart      first counted query position
//	[3]   qEnd        one past the last counted query position
//	[4]   nLast       group 1 counts only the last nLast query rows
//	[5]   nSlots      attention layers that carry the op (slot = build order)
//	[6]   maxHeads    heads stride of the detail tensor
//	[7]   flags       AttnMassFlagDetail: detail tensor written (clear: reduced vector only; a (slot, head) of weight 0 is then skipped by the kernel). AttnMassFlagRenorm: the denominator of the reduced vector sums the block segments only (mass on BOS / separators / question removed)
//	[8]   lenExp      float: a block's reduced mass is divided by (block length)^lenExp (0 = off, 1 = per-token mass)
//	[AttnMassSegStart ..)   segStart[AttnMassMaxSeg]   first key position of each segment (ascending, segStart[0] = 0)
//	[AttnMassSegBucket ..)  segBucket[AttnMassMaxSeg]  bucket of each segment
//	[AttnMassWeight ..)     weight[AttnMassMaxSlots][AttnMassMaxHeads] float weight of (layer slot, head) in the reduced vector (the layer / head selection; 0 = not counted)
//	[AttnMassScale ..)      scale[AttnMassMaxBuckets] float: factor of a bucket in the reduced vector (1 = none; a position-bias calibration table)
//	[AttnMassReduced ..)    reduced[AttnMassGroups][AttnMassMaxBuckets] float: sum over rows of sum over (slot, head) of weight * scale * mass
//	[AttnMassDetail ..)     detail[dgroup][slot][head][bucket] float: sum over rows of the mass; dgroup 0/1 (all / last rows): denominator over all keys, 2/3 (all / last rows):
//	                        denominator over the block segments only (bucket other / question stay 0) -- no layer weight, no length normalisation
//
// Groups (reduced and detail 0/1): 0 = all question rows, 1 = the last nLast question rows. Rows are counted for sequence 0 only; a padded duplicate row of a prefill tile
// (position equal to the row before it) is skipped.
const (
	AttnMassHdr          = 16
	AttnMassMaxSeg       = 256
	AttnMassMaxSlots     = 128
	AttnMassMaxBuckets   = 130
	AttnMassMaxHeads     = 64
	AttnMassMaxHeadDim   = 1024 // the kernel holds a query row in 256 float4 per thread group and measures nothing above it
	AttnMassGroups       = 2    // reduced vector groups
	AttnMassDetailGroups = 4    // detail groups: 0 all rows, 1 last rows, 2 all rows renormalised over the blocks, 3 last rows renormalised

	AttnMassSegStart  = AttnMassHdr
	AttnMassSegBucket = AttnMassSegStart + AttnMassMaxSeg
	AttnMassWeight    = AttnMassSegBucket + AttnMassMaxSeg
	AttnMassScale     = AttnMassWeight + AttnMassMaxSlots*AttnMassMaxHeads
	AttnMassReduced   = AttnMassScale + AttnMassMaxBuckets
	AttnMassDetail    = 9216

	AttnMassFlagRenorm = 1
	AttnMassFlagDetail = 2 // the kernel also fills the detail tensor; clear: only the reduced vector, and a (slot, head) of weight 0 is skipped
)

// AttnMassKernel is the kernel for the K cache format kvFmt: "" (fp32) or a quantized KV format ("q8_0", "q4_1": the blocks are dequantized in the kernel, no fp32 copy).
func AttnMassKernel(kvFmt string) KernelName {
	if kvFmt == "" || kvFmt == "fp32" {
		return KERNEL_ATTN_BLOCK_MASS
	}
	return KernelName("attn_block_mass_" + kvFmt + "_kernel")
}

// AttnMassConfig is the host description of one measurement.
type AttnMassConfig struct {
	SegStart  []int       // first key position of each segment, ascending, SegStart[0] = 0
	SegBucket []int       // bucket of each segment: 0..NBlocks-1 block, NBlocks other, NBlocks+1 question
	NBlocks   int         // candidate blocks
	QStart    int         // first counted query position
	QEnd      int         // one past the last counted query position
	NLast     int         // group 1: the last NLast rows (0 = group 1 empty)
	NSlots    int         // attention layers with the op
	MaxHeads  int         // heads stride of the detail tensor
	Renorm    bool        // see AttnMassFlagRenorm
	Detail    bool        // see AttnMassFlagDetail: fill the detail tensor (analysis); false = reduced vector only, zero-weight (slot, head) skipped
	LenExp    float32     // block-length exponent of the reduced vector
	Scale     []float32   // per bucket factor of the reduced vector (a position-bias calibration table); nil = 1
	Weight    [][]float32 // [slot][head] weight in the reduced vector; nil = every (slot, head) 1/MaxHeads
}

// Buckets is the number of buckets (blocks + other + question).
func (c AttnMassConfig) Buckets() int { return c.NBlocks + 2 }

// DetailIndex is the float index (relative to the detail region) of [group][slot][head][bucket].
func (c AttnMassConfig) DetailIndex(group, slot, head, bucket int) int {
	return ((group*c.NSlots+slot)*c.MaxHeads+head)*c.Buckets() + bucket
}

// DetailFloats is the size of the detail region.
func (c AttnMassConfig) DetailFloats() int {
	return AttnMassDetailGroups * c.NSlots * c.MaxHeads * c.Buckets()
}

// Bytes is the size of the whole buffer.
func (c AttnMassConfig) Bytes() int { return (AttnMassDetail + c.DetailFloats()) * 4 }

// Validate checks the geometry the kernel assumes.
func (c AttnMassConfig) Validate() error {
	switch {
	case len(c.SegStart) == 0 || len(c.SegStart) != len(c.SegBucket):
		return fmt.Errorf("attn mass: %d segment starts for %d buckets", len(c.SegStart), len(c.SegBucket))
	case len(c.SegStart) > AttnMassMaxSeg:
		return fmt.Errorf("attn mass: %d segments, at most %d", len(c.SegStart), AttnMassMaxSeg)
	case c.SegStart[0] != 0:
		return fmt.Errorf("attn mass: the first segment must start at position 0")
	case c.Buckets() > AttnMassMaxBuckets || c.NBlocks < 1:
		return fmt.Errorf("attn mass: %d blocks, 1..%d supported", c.NBlocks, AttnMassMaxBuckets-2)
	case c.NSlots < 1 || c.NSlots > AttnMassMaxSlots:
		return fmt.Errorf("attn mass: %d layer slots, 1..%d supported", c.NSlots, AttnMassMaxSlots)
	case c.MaxHeads < 1 || c.MaxHeads > AttnMassMaxHeads:
		return fmt.Errorf("attn mass: MaxHeads %d", c.MaxHeads)
	case c.QStart < 0 || c.QEnd <= c.QStart:
		return fmt.Errorf("attn mass: query range [%d, %d)", c.QStart, c.QEnd)
	}
	for i := range c.SegStart {
		if i > 0 && c.SegStart[i] <= c.SegStart[i-1] {
			return fmt.Errorf("attn mass: segment starts not ascending at %d", i)
		}
		if c.SegBucket[i] < 0 || c.SegBucket[i] >= c.Buckets() {
			return fmt.Errorf("attn mass: segment %d has bucket %d of %d", i, c.SegBucket[i], c.Buckets())
		}
	}
	if c.Weight != nil && len(c.Weight) != c.NSlots {
		return fmt.Errorf("attn mass: %d weight rows for %d slots", len(c.Weight), c.NSlots)
	}
	for s, row := range c.Weight {
		if len(row) > c.MaxHeads {
			return fmt.Errorf("attn mass: slot %d has %d head weights, MaxHeads is %d", s, len(row), c.MaxHeads)
		}
	}
	return nil
}

// Encode returns the initial buffer contents (all accumulators zero).
func (c AttnMassConfig) Encode() ([]byte, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	b := make([]byte, c.Bytes())
	put := func(w int, v uint32) { binary.LittleEndian.PutUint32(b[w*4:], v) }
	put(0, intconv.To[uint32](len(c.SegStart)))
	put(1, intconv.To[uint32](c.Buckets()))
	put(2, intconv.To[uint32](c.QStart))
	put(3, intconv.To[uint32](c.QEnd))
	put(4, intconv.To[uint32](c.NLast))
	put(5, intconv.To[uint32](c.NSlots))
	put(6, intconv.To[uint32](c.MaxHeads))
	var fl uint32
	if c.Renorm {
		fl |= AttnMassFlagRenorm
	}
	if c.Detail {
		fl |= AttnMassFlagDetail
	}
	put(7, fl)
	put(8, math.Float32bits(c.LenExp))
	for i := range c.SegStart {
		put(AttnMassSegStart+i, intconv.To[uint32](c.SegStart[i]))
		put(AttnMassSegBucket+i, intconv.To[uint32](c.SegBucket[i]))
	}
	for k := 0; k < c.Buckets(); k++ {
		sc := float32(1)
		if k < len(c.Scale) {
			sc = c.Scale[k]
		}
		put(AttnMassScale+k, math.Float32bits(sc))
	}
	for s := 0; s < c.NSlots; s++ {
		for h := 0; h < c.MaxHeads; h++ {
			w := 1 / float32(c.MaxHeads)
			if c.Weight != nil {
				w = 0
				if h < len(c.Weight[s]) {
					w = c.Weight[s][h]
				}
			}
			put(AttnMassWeight+s*AttnMassMaxHeads+h, math.Float32bits(w))
		}
	}
	return b, nil
}

// AttnMassResult is what a measurement read back.
type AttnMassResult struct {
	Cfg     AttnMassConfig
	Reduced [AttnMassGroups][]float32 // [group][bucket]
	Detail  []float32                 // [group][slot][head][bucket]; nil unless requested
}

// Decode reads the accumulators out of a buffer image (detail only when withDetail).
func (c AttnMassConfig) Decode(b []byte, withDetail bool) AttnMassResult {
	f := func(w int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(b[w*4:])) }
	r := AttnMassResult{Cfg: c}
	for g := 0; g < AttnMassGroups; g++ {
		r.Reduced[g] = make([]float32, c.Buckets())
		for k := range r.Reduced[g] {
			r.Reduced[g][k] = f(AttnMassReduced + g*AttnMassMaxBuckets + k)
		}
	}
	if withDetail {
		r.Detail = make([]float32, c.DetailFloats())
		for i := range r.Detail {
			r.Detail[i] = f(AttnMassDetail + i)
		}
	}
	return r
}
