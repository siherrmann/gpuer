package chunkstore

import (
	"fmt"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Plane selects the K or the V half of a layer's KV.
type Plane uint8

const (
	PlaneK Plane = 0
	PlaneV Plane = 1
)

// KV element formats of a pool. The pools are addressed in fp32 element offsets;
// a quantized pool stores each 32-element block in BlockBytes bytes.
const (
	QuantFP32 = ""
	QuantQ8_0 = "q8_0" // 32 int8 + fp32 scale = 36 bytes per 32 values
	QuantQ4_1 = "q4_1" // 24 bytes per 32 values
)

// QuantBlockBytes is the size of one 32-value block of the format.
func QuantBlockBytes(q string) int {
	switch q {
	case QuantQ4_1:
		return 24
	case QuantQ8_0:
		return 36
	}
	return 128
}

// LayerGeom is the placement of one layer's KV inside one sequence region of the
// pool. It mirrors graph/kvlayout.Layout (the runner converts one into the other)
// but depends on nothing outside this package.
type LayerGeom struct {
	Has     bool   // the layer stores KV at all (hybrid models: attention layers only)
	Heads   int    // KV heads
	HeadDim int    // elements per head vector
	Stride  int    // slots per head in the region: the ring length, or the context ceiling
	Ring    bool   // a sliding-window ring: position p lives in slot p % Stride
	Window  int    // attended window of a ring layer (0 = every position)
	KOff    uint64 // element offset of the K plane of this layer inside a region
	VOff    uint64 // element offset of the V plane
}

// Geometry describes one model's KV pool region.
type Geometry struct {
	Layers      []LayerGeom
	Quant       string // QuantFP32, QuantQ8_0 or QuantQ4_1
	Slots       int    // context ceiling (positions of a full-attention layer)
	RegionBytes int64  // size of one sequence region (0 when unknown)
}

// Validate checks the geometry is usable.
func (g *Geometry) Validate() error {
	if g == nil || len(g.Layers) == 0 {
		return fmt.Errorf("chunkstore: empty geometry")
	}
	has := false
	for l, lg := range g.Layers {
		if !lg.Has {
			continue
		}
		has = true
		if lg.Heads <= 0 || lg.HeadDim <= 0 || lg.Stride <= 0 {
			return fmt.Errorf("chunkstore: layer %d has bad shape heads=%d dim=%d stride=%d", l, lg.Heads, lg.HeadDim, lg.Stride)
		}
		if g.Quant != QuantFP32 && lg.HeadDim%32 != 0 {
			return fmt.Errorf("chunkstore: layer %d head dim %d is not a whole number of 32-value blocks", l, lg.HeadDim)
		}
		if lg.Ring && lg.Window <= 0 {
			return fmt.Errorf("chunkstore: ring layer %d has no window", l)
		}
	}
	if !has {
		return fmt.Errorf("chunkstore: no layer stores KV")
	}
	return nil
}

// NumKVLayers is the number of layers that store KV.
func (g *Geometry) NumKVLayers() int {
	n := 0
	for _, l := range g.Layers {
		if l.Has {
			n++
		}
	}
	return n
}

// HasRing reports whether some layer keeps only a ring of its positions.
func (g *Geometry) HasRing() bool {
	for _, l := range g.Layers {
		if l.Has && l.Ring {
			return true
		}
	}
	return false
}

// MaxWindow is the widest attention window of any ring layer (0 without rings).
func (g *Geometry) MaxWindow() int {
	w := 0
	for _, l := range g.Layers {
		if l.Has && l.Ring && l.Window > w {
			w = l.Window
		}
	}
	return w
}

// MinRing is the shortest ring of any ring layer (0 without rings).
func (g *Geometry) MinRing() int {
	r := 0
	for _, l := range g.Layers {
		if l.Has && l.Ring && (r == 0 || l.Stride < r) {
			r = l.Stride
		}
	}
	return r
}

// VecBytes is the size of one (head, position) vector of layer l in the pool.
func (g *Geometry) VecBytes(l int) int {
	hd := g.Layers[l].HeadDim
	if g.Quant == QuantFP32 {
		return hd * 4
	}
	return hd / 32 * QuantBlockBytes(g.Quant)
}

func (g *Geometry) elemBytes(elemOff uint64) int64 {
	if g.Quant == QuantFP32 {
		return intconv.To[int64](elemOff) * 4
	}
	return intconv.To[int64](elemOff/32) * int64(QuantBlockBytes(g.Quant))
}

// BytesPerToken is the stored size of one position over every KV layer, K and V,
// counting a ring layer in full (the upper bound used for admission).
func (g *Geometry) BytesPerToken() int64 {
	var n int64
	for l, lg := range g.Layers {
		if lg.Has {
			n += int64(2 * lg.Heads * g.VecBytes(l))
		}
	}
	return n
}

// Run is a contiguous byte range of a region that holds N consecutive positions
// of one head, starting at position Pos.
type Run struct {
	Off int64 // byte offset inside the region
	Pos int   // first position of the run
	N   int   // positions in the run
}

// Runs maps positions [pos0,pos1) of (layer, plane, head) to the contiguous
// byte ranges that hold them: one for a linear layer, up to two for a ring that
// wraps inside the span (callers pass spans no longer than the ring).
func (g *Geometry) Runs(layer int, plane Plane, head, pos0, pos1 int) []Run {
	lg := g.Layers[layer]
	base := lg.KOff
	if plane == PlaneV {
		base = lg.VOff
	}
	var out []Run
	for p := pos0; p < pos1; {
		slot, n := p, pos1-p
		if lg.Ring {
			slot = p % lg.Stride
			if slot+n > lg.Stride {
				n = lg.Stride - slot
			}
		}
		elem := base + intconv.To[uint64](head*lg.Stride+slot)*intconv.To[uint64](lg.HeadDim)
		out = append(out, Run{Off: g.elemBytes(elem), Pos: p, N: n})
		p += n
	}
	return out
}

// KVReader gives the store read access to a pool region (the device pool, in the
// runner). dst holds (pos1-pos0) position-major vectors of VecBytes(layer) bytes
// for one head.
type KVReader interface {
	ReadKV(layer int, plane Plane, head, pos0, pos1 int, dst []byte) error
}

// KVWriter is the write side, the mirror of KVReader.
//
// ShiftK rotates the K vectors of positions [pos0,pos1) of a layer, already written, forward by delta positions: the RoPE
// shift of a free chunk, done on the device (backend.KShiftOps). It is required, there is no host rotation in the library;
// exact chunks never call it.
type KVWriter interface {
	WriteKV(layer int, plane Plane, head, pos0, pos1 int, src []byte) error
	ShiftK(layer, pos0, pos1, delta int) error
}

// RegionBuffer is an in-memory KV region, the reference KVReader/KVWriter used
// by tests and by hosts without a device pool.
type RegionBuffer struct {
	G    *Geometry
	Data []byte
	// Shift is the RoPE shift of this in-memory region (KVWriter.ShiftK); nil: ShiftK fails. The library has no host rotation;
	// tests set it to the float64 oracle of repair_oracle_test.go.
	Shift func(layer, pos0, pos1, delta int) error
}

// NewRegionBuffer allocates a zeroed region of g.RegionBytes bytes (or the
// extent the layers need when that is 0).
func NewRegionBuffer(g *Geometry) *RegionBuffer {
	n := g.RegionBytes
	if n == 0 {
		for l, lg := range g.Layers {
			if !lg.Has {
				continue
			}
			for _, off := range []uint64{lg.KOff, lg.VOff} {
				e := g.elemBytes(off) + int64(lg.Heads*lg.Stride*g.VecBytes(l))
				if e > n {
					n = e
				}
			}
		}
	}
	return &RegionBuffer{G: g, Data: make([]byte, n)}
}

// ReadKV implements KVReader.
func (r *RegionBuffer) ReadKV(layer int, plane Plane, head, pos0, pos1 int, dst []byte) error {
	vb := r.G.VecBytes(layer)
	if len(dst) != (pos1-pos0)*vb {
		return fmt.Errorf("chunkstore: ReadKV buffer is %d bytes, want %d", len(dst), (pos1-pos0)*vb)
	}
	for _, run := range r.G.Runs(layer, plane, head, pos0, pos1) {
		o := (run.Pos - pos0) * vb
		copy(dst[o:o+run.N*vb], r.Data[run.Off:run.Off+int64(run.N*vb)])
	}
	return nil
}

// WriteKV implements KVWriter.
func (r *RegionBuffer) WriteKV(layer int, plane Plane, head, pos0, pos1 int, src []byte) error {
	vb := r.G.VecBytes(layer)
	if len(src) != (pos1-pos0)*vb {
		return fmt.Errorf("chunkstore: WriteKV buffer is %d bytes, want %d", len(src), (pos1-pos0)*vb)
	}
	for _, run := range r.G.Runs(layer, plane, head, pos0, pos1) {
		o := (run.Pos - pos0) * vb
		copy(r.Data[run.Off:run.Off+int64(run.N*vb)], src[o:o+run.N*vb])
	}
	return nil
}

// KVFlusher is an optional capability of a KVWriter: it may batch the writes of a
// layer and apply them when FlushKV is called, which the load calls after every
// layer it installs (a device writer collects the layer in pinned host memory,
// copies it to the device in one transfer and scatters it into the pool).
type KVFlusher interface {
	FlushKV() error
}

// KVLayerPrefetcher is an optional capability of a KVReader: PrefetchLayer is
// called before the ReadKV calls of one layer with the position range they will
// ask for, so a device reader can gather all heads and both planes with one
// transfer instead of one per (plane, head).
type KVLayerPrefetcher interface {
	PrefetchLayer(layer, pos0, pos1 int) error
}

// KVPieceWriter is an optional capability of a KVWriter: it takes a run of
// positions as several consecutive pieces (one per stored chunk) instead of one
// merged buffer, so a writer that copies into staging memory anyway avoids a
// second copy. The pieces concatenate to (pos1-pos0) vectors.
type KVPieceWriter interface {
	WriteKVPieces(layer int, plane Plane, head, pos0, pos1 int, pieces [][]byte) error
}

// WriteKVPieces implements KVPieceWriter.
func (r *RegionBuffer) WriteKVPieces(layer int, plane Plane, head, pos0, pos1 int, pieces [][]byte) error {
	var all []byte
	for _, p := range pieces {
		all = append(all, p...)
	}
	return r.WriteKV(layer, plane, head, pos0, pos1, all)
}

// ShiftK implements KVWriter through the Shift hook.
func (r *RegionBuffer) ShiftK(layer, pos0, pos1, delta int) error {
	if r.Shift == nil {
		return fmt.Errorf("chunkstore: RegionBuffer has no RoPE shift")
	}
	return r.Shift(layer, pos0, pos1, delta)
}
