package chunkstore

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/quant"
)

// testGeom builds a Gemma-like geometry: nLin full-attention layers and nRing
// sliding-window ring layers, interleaved ring,ring,...,linear.
func testGeom(q string, nRing, nLin, heads, hd, slots, ring, window int) *Geometry {
	g := &Geometry{Quant: q, Slots: slots}
	var acc uint64
	type lay struct{ ring bool }
	var order []lay
	for i := 0; i < nRing; i++ {
		order = append(order, lay{true})
	}
	for i := 0; i < nLin; i++ {
		order = append(order, lay{false})
	}
	// interleave: put the linear layers evenly between ring layers
	mixed := make([]lay, 0, len(order))
	ri, li := 0, 0
	for i := 0; i < len(order); i++ {
		if li < nLin && (i+1)%((nRing+nLin)/max(nLin, 1)) == 0 {
			mixed = append(mixed, lay{false})
			li++
		} else if ri < nRing {
			mixed = append(mixed, lay{true})
			ri++
		} else {
			mixed = append(mixed, lay{false})
			li++
		}
	}
	var kOffs []uint64
	for _, l := range mixed {
		stride := slots
		if l.ring {
			stride = ring
		}
		lg := LayerGeom{Has: true, Heads: heads, HeadDim: hd, Stride: stride, Ring: l.ring, KOff: acc}
		if l.ring {
			lg.Window = window
		}
		g.Layers = append(g.Layers, lg)
		kOffs = append(kOffs, acc)
		acc += uint64(stride) * uint64(heads) * uint64(hd)
	}
	for i := range g.Layers {
		g.Layers[i].VOff = acc + kOffs[i]
	}
	total := 2 * acc
	if q == QuantFP32 {
		g.RegionBytes = int64(total) * 4
	} else {
		g.RegionBytes = int64(total/32) * int64(QuantBlockBytes(q))
	}
	return g
}

func testModel(g *Geometry, seed string) ModelID {
	return ModelID{
		FP:   NewFingerprint("test").Str("seed", seed).Sum(),
		Geom: g,
		Cost: CostModel{FlopsPerToken: 16e9, AttnFlopsPerTokenPerPos: 4 * 32 * 8 * 128},
		RopeFor: func(layer int) RopeParams {
			return RopeParams{Theta: 10000, RotaryDim: g.Layers[layer].HeadDim, Style: RopeNeoX}
		},
	}
}

// vecFor is the deterministic content of one (layer, plane, head, position)
// vector given the token prefix: it depends on every earlier token, like real KV.
func vecFor(dst []byte, layer int, pl Plane, head, pos int, prefixHash uint64) {
	x := splitmix(prefixHash ^ uint64(layer)<<48 ^ uint64(pl)<<44 ^ uint64(head)<<36 ^ uint64(pos))
	for i := 0; i < len(dst); i += 8 {
		x = splitmix(x)
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], x)
		copy(dst[i:], b[:min(8, len(dst)-i)])
	}
}

// fillRegion writes the KV of positions [0,n) of toks into rb in position order,
// so ring layers end up holding the last `stride` positions.
func fillRegion(rb *RegionBuffer, toks []int32, n int) {
	g := rb.G
	h := uint64(0)
	for p := 0; p < n; p++ {
		h = splitmix(h ^ uint64(uint32(toks[p])) ^ uint64(p)<<32)
		for l, lg := range g.Layers {
			if !lg.Has {
				continue
			}
			vb := g.VecBytes(l)
			buf := make([]byte, vb)
			for pl := Plane(0); pl < 2; pl++ {
				for hd := 0; hd < lg.Heads; hd++ {
					vecFor(buf, l, pl, hd, p, h)
					_ = rb.WriteKV(l, pl, hd, p, p+1, buf)
				}
			}
		}
	}
}

func randTokens(seed int64, n int) []int32 {
	r := rand.New(rand.NewSource(seed))
	t := make([]int32, n)
	for i := range t {
		t[i] = int32(r.Intn(30000))
	}
	return t
}

// openTest opens a store in dir with test-sized limits.
func openTest(t testing.TB, dir string, mut func(*Config)) *Store {
	t.Helper()
	cfg := Config{Dir: dir, SegmentBytes: 64 << 20}
	if mut != nil {
		mut(&cfg)
	}
	s, err := Open(cfg)
	require.NoError(t, err)
	return s
}

// equalPositions compares positions [lo,hi) of the layers selected by want.
func equalPositions(t *testing.T, a, b *RegionBuffer, lo, hi int, want func(layer int) (int, int)) {
	t.Helper()
	g := a.G
	for l, lg := range g.Layers {
		if !lg.Has {
			continue
		}
		p0, p1 := want(l)
		p0, p1 = max(p0, lo), min(p1, hi)
		if p0 >= p1 {
			continue
		}
		vb := g.VecBytes(l)
		x, y := make([]byte, (p1-p0)*vb), make([]byte, (p1-p0)*vb)
		for pl := Plane(0); pl < 2; pl++ {
			for hd := 0; hd < lg.Heads; hd++ {
				_ = a.ReadKV(l, pl, hd, p0, p1, x)
				_ = b.ReadKV(l, pl, hd, p0, p1, y)
				for i := range x {
					if x[i] != y[i] {
						t.Fatalf("layer %d plane %d head %d differs at byte %d (positions [%d,%d))", l, pl, hd, i, p0, p1)
					}
				}
			}
		}
	}
}

func waitFlush(t testing.TB, s *Store) {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for s.pending.Load() > 0 {
		if time.Now().After(deadline) {
			t.Fatal("write-behind did not drain")
		}
		time.Sleep(time.Millisecond)
	}
}

// loadAll loads every hit into dst and waits for it.
func loadAll(t *testing.T, s *Store, m ModelID, hits []ChunkHit, dst KVWriter, opts LoadOpts) LoadResult {
	t.Helper()
	h, err := s.Load(context.Background(), m, hits, dst, 0, opts)
	require.NoError(t, err)
	require.NoError(t, h.Wait())
	return h.Result()
}

// segName0 is the first log segment's file name.
func segName0() string { return "00000000.seg" }

// putSeq puts one prefix chain covering n tokens (a few more are written, as a
// real prefill has a tail that is not yet a whole chunk) and returns the tokens.
func putSeq(t *testing.T, s *Store, m ModelID, seed int64, n int) []int32 {
	t.Helper()
	toks := randTokens(seed, n+10)
	src := NewRegionBuffer(m.Geom)
	fillRegion(src, toks, n+10)
	require.NoError(t, s.Put(m, toks, src, Span{0, n}, KindPrefix, PutOpts{Written: n + 10, Sync: true}))
	return toks
}

// Host oracle of the RoPE shift (test only). Production shifts K on the device (backend.KShiftOps, kv_shift_k_kernel): the
// store's KVWriter has a required ShiftK and there is no host rotation in the library. These functions are the independent
// float64 reference the chunkstore tests compare installs against; RegionBuffer.ShiftK is the in-memory KVWriter's shift.
//
// Free chunks are stored as computed standalone at position 0, so their K is post-RoPE at positions 0..n-1. RoPE rotates
// every (even, odd) dimension pair of a head by an angle proportional to the position, so moving the chunk to offset s is
// one more rotation by s (R(p+s) = R(s) R(p)): no pre-RoPE copy is needed.

// RopeFreqs returns the rotation frequencies of rot dimensions: theta^(-2i/rot).
func RopeFreqs(rot int, theta float64) []float64 {
	f := make([]float64, rot/2)
	for i := range f {
		f[i] = math.Pow(theta, -2*float64(i)/float64(rot))
	}
	return f
}

// RotateVec rotates one head vector v in place by delta positions (negative
// delta undoes a positive one). Dimensions beyond the rotary width are untouched.
func RotateVec(v []float32, rope RopeParams, delta int) {
	if rope.Style == RopeNone || delta == 0 {
		return
	}
	rot := rope.RotaryDim
	if rot <= 0 || rot > len(v) {
		rot = len(v)
	}
	half := rot / 2
	halfHead := len(v) / 2 // NeoX pairs dimension i with i + headDim/2, also when only rot dims rotate
	for i := 0; i < half; i++ {
		ang := float64(delta) * math.Pow(rope.Theta, -2*float64(i)/float64(rot))
		sin, cos := math.Sincos(ang)
		var a, b int
		if rope.Style == RopeInterleaved {
			a, b = 2*i, 2*i+1
		} else {
			a, b = i, i+halfHead
		}
		x, y := float64(v[a]), float64(v[b])
		v[a] = float32(x*cos - y*sin)
		v[b] = float32(x*sin + y*cos)
	}
}

// ShiftKFloat32 rotates nPos consecutive head vectors of width headDim by delta.
func ShiftKFloat32(k []float32, headDim int, rope RopeParams, delta int) {
	for o := 0; o+headDim <= len(k); o += headDim {
		RotateVec(k[o:o+headDim], rope, delta)
	}
}

// ShiftKBytes rotates a position-major run of K head vectors of layer l (in the
// pool format of g) by delta positions. fp32 rotates in place; q8_0 dequantizes
// each 32-value block, rotates and requantizes it (the rotation mixes values
// across a block, so the scale is recomputed). q4_1 is not supported.
func ShiftKBytes(g *Geometry, layer int, rope RopeParams, data []byte, delta int) error {
	if rope.Style == RopeNone || delta == 0 {
		return nil
	}
	hd := g.Layers[layer].HeadDim
	vb := g.VecBytes(layer)
	if len(data)%vb != 0 {
		return fmt.Errorf("chunkstore: ShiftKBytes: %d bytes is not a whole number of %d-byte vectors", len(data), vb)
	}
	switch g.Quant {
	case QuantFP32:
		tmp := make([]float32, hd)
		for o := 0; o < len(data); o += vb {
			for i := range tmp {
				tmp[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[o+4*i:]))
			}
			RotateVec(tmp, rope, delta)
			for i, f := range tmp {
				binary.LittleEndian.PutUint32(data[o+4*i:], math.Float32bits(f))
			}
		}
	case QuantQ8_0:
		tmp := make([]float32, hd)
		for o := 0; o < len(data); o += vb {
			quant.DecodeQ8_0(tmp, data[o:o+vb])
			RotateVec(tmp, rope, delta)
			quant.EncodeQ8_0(data[o:o+vb], tmp)
		}
	default:
		return fmt.Errorf("chunkstore: RoPE shift of %q KV is not supported", g.Quant)
	}
	return nil
}

// oracleShift is the RegionBuffer.Shift hook backed by the host oracle: rotate K of [pos0,pos1) of every head in place.
func oracleShift(r *RegionBuffer, rope func(int) RopeParams) func(layer, pos0, pos1, delta int) error {
	return func(layer, pos0, pos1, delta int) error {
		lg := r.G.Layers[layer]
		vb := r.G.VecBytes(layer)
		for hd := 0; hd < lg.Heads; hd++ {
			for _, run := range r.G.Runs(layer, PlaneK, hd, pos0, pos1) {
				if err := ShiftKBytes(r.G, layer, rope(layer), r.Data[run.Off:run.Off+int64(run.N*vb)], delta); err != nil {
					return err
				}
			}
		}
		return nil
	}
}

func randVec(r *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(r.NormFloat64())
	}
	return v
}

func maxDiff(a, b []float32) float64 {
	var m float64
	for i := range a {
		m = math.Max(m, math.Abs(float64(a[i]-b[i])))
	}
	return m
}

// refRotate is an independent oracle: complex multiplication per dimension pair.
func refRotate(v []float32, theta float64, rot int, interleaved bool, delta int) []float32 {
	out := append([]float32(nil), v...)
	half := rot / 2
	for i := 0; i < half; i++ {
		w := math.Pow(theta, -2*float64(i)/float64(rot))
		rotor := complex(math.Cos(float64(delta)*w), math.Sin(float64(delta)*w))
		a, b := i, i+len(v)/2
		if interleaved {
			a, b = 2*i, 2*i+1
		}
		z := complex(float64(v[a]), float64(v[b])) * rotor
		out[a], out[b] = float32(real(z)), float32(imag(z))
	}
	return out
}

type shiftSpy struct {
	*RegionBuffer
	calls [][4]int
	rope  func(int) RopeParams
}

func (s *shiftSpy) ShiftK(layer, p0, p1, delta int) error {
	s.calls = append(s.calls, [4]int{layer, p0, p1, delta})
	g := s.G
	vb := g.VecBytes(layer)
	for h := 0; h < g.Layers[layer].Heads; h++ {
		buf := make([]byte, (p1-p0)*vb)
		_ = s.ReadKV(layer, PlaneK, h, p0, p1, buf)
		_ = ShiftKBytes(g, layer, s.rope(layer), buf, delta)
		_ = s.WriteKV(layer, PlaneK, h, p0, p1, buf)
	}
	return nil
}

func gemmaGeom() *Geometry {
	return testGeom(QuantQ8_0, 20, 4, 2, 256, 8192, 1536, 512)
}

func benchStore(b *testing.B, n int) (*Store, ModelID, []int32, *RegionBuffer) {
	g := gemmaGeom()
	m := testModel(g, "bench")
	toks := randTokens(1, n+1)
	src := NewRegionBuffer(g)
	fillRegion(src, toks, n)
	s := openTest(b, b.TempDir(), nil)
	if err := s.Put(m, toks, src, Span{0, n / ChunkTokens * ChunkTokens}, KindPrefix, PutOpts{Written: n, Sync: true}); err != nil {
		b.Fatal(err)
	}
	return s, m, toks, src
}

// BenchmarkLoadPrefix measures a layer-pipelined load of a 5376-token prefix into
// a host region (the install copies are memcpy here; on a device they are DMA).
