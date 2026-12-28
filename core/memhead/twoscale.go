package memhead

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

// Params are the learnable scalars of the head.
type Params struct {
	KbE    float32 // sharpness of the exact kernel exp(kbE (cos - 1))
	GammaE float32 // pseudocount per unit of exact mass
	GammaC float32 // pseudocount per unit of coarse density
	Kappa  float32 // the model's pseudocount at max p = 0 (c0 = kappa / (1 - max p + eps))
	Eps    float32
}

// DefaultParams are the starting values (measured in baseline/W13-report.md; models differ in the sharpness of their head-input geometry).
func DefaultParams() Params { return Params{KbE: 16, GammaE: 10, GammaC: 0.1, Kappa: 0.4, Eps: 0.02} }

// Config fixes everything that belongs to the fingerprint (and the capacities).
type Config struct {
	Dim, Vocab int
	Dp         int     // random features of the coarse scale (default 4096)
	KbC        float32 // sharpness of the coarse kernel (default 2: diffuse)
	Seed       int64
	Softcap    float32 // final logit softcap of the model (0 = none)
	Params     Params
	MaxPlaces  int // refuse writes beyond this many places (0 = unlimited; the device holds (Dim+2)*4 bytes per place)
	RowsMax    int // rows per kernel launch (default 16)
	KeyTile    int // keys per scoring tile, rounded up to a multiple of 256 (default 65536: a multiple of 4096; one odd-sized 250000-key tile hit a slow matmul shape)
}

// ErrFull is returned by Write when the head holds Config.MaxPlaces places already.
var ErrFull = fmt.Errorf("memhead: the head is full (Config.MaxPlaces)")

type segment struct {
	tag        uint64
	start, end int
	live       bool
}

// TwoScale is the two-scale head.
type TwoScale struct {
	cfg Config
	drv backend.GPUDriver
	eng backend.MathEngine
	ops backend.MemHeadOps

	d                    int
	ones                 backend.DevicePtr // [d] unit gain
	mu                   backend.DevicePtr // [d] centring vector (nil until the first write)
	muHost               []float32
	omega                backend.DevicePtr // [Dp, d]
	negKb                backend.DevicePtr // [Dp]
	keys                 backend.DevicePtr // [keyCap, d] unit centred keys
	toks                 backend.DevicePtr // [keyCap] int32
	wt                   backend.DevicePtr // [keyCap] float32 (1 live, 0 retracted)
	keyCap               int
	n                    int // places stored (live or retracted)
	live                 int64
	hTok                 []int32 // host copies of the index data
	hDict                []int32
	segs                 []segment
	dictIdx              backend.DevicePtr // [Vocab] int32: token -> dictionary id (0 = none)
	hDictIdx             []int32
	dictTok              []int32           // dictionary id -> token (id 0 unused)
	S                    backend.DevicePtr // [dictCap, Dp]
	dictCap              int
	rowsMax              int
	R, Ze                backend.DevicePtr
	N                    backend.DevicePtr // [rowsMax, dictCap]
	scores               backend.DevicePtr
	params               backend.DevicePtr
	stats                backend.DevicePtr
	negMu                backend.DevicePtr // [d] -mu
	qBuf, tmpBuf, phiBuf backend.DevicePtr // scratch of Apply (rowsMax rows)
	upKey                [6]float32        // the parameter record last uploaded
	upDone               bool
	lastCtx              backend.DriverContext
}

var _ backend.MemoryHead = (*TwoScale)(nil)

func f32b(x []float32) []byte {
	if len(x) == 0 {
		return nil
	}
	return membytes.Of(x)
}

func i32b(x []int32) []byte {
	if len(x) == 0 {
		return nil
	}
	return membytes.Of(x)
}

// New creates an empty head on the given device.
func New(drv backend.GPUDriver, eng backend.MathEngine, cfg Config) (*TwoScale, error) {
	ops, ok := eng.(backend.MemHeadOps)
	if !ok {
		return nil, fmt.Errorf("memhead: this platform's math engine has no memory-head ops (backend.MemHeadOps); no fallback")
	}
	if ks, ok := eng.(backend.KernelSupport); ok {
		for _, k := range backend.MemHeadKernels {
			if !ks.HasKernel(k) {
				return nil, fmt.Errorf("memhead: kernel %s is not built into this platform's kernel library (rebuild it)", k)
			}
		}
	}
	if cfg.Dim <= 0 || cfg.Vocab <= 0 {
		return nil, fmt.Errorf("memhead: Dim and Vocab are required")
	}
	if cfg.Dp == 0 {
		cfg.Dp = 4096
	}
	if cfg.KbC == 0 {
		cfg.KbC = 2
	}
	if cfg.Params == (Params{}) {
		cfg.Params = DefaultParams()
	}
	if cfg.RowsMax == 0 {
		cfg.RowsMax = 16
	}
	if cfg.KeyTile == 0 {
		cfg.KeyTile = 65536
	}
	cfg.KeyTile = (cfg.KeyTile + 255) / 256 * 256 // a tile is scored in blocks of 256
	h := &TwoScale{cfg: cfg, drv: drv, eng: eng, ops: ops, d: cfg.Dim, rowsMax: cfg.RowsMax}
	var err error
	one := make([]float32, h.d)
	for i := range one {
		one[i] = 1
	}
	if h.ones, err = h.up(one); err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(cfg.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	om := make([]float32, cfg.Dp*h.d)
	for i := range om {
		om[i] = float32(rng.NormFloat64())
	}
	if h.omega, err = h.up(om); err != nil {
		return nil, err
	}
	nk := make([]float32, cfg.Dp)
	for i := range nk {
		nk[i] = -cfg.KbC
	}
	if h.negKb, err = h.up(nk); err != nil {
		return nil, err
	}
	h.hDictIdx = make([]int32, cfg.Vocab)
	if h.dictIdx, err = h.up32(h.hDictIdx); err != nil {
		return nil, err
	}
	h.dictTok = []int32{-1}
	h.dictCap = 256
	if h.S, err = h.zeros(h.dictCap * cfg.Dp); err != nil {
		return nil, err
	}
	if h.R, err = h.zeros(h.rowsMax * cfg.Vocab); err != nil {
		return nil, err
	}
	if h.Ze, err = h.zeros(h.rowsMax); err != nil {
		return nil, err
	}
	if h.stats, err = h.zeros(h.rowsMax * backend.MemHeadStatsPerRow); err != nil {
		return nil, err
	}
	if h.params, err = h.zeros(backend.MemHeadParamLen); err != nil {
		return nil, err
	}
	if h.N, err = h.zeros(h.rowsMax * h.dictCap); err != nil {
		return nil, err
	}
	if h.qBuf, err = h.drv.Alloc(int64(h.rowsMax*h.d) * 4); err != nil {
		return nil, err
	}
	if h.tmpBuf, err = h.drv.Alloc(int64(h.rowsMax*h.d) * 4); err != nil {
		return nil, err
	}
	if h.phiBuf, err = h.drv.Alloc(int64(h.rowsMax*cfg.Dp) * 4); err != nil {
		return nil, err
	}
	return h, nil
}

// ---- small device helpers (no tensor math) ----

func (h *TwoScale) up(x []float32) (backend.DevicePtr, error) {
	p, err := h.drv.Alloc(int64(max(len(x), 1)) * 4)
	if err != nil {
		return nil, err
	}
	if len(x) > 0 {
		if err := h.drv.MemcpyH2D(p, f32b(x)); err != nil {
			return nil, err
		}
	}
	return p, nil
}

func (h *TwoScale) up32(x []int32) (backend.DevicePtr, error) {
	p, err := h.drv.Alloc(int64(max(len(x), 1)) * 4)
	if err != nil {
		return nil, err
	}
	if len(x) > 0 {
		if err := h.drv.MemcpyH2D(p, i32b(x)); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// zeros returns a zeroed buffer of n floats (zeroed in slabs, so no giant host slice).
func (h *TwoScale) zeros(n int) (backend.DevicePtr, error) {
	p, err := h.drv.Alloc(int64(max(n, 1)) * 4)
	if err != nil {
		return nil, err
	}
	const slab = 1 << 22
	z := make([]float32, min(max(n, 1), slab))
	for off := 0; off < n; off += slab {
		c := min(slab, n-off)
		if err := h.drv.MemcpyH2D(p.Offset(int64(off)*4, int64(c)*4), f32b(z[:c])); err != nil {
			return nil, err
		}
	}
	return p, nil
}

func (h *TwoScale) sync(ctx backend.DriverContext) error {
	if err := h.drv.CommitDeferred(ctx.Stream); err != nil {
		return err
	}
	return h.drv.SynchronizeDevice()
}

func (h *TwoScale) down(ctx backend.DriverContext, p backend.DevicePtr, n int) ([]float32, error) {
	if err := h.sync(ctx); err != nil {
		return nil, err
	}
	out := make([]float32, n)
	return out, h.drv.MemcpyD2H(f32b(out), p)
}

func (h *TwoScale) view(p backend.DevicePtr, off, n int) backend.DevicePtr {
	return p.Offset(int64(off)*4, int64(n)*4)
}

// unitCentred writes unit(x - mu) of the rows x [n,d] to out (mu may be unset: unit(x)). tmp is scratch of n*d floats; when it is nil a temporary is allocated and the
// stream is drained before it is released.
func (h *TwoScale) unitCentred(ctx backend.DriverContext, x, out backend.DevicePtr, n int, tmp backend.DevicePtr) error {
	e := h.eng
	src := x
	own := false
	if h.mu != nil {
		if tmp == nil {
			var err error
			if tmp, err = h.drv.Alloc(int64(n*h.d) * 4); err != nil {
				return err
			}
			own = true
		}
		if err := e.BiasAdd(ctx, x, h.negMu, tmp, n, h.d); err != nil {
			return err
		}
		src = tmp
	}
	if err := e.RMSNorm(ctx, src, h.ones, out, n, h.d, 1e-12, backend.NORM_TYPE_STANDARD); err != nil {
		return err
	}
	if err := e.Scale(ctx, out, out, n*h.d, float32(1/math.Sqrt(float64(h.d)))); err != nil {
		return err
	}
	if own {
		if err := h.sync(ctx); err != nil {
			return err
		}
		_ = h.drv.Free(tmp)
	}
	return nil
}

// phi writes the positive random features of the unit rows x [n,d] to out [n,Dp].
func (h *TwoScale) phi(ctx backend.DriverContext, x, out backend.DevicePtr, n int) error {
	e := h.eng
	dp := h.cfg.Dp
	if err := e.MatMul(ctx, x, h.omega, out, n, dp, h.d, false, true); err != nil {
		return err
	}
	if err := e.Scale(ctx, out, out, n*dp, float32(math.Sqrt(float64(h.cfg.KbC)))); err != nil {
		return err
	}
	if err := e.BiasAdd(ctx, out, h.negKb, out, n, dp); err != nil {
		return err
	}
	if err := e.Exp(ctx, out, out, n*dp); err != nil {
		return err
	}
	return e.Scale(ctx, out, out, n*dp, float32(1/math.Sqrt(float64(dp))))
}

// ---- fingerprint ----

func (h *TwoScale) Fingerprint() [32]byte {
	hs := sha256.New()
	var b [8]byte
	put := func(v uint64) { binary.LittleEndian.PutUint64(b[:], v); hs.Write(b[:]) }
	put(intconv.To[uint64](h.d))
	put(intconv.To[uint64](h.cfg.Dp))
	put(intconv.Wrap[uint64](h.cfg.Seed))
	put(uint64(math.Float32bits(h.cfg.KbC)))
	hs.Write(f32b(h.muHost))
	var out [32]byte
	copy(out[:], hs.Sum(nil))
	return out
}

// SetParams replaces the scalar parameters (KbC is fixed by the fingerprint).
func (h *TwoScale) SetParams(p Params) { h.cfg.Params = p }

// GetParams returns the current scalars.
func (h *TwoScale) GetParams() Params { return h.cfg.Params }

// Len reports live places and device bytes.
func (h *TwoScale) Len() (int64, int64) {
	b := int64(h.keyCap)*int64(h.d+2)*4 + int64(h.dictCap)*int64(h.cfg.Dp)*4 + int64(h.cfg.Dp)*int64(h.d)*4 +
		int64(h.rowsMax)*int64(h.cfg.Vocab)*4 + int64(h.rowsMax*h.dictCap)*4
	return h.live, b
}

// Close frees the device buffers.
func (h *TwoScale) Close() error {
	for _, p := range []backend.DevicePtr{h.ones, h.mu, h.omega, h.negKb, h.keys, h.toks, h.wt, h.dictIdx, h.S, h.R, h.Ze, h.N, h.scores, h.params, h.stats, h.negMu, h.qBuf, h.tmpBuf, h.phiBuf} {
		if p != nil {
			_ = h.drv.Free(p)
		}
	}
	h.ones, h.mu, h.omega, h.negKb, h.keys, h.toks, h.wt, h.dictIdx, h.S, h.R, h.Ze, h.N, h.scores, h.params, h.stats, h.negMu, h.qBuf, h.tmpBuf, h.phiBuf = nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil, nil
	return nil
}

// Tags lists the tags of the stored segments with their liveness.
func (h *TwoScale) Tags() map[uint64]bool {
	m := map[uint64]bool{}
	for _, s := range h.segs {
		m[s.tag] = s.live
	}
	return m
}

// ---- growth ----

func (h *TwoScale) growKeys(ctx backend.DriverContext, need int) error {
	if need <= h.keyCap {
		return nil
	}
	nc := (max(need, max(4096, h.keyCap*2)) + 255) / 256 * 256 // a multiple of 256: scoring tiles are padded to it (zero-weight keys score nothing)
	keys, err := h.drv.Alloc(int64(nc) * int64(h.d) * 4)
	if err != nil {
		return fmt.Errorf("memhead: %d places do not fit the device: %w", nc, err)
	}
	toks, err := h.zeros(nc)
	if err != nil {
		return err
	}
	wt, err := h.zeros(nc)
	if err != nil {
		return err
	}
	if h.n > 0 {
		if err := h.sync(ctx); err != nil {
			return err
		}
		if err := h.drv.MemcpyD2D(keys, 0, h.keys, 0, int64(h.n)*int64(h.d)*4); err != nil {
			return err
		}
		if err := h.drv.MemcpyD2D(toks, 0, h.toks, 0, int64(h.n)*4); err != nil {
			return err
		}
		if err := h.drv.MemcpyD2D(wt, 0, h.wt, 0, int64(h.n)*4); err != nil {
			return err
		}
	}
	for _, p := range []backend.DevicePtr{h.keys, h.toks, h.wt, h.scores} {
		if p != nil {
			_ = h.drv.Free(p)
		}
	}
	h.keys, h.toks, h.wt, h.scores = keys, toks, wt, nil
	h.keyCap = nc
	return nil
}

func (h *TwoScale) growDict(ctx backend.DriverContext, ids int) error {
	if ids < h.dictCap {
		return nil
	}
	nc := max(ids+1, h.dictCap*2)
	S, err := h.zeros(nc * h.cfg.Dp)
	if err != nil {
		return err
	}
	if err := h.sync(ctx); err != nil {
		return err
	}
	if err := h.drv.MemcpyD2D(S, 0, h.S, 0, int64(h.dictCap)*int64(h.cfg.Dp)*4); err != nil {
		return err
	}
	_ = h.drv.Free(h.S)
	_ = h.drv.Free(h.N)
	h.S, h.dictCap = S, nc
	h.N, err = h.zeros(h.rowsMax * nc)
	return err
}

// ---- writing ----

// Write adds (sign +1) or retracts (sign -1) the batch under tag.
func (h *TwoScale) Write(ctx backend.DriverContext, b backend.MemHeadBatch, tag uint64, sign int8) error {
	h.lastCtx = ctx
	if sign < 0 {
		return h.Retract(ctx, tag)
	}
	for _, s := range h.segs {
		if s.tag == tag {
			return fmt.Errorf("memhead: tag %d was already written (retract it, or use a new tag)", tag)
		}
	}
	if b.N <= 0 {
		return nil
	}
	if h.cfg.MaxPlaces > 0 && h.n+b.N > h.cfg.MaxPlaces {
		return ErrFull
	}
	if len(b.Tokens) != b.N {
		return fmt.Errorf("memhead: %d tokens for %d keys", len(b.Tokens), b.N)
	}
	if h.mu == nil {
		if err := h.FixCentre(ctx, b.Keys, b.N); err != nil {
			return err
		}
	}
	unit, err := h.drv.Alloc(int64(b.N*h.d) * 4)
	if err != nil {
		return err
	}
	defer func() { _ = h.drv.Free(unit) }()
	if err := h.unitCentred(ctx, b.Keys, unit, b.N, nil); err != nil {
		return err
	}
	return h.appendUnit(ctx, unit, b.Tokens, tag)
}

// FixCentre fixes the centring vector of the head to the mean of the n head inputs keys [n, d] (frozen from then on and part of the fingerprint) without storing them. Write
// does it with the first batch it gets (>= 32 rows); a caller that writes small batches (one document at a time) fixes the centre once from a larger sample first.
func (h *TwoScale) FixCentre(ctx backend.DriverContext, keys backend.DevicePtr, n int) error {
	h.lastCtx = ctx
	if h.mu != nil {
		return fmt.Errorf("memhead: the centring vector is fixed already")
	}
	if n < 32 {
		return fmt.Errorf("memhead: the centring vector needs >= 32 rows (has %d)", n)
	}
	w := make([]float32, n)
	for i := range w {
		w[i] = 1 / float32(n)
	}
	dw, err := h.up(w)
	if err != nil {
		return err
	}
	mu, err := h.drv.Alloc(int64(h.d) * 4)
	if err != nil {
		return err
	}
	err = h.eng.MatMul(ctx, dw, keys, mu, 1, h.d, n, false, false)
	_ = h.sync(ctx)
	_ = h.drv.Free(dw)
	if err != nil {
		return err
	}
	if h.muHost, err = h.down(ctx, mu, h.d); err != nil {
		return err
	}
	h.mu = mu
	if h.negMu, err = h.drv.Alloc(int64(h.d) * 4); err != nil {
		return err
	}
	if err := h.eng.Scale(ctx, mu, h.negMu, h.d, -1); err != nil {
		return err
	}
	return h.sync(ctx)
}

// appendUnit stores already unit/centred keys [n,d] with their tokens and adds them to both scales.
func (h *TwoScale) appendUnit(ctx backend.DriverContext, unit backend.DevicePtr, tokens []int32, tag uint64) error {
	n := len(tokens)
	if err := h.growKeys(ctx, h.n+n); err != nil {
		return err
	}
	if err := h.sync(ctx); err != nil {
		return err
	}
	if err := h.drv.MemcpyD2D(h.keys, int64(h.n)*int64(h.d)*4, unit, 0, int64(n)*int64(h.d)*4); err != nil {
		return err
	}
	// dictionary ids of the new tokens (host index data), growing S when needed
	dict := make([]int32, n)
	tk := make([]int32, n)
	w := make([]float32, n)
	changed := false
	for i, t := range tokens {
		tk[i] = -1
		if t < 0 || int(t) >= h.cfg.Vocab {
			continue
		}
		tk[i] = t
		w[i] = 1
		id := h.hDictIdx[t]
		if id == 0 {
			id = intconv.To[int32](len(h.dictTok))
			h.hDictIdx[t] = id
			h.dictTok = append(h.dictTok, t)
			changed = true
		}
		dict[i] = id
	}
	if err := h.growDict(ctx, len(h.dictTok)); err != nil {
		return err
	}
	if changed {
		if err := h.drv.MemcpyH2D(h.dictIdx, i32b(h.hDictIdx)); err != nil {
			return err
		}
	}
	if err := h.drv.MemcpyH2D(h.view(h.toks, h.n, n), i32b(tk)); err != nil {
		return err
	}
	if err := h.drv.MemcpyH2D(h.view(h.wt, h.n, n), f32b(w)); err != nil {
		return err
	}
	live := 0
	for _, t := range tk {
		if t >= 0 {
			live++
		}
	}
	h.hTok = append(h.hTok, tk...)
	h.hDict = append(h.hDict, dict...)
	start := h.n
	h.n += n
	h.segs = append(h.segs, segment{tag: tag, start: start, end: h.n, live: true})
	h.live += int64(live)
	if err := h.coarse(ctx, start, h.n, 1); err != nil {
		return err
	}
	return h.sync(ctx)
}

// coarse adds (sign +1) or subtracts (-1) the random features of the stored places [lo, hi) to S.
func (h *TwoScale) coarse(ctx backend.DriverContext, lo, hi int, sign float32) error {
	const ch = 1024
	dp := h.cfg.Dp
	phi, err := h.drv.Alloc(int64(ch*dp) * 4)
	if err != nil {
		return err
	}
	defer func() { _ = h.drv.Free(phi) }()
	for c := lo; c < hi; c += ch {
		r := min(ch, hi-c)
		if err := h.phi(ctx, h.view(h.keys, c*h.d, r*h.d), phi, r); err != nil {
			return err
		}
		di, err := h.up32(h.hDict[c : c+r])
		if err != nil {
			return err
		}
		err = h.ops.MemHeadDictAdd(ctx, h.S, phi, di, sign, r, dp)
		if e2 := h.sync(ctx); err == nil {
			err = e2
		}
		_ = h.drv.Free(di)
		if err != nil {
			return err
		}
	}
	return nil
}

func (h *TwoScale) setSeg(ctx backend.DriverContext, tag uint64, live bool) error {
	found := false
	for i := range h.segs {
		s := &h.segs[i]
		if s.tag != tag || s.live == live {
			continue
		}
		found = true
		w := make([]float32, s.end-s.start)
		cnt := 0
		for j := range w {
			if h.hTok[s.start+j] >= 0 {
				if live {
					w[j] = 1
				}
				cnt++
			}
		}
		if err := h.sync(ctx); err != nil {
			return err
		}
		if err := h.drv.MemcpyH2D(h.view(h.wt, s.start, s.end-s.start), f32b(w)); err != nil {
			return err
		}
		sg := float32(-1)
		if live {
			sg = 1
		}
		if err := h.coarse(ctx, s.start, s.end, sg); err != nil {
			return err
		}
		s.live = live
		h.live += int64(sg) * int64(cnt)
	}
	if !found {
		return fmt.Errorf("memhead: tag %d is not %s", tag, map[bool]string{true: "retracted", false: "live"}[live])
	}
	return nil
}

// Retract removes everything written under tag (the keys stay until the head is rebuilt; their weight is 0 and their random features are subtracted).
func (h *TwoScale) Retract(ctx backend.DriverContext, tag uint64) error {
	return h.setSeg(ctx, tag, false)
}

// Restore brings a retracted tag back.
func (h *TwoScale) Restore(ctx backend.DriverContext, tag uint64) error {
	return h.setSeg(ctx, tag, true)
}

// Merge adds the places of another head of the same fingerprint (tags must differ).
func (h *TwoScale) Merge(ctx backend.DriverContext, other backend.MemoryHead) error {
	o, ok := other.(*TwoScale)
	if !ok {
		return fmt.Errorf("memhead: cannot merge a %T", other)
	}
	if h.mu == nil || o.Fingerprint() != h.Fingerprint() {
		return fmt.Errorf("memhead: fingerprints differ (kernel family, dimensions, centring vector or feature seed): refuse to mix incompatible sums")
	}
	mine := h.Tags()
	for _, s := range o.segs {
		if _, dup := mine[s.tag]; dup {
			return fmt.Errorf("memhead: tag %d exists in both heads", s.tag)
		}
	}
	for _, s := range o.segs {
		n := s.end - s.start
		if err := h.sync(ctx); err != nil {
			return err
		}
		tmp, err := h.drv.Alloc(int64(n*h.d) * 4)
		if err != nil {
			return err
		}
		err = h.drv.MemcpyD2D(tmp, 0, o.keys, int64(s.start)*int64(h.d)*4, int64(n)*int64(h.d)*4)
		if err == nil {
			err = h.appendUnit(ctx, tmp, append([]int32(nil), o.hTok[s.start:s.end]...), s.tag)
		}
		_ = h.drv.Free(tmp)
		if err != nil {
			return err
		}
		if !s.live {
			if err := h.Retract(ctx, s.tag); err != nil {
				return err
			}
		}
	}
	return nil
}

// ---- reading ----

func (h *TwoScale) uploadParams(ctx backend.DriverContext) error {
	p := h.cfg.Params
	key := [6]float32{h.cfg.Softcap, p.Kappa, p.Eps, p.GammaE, p.GammaC, float32(max(h.live, 1))}
	if h.upDone && key == h.upKey {
		return nil
	}
	// a mix kernel of an earlier call may still be queued: it must read the old record
	if err := h.sync(ctx); err != nil {
		return err
	}
	rec := make([]float32, backend.MemHeadParamLen)
	copy(rec, key[:])
	if err := h.drv.MemcpyH2D(h.params, f32b(rec)); err != nil {
		return err
	}
	h.upKey, h.upDone = key, true
	return nil
}

// Apply corrects the logits [m, vocab] of the head inputs hin [m, d] (see backend.MemoryHead).
func (h *TwoScale) Apply(ctx backend.DriverContext, hin, logits backend.DevicePtr, m, vocab int) error {
	h.lastCtx = ctx
	if h.live <= 0 || h.mu == nil {
		return nil // empty store: the model's own logits, untouched
	}
	if vocab != h.cfg.Vocab {
		return fmt.Errorf("memhead: head vocabulary %d, the store was built for %d", vocab, h.cfg.Vocab)
	}
	if err := h.uploadParams(ctx); err != nil {
		return err
	}
	for lo := 0; lo < m; lo += h.rowsMax {
		c := min(h.rowsMax, m-lo)
		if err := h.applyChunk(ctx, h.view(hin, lo*h.d, c*h.d), h.view(logits, lo*vocab, c*vocab), c, vocab); err != nil {
			return err
		}
	}
	return nil
}

func (h *TwoScale) applyChunk(ctx backend.DriverContext, hin, logits backend.DevicePtr, c, vocab int) error {
	e := h.eng
	var err error
	q := h.qBuf
	if err := h.unitCentred(ctx, hin, q, c, h.tmpBuf); err != nil {
		return err
	}
	// exact scale: scores of the unit query against the keys, tile by tile, scattered into R / Ze
	tile := min(h.cfg.KeyTile, h.n)
	need := int64(h.rowsMax) * int64((tile+255)/256*256) * 4
	if h.scores == nil || h.scores.Size() < need {
		if h.scores != nil {
			_ = h.drv.Free(h.scores)
		}
		if h.scores, err = h.drv.Alloc(need); err != nil {
			return err
		}
	}
	for off := 0; off < h.n; off += tile {
		t := min(tile, h.n-off)
		t = min((t+255)/256*256, h.keyCap-off) // padded keys have weight 0
		if err := e.MatMul(ctx, q, h.view(h.keys, off*h.d, t*h.d), h.scores, c, t, h.d, false, true); err != nil {
			return err
		}
		if err := h.ops.MemHeadScatter(ctx, h.scores, h.view(h.toks, off, t), h.view(h.wt, off, t), h.R, h.Ze, c, t, vocab, h.cfg.Params.KbE); err != nil {
			return err
		}
	}
	// coarse scale: N[r, j] = phi(q_r) . S[j]  (column 0 is the mass)
	dp := h.cfg.Dp
	phi := h.phiBuf
	if err := h.phi(ctx, q, phi, c); err != nil {
		return err
	}
	if err := e.MatMul(ctx, phi, h.S, h.N, c, h.dictCap, dp, false, true); err != nil {
		return err
	}
	return h.ops.MemHeadMix(ctx, logits, h.R, h.Ze, h.N, h.dictIdx, h.params, h.stats, c, vocab, h.dictCap)
}

// Evidence reads back the statistics of the last Apply chunk (c rows; diagnostics only).
func (h *TwoScale) Evidence(ctx backend.DriverContext, c int) ([]backend.MemHeadEvidence, error) {
	c = min(c, h.rowsMax)
	s, err := h.down(ctx, h.stats, c*backend.MemHeadStatsPerRow)
	if err != nil {
		return nil, err
	}
	out := make([]backend.MemHeadEvidence, c)
	for i := range out {
		out[i] = backend.MemHeadEvidence{Ze: s[i*8], Density: s[i*8+1], PMax: s[i*8+2], C0: s[i*8+3], Weight: s[i*8+4]}
	}
	return out, nil
}

// CentreFixed reports whether the centring vector is fixed (by FixCentre, by the first Write, or by a loaded file).
func (h *TwoScale) CentreFixed() bool { return h.mu != nil }
