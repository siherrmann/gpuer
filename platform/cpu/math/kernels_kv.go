package math

import (
	leb "encoding/binary"
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

func attnF32View(b []byte) []float32 {
	_ = b[0] // an empty buffer is a mistake of the caller
	return membytes.As[float32](b)
}

func attnU32View(b []byte) []uint32 {
	_ = b[0] // an empty buffer is a mistake of the caller
	return membytes.As[uint32](b)
}

func init() {
	regKernel(backend.KERNEL_ROPE_PAIRWISE, ropePairwise)
	regKernel(backend.KERNEL_ROPE_LEADING, ropeLeading)
	regKernel(backend.KERNEL_ROPE_NEOX_KVSTORE, ropeNeoxKCacheFuse)
	regKernel(backend.KERNEL_MROPE_ROTATE, mropeRotate)
	regKernel(backend.KERNEL_KV_STORE, kvCacheStore)
	regKernel(backend.KERNEL_KV_SHIFT_K, kvShiftKKernel)
	regKernel(backend.KERNEL_KV_STORE_Q8_0, func(a *kargs) error { return kvStoreBatchedQuant(a, "q8_0") })
	regKernel(backend.KERNEL_KV_STORE_Q4_1, func(a *kargs) error { return kvStoreBatchedQuant(a, "q4_1") })
	regKernel(backend.KERNEL_QKNORM, qkNorm)
	regKernel(backend.KERNEL_QKNORM_KVSTORE, qkNormVCacheFuse)
}

// ropeDen returns the n RoPE frequency divisors theta^(2i/rotDim) for i in
// [0, n).
func ropeDen(theta float64, rotDim, n int) []float64 {
	den := make([]float64, n)
	for i := range den {
		den[i] = math.Pow(theta, float64(2*i)/float64(rotDim))
	}
	return den
}

// ropeSinCos fills cos/sin with the per-frequency cos(pos/den[i]),
// sin(pos/den[i]) values for RoPE at position pos.
func ropeSinCos(pos int, den []float64, cos, sin []float32) {
	p := float64(pos)
	for i, d := range den {
		s, c := math.Sincos(p / d)
		cos[i], sin[i] = float32(c), float32(s)
	}
}

// ropeHeads applies rotary embeddings in place to every head of v, using
// the NeoX (split-half) convention if neox is set, else the interleaved
// pairwise convention.
func ropeHeads(v []float32, nHeads, headDim int, neox bool, cos, sin []float32) {
	half := headDim / 2
	for h := 0; h < nHeads; h++ {
		vec := v[h*headDim : (h+1)*headDim]
		if neox {
			for i, c := range cos {
				s := sin[i]
				x1, x2 := vec[i], vec[i+half]
				vec[i] = x1*c - x2*s
				vec[i+half] = x1*s + x2*c
			}
		} else {
			for i, c := range cos {
				s := sin[i]
				x1, x2 := vec[2*i], vec[2*i+1]
				vec[2*i] = x1*c - x2*s
				vec[2*i+1] = x1*s + x2*c
			}
		}
	}
}

// ropePairwise is rope_pairwise_kernel: applies RoPE to Q (and K, if
// present) for one or more rows, resolving each row's position from the
// batched-decode seqPos buffer when given, else from state/row index.
func ropePairwise(a *kargs) error {
	const name = backend.KERNEL_ROPE_PAIRWISE
	q, k := attnSpanF32(a, 0), attnSpanF32(a, 1)
	nHeads, nKV, hd := a.n(3), a.n(4), a.n(5)
	theta, rotDim := a.fl(6), int(a.fl(7))
	mode := a.un(8)
	if a.err != nil {
		return a.err
	}
	neox := mode&0xFF != 0
	batchedDecode := mode&0x100 != 0
	tokenPos := attnState(a, 2, 0)
	rows := 1
	if a.has(2) {
		rows = max(attnState(a, 2, 3), 1)
	}
	var seqPos []int32
	if batchedDecode && a.has(9) {
		seqPos = a.i32(9)
		if err := attnNeed(name, "seqPos", len(seqPos), rows); err != nil {
			return err
		}
	}
	return ropeRows(name, q, k, nHeads, nKV, hd, rotDim, float64(theta), neox, rows, func(r int) int {
		switch {
		case rows <= 1:
			return tokenPos
		case batchedDecode && seqPos != nil:
			return int(seqPos[r])
		case batchedDecode:
			return tokenPos
		}
		return tokenPos + r
	})
}

// ropeRows applies RoPE to Q and (if present) K across rows rows, computing
// each row's position via posOf and parallelizing when there is more than
// one row.
func ropeRows(name string, q, k []float32, nHeads, nKV, hd, rotDim int, theta float64, neox bool, rows int, posOf func(row int) int) error {
	if rotDim <= 0 || rotDim > hd {
		rotDim = hd
	}
	halfRot := rotDim / 2
	if err := attnNeed(name, "q", len(q), rows*nHeads*hd); err != nil {
		return err
	}
	hasK := k != nil && nKV > 0
	if hasK {
		if err := attnNeed(name, "k", len(k), rows*nKV*hd); err != nil {
			return err
		}
	}
	den := ropeDen(theta, rotDim, halfRot)
	work := func(lo, hi int) {
		cos := make([]float32, halfRot)
		sin := make([]float32, halfRot)
		for r := lo; r < hi; r++ {
			ropeSinCos(posOf(r), den, cos, sin)
			ropeHeads(q[r*nHeads*hd:], nHeads, hd, neox, cos, sin)
			if hasK {
				ropeHeads(k[r*nKV*hd:], nKV, hd, neox, cos, sin)
			}
		}
	}
	if rows == 1 {
		work(0, 1)
		return nil
	}
	parallelMACs(rows, (nHeads+nKV)*hd+halfRot*40, work)
	return nil
}

// ropeLeading is rope_leading_kernel: rotates the first rotDim dims of every Q head, and of every K head if present,
// pairing dim i with dim i + rotDim/2. A row's position comes from the positions buffer (batched decode, or three axes
// axisStride entries apart), else from the state block; a row whose position there is negative is padding and stays.
func ropeLeading(a *kargs) error {
	const name = backend.KERNEL_ROPE_LEADING
	q, k := attnSpanF32(a, 0), attnSpanF32(a, 1)
	nHeads, nKV, hd, rot := a.n(3), a.n(4), a.n(5), a.n(6)
	theta, batched, stride, pairsH, pairsW := a.fl(7), a.n(8) != 0, a.n(9), a.n(10), a.n(11)
	if a.err != nil {
		return a.err
	}
	if rot < 2 || rot%2 != 0 || rot > hd {
		return fmt.Errorf("cpu %s: %d rotary dims of heads of %d", name, rot, hd)
	}
	tokenPos, rows := attnState(a, 2, 0), max(attnState(a, 2, 3), 1)
	var positions []int32
	if (batched || stride > 0) && a.has(12) {
		positions = a.i32(12)
		if err := attnNeed(name, "positions", len(positions), 2*stride+rows); err != nil {
			return err
		}
	} else if stride > 0 {
		return fmt.Errorf("cpu %s: three-axis rotation without positions", name)
	}
	if err := attnNeed(name, "q", len(q), rows*nHeads*hd); err != nil {
		return err
	}
	if k == nil {
		nKV = 0
	}
	if err := attnNeed(name, "k", len(k), rows*nKV*hd); err != nil {
		return err
	}
	half := rot / 2
	den := ropeDen(float64(theta), rot, half)
	parallelMACs(rows, (nHeads+nKV)*rot+half*40, func(lo, hi int) {
		cos, sin := make([]float32, half), make([]float32, half)
		for r := lo; r < hi; r++ {
			if positions != nil && positions[r] < 0 {
				continue
			}
			for i := range cos {
				pos := tokenPos
				switch {
				case positions != nil:
					pos = int(positions[ropeAxis(i, pairsH, pairsW)*stride+r])
				case !batched:
					pos += r
				}
				s, c := math.Sincos(float64(pos) / den[i])
				cos[i], sin[i] = float32(c), float32(s)
			}
			rotateLeading(q[r*nHeads*hd:], nHeads, hd, cos, sin)
			if nKV > 0 {
				rotateLeading(k[r*nKV*hd:], nKV, hd, cos, sin)
			}
		}
	})
	return nil
}

// ropeAxis is the position axis (0 T, 1 H, 2 W) of frequency i when the frequencies go to T, H and W in turn until H
// has pairsH and W has pairsW of them; T takes the rest.
func ropeAxis(i, pairsH, pairsW int) int {
	switch axis := i % 3; {
	case axis == 1 && i < 3*pairsH, axis == 2 && i < 3*pairsW:
		return axis
	}
	return 0
}

// rotateLeading rotates the first 2*len(cos) dims of each of heads vectors of hd dims in x, pairing dim i with dim
// i + len(cos).
func rotateLeading(x []float32, heads, hd int, cos, sin []float32) {
	half := len(cos)
	for h := 0; h < heads; h++ {
		vec := x[h*hd:][:2*half]
		for i, c := range cos {
			s := sin[i]
			x1, x2 := vec[i], vec[i+half]
			vec[i] = x1*c - x2*s
			vec[i+half] = x1*s + x2*c
		}
	}
}

// ropeNeoxKCacheFuse is rope_neox_kvstore_kernel: applies NeoX-style RoPE
// to Q and K for the current decode token, then (if a K cache is given)
// writes the rotated K directly into its cache slot instead of back to k.
func ropeNeoxKCacheFuse(a *kargs) error {
	const name = backend.KERNEL_ROPE_NEOX_KVSTORE
	q, k, kc := attnSpanF32(a, 0), attnSpanF32(a, 1), attnSpanF32(a, 2)
	nHeads, nKV, hd := a.n(4), a.n(5), a.n(6)
	theta, rotDim := a.fl(7), int(a.fl(8))
	window, circular := a.n(9), a.n(10) != 0
	if a.err != nil {
		return a.err
	}
	tokenPos := attnStateOr(a, 3, 0, 0)
	maxSeqLen := attnStateOr(a, 3, 1, 4096)
	if rotDim <= 0 {
		rotDim = hd
	}
	halfRot, half := rotDim/2, hd/2
	if err := attnNeed(name, "q", len(q), nHeads*hd); err != nil {
		return err
	}
	hasK := k != nil && nKV > 0
	if hasK {
		if err := attnNeed(name, "k", len(k), nKV*hd); err != nil {
			return err
		}
	}
	den := ropeDen(float64(theta), rotDim, halfRot)
	cos := make([]float32, halfRot)
	sin := make([]float32, halfRot)
	ropeSinCos(tokenPos, den, cos, sin)
	ropeHeads(q, nHeads, hd, true, cos, sin)
	if !hasK {
		return nil
	}
	if kc == nil {
		ropeHeads(k, nKV, hd, true, cos, sin)
		return nil
	}
	ring := kvRingLen(window, circular)
	stride := kvHeadStride(ring, maxSeqLen)
	slot := kvSlotPos(tokenPos, ring)
	if slot >= stride {
		return nil
	}
	if err := attnNeed(name, "kCache", len(kc), ((nKV-1)*stride+slot+1)*hd); err != nil {
		return err
	}
	for h := 0; h < nKV; h++ {
		src := k[h*hd : (h+1)*hd]
		dst := kc[(h*stride+slot)*hd : (h*stride+slot+1)*hd]
		copy(dst, src)
		for i := 0; i < halfRot; i++ {
			c, s := cos[i], sin[i]
			x1, x2 := src[i], src[i+half]
			dst[i] = x1*c - x2*s
			dst[i+half] = x1*s + x2*c
		}
	}
	return nil
}

// mropeRotate is mrope_rotate_kernel: applies multimodal RoPE (M-RoPE),
// picking each frequency's position from one of three position axes
// (text/height/width, selected by sec0/sec1 boundaries) per row.
func mropeRotate(a *kargs) error {
	const name = backend.KERNEL_MROPE_ROTATE
	q, k := attnSpanF32(a, 0), attnSpanF32(a, 1)
	positions := a.i32(2)
	numRows, nHeads, nKV, hd := a.n(3), a.n(4), a.n(5), a.n(6)
	sec0, sec1 := a.n(7), a.n(8)
	theta := float64(a.fl(9))
	neox := a.n(10) == 1
	if a.err != nil {
		return a.err
	}
	half := hd / 2
	if half-sec0-sec1 < 0 {
		return nil
	}
	if err := attnNeed(name, "positions", len(positions), 3*numRows); err != nil {
		return err
	}
	if err := attnNeed(name, "q", len(q), numRows*nHeads*hd); err != nil {
		return err
	}
	hasK := k != nil && nKV > 0
	if hasK {
		if err := attnNeed(name, "k", len(k), numRows*nKV*hd); err != nil {
			return err
		}
	}
	den := ropeDen(theta, hd, half)
	parallelMACs(numRows, (nHeads+nKV)*hd+half*40, func(lo, hi int) {
		cos := make([]float32, half)
		sin := make([]float32, half)
		for r := lo; r < hi; r++ {
			for i := 0; i < half; i++ {
				axis := 2
				if i < sec0 {
					axis = 0
				} else if i < sec0+sec1 {
					axis = 1
				}
				s, c := math.Sincos(float64(positions[axis*numRows+r]) / den[i])
				cos[i], sin[i] = float32(c), float32(s)
			}
			ropeHeads(q[r*nHeads*hd:], nHeads, hd, neox, cos, sin)
			if hasK {
				ropeHeads(k[r*nKV*hd:], nKV, hd, neox, cos, sin)
			}
		}
	})
	return nil
}

// kvRingLen returns the ring length R of a store kernel: with the circular flag
// set and windowSize>0, windowSize IS the ring length (slots per head); else 0
// (linear cache strided by maxSeqLen).
func kvRingLen(window int, circular bool) int {
	if window > 0 && circular {
		return window
	}
	return 0
}

// kvSlotPos maps a token position to its slot: pos % ring for a ring (ring>0),
// else the position itself.
func kvSlotPos(tokenPos, ring int) int {
	if ring > 0 {
		return tokenPos % ring
	}
	return tokenPos
}

// kvHeadStride is the per-head stride in slots: the ring length for a ring,
// else maxSeqLen.
func kvHeadStride(ring, maxSeqLen int) int {
	if ring > 0 {
		return ring
	}
	return maxSeqLen
}

// kvCacheStore is kv_store_kernel: writes one or more K/V rows into their
// fp32 cache slots (linear or ring), handling single-token decode,
// tree-verification/batched-sequence placement (flags&2), and contiguous
// prefill tiles.
func kvCacheStore(a *kargs) error {
	const name = backend.KERNEL_KV_STORE
	k, v := attnSpanF32(a, 0), attnSpanF32(a, 1)
	kc, vc := attnSpanF32(a, 2), attnSpanF32(a, 3)
	nKV, hd := a.n(5), a.n(6)
	window := int(a.fl(7))
	flags := a.un(8)
	if a.err != nil {
		return a.err
	}
	circular := flags&1 != 0
	tokenPos := attnStateOr(a, 4, 0, 0)
	maxSeqLen := attnStateOr(a, 4, 1, 4096)
	active := attnStateOr(a, 4, 3, 1)
	rowElems := nKV * hd

	ring := kvRingLen(window, circular)
	stride := kvHeadStride(ring, maxSeqLen)
	slotOf := func(pos int) (slot int, ok bool) {
		if pos < 0 {
			return 0, false
		}
		slot = kvSlotPos(pos, ring)
		return slot, slot < stride
	}
	extent := func(slot, regOff int) error {
		want := regOff + ((nKV-1)*stride+slot+1)*hd
		if kc != nil {
			if err := attnNeed(name, "keyCache", len(kc), want); err != nil {
				return err
			}
		}
		if vc != nil {
			return attnNeed(name, "valueCache", len(vc), want)
		}
		return nil
	}
	store := func(kRow, vRow []float32, regOff, slot int) {
		for h := 0; h < nKV; h++ {
			o := regOff + (h*stride+slot)*hd
			if kc != nil {
				copy(kc[o:o+hd], kRow[h*hd:(h+1)*hd])
			}
			if vc != nil {
				copy(vc[o:o+hd], vRow[h*hd:(h+1)*hd])
			}
		}
	}

	if active <= 1 {
		if err := attnNeed(name, "k", len(k), rowElems); err != nil {
			return err
		}
		if err := attnNeed(name, "v", len(v), rowElems); err != nil {
			return err
		}
		if slot, ok := slotOf(tokenPos); ok {
			if err := extent(slot, 0); err != nil {
				return err
			}
			store(k, v, 0, slot)
		}
		return nil
	}
	if err := attnNeed(name, "k", len(k), active*rowElems); err != nil {
		return err
	}
	if err := attnNeed(name, "v", len(v), active*rowElems); err != nil {
		return err
	}
	if flags&2 != 0 {
		perSeq := attnStateOr(a, 4, 12, 0)
		T := max(attnStateOr(a, 4, 13, 1), 1)
		var seqPos []int32
		if a.has(9) {
			seqPos = a.i32(9)
			if err := attnNeed(name, "seqPos", len(seqPos), treeSeqPosLen(a, active)); err != nil {
				return err
			}
		}
		for bt := 0; bt < active; bt++ {
			pos := tokenPos
			if seqPos != nil {
				pos = int(seqPos[bt])
				if treeSeqPos(a) { // tree verification: the KV slot is seqPos[active+bt], the position seqPos[bt]
					pos = int(seqPos[active+bt])
				}
				if pos < 0 {
					continue // a padding row (see PadRowSkip) stores nothing
				}
			}
			slot, ok := slotOf(pos)
			if !ok {
				continue
			}
			reg := (bt / T) * perSeq
			if err := extent(slot, reg); err != nil {
				return err
			}
			store(k[bt*rowElems:], v[bt*rowElems:], reg, slot)
		}
		return nil
	}
	first := 0
	if ring > 0 && active > ring {
		first = active - ring // older rows would be overwritten within this dispatch
	}
	maxSlot := -1
	for _, b := range []int{first, active - 1} {
		if slot, ok := slotOf(tokenPos + b); ok {
			maxSlot = max(maxSlot, slot)
		}
	}
	if ring > 0 {
		maxSlot = ring - 1
	}
	if maxSlot >= 0 {
		if err := extent(maxSlot, 0); err != nil {
			return err
		}
	}
	parallelMACs(active-first, rowElems, func(lo, hi int) {
		for b := first + lo; b < first+hi; b++ {
			if slot, ok := slotOf(tokenPos + b); ok {
				store(k[b*rowElems:], v[b*rowElems:], 0, slot)
			}
		}
	})
	return nil
}

// kvBlkBytes is the per-block byte size of the quantized KV store/convert format format ("q4_1" or "q8_0").
func kvBlkBytes(format string) int {
	if format == "q4_1" {
		return KV_BLK_Q_4_1_BLOCK_BYTES
	}
	return KV_BLK_Q_8_0_BLOCK_BYTES
}

// kvQuantQ8_0 quantizes a 32-element block_q8_0 row from src into dst
// (4-byte fp32 scale followed by 32 int8 codes).
func kvQuantQ8_0(src []float32, dst []byte) {
	var amax float32
	for _, x := range src[:32] {
		amax = max(amax, float32(math.Abs(float64(x))))
	}
	scale := amax / 127
	var inv float32
	if scale > 0 {
		inv = 1 / scale
	}
	leb.LittleEndian.PutUint32(dst[0:4], math.Float32bits(scale))
	for i := 0; i < 32; i++ {
		q := int(math.Round(float64(src[i] * inv)))
		q = min(max(q, -127), 127)
		dst[4+i] = intconv.Wrap[byte](int8(q))
	}
}

func kvDequantQ8_0(blk []byte, out []float32) {
	scale := math.Float32frombits(leb.LittleEndian.Uint32(blk[0:4]))
	for i := 0; i < 32; i++ {
		out[i] = float32(intconv.Wrap[int8](blk[4+i])) * scale
	}
}

// kvQuantQ4_1 quantizes a 32-element block_q4_1 row from src into dst
// (fp32 delta, fp32 min, then 16 bytes of packed 4-bit codes).
func kvQuantQ4_1(src []float32, dst []byte) {
	mn, mx := src[0], src[0]
	for _, x := range src[1:32] {
		mn = min(mn, x)
		mx = max(mx, x)
	}
	d := (mx - mn) * (1.0 / 15.0)
	var inv float32
	if d > 0 {
		inv = 1 / d
	}
	leb.LittleEndian.PutUint32(dst[0:4], math.Float32bits(d))
	leb.LittleEndian.PutUint32(dst[4:8], math.Float32bits(mn))
	var q [32]int
	for i := 0; i < 32; i++ {
		q[i] = min(max(int(math.Round(float64((src[i]-mn)*inv))), 0), 15)
	}
	for j := 0; j < 16; j++ {
		dst[8+j] = intconv.Wrap[byte](q[2*j] | q[2*j+1]<<4)
	}
}

func kvDequantQ4_1(blk []byte, out []float32) {
	d := math.Float32frombits(leb.LittleEndian.Uint32(blk[0:4]))
	m := math.Float32frombits(leb.LittleEndian.Uint32(blk[4:8]))
	for j := 0; j < 16; j++ {
		b := blk[8+j]
		out[2*j] = float32(b&0xF)*d + m
		out[2*j+1] = float32(b>>4)*d + m
	}
}

func kvQuantBlock(format string, src []float32, dst []byte) {
	if format == "q4_1" {
		kvQuantQ4_1(src, dst)
	} else {
		kvQuantQ8_0(src, dst)
	}
}

// qkNormHeads RMS-normalizes each of nHeads [hd]-wide rows of x (optionally
// scaled by gamma, Gemma-style "(1+gamma)" or plain multiplicative),
// writing to dst(h) if given, else in place.
func qkNormHeads(x []float32, gamma []float32, nHeads, hd int, eps float32, gemma bool, dst func(h int) []float32) {
	for h := 0; h < nHeads; h++ {
		row := x[h*hd : (h+1)*hd]
		inv := qkInvScale(row, eps)
		out := row
		if dst != nil {
			out = dst(h)
		}
		switch {
		case gamma == nil:
			for d, v := range row {
				out[d] = v * inv
			}
		case gemma:
			for d, v := range row {
				out[d] = v * inv * (1 + gamma[d])
			}
		default:
			for d, v := range row {
				out[d] = v * inv * gamma[d]
			}
		}
	}
}

// qkInvScale returns the RMS-norm inverse scale 1/sqrt(mean(x^2)+eps) for x,
// substituting a default eps if eps is non-positive or NaN.
func qkInvScale(x []float32, eps float32) float32 {
	if eps <= 0 || eps != eps {
		eps = 1e-6
	}
	ss := dotF32(x, x)
	return float32(1 / math.Sqrt(float64(ss)/float64(len(x))+float64(eps)))
}

// qkNorm is qknorm_kernel: applies per-head QK RMS-norm to Q, K, and
// (optionally) V in place.
func qkNorm(a *kargs) error {
	const name = backend.KERNEL_QKNORM
	q, k := attnSpanF32(a, 0), attnSpanF32(a, 1)
	wq, wk := attnSpanF32(a, 2), attnSpanF32(a, 3)
	var v []float32
	if a.has(4) {
		v = attnSpanF32(a, 4)
	}
	nHeads, nKV, hd := a.n(5), a.n(6), a.n(7)
	eps := a.fl(8)
	gemma := a.un(9)&0xFF == 0
	if a.err != nil {
		return a.err
	}
	return qkNormRun(name, q, k, v, wq, wk, nHeads, nKV, hd, eps, gemma, nil)
}

func qkNormRun(name string, q, k, v, wq, wk []float32, nHeads, nKV, hd int, eps float32, gemma bool, vDst func(h int) []float32) error {
	if wq != nil {
		if err := attnNeed(name, "wQNorm", len(wq), hd); err != nil {
			return err
		}
		if err := attnNeed(name, "q", len(q), nHeads*hd); err != nil {
			return err
		}
	}
	if wk != nil {
		if err := attnNeed(name, "wKNorm", len(wk), hd); err != nil {
			return err
		}
		if err := attnNeed(name, "k", len(k), nKV*hd); err != nil {
			return err
		}
	}
	if v != nil {
		if err := attnNeed(name, "v", len(v), nKV*hd); err != nil {
			return err
		}
	}
	nq, nk := 0, 0
	if wq != nil {
		nq = nHeads
	}
	if wk != nil {
		nk = nKV
	}
	nv := 0
	if v != nil {
		nv = nKV
	}
	parallelMACs(nq+nk+nv, hd*3, func(lo, hi int) {
		for it := lo; it < hi; it++ {
			switch {
			case it < nq:
				qkNormHeads(q[it*hd:], wq[:hd], 1, hd, eps, gemma, nil)
			case it < nq+nk:
				h := it - nq
				qkNormHeads(k[h*hd:], wk[:hd], 1, hd, eps, gemma, nil)
			default:
				h := it - nq - nk
				var dst func(int) []float32
				if vDst != nil {
					dst = func(int) []float32 { return vDst(h) }
				}
				qkNormHeads(v[h*hd:], nil, 1, hd, eps, gemma, dst)
			}
		}
	})
	return nil
}

// qkNormVCacheFuse is qknorm_kvstore_kernel: QK RMS-norm on Q/K plus,
// when a V cache is given, normalizing V directly into its cache slot
// instead of writing it back to v.
func qkNormVCacheFuse(a *kargs) error {
	const name = backend.KERNEL_QKNORM_KVSTORE
	q, k := attnSpanF32(a, 0), attnSpanF32(a, 1)
	wq, wk := attnSpanF32(a, 2), attnSpanF32(a, 3)
	var v []float32
	if a.has(4) {
		v = attnSpanF32(a, 4)
	}
	vc := attnSpanF32(a, 5)
	nHeads, nKV, hd := a.n(7), a.n(8), a.n(9)
	eps := a.fl(10)
	gemma := a.un(11)&0xFF == 0
	window, circular := a.n(12), a.n(13) != 0
	if a.err != nil {
		return a.err
	}
	tokenPos := attnStateOr(a, 6, 0, 0)
	maxSeqLen := attnStateOr(a, 6, 1, 4096)
	ring := kvRingLen(window, circular)
	stride := kvHeadStride(ring, maxSeqLen)
	slot := kvSlotPos(tokenPos, ring)
	var vDst func(h int) []float32
	if v != nil && vc != nil {
		if slot >= stride {
			v, vDst = nil, nil
		} else {
			if err := attnNeed(name, "vCache", len(vc), ((nKV-1)*stride+slot+1)*hd); err != nil {
				return err
			}
			vDst = func(h int) []float32 {
				o := (h*stride + slot) * hd
				return vc[o : o+hd]
			}
		}
	}
	return qkNormRun(name, q, k, v, wq, wk, nHeads, nKV, hd, eps, gemma, vDst)
}

// kvStoreBatchedQuant is kvCacheStore for a quantized pool: it quantizes every
// row of a dispatch (prefill tile or B decode tokens) into 32-float blocks of
// the given format. Row modes match kv_store_kernel: one token at state[0]; or,
// with flags&2, row bt -> sequence bt/T at position seqPos[bt]; or consecutive
// positions of one sequence. Offsets are float offsets / 32 = block offsets.
func kvStoreBatchedQuant(a *kargs, format string) error {
	name := backend.KVStoreQuantKernel(format)
	k, v := attnSpanF32(a, 0), attnSpanF32(a, 1)
	kc, vc := attnSpanBytes(a, 2), attnSpanBytes(a, 3)
	nKV, hd, window := a.n(5), a.n(6), a.n(7)
	flags := a.un(8)
	if a.err != nil {
		return a.err
	}
	if hd%32 != 0 {
		return fmt.Errorf("cpu %s: headDim %d is not a multiple of 32", name, hd)
	}
	circular := flags&1 != 0
	tokenPos := attnStateOr(a, 4, 0, 0)
	maxSeqLen := attnStateOr(a, 4, 1, 4096)
	active := attnStateOr(a, 4, 3, 1)
	ring := kvRingLen(window, circular)
	stride := kvHeadStride(ring, maxSeqLen)
	bph := hd / 32
	bb := kvBlkBytes(format)
	rowElems := nKV * hd

	store := func(row, regBlk, pos int) error {
		if pos < 0 {
			return nil
		}
		slot := kvSlotPos(pos, ring)
		if slot >= stride {
			return nil
		}
		last := regBlk + ((nKV-1)*stride+slot+1)*bph
		if err := attnNeed(name, "kCache blocks", len(kc)/bb, last); err != nil {
			return err
		}
		if err := attnNeed(name, "vCache blocks", len(vc)/bb, last); err != nil {
			return err
		}
		for h := 0; h < nKV; h++ {
			for b := 0; b < bph; b++ {
				dst := (regBlk + (h*stride+slot)*bph + b) * bb
				src := row*rowElems + h*hd + b*32
				kvQuantBlock(format, k[src:src+32], kc[dst:dst+bb])
				kvQuantBlock(format, v[src:src+32], vc[dst:dst+bb])
			}
		}
		return nil
	}

	rows := max(active, 1)
	if err := attnNeed(name, "k", len(k), rows*rowElems); err != nil {
		return err
	}
	if err := attnNeed(name, "v", len(v), rows*rowElems); err != nil {
		return err
	}
	switch {
	case active <= 1:
		return store(0, 0, tokenPos)
	case flags&2 != 0:
		perSeqBlk := attnStateOr(a, 4, 12, 0) / 32
		T := max(attnStateOr(a, 4, 13, 1), 1)
		var seqPos []int32
		if a.has(9) {
			seqPos = a.i32(9)
			if err := attnNeed(name, "seqPos", len(seqPos), treeSeqPosLen(a, active)); err != nil {
				return err
			}
		}
		for bt := 0; bt < active; bt++ {
			pos := tokenPos
			if seqPos != nil {
				pos = int(seqPos[bt])
				if treeSeqPos(a) { // tree verification: the KV slot is seqPos[active+bt], the position seqPos[bt]
					pos = int(seqPos[active+bt])
				}
				if pos < 0 {
					continue // a padding row (see PadRowSkip) stores nothing
				}
			}
			if err := store(bt, (bt/T)*perSeqBlk, pos); err != nil {
				return err
			}
		}
	default:
		for b := 0; b < active; b++ {
			if err := store(b, 0, tokenPos+b); err != nil {
				return err
			}
		}
	}
	return nil
}

// treeSeqPos reports whether the batched KV store runs in tree-verification mode
// (state[14] != 0): seqPos then holds five arrays of `active` entries -- position,
// KV slot, ancestor mask (slots 0-31), mask (slots 32-63), tile base slot -- and a
// row is stored at its slot rather than at its position (see tree attention in
// platform/rocm/shaders/attention.hip and kv_cache.hip, which this mirrors).
func treeSeqPos(a *kargs) bool { return attnStateOr(a, 4, 14, 0) != 0 }

// treeSeqPosLen is the number of seqPos entries the store needs for `active` rows.
func treeSeqPosLen(a *kargs, active int) int {
	if treeSeqPos(a) {
		return 2 * active
	}
	return active
}
