package math

import (
	"fmt"
	"math/bits"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	FLASH_TILE_N             = 64 // keys one flash attention tile covers
	KV_BLK_Q_8_0_BLOCK_BYTES = 36 // fp32 scale + 32 int8 per q8_0 KV block
	KV_BLK_Q_4_1_BLOCK_BYTES = 24 // fp32 scale, fp32 minimum + 16 nibble bytes per q4_1 KV block
)

// fdMaxSplits is the number of split-KV partial records every (row, head) has: the compile layer sizes the scratch
// for it (nHeads*16*(headDim+2) floats per row) and the merge kernels read that many.
const fdMaxSplits = 16

// fdSplits returns the number of splits a row that attends span keys uses, ceil(span / 128) clamped to
// [1, fdMaxSplits]; its records past them stay empty. It depends on the row's own span alone, never on the batch, so
// a row's partial sums are formed and merged in the same order whether it runs alone, batched or as one row of a
// speculative verification (flash_decode_partial_kernel splits each row on its own span the same way; 128 keys per
// split rather than the GPU's 32 because a CPU worker amortizes a split over more keys).
func fdSplits(span int) int {
	const fdSplitSpan = 128
	n := (span + fdSplitSpan - 1) / fdSplitSpan
	return min(max(n, 1), fdMaxSplits)
}

// attnSpanBytes returns argument i's full buffer contents (unlike
// kargs.bytes, not clamped to the buffer's declared size), or nil if the
// buffer is absent.
func attnSpanBytes(a *kargs, i int) []byte {
	p, err := a.kc.Buf(i)
	if err != nil {
		a.fail(err)
		return nil
	}
	if p == nil {
		return nil
	}
	return p.Bytes()
}

func attnSpanF32(a *kargs, i int) []float32 {
	b := attnSpanBytes(a, i)
	if len(b) < 4 {
		return nil
	}
	return attnF32View(b)
}

// attnState reads the i-th uint32 out of the state buffer at argument ai,
// returning 0 if the buffer is absent or too short.
func attnState(a *kargs, ai, i int) int {
	b := attnSpanBytes(a, ai)
	if len(b) < 4*(i+1) {
		return 0
	}
	return int(attnU32View(b)[i])
}

// attnStateOr is attnState but returns def if the state buffer is missing
// entirely.
func attnStateOr(a *kargs, ai, i, def int) int {
	if len(attnSpanBytes(a, ai)) < 4 {
		return def
	}
	return attnState(a, ai, i)
}

func attnNeed(kernel, what string, have, want int) error {
	if have < want {
		return fmt.Errorf("cpu %s: %s holds %d elements, need %d", kernel, what, have, want)
	}
	return nil
}

// kvRows resolves K/V rows for a tile of key positions of one KV head. baseF
// is the float offset of (kvHead, slot 0); rows are headDim floats.
type kvRows interface {
	tile(baseF int, slots []int, kr, vr [][]float32, buf []float32)
	// scratch is the number of floats tile needs in buf for a full tile.
	scratch() int
}

type kvRowsF32 struct {
	k, v []float32
	hd   int
}

func (r *kvRowsF32) scratch() int { return 0 }

func (r *kvRowsF32) tile(baseF int, slots []int, kr, vr [][]float32, _ []float32) {
	for j, s := range slots {
		o := baseF + s*r.hd
		kr[j] = r.k[o : o+r.hd]
		vr[j] = r.v[o : o+r.hd]
	}
}

// kvRowsQ reads block_q8_0 / block_q4_1 rows, dequantizing each tile into buf.
type kvRowsQ struct {
	k, v     []byte
	hd       int
	q4       bool
	blkBytes int
}

func (r *kvRowsQ) scratch() int { return 2 * FLASH_TILE_N * r.hd }

func (r *kvRowsQ) tile(baseF int, slots []int, kr, vr [][]float32, buf []float32) {
	bph := r.hd / 32
	baseBlk := baseF / 32
	for j, s := range slots {
		blk := baseBlk + s*bph
		kd := buf[(2*j)*r.hd : (2*j+1)*r.hd]
		vd := buf[(2*j+1)*r.hd : (2*j+2)*r.hd]
		if r.q4 {
			for b := 0; b < bph; b++ {
				kvDequantQ4_1(r.k[(blk+b)*r.blkBytes:], kd[b*32:b*32+32])
				kvDequantQ4_1(r.v[(blk+b)*r.blkBytes:], vd[b*32:b*32+32])
			}
		} else {
			for b := 0; b < bph; b++ {
				kvDequantQ8_0(r.k[(blk+b)*r.blkBytes:], kd[b*32:b*32+32])
				kvDequantQ8_0(r.v[(blk+b)*r.blkBytes:], vd[b*32:b*32+32])
			}
		}
		kr[j], vr[j] = kd, vd
	}
}

// flashCfg is the per-call configuration of the online-softmax flash-decode core.
type flashCfg struct {
	hd      int
	window  int // sliding window (0 = none)
	ring    int // 0 = linear; R>0 = ring length (slot = s % R, head stride R)
	scale   float32
	softcap float32
}

// flashWork is per-worker scratch plus the running softmax state of the query
// heads (one KV group) currently being processed.
type flashWork struct {
	cfg   *flashCfg
	rd    kvRows
	slots [FLASH_TILE_N]int
	kr    [FLASH_TILE_N][]float32
	vr    [FLASH_TILE_N][]float32
	sc    [FLASH_TILE_N]float32
	buf   []float32
	m, l  []float32
	qs    [][]float32
	accs  [][]float32

	// Tree verification (set per item by the batched partial kernel): slots at or
	// after tBase belong to the draft tile, and only those whose bit is set in the
	// 64-bit ancestor mask (mLo = slots 0-31, mHi = 32-63) are attended to.
	tree     bool
	tBase    int
	mLo, mHi uint32

	// Relative-position bias (Inkling 2, set per item by the relative-bias partial kernel): score += <rel[g],
	// table[d]> for d = qPos - s < extent, else 0. dist holds qPos - s of every tile slot.
	relOn  bool
	rel    [][]float32
	table  []float32
	nRel   int
	extent int
	qPos   int
	dist   [FLASH_TILE_N]int

	// QSA restriction (Qwen4, set per item by the QSA partial kernel): a key in a complete group attends only when
	// the group passes the row's selection. The zero value restricts nothing.
	qsa qsaRowSel
}

func newFlashWork(cfg *flashCfg, rd kvRows, groupHeads int) *flashWork {
	w := &flashWork{cfg: cfg, rd: rd}
	if n := rd.scratch(); n > 0 {
		w.buf = make([]float32, n)
	}
	w.m = make([]float32, groupHeads)
	w.l = make([]float32, groupHeads)
	w.rel = make([][]float32, groupHeads)
	w.qs = make([][]float32, groupHeads)
	w.accs = make([][]float32, groupHeads)
	return w
}

// begin resets the running online-softmax state (max, sum-exp, accumulator)
// for the first n query heads of the group.
func (w *flashWork) begin(n int) {
	for i := 0; i < n; i++ {
		w.m[i] = -1e30
		w.l[i] = 0
		clear(w.accs[i])
	}
}

// accumulate folds key positions [s0, s1) of the KV head at float offset
// baseF into the n query heads' running softmax state, in tiles of up to
// FLASH_TILE_N positions, skipping tree-masked slots and remapping ring
// positions to their slot.
func (w *flashWork) accumulate(n, baseF, s0, s1 int) {
	cfg := w.cfg
	ring := cfg.ring
	for s := s0; s < s1; {
		cnt := 0
		for ; s < s1 && cnt < FLASH_TILE_N; s++ {
			if w.tree && s >= w.tBase && !w.treeVisible(s-w.tBase) {
				continue
			}
			if !w.qsa.attends(s) {
				continue
			}
			slot := s
			if ring > 0 {
				slot = s % ring
			}
			w.slots[cnt] = slot
			w.dist[cnt] = w.qPos - s
			cnt++
		}
		if cnt == 0 {
			continue
		}
		w.rd.tile(baseF, w.slots[:cnt], w.kr[:cnt], w.vr[:cnt], w.buf)
		for g := 0; g < n; g++ {
			w.fold(g, cnt)
		}
	}
}

// treeRowEnd is the end (exclusive) of a tree row's key range: one past the highest
// tile slot its mask (mLo = slots 0-31, mHi = 32-63) sets, tBase for an empty mask. A
// tree row's mask holds its ancestors and itself, so this is its own slot + 1; a
// block-bidirectional row, every slot of its block set, sees to the block's end.
func treeRowEnd(tBase int, mLo, mHi uint32) int {
	if mHi != 0 {
		return tBase + 32 + bits.Len32(mHi)
	}
	return tBase + bits.Len32(mLo)
}

// treeVisible reports whether tile slot j is in the row's ancestor mask.
func (w *flashWork) treeVisible(j int) bool {
	switch {
	case j < 0:
		return true
	case j < 32:
		return (w.mLo>>uint(j))&1 != 0
	case j < 64:
		return (w.mHi>>uint(j-32))&1 != 0
	}
	return false
}

// fold scores query head g against the cnt tiled key rows (applying scale
// and optional softcap), then updates that head's online-softmax max, sum,
// and weighted-value accumulator with the new tile.
func (w *flashWork) fold(g, cnt int) {
	cfg := w.cfg
	q := w.qs[g]
	tmax := float32(-3.0e38)
	for j := 0; j < cnt; j++ {
		s := dotF32(q, w.kr[j]) * cfg.scale
		if cfg.softcap > 0 {
			s = cfg.softcap * fastTanh(s/cfg.softcap)
		}
		if w.relOn {
			if d := w.dist[j]; d >= 0 && d < w.extent {
				s += dotF32(w.rel[g], w.table[d*w.nRel:(d+1)*w.nRel])
			}
		}
		w.sc[j] = s
		if s > tmax {
			tmax = s
		}
	}
	m := w.m[g]
	nm := max(m, tmax)
	alpha := fastExp(m - nm)
	acc := w.accs[g]
	if alpha != 1 {
		for d := range acc {
			acc[d] *= alpha
		}
	}
	l := w.l[g] * alpha
	for j := 0; j < cnt; j++ {
		p := fastExp(w.sc[j] - nm)
		l += p
		axpyF32(p, w.vr[j], acc)
	}
	w.m[g], w.l[g] = nm, l
}

// fdGroups returns the GQA group size (query heads per KV head) and the
// resulting number of KV groups for nHeads query heads over nKVHeads KV
// heads.
func fdGroups(nHeads, nKVHeads int) (gqa, nGroups int) {
	gqa = 1
	if nKVHeads > 0 {
		gqa = max(nHeads/nKVHeads, 1)
	}
	return gqa, (nHeads + gqa - 1) / gqa
}

// fdMaxSlot returns the highest KV slot index that can hold a sequence of
// seqLen tokens: seqLen-1 for a linear cache, or the last ring slot once the
// ring buffer has wrapped.
func fdMaxSlot(seqLen, ring int) int {
	if ring > 0 {
		return min(seqLen, ring) - 1
	}
	return seqLen - 1
}

func init() {
	regKernel(backend.KERNEL_FLASH_DECODE_PARTIAL, flashDecodeBatchedPartial)
	regKernel(backend.KERNEL_FLASH_DECODE_PARTIAL_Q8_0, func(a *kargs) error {
		return flashDecodeBatchedPartialQ(a, backend.KERNEL_FLASH_DECODE_PARTIAL_Q8_0, "q8_0")
	})
	regKernel(backend.KERNEL_FLASH_DECODE_PARTIAL_Q4_1, func(a *kargs) error {
		return flashDecodeBatchedPartialQ(a, backend.KERNEL_FLASH_DECODE_PARTIAL_Q4_1, "q4_1")
	})
	regKernel(backend.KERNEL_FLASH_DECODE_MERGE, flashDecodeBatchedMerge)
}

// newKVRows builds the kvRows accessor for argument buffers 1 (K) and 2 (V):
// fp32 rows if quant is "", else dequantized block_q8_0/block_q4_1 rows
// (requiring hd to be a multiple of 32).
func newKVRows(a *kargs, quant string, hd int) (kvRows, error) {
	if quant == "" {
		return &kvRowsF32{k: attnSpanF32(a, 1), v: attnSpanF32(a, 2), hd: hd}, nil
	}
	if hd%32 != 0 {
		return nil, fmt.Errorf("cpu quantized KV attention: headDim %d is not a multiple of 32", hd)
	}
	r := &kvRowsQ{k: attnSpanBytes(a, 1), v: attnSpanBytes(a, 2), hd: hd, q4: quant == "q4_1", blkBytes: KV_BLK_Q_8_0_BLOCK_BYTES}
	if r.q4 {
		r.blkBytes = KV_BLK_Q_4_1_BLOCK_BYTES
	}
	return r, nil
}

// kvExtent reports an error if rd's underlying K/V buffers are too small to
// cover floats elements (rounded up to whole quant blocks for a quantized
// kvRows).
func kvExtent(kernel string, rd kvRows, floats int) error {
	switch r := rd.(type) {
	case *kvRowsF32:
		if err := attnNeed(kernel, "K cache", len(r.k), floats); err != nil {
			return err
		}
		return attnNeed(kernel, "V cache", len(r.v), floats)
	case *kvRowsQ:
		blocks := (floats + 31) / 32
		if err := attnNeed(kernel, "K cache blocks", len(r.k)/r.blkBytes, blocks); err != nil {
			return err
		}
		return attnNeed(kernel, "V cache blocks", len(r.v)/r.blkBytes, blocks)
	}
	return nil
}

// mergePartials combines nSplits split-KV partial records (stride hd+2,
// starting at base) into a single softmax-normalized output vector of hd
// floats.
func mergePartials(base []float32, nSplits, hd int, out []float32) {
	pstride := hd + 2
	m := float32(-1e30)
	for sp := 0; sp < nSplits; sp++ {
		m = max(m, base[sp*pstride])
	}
	var l float32
	clear(out)
	for sp := 0; sp < nSplits; sp++ {
		p := base[sp*pstride : (sp+1)*pstride]
		if p[1] == 0 {
			continue // an empty split (past the row's own split count) adds exactly zero
		}
		wgt := fastExp(p[0] - m)
		l += p[1] * wgt
		axpyF32(wgt, p[2:2+hd], out)
	}
	inv := float32(1)
	if l > 0 {
		inv = 1 / l
	}
	for d := range out {
		out[d] *= inv
	}
}

// flashDecodeBatchedPartial is flash_decode_partial_kernel: split-KV
// flash-decode partials over fp32 K/V.
func flashDecodeBatchedPartial(a *kargs) error {
	return flashDecodeBatchedPartialQ(a, backend.KERNEL_FLASH_DECODE_PARTIAL, "")
}

// flashDecodeBatchedPartialQ is flashDecodeBatchedPartial over fp32 K/V (quant
// == "") or a quantized pool of the given format.
func flashDecodeBatchedPartialQ(a *kargs, name, quant string) error {
	return flashDecodeBatchedPartialImpl(a, name, quant, fdPlain)
}

// fdKind selects what the batched partial pass adds to plain split-KV attention.
type fdKind int

const (
	fdPlain fdKind = iota // plain causal attention
	fdRelB                // the Inkling 2 relative-position bias
	fdQSA                 // restricted to the keys Qwen4's QSA indexer selected
)

// flashDecodeBatchedPartialImpl is the partial pass of kind. For fdRelB the buffers rel [rows*nHeads*nRel] and
// relTable [extent*nRel] sit at 5 and 6, for fdQSA scores [rows*groupStride] and sel [rows*2]; the scalars then move
// to 7..14, nRel and extent (groupStride and groupSize) follow at 15 and 16 and seqPos is argument 17.
func flashDecodeBatchedPartialImpl(a *kargs, name, quant string, kind fdKind) error {
	relb := kind == fdRelB
	sc := 5
	if kind != fdPlain {
		sc = 7
	}
	q, partials := attnSpanF32(a, 0), attnSpanF32(a, 3)
	B, nHeads, nKV, hd, window := a.n(sc), a.n(sc+1), a.n(sc+2), a.n(sc+3), a.n(sc+4)
	scale, softcap := a.fl(sc+5), a.fl(sc+6)
	ring := max(a.n(sc+7), 0) // 0 = linear, R>0 = ring length
	var rel, relTable []float32
	nRel, extent := 0, 0
	seqArg := sc + 8
	var scores []float32
	var sel []uint32
	groupStride, groupSize := 0, 0
	switch kind {
	case fdRelB:
		rel, relTable = attnSpanF32(a, 5), attnSpanF32(a, 6)
		nRel, extent = a.n(sc+8), a.n(sc+9)
		seqArg = sc + 10
	case fdQSA:
		scores, sel = attnSpanF32(a, 5), attnU32View(attnSpanBytes(a, 6))
		groupStride, groupSize = a.n(sc+8), a.n(sc+9)
		seqArg = sc + 10
	}
	if a.err != nil {
		return a.err
	}
	var seqPos []int32
	if a.has(seqArg) {
		seqPos = a.i32(seqArg)
	}
	if relb {
		if err := attnNeed(name, "rel", len(rel), B*nHeads*nRel); err != nil {
			return err
		}
		if err := attnNeed(name, "relTable", len(relTable), extent*nRel); err != nil {
			return err
		}
	}
	if kind == fdQSA {
		if groupStride < 1 || groupSize < 1 {
			return fmt.Errorf("cpu %s: group stride %d / size %d", name, groupStride, groupSize)
		}
		if err := attnNeed(name, "scores", len(scores), B*groupStride); err != nil {
			return err
		}
		if err := attnNeed(name, "sel", len(sel), 2*B); err != nil {
			return err
		}
	}
	tokenPos, maxSeqLen := attnState(a, 4, 0), attnState(a, 4, 1)
	T := max(attnState(a, 4, 13), 1)
	perSeqKV := attnState(a, 4, 12)
	stride := maxSeqLen
	if ring > 0 {
		stride = ring
	}
	if perSeqKV == 0 {
		perSeqKV = nKV * stride * hd
	}
	rd, err := newKVRows(a, quant, hd)
	if err != nil {
		return err
	}
	if a.err != nil {
		return a.err
	}
	if B < 1 || nHeads < 1 {
		return nil
	}
	const nSplits = fdMaxSplits
	gqa, nGroups := fdGroups(nHeads, nKV)
	pstride := hd + 2

	rowSeqLen := func(bt int) int {
		if seqPos != nil {
			return int(seqPos[bt]) + 1
		}
		return tokenPos + 1
	}
	// Tree verification (state[14] != 0): seqPos holds five arrays of B entries -- position,
	// KV slot, ancestor mask (slots 0-31), mask (slots 32-63), tile base slot. The key range
	// of a row ends at the last tile slot its mask makes visible (treeRowEnd) and tile slots
	// outside the mask are skipped; everything before the tile is the cached prefix.
	// (Mirrors flash_decode_partial_kernel.)
	treeRows := seqPos != nil && attnState(a, 4, 14) != 0
	rowEnd := func(bt int) int {
		if treeRows {
			return treeRowEnd(int(seqPos[4*B+bt]), intconv.Wrap[uint32](seqPos[2*B+bt]), intconv.Wrap[uint32](seqPos[3*B+bt]))
		}
		return rowSeqLen(bt)
	}
	if seqPos != nil {
		needPos := B
		if treeRows {
			needPos = 5 * B
		}
		if err := attnNeed(name, "seqPos", len(seqPos), needPos); err != nil {
			return err
		}
	}
	if err := attnNeed(name, "q", len(q), B*nHeads*hd); err != nil {
		return err
	}
	if err := attnNeed(name, "partials", len(partials), B*nHeads*nSplits*pstride); err != nil {
		return err
	}
	for bt := 0; bt < B; bt++ {
		sl := rowEnd(bt)
		if rowSeqLen(bt) <= 0 {
			continue
		}
		b := bt / T
		floats := b*perSeqKV + ((nGroups-1)*stride+fdMaxSlot(sl, ring)+1)*hd
		if err := kvExtent(name, rd, floats); err != nil {
			return err
		}
	}

	cfg := &flashCfg{hd: hd, window: window, ring: ring, scale: scale, softcap: softcap}
	perRow := nGroups * nSplits
	items := B * perRow
	parallelMACsT(items, 128*gqa*hd*2, memThreads(), func(lo, hi int) {
		w := newFlashWork(cfg, rd, gqa)
		for it := lo; it < hi; it++ {
			bt, rem := it/perRow, it%perRow
			g, sp := rem/nSplits, rem%nSplits
			b := bt / T
			seqLen := rowSeqLen(bt)
			sStart := 0
			if window > 0 && seqLen > window {
				sStart = seqLen - window
			}
			sEnd := rowEnd(bt)
			spanB := max(sEnd-sStart, 1)
			rowSplits := fdSplits(spanB)
			chunk := (spanB + rowSplits - 1) / rowSplits
			h0 := g * gqa
			n := min(gqa, nHeads-h0)
			for i := 0; i < n; i++ {
				bh := bt*nHeads + h0 + i
				w.qs[i] = q[bh*hd : (bh+1)*hd]
				rec := partials[(bh*nSplits+sp)*pstride : (bh*nSplits+sp+1)*pstride]
				w.accs[i] = rec[2 : 2+hd]
				if relb {
					w.rel[i] = rel[bh*nRel : (bh+1)*nRel]
				}
			}
			w.relOn, w.table, w.nRel, w.extent, w.qPos = relb, relTable, nRel, extent, seqLen-1
			if kind == fdQSA {
				w.qsa = qsaRowSel{scores: scores[bt*groupStride : (bt+1)*groupStride], thr: sel[2*bt], tie: sel[2*bt+1],
					group: groupSize, complete: min(seqLen/groupSize, groupStride)}
			}
			w.begin(n)
			s0 := sStart + sp*chunk
			s1 := min(s0+chunk, sEnd)
			w.tree = treeRows
			if treeRows {
				w.mLo, w.mHi, w.tBase = intconv.Wrap[uint32](seqPos[2*B+bt]), intconv.Wrap[uint32](seqPos[3*B+bt]), int(seqPos[4*B+bt])
			}
			w.accumulate(n, b*perSeqKV+g*stride*hd, s0, s1)
			for i := 0; i < n; i++ {
				bh := bt*nHeads + h0 + i
				rec := partials[(bh*nSplits+sp)*pstride:]
				rec[0], rec[1] = w.m[i], w.l[i]
			}
		}
	})
	return nil
}

// flashDecodeBatchedMerge is flash_decode_merge_kernel: merges each
// (batch, head)'s split-KV partials into the final attention output.
func flashDecodeBatchedMerge(a *kargs) error {
	const name = backend.KERNEL_FLASH_DECODE_MERGE
	partials, out := attnSpanF32(a, 0), attnSpanF32(a, 1)
	B, nHeads, hd, _ := a.n(3), a.n(4), a.n(5), a.n(6)
	if a.err != nil {
		return a.err
	}
	const nSplits = fdMaxSplits
	pstride := hd + 2
	total := B * nHeads
	if err := attnNeed(name, "partials", len(partials), total*nSplits*pstride); err != nil {
		return err
	}
	if err := attnNeed(name, "out", len(out), total*hd); err != nil {
		return err
	}
	parallelMACs(total, nSplits*hd*2, func(lo, hi int) {
		for bh := lo; bh < hi; bh++ {
			mergePartials(partials[bh*nSplits*pstride:], nSplits, hd, out[bh*hd:(bh+1)*hd])
		}
	})
	return nil
}

// mergePartialsSink is mergePartials with a learned attention sink: one extra logit (no value) joins the softmax
// denominator, out = sum_i p_i v_i / (sum_i p_i + exp(sink - m)).
func mergePartialsSink(base []float32, nSplits, hd int, sink float32, out []float32) {
	pstride := hd + 2
	m := sink
	for sp := 0; sp < nSplits; sp++ {
		m = max(m, base[sp*pstride])
	}
	l := fastExp(sink - m)
	clear(out)
	for sp := 0; sp < nSplits; sp++ {
		p := base[sp*pstride : (sp+1)*pstride]
		if p[1] == 0 {
			continue // an empty split (past the row's own split count) adds exactly zero
		}
		wgt := fastExp(p[0] - m)
		l += p[1] * wgt
		axpyF32(wgt, p[2:2+hd], out)
	}
	inv := float32(1)
	if l > 0 {
		inv = 1 / l
	}
	for d := range out {
		out[d] *= inv
	}
}

// flashDecodeBatchedMergeSink is flash_decode_merge_sink_kernel: the merge kernel plus a `sinks`
// [nHeads] buffer (arg 3) ahead of the scalars (B, nHeads, headDim, window at 4..7).
func flashDecodeBatchedMergeSink(a *kargs) error {
	const name = backend.KERNEL_FLASH_DECODE_MERGE_SINK
	partials, out, sinks := attnSpanF32(a, 0), attnSpanF32(a, 1), attnSpanF32(a, 3)
	B, nHeads, hd, _ := a.n(4), a.n(5), a.n(6), a.n(7)
	if a.err != nil {
		return a.err
	}
	const nSplits = fdMaxSplits
	pstride := hd + 2
	total := B * nHeads
	if err := attnNeed(name, "partials", len(partials), total*nSplits*pstride); err != nil {
		return err
	}
	if err := attnNeed(name, "out", len(out), total*hd); err != nil {
		return err
	}
	if err := attnNeed(name, "sinks", len(sinks), nHeads); err != nil {
		return err
	}
	parallelMACs(total, nSplits*hd*2, func(lo, hi int) {
		for bh := lo; bh < hi; bh++ {
			mergePartialsSink(partials[bh*nSplits*pstride:], nSplits, hd, sinks[bh%nHeads], out[bh*hd:(bh+1)*hd])
		}
	})
	return nil
}

func init() {
	regKernel(backend.KERNEL_FLASH_DECODE_MERGE_SINK, flashDecodeBatchedMergeSink)
	regKernel(backend.KERNEL_FLASH_DECODE_MERGE_RSINK, flashDecodeBatchedMergeRowSink)
	for _, f := range []string{"", "q8_0", "q4_1"} {
		name := backend.FlashDecodePartialRelBKernel(f)
		regKernel(name, func(a *kargs) error { return flashDecodeBatchedPartialImpl(a, name, f, fdRelB) })
	}
}

// flashDecodeBatchedMergeRowSink is flash_decode_merge_rsink_kernel: flashDecodeBatchedMergeSink with one
// sink logit per (row, head), sinks [B*nHeads] (arg 3).
func flashDecodeBatchedMergeRowSink(a *kargs) error {
	const name = backend.KERNEL_FLASH_DECODE_MERGE_RSINK
	partials, out, sinks := attnSpanF32(a, 0), attnSpanF32(a, 1), attnSpanF32(a, 3)
	B, nHeads, hd, _ := a.n(4), a.n(5), a.n(6), a.n(7)
	if a.err != nil {
		return a.err
	}
	const nSplits = fdMaxSplits
	pstride := hd + 2
	total := B * nHeads
	if err := attnNeed(name, "partials", len(partials), total*nSplits*pstride); err != nil {
		return err
	}
	if err := attnNeed(name, "out", len(out), total*hd); err != nil {
		return err
	}
	if err := attnNeed(name, "sinks", len(sinks), total); err != nil {
		return err
	}
	parallelMACs(total, nSplits*hd*2, func(lo, hi int) {
		for bh := lo; bh < hi; bh++ {
			mergePartialsSink(partials[bh*nSplits*pstride:], nSplits, hd, sinks[bh], out[bh*hd:(bh+1)*hd])
		}
	})
	return nil
}
