package chunkstore

import (
	"fmt"
	"sort"
	"time"
)

// WaitLayer blocks until layer l has been read and verified, installs it (and
// every earlier layer not yet installed) into the destination, and returns.
func (h *loadHandle) WaitLayer(l int) error {
	i, ok := h.pos[l]
	if !ok {
		return nil
	}
	for j := 0; j <= i; j++ {
		if err := h.installLayer(j); err != nil {
			h.finish()
			return err
		}
	}
	if i == len(h.layers)-1 {
		h.finish()
	}
	return nil
}

// Wait installs every layer.
func (h *loadHandle) Wait() error {
	if len(h.layers) == 0 {
		h.finish()
		return nil
	}
	return h.WaitLayer(h.layers[len(h.layers)-1])
}

// Cancel stops the background reads and releases the load.
func (h *loadHandle) Cancel() {
	h.cancel()
	h.finish()
}

func (h *loadHandle) installLayer(i int) error {
	slot := h.slots[i]
	tw := time.Now()
	select {
	case <-slot.ready:
	case <-h.ctx.Done():
		select {
		case <-slot.ready: // a finished load is cancelled too, its layers are there
		default:
			return h.ctx.Err()
		}
	}
	h.waitNs.Add(int64(time.Since(tw)))
	slot.once.Do(func() {
		if slot.err != nil {
			slot.ierr = slot.err
		} else {
			ti := time.Now()
			slot.ierr = h.install(i, h.layers[i])
			h.installNs.Add(int64(time.Since(ti)))
		}
		slot.data = nil
		<-h.sem
	})
	return slot.ierr
}

type piece struct {
	ci       int // chunk index
	relLo    int // positions relative to the chunk start
	relHi    int
	destLo   int
	free     bool
	delta    int // RoPE shift of a free chunk
	blockOff int // byte offset of plane 0 head 0 position relLo inside the block data
}

type run struct {
	lo, hi int
	pieces []piece
}

// install writes layer l into dst: K and V of every head, as few writes as the
// layout allows. Consecutive exact chunks are merged into one write per head and
// plane (one host-to-device copy covers the whole span).
func (h *loadHandle) install(i, l int) error {
	g := h.m.Geom
	lg := g.Layers[l]
	vb := g.VecBytes(l)
	slot := h.slots[i]
	var pieces []piece
	for ci, lc := range h.chunks {
		lo, hi := h.layerRange(lc, l)
		if lo >= hi {
			continue
		}
		b := lc.blocks[blockIndex(lc.blocks, l)]
		relLo, relHi := lo-lc.dest, hi-lc.dest
		if relLo < b.PosLo || relHi > b.PosHi {
			return fmt.Errorf("%w: layer %d chunk %s holds [%d,%d) of the chunk, need [%d,%d)", ErrRingMissing, l, lc.e.Key, b.PosLo, b.PosHi, relLo, relHi)
		}
		if slot.data[ci] == nil {
			return fmt.Errorf("chunkstore: layer %d of %s missing", l, lc.e.Key)
		}
		pieces = append(pieces, piece{ci: ci, relLo: relLo, relHi: relHi, destLo: lo, free: lc.e.Kind == KindFree, delta: lc.dest - int(lc.e.StartPos),
			blockOff: (relLo - b.PosLo) * vb})
	}
	if len(pieces) == 0 {
		return nil
	}
	sort.Slice(pieces, func(a, b int) bool { return pieces[a].destLo < pieces[b].destLo })
	var runs []run
	for _, p := range pieces {
		hi := p.destLo + (p.relHi - p.relLo)
		if n := len(runs); n > 0 && !p.free && !runs[n-1].pieces[0].free && runs[n-1].hi == p.destLo {
			runs[n-1].hi = hi
			runs[n-1].pieces = append(runs[n-1].pieces, p)
			continue
		}
		runs = append(runs, run{lo: p.destLo, hi: hi, pieces: []piece{p}})
	}
	needShift := false
	for _, r := range runs {
		needShift = needShift || (r.pieces[0].free && r.pieces[0].delta != 0)
	}
	for pl := Plane(0); pl < 2; pl++ {
		for hd := 0; hd < lg.Heads; hd++ {
			for _, r := range runs {
				if pw, ok := h.dst.(KVPieceWriter); ok && len(r.pieces) > 1 && !r.pieces[0].free {
					if err := h.writePieces(pw, slot, l, r, pl, hd, vb); err != nil {
						return err
					}
					continue
				}
				buf, err := h.gather(slot, l, r, pl, hd, vb)
				if err != nil {
					return err
				}
				if err := h.dst.WriteKV(l, pl, hd, r.lo, r.hi, buf); err != nil {
					return fmt.Errorf("chunkstore: install layer %d: %w", l, err)
				}
				h.insBytes.Add(int64(len(buf)))
			}
		}
		if pl == PlaneK && needShift {
			if err := flushDst(h.dst); err != nil {
				return fmt.Errorf("chunkstore: flush layer %d: %w", l, err)
			}
			for _, r := range runs {
				if p := r.pieces[0]; p.free && p.delta != 0 {
					if err := h.dst.ShiftK(l, r.lo, r.hi, p.delta); err != nil {
						return fmt.Errorf("chunkstore: shift layer %d: %w", l, err)
					}
				}
			}
		}
	}
	if err := flushDst(h.dst); err != nil {
		return fmt.Errorf("chunkstore: flush layer %d: %w", l, err)
	}
	return nil
}

func flushDst(dst KVWriter) error {
	if f, ok := dst.(KVFlusher); ok {
		return f.FlushKV()
	}
	return nil
}

// gather returns the bytes of run r for (plane, head): a sub-slice of the read
// block when the run is a single piece, otherwise a merged copy. A free chunk
// is written as stored; ShiftK rotates its K on the device afterwards.
func (h *loadHandle) gather(slot *layerSlot, l int, r run, pl Plane, hd, vb int) ([]byte, error) {
	g := h.m.Geom
	var out []byte
	for _, p := range r.pieces {
		lc := h.chunks[p.ci]
		b := lc.blocks[blockIndex(lc.blocks, l)]
		per := (b.PosHi - b.PosLo) * vb
		off := (int(pl)*g.Layers[l].Heads+hd)*per + p.blockOff
		src := slot.data[p.ci][off : off+(p.relHi-p.relLo)*vb]
		if len(r.pieces) == 1 {
			return src, nil
		}
		out = append(out, src...)
	}
	return out, nil
}

// finish records the load in the store counters, once.
func (h *loadHandle) finish() {
	if !h.finished.CompareAndSwap(false, true) {
		return
	}
	s := h.s
	s.loadsActive.Add(-1)
	rb, hb := h.readBytes.Load(), h.hostBytes.Load()
	s.st.bytesRead.Add(rb)
	s.st.bytesHost.Add(hb)
	s.st.bytesIns.Add(h.insBytes.Load())
	s.st.loadNanos.Add(int64(time.Since(h.t0)))
	// The read time, not the wall time since Load: a load is paced by its consumer (the install, and for a free chunk the whole prefill in front of it), so
	// wall time would make the disk look slow and flip the admission rule to "recompute".
	if ns := h.readNs.Load(); rb > 0 && ns > 0 {
		s.perf.observeRead(TierDisk, rb, time.Duration(ns))
	}
	tok := 0
	for _, lc := range h.chunks {
		tok += lc.n
	}
	if rb+hb > 0 {
		hostTok := int64(float64(tok) * float64(hb) / float64(rb+hb))
		s.st.hitTokensHost.Add(hostTok)
		s.st.hitTokensDisk.Add(int64(tok) - hostTok)
	}
	h.cancel()
}

// Result reports what the load did so far.
func (h *loadHandle) Result() LoadResult {
	tok := 0
	for _, lc := range h.chunks {
		tok += lc.n
	}
	r := LoadResult{Chunks: len(h.chunks), Tokens: tok, BytesRead: h.readBytes.Load(), BytesHost: h.hostBytes.Load(), BytesWritten: h.insBytes.Load()}
	if last := h.lastRead.Load(); last > 0 {
		r.ReadTime = last - h.t0.UnixNano()
	}
	r.WaitTime, r.InstallTime = h.waitNs.Load(), h.installNs.Load()
	return r
}

// RepairSet lists the token indices to recompute at layer l (see repair.go).
func (h *loadHandle) RepairSet(l int) []int {
	h.repairMu.Lock()
	defer h.repairMu.Unlock()
	if h.repairAt < 0 || l < h.repairAt {
		return nil
	}
	return append([]int(nil), h.repairSel...)
}

// writePieces hands the pieces of an exact run to a KVPieceWriter without merging
// them first.
func (h *loadHandle) writePieces(pw KVPieceWriter, slot *layerSlot, l int, r run, pl Plane, hd, vb int) error {
	g := h.m.Geom
	pieces := make([][]byte, len(r.pieces))
	var n int
	for i, p := range r.pieces {
		lc := h.chunks[p.ci]
		b := lc.blocks[blockIndex(lc.blocks, l)]
		per := (b.PosHi - b.PosLo) * vb
		off := (int(pl)*g.Layers[l].Heads+hd)*per + p.blockOff
		pieces[i] = slot.data[p.ci][off : off+(p.relHi-p.relLo)*vb]
		n += len(pieces[i])
	}
	if err := pw.WriteKVPieces(l, pl, hd, r.lo, r.hi, pieces); err != nil {
		return fmt.Errorf("chunkstore: install layer %d: %w", l, err)
	}
	h.insBytes.Add(int64(n))
	return nil
}
