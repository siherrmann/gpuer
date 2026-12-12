package chunkstore

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/siherrmann/gpuer/storage/seglog"
)

// ErrCorrupt is returned (wrapped) when a stored block fails its checksum.
var ErrCorrupt = errors.New("chunkstore: corrupt chunk")

// ErrRingMissing is returned when a chunk lacks the sliding-window ring data the
// resume position needs.
var ErrRingMissing = errors.New("chunkstore: chunk has no ring data for the resume window")

type loadChunk struct {
	hit    ChunkHit
	e      *Entry
	dest   int // destination position of the chunk first token
	blocks []BlockSpec
	hdrLen int
	crcs   []uint32 // per block, from the header (nil until read)
	hdrErr error
	hdrCh  <-chan seglog.Result
	hdrOne sync.Once
	n      int
}

type layerSlot struct {
	ready chan struct{}
	err   error
	data  [][]byte // per chunk: block bytes, nil when the chunk is not needed for this layer
	once  sync.Once
	ierr  error
}

type loadHandle struct {
	s      *Store
	m      ModelID
	dst    KVWriter
	opts   LoadOpts
	chunks []*loadChunk
	layers []int // KV layer ids, ascending
	slots  []*layerSlot
	pos    map[int]int // layer id -> index in layers
	resume int         // position prefill resumes at (ring windows end here)
	ctx    context.Context
	cancel context.CancelFunc
	sem    chan struct{} // read-ahead window
	t0     time.Time

	readBytes, hostBytes, insBytes atomic.Int64
	lastRead                       atomic.Int64 // unix nanos of the last completed read
	readNs                         atomic.Int64 // summed time layers spent waiting for their reads (the disk rate observation)
	waitNs, installNs              atomic.Int64
	finished                       atomic.Bool

	repairMu  sync.Mutex
	repairSel []int
	repairAt  int
}

// Load starts a layer-pipelined load of hits into dst. Reads of all layers are
// queued on the foreground priority class right away (bounded by
// opts.Window layers ahead of the one being installed); WaitLayer(l) blocks
// until layer l has arrived, verifies it and installs it into dst in the CALLING
// goroutine (device writes stay on the thread that owns the driver context).
//
// startPos is added to the destination position of every chunk: exact prefix
// chunks load at their own position (startPos 0); free chunks load at hit.Start +
// startPos and are rotated by that offset (RoPE shift, on the device through
// KVWriter.ShiftK) after being written.
func (s *Store) Load(ctx context.Context, m ModelID, hits []ChunkHit, dst KVWriter, startPos int, opts LoadOpts) (LoadHandle, error) {
	if err := m.Geom.Validate(); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	g := m.Geom
	h := &loadHandle{s: s, m: m, dst: dst, opts: opts, pos: map[int]int{}, t0: time.Now(), repairAt: -1}
	h.ctx, h.cancel = context.WithCancel(ctx)
	if opts.Window <= 0 {
		opts.Window = 8
	}
	h.sem = make(chan struct{}, opts.Window)
	for l, lg := range g.Layers {
		if lg.Has {
			h.pos[l] = len(h.layers)
			h.layers = append(h.layers, l)
		}
	}
	for _, ht := range hits {
		e := s.ix.get(ht.Key)
		if e == nil {
			return nil, fmt.Errorf("chunkstore: chunk %s is gone", ht.Key)
		}
		lc := &loadChunk{hit: ht, e: e, n: int(e.NTok), dest: ht.Start + startPos}
		if e.Kind == KindPrefix {
			lc.dest = int(e.StartPos) + startPos
		}
		lc.blocks, lc.hdrLen = Layout(g, int(e.StartPos), int(e.NTok), int(e.RingFrom), int(e.NTok))
		h.chunks = append(h.chunks, lc)
		if end := lc.dest + lc.n; end > h.resume {
			h.resume = end
		}
		s.ix.touch(e.Key, time.Now().UnixMilli())
	}
	if opts.ResumeAt > 0 {
		h.resume = opts.ResumeAt
	}
	h.slots = make([]*layerSlot, len(h.layers))
	for i := range h.slots {
		h.slots[i] = &layerSlot{ready: make(chan struct{})}
	}
	s.loadsActive.Add(1)
	s.st.loads.Add(1)
	// Block checksums live in each chunk header: one small read per chunk, in
	// flight while the first layer is being read.
	for _, lc := range h.chunks {
		nb := len(lc.blocks)
		lc.hdrCh = s.rd.ReadRange(lc.e.Loc, 0, fixedHeader+nb*blockEntry, seglog.PrioForeground)
	}
	go h.fetchAll()
	return h, nil
}

// layerRange is the part of chunk lc (in destination positions) that layer l must
// have installed: [lo,hi), empty when the chunk does not matter to the layer.
func (h *loadHandle) layerRange(lc *loadChunk, l int) (lo, hi int) {
	lg := h.m.Geom.Layers[l]
	lo, hi = lc.dest, lc.dest+lc.n
	if lg.Ring {
		lo = max(lo, h.resume-lg.Window)
		hi = min(hi, h.resume)
	} else if lc.e.Kind == KindPrefix {
		lo = max(lo, h.opts.FromPos)
	}
	if lo >= hi {
		return 0, 0
	}
	return lo, hi
}

func (h *loadHandle) fetchAll() {
	for i, l := range h.layers {
		select {
		case h.sem <- struct{}{}:
		case <-h.ctx.Done():
			for j := i; j < len(h.slots); j++ {
				h.slots[j].err = h.ctx.Err()
				close(h.slots[j].ready)
			}
			return
		}
		go h.fetchLayer(i, l)
	}
}

func (h *loadHandle) fetchLayer(i, l int) {
	slot := h.slots[i]
	defer close(slot.ready)
	s := h.s
	slot.data = make([][]byte, len(h.chunks))
	type pend struct {
		ci int
		bi int
		ch <-chan seglog.Result
	}
	var pends []pend
	readT0 := time.Now()
	defer func() {
		if len(pends) > 0 {
			h.readNs.Add(int64(time.Since(readT0)))
		}
	}()
	for ci, lc := range h.chunks {
		lo, hi := h.layerRange(lc, l)
		if lo >= hi {
			continue
		}
		bi := blockIndex(lc.blocks, l)
		b := lc.blocks[bi]
		if b.Len == 0 {
			slot.err = fmt.Errorf("%w: layer %d chunk %s", ErrRingMissing, l, lc.e.Key)
			return
		}
		if d := s.host.get(lc.e.Key, l); d != nil {
			slot.data[ci] = d
			h.hostBytes.Add(int64(len(d)))
			continue
		}
		pends = append(pends, pend{ci, bi, s.rd.ReadRange(lc.e.Loc, b.Off, b.Len, seglog.PrioForeground)})
	}
	for _, p := range pends {
		lc := h.chunks[p.ci]
		var r seglog.Result
		select {
		case r = <-p.ch:
		case <-h.ctx.Done():
			slot.err = h.ctx.Err()
			return
		}
		if r.Err != nil {
			// A compaction may have moved the record: retry once at its new place.
			if e := s.ix.get(lc.e.Key); e != nil && e.Loc != lc.e.Loc {
				b := lc.blocks[p.bi]
				r = <-s.rd.ReadRange(e.Loc, b.Off, b.Len, seglog.PrioForeground)
			}
			if r.Err != nil {
				slot.err = fmt.Errorf("chunkstore: read layer %d of %s: %w", l, lc.e.Key, r.Err)
				return
			}
		}
		if err := h.checkBlock(lc, p.bi, r.Payload); err != nil {
			slot.err = err
			return
		}
		h.readBytes.Add(int64(len(r.Payload)))
		h.lastRead.Store(time.Now().UnixNano())
		slot.data[p.ci] = r.Payload
		s.host.put(lc.e.Key, l, r.Payload, s.bufs)
	}
}

func blockIndex(blocks []BlockSpec, layer int) int {
	for i, b := range blocks {
		if b.Layer == layer {
			return i
		}
	}
	return -1
}

// checkBlock verifies a block against the checksum in its chunk header; the
// header read is awaited on first use.
func (h *loadHandle) checkBlock(lc *loadChunk, bi int, data []byte) error {
	lc.hdrOne.Do(func() {
		r := <-lc.hdrCh
		if r.Err != nil || len(r.Payload) < fixedHeader+len(lc.blocks)*blockEntry {
			lc.hdrErr = fmt.Errorf("chunkstore: read header of %s: %v", lc.e.Key, r.Err)
		} else {
			crcs := make([]uint32, len(lc.blocks))
			for i := range lc.blocks {
				o := fixedHeader + i*blockEntry
				p := r.Payload[o:]
				if int(binary.LittleEndian.Uint16(p[24:])) != lc.blocks[i].Heads || int(binary.LittleEndian.Uint16(p[26:])) != lc.blocks[i].HeadDim {
					lc.hdrErr = fmt.Errorf("%w: %s block shape disagrees with the geometry", ErrCorrupt, lc.e.Key)
					break
				}
				if int(binary.LittleEndian.Uint32(p[0:])) != lc.blocks[i].Layer || int(binary.LittleEndian.Uint32(p[12:])) != lc.blocks[i].Off || int(binary.LittleEndian.Uint32(p[16:])) != lc.blocks[i].Len {
					lc.hdrErr = fmt.Errorf("%w: %s block table disagrees with the geometry", ErrCorrupt, lc.e.Key)
					break
				}
				crcs[i] = binary.LittleEndian.Uint32(p[28:])
			}
			if lc.hdrErr == nil {
				lc.crcs = crcs
			}
		}
	})
	if lc.hdrErr != nil {
		return lc.hdrErr
	}
	if ChecksumBlock(data) != lc.crcs[bi] {
		h.s.st.corrupt.Add(1)
		return fmt.Errorf("%w: %s layer block %d", ErrCorrupt, lc.e.Key, lc.blocks[bi].Layer)
	}
	return nil
}
