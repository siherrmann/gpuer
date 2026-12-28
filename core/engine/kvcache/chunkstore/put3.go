package chunkstore

import (
	"fmt"
	"time"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/storage/seglog"
)

func (s *Store) writeJob(job *putJob) error {
	g := job.m.Geom
	var firstErr error
	for ci, c := range job.chunks {
		s.yield()
		t0 := time.Now()
		key := job.keys[c.idx]
		var parent ChunkKey
		if job.kind == KindPrefix && c.idx > 0 {
			parent = job.keys[c.idx-1]
		}
		ringFrom := rfFor(g, job.rf)
		blocks, hdrLen := Layout(g, c.start, c.n, ringFrom, c.n)
		h := &Header{Kind: job.kind, Key: key, Parent: parent, FP: job.m.FP, StartPos: c.start, NTok: c.n, RingFrom: ringFrom,
			Quant: g.Quant, NumGeom: len(g.Layers), Blocks: blocks, Tokens: job.toks[c.start-job.tokBase : c.start-job.tokBase+c.n], HdrLen: hdrLen}
		payload := make([]byte, PayloadSize(blocks, hdrLen))
		crcs := make([]uint32, len(blocks))
		for bi, b := range blocks {
			if b.Len == 0 {
				continue
			}
			lg := g.Layers[b.Layer]
			vb := g.VecBytes(b.Layer)
			o := b.Off
			for pl := 0; pl < 2; pl++ {
				for hd := 0; hd < lg.Heads; hd++ {
					src := job.stage[b.Layer][pl][hd]
					a := (c.start + b.PosLo - job.stage0[b.Layer]) * vb
					o += copy(payload[o:], src[a:a+(b.PosHi-b.PosLo)*vb])
				}
			}
			crcs[bi] = ChecksumBlock(payload[b.Off : b.Off+b.Len])
		}
		copy(payload, EncodeHeader(h, crcs))
		loc, err := s.log.Append(job.kind, payload)
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			continue
		}
		now := time.Now().UnixMilli()
		e := &Entry{Key: key, Parent: parent, Kind: job.kind, StartPos: intconv.To[uint32](c.start), NTok: intconv.To[uint32](c.n), RingFrom: intconv.To[int32](ringFrom),
			Loc: loc, Span: intconv.To[uint32](loc.Span(seglog.PageSize)), LastAccess: now, Created: now,
			Flops: float32(job.m.Cost.PrefillFlops(c.start, c.n))}
		old := s.ix.get(key)
		if old != nil {
			e.Hits, e.Flags, e.Created = old.Hits, old.Flags&flagPinned, old.Created
			if old.Flags&flagState != 0 {
				e.Flags |= flagState
				e.StateLoc = old.StateLoc
			}
		}
		if len(job.state) > 0 && ci == len(job.chunks)-1 && job.kind == KindPrefix {
			if sl, err := s.appendState(job, key, c); err == nil {
				if e.Flags&flagState != 0 {
					s.log.Free(e.StateLoc)
				}
				e.StateLoc, e.Flags = sl, e.Flags|flagState
			} else if firstErr == nil {
				firstErr = err
			}
		}
		s.ix.put(e)
		if old != nil {
			s.log.Free(old.Loc)
			s.host.forget(key)
		}
		if s.cfg.Verify {
			if err := s.verify(e, crcs, blocks); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		s.st.puts.Add(1)
		s.st.putBytes.Add(int64(len(payload)))
		s.st.writeNanos.Add(int64(time.Since(t0)))
		s.throttle(len(payload), t0)
	}
	s.maintain()
	return firstErr
}

func (s *Store) appendState(job *putJob, chunk ChunkKey, c putChunk) (seglog.Loc, error) {
	n := len(job.state)
	hdrLen := payloadBase
	b := BlockSpec{Layer: 0xFFFFFFF, Off: hdrLen, Len: n, Padded: roundUp(n, layerAlign)}
	h := &Header{Kind: KindState, Key: StateKey(chunk), Parent: chunk, FP: job.m.FP, StartPos: c.start, NTok: c.n,
		Quant: job.m.Geom.Quant, NumGeom: len(job.m.Geom.Layers), Blocks: []BlockSpec{b}, HdrLen: hdrLen}
	payload := make([]byte, b.Off+b.Padded)
	copy(payload[b.Off:], job.state)
	copy(payload, EncodeHeader(h, []uint32{ChecksumBlock(job.state)}))
	return s.log.Append(KindState, payload)
}

func (s *Store) verify(e *Entry, crcs []uint32, blocks []BlockSpec) error {
	for i, b := range blocks {
		if b.Len == 0 {
			continue
		}
		r := <-s.rd.ReadRange(e.Loc, b.Off, b.Len, seglog.PrioWriteBehind)
		if r.Err != nil {
			return r.Err
		}
		if ChecksumBlock(r.Payload) != crcs[i] {
			return fmt.Errorf("chunkstore: verify failed for %s layer %d", e.Key, b.Layer)
		}
	}
	return nil
}
