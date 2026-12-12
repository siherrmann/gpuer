package chunkstore

import "fmt"

// LoadState reads the recurrent-state checkpoint stored with a chunk (hybrid
// models). The hit must come from LookupPrefix with HasState set.
func (s *Store) LoadState(h ChunkHit) ([]byte, error) {
	e := s.ix.get(h.Key)
	if e == nil || e.Flags&flagState == 0 {
		return nil, fmt.Errorf("chunkstore: chunk %s has no state checkpoint", h.Key)
	}
	payload, kind, err := s.log.Read(e.StateLoc)
	if err != nil {
		return nil, err
	}
	if kind != KindState {
		return nil, fmt.Errorf("%w: state record of %s has kind %d", ErrCorrupt, h.Key, kind)
	}
	hd, crcs, err := DecodeHeader(payload)
	if err != nil || len(hd.Blocks) != 1 {
		return nil, fmt.Errorf("%w: state header of %s", ErrCorrupt, h.Key)
	}
	b := hd.Blocks[0]
	data := payload[b.Off : b.Off+b.Len]
	if ChecksumBlock(data) != crcs[0] {
		s.st.corrupt.Add(1)
		return nil, fmt.Errorf("%w: state of %s", ErrCorrupt, h.Key)
	}
	return append([]byte(nil), data...), nil
}
