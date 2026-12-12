package lsm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"sort"
	"strconv"
	"strings"
)

// Run is the manifest entry of one immutable run: a directory runs/<id>/ holding the caller's files.
type Run struct {
	ID    uint64          `json:"id"`
	Level int             `json:"level"`
	Lo    uint64          `json:"lo"` // epoch range [Lo, Hi] the run covers (opaque to this package, used for ordering)
	Hi    uint64          `json:"hi"`
	Files []string        `json:"files"` // names inside the run directory
	Count int64           `json:"count"` // caller defined (units, entries)
	Bytes int64           `json:"bytes"`
	Meta  json.RawMessage `json:"meta,omitempty"` // caller defined
}

// Manifest is one generation of the store state. Extra carries the caller's own state that must change atomically with the
// run set (WAL position, tombstone watermark, affinity generation, filler checkpoint).
type Manifest struct {
	Gen    uint64          `json:"gen"`
	Epoch  uint64          `json:"epoch"`
	NextID uint64          `json:"nextID"`
	Runs   []Run           `json:"runs"`
	Extra  json.RawMessage `json:"extra,omitempty"`
}

// Clone deep-copies m.
func (m *Manifest) Clone() *Manifest {
	c := *m
	c.Runs = make([]Run, len(m.Runs))
	for i, r := range m.Runs {
		r.Files = append([]string(nil), r.Files...)
		r.Meta = append(json.RawMessage(nil), r.Meta...)
		c.Runs[i] = r
	}
	c.Extra = append(json.RawMessage(nil), m.Extra...)
	return &c
}

// Run returns the run with the given id.
func (m *Manifest) Run(id uint64) (Run, bool) {
	for _, r := range m.Runs {
		if r.ID == id {
			return r, true
		}
	}
	return Run{}, false
}

func (m *Manifest) has(id uint64) bool { _, ok := m.Run(id); return ok }

func (m *Manifest) normalize() {
	sort.SliceStable(m.Runs, func(i, j int) bool {
		a, b := m.Runs[i], m.Runs[j]
		if a.Lo != b.Lo {
			return a.Lo < b.Lo
		}
		if a.Hi != b.Hi {
			return a.Hi < b.Hi
		}
		return a.ID < b.ID
	})
}

func (m *Manifest) equalState(o *Manifest) bool {
	a, _ := json.Marshal(struct {
		E uint64
		R []Run
		X json.RawMessage
	}{m.Epoch, m.Runs, m.Extra})
	b, _ := json.Marshal(struct {
		E uint64
		R []Run
		X json.RawMessage
	}{o.Epoch, o.Runs, o.Extra})
	return bytes.Equal(a, b)
}

const manifestMagic = "gpuer-lsm manifest 1"

func manifestName(gen uint64) string { return fmt.Sprintf("manifest-%08d.json", gen) }

func parseManifestName(n string) (uint64, bool) {
	if !strings.HasPrefix(n, "manifest-") || !strings.HasSuffix(n, ".json") {
		return 0, false
	}
	g, err := strconv.ParseUint(n[len("manifest-"):len(n)-len(".json")], 10, 64)
	return g, err == nil
}

// encodeManifest: "gpuer-lsm manifest 1 crc=%08x len=%d\n" + JSON. The CRC makes a torn write detectable.
func encodeManifest(m *Manifest) ([]byte, error) {
	js, err := json.Marshal(m)
	if err != nil {
		return nil, err
	}
	hdr := fmt.Sprintf("%s crc=%08x len=%d\n", manifestMagic, crc32.Checksum(js, crcTable), len(js))
	return append([]byte(hdr), js...), nil
}

func decodeManifest(b []byte) (*Manifest, error) {
	nl := bytes.IndexByte(b, '\n')
	if nl < 0 {
		return nil, fmt.Errorf("%w: manifest header", ErrCorrupt)
	}
	var crc uint32
	var n int
	if _, err := fmt.Sscanf(string(b[:nl]), manifestMagic+" crc=%x len=%d", &crc, &n); err != nil {
		return nil, fmt.Errorf("%w: manifest header %q", ErrCorrupt, b[:nl])
	}
	js := b[nl+1:]
	if len(js) != n || crc32.Checksum(js, crcTable) != crc {
		return nil, fmt.Errorf("%w: manifest body (torn or damaged)", ErrCorrupt)
	}
	var m Manifest
	if err := json.Unmarshal(js, &m); err != nil {
		return nil, fmt.Errorf("%w: manifest json: %v", ErrCorrupt, err)
	}
	return &m, nil
}
