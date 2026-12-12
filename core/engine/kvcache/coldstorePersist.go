package kvcache

import (
	"encoding/json"
	"os"
	"slices"
)

// coldstorePersist.go: a packed-weights scratch file that outlives its store.
//
// Packing a cold layer (dequantizing/repacking the checkpoint into the device
// layout) is most of what it costs to bring a model back after a switch. With a
// persistence key the layer file and a sidecar naming the staged layers are kept
// on close, and the next store opened with the same key and layer sizes adopts
// them. The sidecar is only written after the file has been synced, and is
// removed when a store opens the file, so a crash can never leave a sidecar that
// vouches for bytes that were not fully written.

// layerMeta is the sidecar's content.
type layerMeta struct {
	Key         string
	NumResident int
	Sizes       []int64
	Staged      []bool
}

func layerMetaPath(path string) string { return path + ".meta" }

// readLayerMeta returns the staged flags of a previous store if its sidecar
// matches this one's key, floor and layer sizes.
func readLayerMeta(path, key string, numResident int, sizes []int64) ([]bool, bool) {
	raw, err := os.ReadFile(layerMetaPath(path))
	if err != nil {
		return nil, false
	}
	var m layerMeta
	if json.Unmarshal(raw, &m) != nil {
		return nil, false
	}
	if m.Key != key || m.NumResident != numResident || !slices.Equal(m.Sizes, sizes) || len(m.Staged) != len(sizes) {
		return nil, false
	}
	return m.Staged, true
}

// persist writes the sidecar for a closing store (after its file was synced).
func (lf *layerFile) persist() {
	m := layerMeta{Key: lf.persistKey, NumResident: lf.numResident, Sizes: lf.sizes, Staged: lf.staged}
	raw, err := json.Marshal(m)
	if err != nil {
		return
	}
	tmp := layerMetaPath(lf.path) + ".tmp"
	if os.WriteFile(tmp, raw, 0o600) != nil {
		return
	}
	_ = os.Rename(tmp, layerMetaPath(lf.path))
}
