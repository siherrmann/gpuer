//go:build windows

package kvcache

import (
	"github.com/siherrmann/gpuer/backend"
)

// ColdStore is a no-op on Windows: zero-copy weight streaming needs POSIX
// anonymous mmap, which has no Windows equivalent. Both constructors return
// (nil, nil) -- the same "driver has no zero-copy capability" result the POSIX
// build gives non-unified-memory backends -- so the caller falls back to the
// staging-ring path (each cold layer copied into a bounded device ring) and
// retains the blobs itself. That is the right streaming strategy for a
// discrete GPU anyway.
//
// The symbols must keep the exported shape of coldstore.go so callers such as
// modelrunner/modalities/llm/engineLoad.go compile under this build tag.
type ColdStore struct {
	lf *layerFile // read-based streaming source (only set by NewColdStoreLazy)
}

// NewColdStoreLazy has no file-backed form on Windows: it reports no store,
// and the caller keeps every layer resident.
func NewColdStoreLazy(driver backend.GPUDriver, numLayers, numResident int, filePath string, sizeOf func(layer int) int64, pack func(layer int) ([]byte, error)) (*ColdStore, error) {
	if filePath == "" || pack == nil {
		return nil, nil
	}
	lf, err := newLayerFile(filePath, numLayers, numResident, sizeOf, pack)
	if err != nil {
		return nil, err
	}
	return &ColdStore{lf: lf}, nil
}

// NewColdStore has no file-backed form on Windows: it reports no store, and
// the caller keeps every layer resident.
func NewColdStore(driver backend.GPUDriver, blobs [][]byte, numResident int, filePath string) (*ColdStore, error) {
	return nil, nil
}

func (cs *ColdStore) FileBacked() bool                   { return false }
func (cs *ColdStore) Buffer(layer int) backend.DevicePtr { return nil }
func (cs *ColdStore) Bytes() int64                       { return 0 }
func (cs *ColdStore) Close() {
	if cs != nil {
		cs.lf.close()
	}
}
func (cs *ColdStore) Prefetch(layer int)             {}
func (cs *ColdStore) PrefetchAhead(layer, ahead int) {}

// NewColdStoreLazyPersistent is NewColdStoreLazy for a packed-weights file kept
// across stores: with the same persistKey and layer sizes a later store reuses
// the layers an earlier one already packed (see coldstorePersist.go).
func NewColdStoreLazyPersistent(driver backend.GPUDriver, numLayers, numResident int, filePath, persistKey string, sizeOf func(layer int) int64, pack func(layer int) ([]byte, error)) (*ColdStore, error) {
	if filePath == "" || pack == nil {
		return nil, nil
	}
	lf, err := newLayerFilePersistent(filePath, persistKey, numLayers, numResident, sizeOf, pack)
	if err != nil {
		return nil, err
	}
	return &ColdStore{lf: lf}, nil
}
