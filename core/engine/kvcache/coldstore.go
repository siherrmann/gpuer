//go:build !windows

package kvcache

import (
	"fmt"
	"os"
	"syscall"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
)

// noCopyAllocator is the optional driver capability that wraps caller-owned,
// page-aligned host memory as a device buffer with no copy (Apple unified
// memory). Detected by type assertion so non-Metal backends need no stub.
type noCopyAllocator interface {
	AllocNoCopy(host unsafe.Pointer, size int64) (backend.DevicePtr, error)
}

// ColdStore holds the cold (streamed) transformer layers' packed weights and
// exposes each as a zero-copy device buffer. On unified memory this eliminates
// the per-token weight copy entirely: the compiled program reads the mapped pages
// directly, exactly as it would a resident VRAM buffer, so a bounded-VRAM run
// keeps full decode throughput while VRAM holds only the resident set.
//
// Two backings:
//   - anonymous (default): MAP_ANON|MAP_PRIVATE per layer; the cold weights
//     occupy committed RAM (evictable only to swap). Use when the model fits RAM
//     and the VRAM budget is the only constraint.
//   - file (Increment 4, --offload disk): the cold packed blobs are written to
//     one scratch file, mmap'd MAP_SHARED|PROT_READ per layer. Clean pages drop
//     under memory pressure and re-fault from the file — so a model whose cold
//     weight set exceeds RAM still runs, bounded by the OS page cache.
type ColdStore struct {
	driver  backend.GPUDriver
	regions [][]byte            // mmap per layer; nil for resident layers
	buffers []backend.DevicePtr // zero-copy device buffer per layer; nil for resident
	file    *os.File            // non-nil for the file backing (removed on Close)
	lf      *layerFile          // non-nil for the read-based streaming source (no zero-copy driver)
}

// NewColdStoreLazy is a cold store that packs a layer only when it is first
// needed, so a model larger than memory can be staged layer by layer. The
// first numResident layers stay in device memory.
func NewColdStoreLazy(driver backend.GPUDriver, numLayers, numResident int, filePath string, sizeOf func(layer int) int64, pack func(layer int) ([]byte, error)) (*ColdStore, error) {
	numResident = max(numResident, 0)
	nc, ok := driver.(noCopyAllocator)
	if !ok {
		if filePath == "" || pack == nil {
			return nil, nil
		}
		lf, err := newLayerFile(filePath, numLayers, numResident, sizeOf, pack)
		if err != nil {
			return nil, err
		}
		return &ColdStore{driver: driver, lf: lf}, nil
	}
	if filePath == "" {
		return nil, fmt.Errorf("cold store: NewColdStoreLazy requires a file path")
	}
	cs := &ColdStore{
		driver:  driver,
		regions: make([][]byte, numLayers),
		buffers: make([]backend.DevicePtr, numLayers),
	}
	f, err := os.OpenFile(filePath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o600) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, fmt.Errorf("cold store: create %s: %w", filePath, err)
	}
	cs.file = f

	type region struct {
		layer       int
		off, mapped int64
	}
	var regions []region
	var cur int64
	for i := numResident; i < numLayers; i++ {
		blob, perr := pack(i)
		if perr != nil {
			cs.Close()
			return nil, fmt.Errorf("cold store: pack layer %d: %w", i, perr)
		}
		if len(blob) == 0 {
			continue
		}
		mapped := alignUp(int64(len(blob)), pageSize)
		if _, werr := f.WriteAt(blob, cur); werr != nil {
			cs.Close()
			return nil, fmt.Errorf("cold store: write layer %d: %w", i, werr)
		}
		regions = append(regions, region{layer: i, off: cur, mapped: mapped})
		cur += mapped
		blob = nil
		_ = blob
	}
	if err := f.Sync(); err != nil {
		cs.Close()
		return nil, fmt.Errorf("cold store: sync %s: %w", filePath, err)
	}
	for _, r := range regions {
		m, merr := syscall.Mmap(int(f.Fd()), r.off, int(r.mapped),
			syscall.PROT_READ, syscall.MAP_SHARED)
		if merr != nil {
			cs.Close()
			return nil, fmt.Errorf("cold store: mmap layer %d from file: %w", r.layer, merr)
		}
		buf, berr := nc.AllocNoCopy(unsafe.Pointer(&m[0]), r.mapped) // #nosec G103 -- the device maps the memory of the file region in place
		if berr != nil {
			_ = syscall.Munmap(m)
			cs.Close()
			return nil, fmt.Errorf("cold store: wrap layer %d: %w", r.layer, berr)
		}
		cs.regions[r.layer] = m
		cs.buffers[r.layer] = buf
	}
	return cs, nil
}

func NewColdStore(driver backend.GPUDriver, blobs [][]byte, numResident int, filePath string) (*ColdStore, error) {
	nc, ok := driver.(noCopyAllocator)
	if !ok {
		return nil, nil
	}
	numResident = max(numResident, 0)
	cs := &ColdStore{
		driver:  driver,
		regions: make([][]byte, len(blobs)),
		buffers: make([]backend.DevicePtr, len(blobs)),
	}

	if filePath != "" {
		if err := cs.stageFile(nc, blobs, numResident, filePath); err != nil {
			cs.Close()
			return nil, err
		}
		return cs, nil
	}

	for i := numResident; i < len(blobs); i++ {
		blob := blobs[i]
		if len(blob) == 0 {
			continue
		}
		mapped := alignUp(int64(len(blob)), pageSize)
		region, err := syscall.Mmap(-1, 0, int(mapped),
			syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		if err != nil {
			cs.Close()
			return nil, fmt.Errorf("cold store: mmap %d B for layer %d: %w", mapped, i, err)
		}
		copy(region, blob)
		buf, err := nc.AllocNoCopy(unsafe.Pointer(&region[0]), mapped) // #nosec G103 -- the device maps the memory of the file region in place
		if err != nil {
			_ = syscall.Munmap(region)
			cs.Close()
			return nil, fmt.Errorf("cold store: wrap layer %d: %w", i, err)
		}
		cs.regions[i] = region
		cs.buffers[i] = buf
	}
	return cs, nil
}

// stageFile writes the layer blobs into the backing file and maps every
// non-resident layer out of it.
func (cs *ColdStore) stageFile(nc noCopyAllocator, blobs [][]byte, numResident int, filePath string) error {
	f, err := os.OpenFile(filePath, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o600) // #nosec G304 -- the caller names the file
	if err != nil {
		return fmt.Errorf("cold store: create %s: %w", filePath, err)
	}
	cs.file = f

	type region struct {
		layer       int
		off, mapped int64
	}
	var regions []region
	var cur int64
	for i := numResident; i < len(blobs); i++ {
		blob := blobs[i]
		if len(blob) == 0 {
			continue
		}
		mapped := alignUp(int64(len(blob)), pageSize)
		if _, err := f.WriteAt(blob, cur); err != nil {
			return fmt.Errorf("cold store: write layer %d: %w", i, err)
		}
		regions = append(regions, region{layer: i, off: cur, mapped: mapped})
		cur += mapped
	}
	if err := f.Sync(); err != nil {
		return fmt.Errorf("cold store: sync %s: %w", filePath, err)
	}

	for _, r := range regions {
		m, err := syscall.Mmap(int(f.Fd()), r.off, int(r.mapped),
			syscall.PROT_READ, syscall.MAP_SHARED)
		if err != nil {
			return fmt.Errorf("cold store: mmap layer %d from file: %w", r.layer, err)
		}
		buf, err := nc.AllocNoCopy(unsafe.Pointer(&m[0]), r.mapped) // #nosec G103 -- the device maps the memory of the file region in place
		if err != nil {
			_ = syscall.Munmap(m)
			return fmt.Errorf("cold store: wrap layer %d: %w", r.layer, err)
		}
		cs.regions[r.layer] = m
		cs.buffers[r.layer] = buf
	}
	return nil
}

// FileBacked reports whether the cold layers are mapped from a file instead
// of held in memory.
func (cs *ColdStore) FileBacked() bool { return cs != nil && cs.file != nil }

// Buffer is the device buffer of a layer, nil for an index the store does not
// have.
func (cs *ColdStore) Buffer(layer int) backend.DevicePtr {
	if cs == nil || layer < 0 || layer >= len(cs.buffers) {
		return nil
	}
	return cs.buffers[layer]
}

// Bytes is the size of every layer the store holds.
func (cs *ColdStore) Bytes() int64 {
	if cs == nil {
		return 0
	}
	var n int64
	for _, r := range cs.regions {
		n += int64(len(r))
	}
	return n
}

// Close frees the device buffers, unmaps the regions and removes the backing
// file.
func (cs *ColdStore) Close() {
	if cs == nil {
		return
	}
	cs.lf.close()
	for i, buf := range cs.buffers {
		if buf != nil {
			if cs.driver != nil {
				_ = cs.driver.Free(buf)
			}
			cs.buffers[i] = nil
		}
	}
	for i, region := range cs.regions {
		if region != nil {
			_ = syscall.Munmap(region)
			cs.regions[i] = nil
		}
	}
	if cs.file != nil {
		name := cs.file.Name()
		_ = cs.file.Close()
		_ = os.Remove(name)
		cs.file = nil
	}
}

// Prefetch asks the kernel to read one mapped layer in ahead of its use.
func (cs *ColdStore) Prefetch(layer int) {
	if cs == nil || cs.file == nil || layer < 0 || layer >= len(cs.regions) {
		return
	}
	r := cs.regions[layer]
	if len(r) == 0 {
		return
	}
	_ = madviseWillNeed(r)
}

// PrefetchAhead prefetches the next ahead layers after layer, so streaming
// stays ahead of the decode loop.
func (cs *ColdStore) PrefetchAhead(layer, ahead int) {
	if cs == nil || cs.file == nil {
		return
	}
	for i := 1; i <= ahead; i++ {
		cs.Prefetch(layer + i)
	}
}

// coldPrefetchAhead is how many cold layers ahead the streaming loop asks the
// kernel to read. Two is enough to cover one layer's GPU time with I/O without
// asking the page cache to hold more of the model than it has to — the point is
// to overlap, not to pull the whole cold set in.
const coldPrefetchAhead = 2

// NewColdStoreLazyPersistent is NewColdStoreLazy for a packed-weights file that
// is kept across stores: with the same persistKey and layer sizes a later store
// reuses the layers an earlier one already packed (see coldstorePersist.go). It
// only applies to drivers that stream cold layers from a file (every discrete
// GPU); other drivers get the plain behaviour.
func NewColdStoreLazyPersistent(driver backend.GPUDriver, numLayers, numResident int, filePath, persistKey string, sizeOf func(layer int) int64, pack func(layer int) ([]byte, error)) (*ColdStore, error) {
	if _, ok := driver.(noCopyAllocator); ok || persistKey == "" {
		return NewColdStoreLazy(driver, numLayers, numResident, filePath, sizeOf, pack)
	}
	if filePath == "" || pack == nil {
		return nil, nil
	}
	lf, err := newLayerFilePersistent(filePath, persistKey, numLayers, numResident, sizeOf, pack)
	if err != nil {
		return nil, err
	}
	return &ColdStore{driver: driver, lf: lf}, nil
}
