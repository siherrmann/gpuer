package kvcache

import (
	"context"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
)

// layerFile is the file-backed cold weight source for drivers WITHOUT
// zero-copy host mapping (every discrete GPU: ROCm, CUDA; and Windows in
// general).
//
// Every cold layer byte range within the scratch file is reserved up front
// from its size alone (sizeOf, cheap metadata -- no dequant, no disk I/O), so
// the file can be given its final length and mapped once at construction.
// The actual pack (potentially a large dequantize/requantize pass reading a
// good chunk of the mmap-ed checkpoint) and the WriteAt that stages a layer
// bytes into the file only happen on that layer first real use, via
// ensureStaged, called from ReadLayer and MapLayer.
//
// This laziness matters for exactly the scenario DynamicResidency exists
// for: a model loaded at a small VRAM floor and parked (never decoded) must
// not pay the pack cost of every one of its cold layers just because it was
// loaded -- see coder model switcher, which loads every configured profile
// at its floor on startup. Before this, every cold layer was packed and
// written here unconditionally in one synchronous loop at construction,
// which, for a model with dozens of cold layers, meant touching nearly the
// whole checkpoint file and re-dequantizing/repacking it on every single
// load, active or not.
type layerFile struct {
	f *os.File
	// readers are extra read-only handles on the same file: on Windows reads through
	// one handle serialise in the OS cache (~8.5 GB/s) while separate handles scale
	// (~18 GB/s with 8), so a layer read is split across them.
	readers []*os.File
	mapping *fileMapping // the whole file, mapped once its final size is known

	// whole is a read-only view of the entire scratch file, built once the
	// file has been given its final length. Copying out of a mapping runs at
	// ~30 GB/s where ReadAt tops out near 8.5 GB/s.
	whole      []byte
	unmapWhole func()
	fileSize   int64
	path       string

	// persistKey, when set, keeps the file and a sidecar across close() (see
	// newLayerFilePersistent).
	persistKey  string
	numResident int

	pack func(layer int) ([]byte, error)

	layerMu []sync.Mutex // one per layer: guards that layer's staging, see ensureStaged
	closeMu sync.RWMutex // held (read) while staging; close() takes it for write

	offs   []int64 // per layer; -1 for a layer with nothing to stage (size 0)
	sizes  []int64 // per layer; reserved size, known before staging
	staged []bool  // per layer; whether pack+WriteAt has actually happened yet
	max    int64
}

func newLayerFile(path string, numLayers, numResident int, sizeOf func(layer int) int64, pack func(layer int) ([]byte, error)) (*layerFile, error) {
	return newLayerFilePersistent(path, "", numLayers, numResident, sizeOf, pack)
}

// newLayerFilePersistent is newLayerFile with an optional persistence key. With a
// non-empty key the file survives close() together with a sidecar listing which
// layers are staged, and a later open with the same key and layer sizes adopts
// both instead of truncating: the packed bytes are reused, not recomputed.
func newLayerFilePersistent(path, persistKey string, numLayers, numResident int, sizeOf func(layer int) int64, pack func(layer int) ([]byte, error)) (*layerFile, error) {
	numResident = max(numResident, 0)
	const readerThreads = 8
	const mapAlign = 64 << 10
	if path == "" || pack == nil || sizeOf == nil {
		return nil, fmt.Errorf("cold store: file streaming needs a path, a size func and a pack func")
	}
	lf := &layerFile{
		path: path, pack: pack, persistKey: persistKey, numResident: numResident,
		offs:    make([]int64, numLayers),
		sizes:   make([]int64, numLayers),
		staged:  make([]bool, numLayers),
		layerMu: make([]sync.Mutex, numLayers),
	}
	for i := range lf.offs {
		lf.offs[i] = -1
	}

	var cur int64
	for i := numResident; i < numLayers; i++ {
		sz := sizeOf(i)
		if sz <= 0 {
			continue
		}
		cur = (cur + mapAlign - 1) &^ (mapAlign - 1)
		lf.offs[i], lf.sizes[i] = cur, sz
		cur += sz
		if sz > lf.max {
			lf.max = sz
		}
	}
	lf.fileSize = cur

	flags := os.O_RDWR | os.O_CREATE | os.O_TRUNC
	if persistKey != "" {
		if staged, ok := readLayerMeta(path, persistKey, numResident, lf.sizes); ok {
			if st, err := os.Stat(path); err == nil && st.Size() == lf.fileSize {
				flags = os.O_RDWR | os.O_CREATE
				copy(lf.staged, staged)
			}
		}
		// A file that is about to be written is not trustworthy until close()
		// writes its sidecar again.
		_ = os.Remove(path + ".meta")
	}
	f, err := os.OpenFile(path, flags, 0o600) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, fmt.Errorf("cold store: create %s: %w", path, err)
	}
	lf.f = f

	if lf.fileSize > 0 {
		if err := f.Truncate(lf.fileSize); err != nil {
			lf.close()
			return nil, fmt.Errorf("cold store: reserve %d B for %s: %w", lf.fileSize, path, err)
		}
		if m, merr := newFileMapping(f); merr == nil {
			if v, un, verr := m.view(0, lf.fileSize); verr == nil {
				lf.mapping, lf.whole, lf.unmapWhole = m, v, un
			} else {
				m.close()
			}
		}
	}
	for i := 0; i < readerThreads; i++ {
		rf, oerr := os.Open(path) // #nosec G304 -- the caller names the file
		if oerr != nil {
			break
		}
		lf.readers = append(lf.readers, rf)
	}
	return lf, nil
}

// ensureStaged packs layer and writes its bytes into its already-reserved
// range in the scratch file, if that has not happened yet. A no-op for a
// layer with nothing to stage (offs[layer] == -1) or one already staged.
// Safe for concurrent callers; each layer is packed and written at most once.
func (lf *layerFile) ensureStaged(layer int) error {
	if layer < 0 || layer >= len(lf.offs) || lf.offs[layer] < 0 {
		return nil
	}
	// A per-layer lock, not one for the whole file: layers are independent, and
	// a single lock made every pack run strictly one after another, so a whole
	// model was staged at the speed of one CPU thread (~0.45 GB/s measured)
	// however many cores were idle. closeMu only keeps close() from pulling the
	// file out from under a stager that is mid-write.
	lf.layerMu[layer].Lock()
	defer lf.layerMu[layer].Unlock()
	if lf.staged[layer] {
		return nil
	}
	lf.closeMu.RLock()
	defer lf.closeMu.RUnlock()
	if lf.f == nil {
		return fmt.Errorf("cold store: layer %d: store is closed", layer)
	}
	blob, err := lf.pack(layer)
	if err != nil {
		return fmt.Errorf("cold store: pack layer %d: %w", layer, err)
	}
	want := lf.sizes[layer]
	if int64(len(blob)) != want {
		return fmt.Errorf("cold store: layer %d packed %d B, reserved %d B", layer, len(blob), want)
	}
	if _, werr := lf.f.WriteAt(blob, lf.offs[layer]); werr != nil {
		return fmt.Errorf("cold store: write layer %d: %w", layer, werr)
	}
	lf.staged[layer] = true
	return nil
}

func (lf *layerFile) close() {
	if lf == nil {
		return
	}
	lf.closeMu.Lock()
	defer lf.closeMu.Unlock()
	if lf.f == nil {
		return
	}
	if lf.unmapWhole != nil {
		lf.unmapWhole()
		lf.unmapWhole, lf.whole = nil, nil
	}
	if lf.mapping != nil {
		lf.mapping.close()
		lf.mapping = nil
	}
	for _, r := range lf.readers {
		_ = r.Close()
	}
	if lf.persistKey != "" {
		_ = lf.f.Sync()
	}
	_ = lf.f.Close()
	if lf.persistKey != "" {
		lf.persist()
	} else {
		_ = os.Remove(lf.path)
	}
	lf.f = nil
}

func (cs *ColdStore) Streamable() bool { return cs != nil && cs.lf != nil }

func (cs *ColdStore) MaxLayerBytes() int64 {
	if !cs.Streamable() {
		return 0
	}
	return cs.lf.max
}

func (cs *ColdStore) ReadLayer(layer int, dst []byte) (int, error) {
	if !cs.Streamable() || layer < 0 || layer >= len(cs.lf.offs) {
		return 0, fmt.Errorf("cold store: layer %d not staged", layer)
	}
	if err := cs.lf.ensureStaged(layer); err != nil {
		return 0, err
	}
	if cs.lf.offs[layer] < 0 {
		return 0, fmt.Errorf("cold store: layer %d not staged", layer)
	}
	n := cs.lf.sizes[layer]
	if int64(len(dst)) < n {
		return 0, fmt.Errorf("cold store: layer %d needs %d B, scratch is %d B", layer, n, len(dst))
	}
	if err := cs.lf.readParallel(dst[:n], cs.lf.offs[layer]); err != nil {
		return 0, fmt.Errorf("cold store: read layer %d: %w", layer, err)
	}
	return int(n), nil
}

func (lf *layerFile) readParallel(dst []byte, off int64) error {
	n := int64(len(dst))
	if lf.whole != nil {
		copyParallel(dst, lf.whole[off:off+n])
		return nil
	}
	if n < 8<<20 || len(lf.readers) == 0 {
		_, err := lf.f.ReadAt(dst, off)
		return err
	}
	chunk := (n/int64(len(lf.readers)) + 4095) &^ 4095
	errs := make(chan error, len(lf.readers))
	started := 0
	for lo := int64(0); lo < n; lo += chunk {
		hi := lo + chunk
		if hi > n {
			hi = n
		}
		h := lf.readers[started]
		started++
		go func(h *os.File, lo, hi int64) {
			_, err := h.ReadAt(dst[lo:hi], off+lo)
			errs <- err
		}(h, lo, hi)
	}
	var first error
	for i := 0; i < started; i++ {
		if err := <-errs; err != nil && first == nil {
			first = err
		}
	}
	return first
}

func (cs *ColdStore) MapLayer(layer int) ([]byte, func(), error) {
	if !cs.Streamable() || layer < 0 || layer >= len(cs.lf.offs) {
		return nil, nil, fmt.Errorf("cold store: layer %d not staged", layer)
	}
	if err := cs.lf.ensureStaged(layer); err != nil {
		return nil, nil, err
	}
	if cs.lf.offs[layer] < 0 {
		return nil, nil, fmt.Errorf("cold store: layer %d not staged", layer)
	}
	if cs.lf.mapping == nil {
		m, err := newFileMapping(cs.lf.f)
		if err != nil {
			return nil, nil, err
		}
		cs.lf.mapping = m
	}
	return cs.lf.mapping.view(cs.lf.offs[layer], cs.lf.sizes[layer])
}

func copyParallel(dst, src []byte) {
	const threads = 4
	n := len(src)
	if n < 8<<20 {
		copy(dst, src)
		return
	}
	chunk := (n/threads + 4095) &^ 4095
	var wg sync.WaitGroup
	for lo := 0; lo < n; lo += chunk {
		hi := lo + chunk
		if hi > n {
			hi = n
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			copy(dst[lo:hi], src[lo:hi])
		}(lo, hi)
	}
	wg.Wait()
}

// StageLayers packs and stages layers [from, to) into the scratch file with
// `workers` goroutines, in layer order, so a later ReadLayer finds each layer
// already staged instead of packing it itself. It returns the first error
// (remaining layers are skipped) or ctx's error if cancelled. A no-op for a
// store that is not file-backed.
//
// Promotion reads layers in order and used to stage each one on demand, one at
// a time; staging ahead, in parallel, is what turns a promotion bound by one
// CPU thread into one bound by the disk or the PCIe link.
func (cs *ColdStore) StageLayers(ctx context.Context, from, to, workers int) error {
	if !cs.Streamable() {
		return nil
	}
	if workers < 1 {
		workers = 1
	}
	if to > len(cs.lf.offs) {
		to = len(cs.lf.offs)
	}
	if from < 0 {
		from = 0
	}
	next := int64(from)
	var (
		wg       sync.WaitGroup
		errOnce  sync.Once
		firstErr error
	)
	fail := func(err error) { errOnce.Do(func() { firstErr = err }) }
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				if ctx.Err() != nil {
					fail(ctx.Err())
					return
				}
				l := int(atomic.AddInt64(&next, 1) - 1)
				if l >= to {
					return
				}
				if err := cs.lf.ensureStaged(l); err != nil {
					fail(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	return firstErr
}
