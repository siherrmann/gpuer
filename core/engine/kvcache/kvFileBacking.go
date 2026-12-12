//go:build !windows

package kvcache

import (
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
)

// KVFileBacking backs a KV cache pool with an mmap'd scratch file instead of
// device memory, wrapping the mapping zero-copy so the GPU addresses the file's
// pages directly.
//
// This exists to remove the KV budget as the ceiling on context length. The
// budget (llm.ResolveContextSlots, default 2 GiB) is what caps context on a
// small machine: the cache is sized slots * layers * kvHeads * headDim * 2 and
// must fit alongside the weights. Backed by a file, the resident footprint
// becomes whatever the OS chooses to keep in the page cache, and the ceiling
// becomes disk.
//
// It is a CAPACITY mechanism, not a speed one, and on a model that already fits
// it will be slower: clean pages can be dropped under pressure and re-faulted,
// and a fault taken by the GPU stalls the dispatch that took it. Enable it when
// the context you need does not otherwise fit.
//
// Apple Silicon makes this unusually cheap. There is no host/device copy to
// arrange — the same physical pages are mapped once and read by both — so the
// whole mechanism is mmap plus AllocNoCopy, the same two calls ColdStore
// already uses for cold weights.
//
// PROT_WRITE, unlike ColdStore's read-only weight mappings: KV is written every
// token. MAP_SHARED so those writes are backed by the file rather than by
// copy-on-write anonymous memory, which would defeat the purpose.
type KVFileBacking struct {
	file   *os.File
	region []byte
	buf    backend.DevicePtr
	driver backend.GPUDriver
	path   string
	bytes  int64
	// fresh is true until the first Zero. A file created by Truncate reads as
	// zeros already (it is sparse), so zeroing it explicitly would write out
	// the whole cache — tens of gigabytes at a 128k context — to accomplish
	// nothing. Only a REUSED backing actually needs clearing.
	fresh bool
}

// NewKVFileBacking maps bytes bytes of a file as the KV pool, for a context
// that does not fit in memory. The driver has to be able to allocate over
// host memory without copying it; any other driver is an error.
func NewKVFileBacking(driver backend.GPUDriver, path string, bytes int64) (*KVFileBacking, error) {
	nc, ok := driver.(noCopyAllocator)
	if !ok {
		return nil, fmt.Errorf("kv file backing: the %T driver cannot map host memory without a copy", driver)
	}
	if bytes <= 0 {
		return nil, fmt.Errorf("kv file backing: non-positive size %d", bytes)
	}
	mapped := alignUp(bytes, pageSize)

	if avail, err := availableBytes(filepath.Dir(path)); err == nil && avail > 0 {
		need := mapped + mapped/20
		if need > avail {
			return nil, fmt.Errorf(
				"kv file backing: KV cache needs %.2f GB on %s but only %.2f GB is free; "+
					"lower --context-length, or use --kv-quant q8_0 (~3.5x smaller)",
				float64(mapped)/1e9, filepath.Dir(path), float64(avail)/1e9)
		}
	}

	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return nil, fmt.Errorf("kv file backing: create %s: %w", path, err)
	}
	if err := f.Truncate(mapped); err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("kv file backing: truncate %s to %d: %w", path, mapped, err)
	}
	m, err := syscall.Mmap(int(f.Fd()), 0, int(mapped),
		syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
	if err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("kv file backing: mmap %s: %w", path, err)
	}
	buf, err := nc.AllocNoCopy(unsafe.Pointer(&m[0]), mapped)
	if err != nil {
		_ = syscall.Munmap(m)
		_ = f.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("kv file backing: wrap %s: %w", path, err)
	}
	return &KVFileBacking{file: f, region: m, buf: buf, driver: driver, path: path, bytes: mapped, fresh: true}, nil
}

// Buffer is the device buffer over the mapped file, nil for a nil backing.
func (k *KVFileBacking) Buffer() backend.DevicePtr {
	if k == nil {
		return nil
	}
	return k.buf
}

// Bytes is the size of the mapped region.
func (k *KVFileBacking) Bytes() int64 {
	if k == nil {
		return 0
	}
	return k.bytes
}

// Zero clears the whole mapped region, so a new conversation starts from an
// empty cache.
func (k *KVFileBacking) Zero() {
	if k == nil || len(k.region) == 0 {
		return
	}
	if k.fresh {
		k.fresh = false
		return
	}
	clear(k.region)
}

// Prefetch asks the kernel to read n bytes of the region at off in.
func (k *KVFileBacking) Prefetch(off, n int64) {
	if k == nil || len(k.region) == 0 || n <= 0 || off < 0 || off >= int64(len(k.region)) {
		return
	}
	end := off + n
	if end > int64(len(k.region)) {
		end = int64(len(k.region))
	}
	_ = madviseWillNeed(k.region[off:end])
}

// Close frees the device buffer, unmaps the region and removes the file.
func (k *KVFileBacking) Close() {
	if k == nil {
		return
	}
	if k.buf != nil {
		_ = k.driverFree()
	}
	if len(k.region) > 0 {
		_ = syscall.Munmap(k.region)
		k.region = nil
	}
	if k.file != nil {
		_ = k.file.Close()
		_ = os.Remove(k.path)
		k.file = nil
	}
}

// driverFree gives the device buffer back and clears it, so Close is safe to
// call twice.
func (k *KVFileBacking) driverFree() error {
	buf := k.buf
	k.buf = nil
	if buf == nil || k.driver == nil {
		return nil
	}
	return k.driver.Free(buf)
}

// AvailableBytesFor is the free space of the file system holding dir, zero
// when it cannot be read.
func AvailableBytesFor(dir string) int64 {
	n, err := availableBytes(dir)
	if err != nil || n < 0 {
		return 0
	}
	return n
}
