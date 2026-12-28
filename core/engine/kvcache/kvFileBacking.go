package kvcache

import (
	"fmt"
	"os"
	"path/filepath"
	"syscall"

	"github.com/siherrmann/gpuer/backend"
)

// pageSize is the vm page size used to align zero-copy host allocations.
// newBufferWithBytesNoCopy requires both the pointer and length to be a
// multiple of it. 16 KiB on Apple Silicon, 4 KiB on Windows and x86 Linux.
var pageSize = int64(syscall.Getpagesize())

// alignUp rounds n up to a multiple of the power of two a.
func alignUp(n, a int64) int64 { return (n + a - 1) &^ (a - 1) }

// KVFileBacking backs a KV cache pool with a shared mapping of a scratch file
// instead of device memory, handed to the driver as a backend.HostMapper range
// so the kernels address the file's pages directly.
//
// This exists to remove the KV budget as the ceiling on context length. The
// budget (llm.ResolveContextSlots, default 2 GiB) is what caps context on a
// small machine: the cache is sized slots * layers * kvHeads * headDim * 2 and
// must fit alongside the weights. Backed by a file, the ceiling becomes disk.
//
// It is a CAPACITY mechanism, not a speed one, and on a model that already fits
// it will be slower: on unified memory clean pages can be dropped under
// pressure and re-faulted, and a fault taken by the GPU stalls the dispatch that
// took it; a discrete GPU registers the mapping (which keeps it resident) and
// reads and writes it across the bus. Enable it when the context you need does
// not otherwise fit.
//
// The mapping is writable and shared, unlike ColdStore's read-only weight
// mappings: KV is written every token, and those writes have to be backed by
// the file rather than by copy-on-write anonymous memory, which would defeat
// the purpose. mapShared and unmapShared are the per-system halves.
type KVFileBacking struct {
	file   *os.File
	region []byte
	buf    backend.DevicePtr
	mapper backend.HostMapper
	path   string
	bytes  int64
	// fresh is true until the first Zero. A file extended by Truncate reads as
	// zeros already, so zeroing it explicitly would write out the whole cache —
	// tens of gigabytes at a 128k context — to accomplish nothing. Only a
	// REUSED backing actually needs clearing.
	fresh bool
}

// SupportsKVFile reports whether driver can work on a mapped file: it has to address host memory in place.
func SupportsKVFile(driver backend.GPUDriver) bool {
	_, ok := driver.(backend.HostMapper)
	return ok
}

// NewKVFileBacking maps bytes bytes of a file as the KV pool, for a context
// that does not fit in memory. The driver has to be a backend.HostMapper; any
// other driver is an error.
func NewKVFileBacking(driver backend.GPUDriver, path string, bytes int64) (*KVFileBacking, error) {
	hm, ok := driver.(backend.HostMapper)
	if !ok {
		return nil, fmt.Errorf("kv file backing: the %T driver cannot map host memory", driver)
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

	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0o600) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, fmt.Errorf("kv file backing: create %s: %w", path, err)
	}
	if err := f.Truncate(mapped); err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("kv file backing: truncate %s to %d: %w", path, mapped, err)
	}
	m, err := mapShared(f, mapped)
	if err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("kv file backing: map %s: %w", path, err)
	}
	buf, err := hm.MapHost(m)
	if err != nil {
		_ = unmapShared(m)
		_ = f.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("kv file backing: wrap %s: %w", path, err)
	}
	return &KVFileBacking{file: f, region: m, buf: buf, mapper: hm, path: path, bytes: mapped, fresh: true}, nil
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
	if end > int64(len(k.region)) || end < off {
		end = int64(len(k.region))
	}
	_ = madviseWillNeed(k.region[off:end])
}

// Close gives the device view back, unmaps the region and removes the file.
// The view goes first: the driver must not hold pages that are unmapped.
func (k *KVFileBacking) Close() {
	if k == nil {
		return
	}
	if k.buf != nil {
		_ = k.unmapDevice()
	}
	if len(k.region) > 0 {
		_ = unmapShared(k.region)
		k.region = nil
	}
	if k.file != nil {
		_ = k.file.Close()
		_ = os.Remove(k.path)
		k.file = nil
	}
}

// unmapDevice gives the device view back and clears it, so Close is safe to
// call twice.
func (k *KVFileBacking) unmapDevice() error {
	buf := k.buf
	k.buf = nil
	if buf == nil || k.mapper == nil {
		return nil
	}
	return k.mapper.UnmapHost(buf)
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
