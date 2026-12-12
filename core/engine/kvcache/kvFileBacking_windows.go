//go:build windows

package kvcache

import (
	"errors"

	"github.com/siherrmann/gpuer/backend"
)

// KVFileBacking maps a KV pool from a file into GPU-visible memory
// (mmap + no-copy device buffer). Neither exists on Windows, so this is an
// API-compatible stub whose constructor always fails: callers already treat a
// failed constructor as "keep the KV cache in device memory".
type KVFileBacking struct{}

var errKVFileBackingUnsupported = errors.New("kvcache: file-backed KV is not supported on windows")

func NewKVFileBacking(driver backend.GPUDriver, path string, bytes int64) (*KVFileBacking, error) {
	return nil, errKVFileBackingUnsupported
}

func (k *KVFileBacking) Buffer() backend.DevicePtr { return nil }
func (k *KVFileBacking) Bytes() int64              { return 0 }
func (k *KVFileBacking) Zero()                     {}
func (k *KVFileBacking) Prefetch(off, n int64)     {}
func (k *KVFileBacking) Close()                    {}

// AvailableBytesFor reports no space on Windows, where there is no
// file-backed KV pool.
func AvailableBytesFor(dir string) int64 { return 0 }
