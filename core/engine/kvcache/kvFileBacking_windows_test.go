//go:build windows

package kvcache

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestNewKVFileBacking(t *testing.T) {
	path := filepath.Join(t.TempDir(), "kv.bin")

	t.Run("always fails so callers keep the KV cache in device memory", func(t *testing.T) {
		fb, err := NewKVFileBacking(newCPUDriver(t), path, 4096)
		assert.ErrorIs(t, err, errKVFileBackingUnsupported)
		assert.Nil(t, fb)
	})

	t.Run("fails for a nil driver and a non-positive size too", func(t *testing.T) {
		fb, err := NewKVFileBacking(nil, path, 0)
		assert.ErrorIs(t, err, errKVFileBackingUnsupported)
		assert.Nil(t, fb)
	})

	t.Run("never creates the scratch file", func(t *testing.T) {
		_, _ = NewKVFileBacking(newCPUDriver(t), path, 4096)
		assert.NoFileExists(t, path)
	})
}

func TestKVFileBacking_Buffer(t *testing.T) {
	t.Run("there is no device buffer", func(t *testing.T) {
		var fb *KVFileBacking
		assert.Nil(t, fb.Buffer())
		assert.Nil(t, (&KVFileBacking{}).Buffer())
	})
}

func TestKVFileBacking_Bytes(t *testing.T) {
	t.Run("no bytes are mapped", func(t *testing.T) {
		var fb *KVFileBacking
		assert.Zero(t, fb.Bytes())
		assert.Zero(t, (&KVFileBacking{}).Bytes())
	})
}

func TestKVFileBacking_Zero(t *testing.T) {
	t.Run("is a no-op on every receiver", func(t *testing.T) {
		var fb *KVFileBacking
		assert.NotPanics(t, fb.Zero)
		assert.NotPanics(t, (&KVFileBacking{}).Zero)
	})
}

func TestKVFileBacking_Prefetch(t *testing.T) {
	t.Run("is a no-op for any range", func(t *testing.T) {
		var fb *KVFileBacking
		for _, r := range [][2]int64{{0, 0}, {0, 4096}, {-1, 10}, {1 << 40, 1}} {
			assert.NotPanics(t, func() { fb.Prefetch(r[0], r[1]) })
			assert.NotPanics(t, func() { (&KVFileBacking{}).Prefetch(r[0], r[1]) })
		}
	})
}

func TestKVFileBacking_Close(t *testing.T) {
	t.Run("is a no-op and may be repeated", func(t *testing.T) {
		var fb *KVFileBacking
		assert.NotPanics(t, fb.Close)
		k := &KVFileBacking{}
		assert.NotPanics(t, k.Close)
		assert.NotPanics(t, k.Close)
	})
}

func TestAvailableBytesFor(t *testing.T) {
	t.Run("free space is not reportable on Windows", func(t *testing.T) {
		assert.Zero(t, AvailableBytesFor(t.TempDir()))
		assert.Zero(t, AvailableBytesFor(`C:\no\such\directory`))
		assert.Zero(t, AvailableBytesFor(""))
	})
}
