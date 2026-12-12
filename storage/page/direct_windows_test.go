//go:build windows

package page

import (
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenDirect(t *testing.T) {
	t.Run("reads a page file unbuffered", func(t *testing.T) {
		path, pb := writeTriples(t)
		f, err := OpenDirect(path + ".pages")
		require.NoError(t, err)
		defer f.Close()
		buf := AlignedBuf(pb)
		n, err := f.ReadAt(buf, 0)
		require.NoError(t, err)
		require.Equal(t, pb, n)
		rec, ok := Record(buf, 0)
		require.True(t, ok)
		assert.Equal(t, []byte{0, 1, 2}, rec)
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		_, err := OpenDirect(filepath.Join(t.TempDir(), "missing"))
		assert.Error(t, err)
	})
}

func TestAlignedBuf(t *testing.T) {
	t.Run("is as long as asked for", func(t *testing.T) {
		assert.Len(t, AlignedBuf(8192), 8192)
	})

	t.Run("starts on a 4 KiB boundary, as unbuffered reads need", func(t *testing.T) {
		for _, n := range []int{1, 4096, 8192, 65536} {
			b := AlignedBuf(n)
			require.Zerof(t, uintptr(unsafe.Pointer(&b[0]))&4095, "length %d", n)
		}
	})
}
