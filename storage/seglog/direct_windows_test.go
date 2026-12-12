//go:build windows

package seglog

import (
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenDirect(t *testing.T) {
	t.Run("opens a segment for unbuffered reads", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, []byte("payload"))
		require.NoError(t, err)
		f, err := openDirect(filepath.Join(l.dir, segName(loc.Seg)))
		require.NoError(t, err)
		defer f.Close()
		buf := alignedBuf(PageSize)
		n, err := f.ReadAt(buf, 0)
		require.NoError(t, err)
		require.Equal(t, PageSize, n)
		got, _, err := decode(buf, loc)
		require.NoError(t, err)
		assert.Equal(t, []byte("payload"), got)
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		_, err := openDirect(filepath.Join(t.TempDir(), "missing"))
		assert.Error(t, err)
	})
}

func TestAlignedBuf(t *testing.T) {
	t.Run("is as long as asked for", func(t *testing.T) {
		assert.Len(t, alignedBuf(2*PageSize), 2*PageSize)
	})

	t.Run("starts on a page boundary, as FILE_FLAG_NO_BUFFERING needs", func(t *testing.T) {
		for _, n := range []int{PageSize, 2 * PageSize, 16 * PageSize} {
			b := alignedBuf(n)
			require.Zerof(t, uintptr(unsafe.Pointer(&b[0]))&(PageSize-1), "length %d", n)
		}
	})
}
