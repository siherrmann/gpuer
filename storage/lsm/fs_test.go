package lsm

import (
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// bothFS runs fn against the real file system and against MemFS, so the two
// agree on everything the package relies on.
func bothFS(t *testing.T, fn func(t *testing.T, fsys FS, dir string)) {
	t.Helper()
	t.Run("OSFS", func(t *testing.T) { fn(t, OSFS{}, t.TempDir()) })
	t.Run("MemFS", func(t *testing.T) {
		fsys := NewMemFS()
		require.NoError(t, fsys.MkdirAll("/d"))
		fn(t, fsys, "/d")
	})
}

func TestOsFile_Size(t *testing.T) {
	t.Run("is the length written so far", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f")
		f, err := OSFS{}.Create(p)
		require.NoError(t, err)
		defer f.Close()
		n, err := f.Size()
		require.NoError(t, err)
		assert.Zero(t, n)
		_, err = f.Write([]byte("hello"))
		require.NoError(t, err)
		n, err = f.Size()
		require.NoError(t, err)
		assert.Equal(t, int64(5), n)
	})
}

func TestOSFS_MkdirAll(t *testing.T) {
	t.Run("creates the whole path", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "a", "b", "c")
		require.NoError(t, OSFS{}.MkdirAll(dir))
		assert.DirExists(t, dir)
	})

	t.Run("a directory that exists is no error", func(t *testing.T) {
		dir := t.TempDir()
		assert.NoError(t, OSFS{}.MkdirAll(dir))
	})
}

func TestOSFS_Create(t *testing.T) {
	t.Run("creates a file for writing and reading", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f")
		f, err := OSFS{}.Create(p)
		require.NoError(t, err)
		_, err = f.Write([]byte("abc"))
		require.NoError(t, err)
		b := make([]byte, 3)
		_, err = f.ReadAt(b, 0)
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), b)
		require.NoError(t, f.Close())
	})

	t.Run("truncates a file that is there", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f")
		require.NoError(t, os.WriteFile(p, []byte("old content"), 0o644))
		f, err := OSFS{}.Create(p)
		require.NoError(t, err)
		defer f.Close()
		n, err := f.Size()
		require.NoError(t, err)
		assert.Zero(t, n)
	})

	t.Run("reports a path it cannot create", func(t *testing.T) {
		_, err := OSFS{}.Create(filepath.Join(t.TempDir(), "no", "such", "f"))
		assert.Error(t, err)
	})
}

func TestOSFS_CreateExcl(t *testing.T) {
	t.Run("creates a file that is not there", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f")
		f, err := OSFS{}.CreateExcl(p)
		require.NoError(t, err)
		require.NoError(t, f.Close())
		assert.FileExists(t, p)
	})

	t.Run("refuses a file that is there", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f")
		require.NoError(t, os.WriteFile(p, nil, 0o644))
		_, err := OSFS{}.CreateExcl(p)
		assert.ErrorIs(t, err, fs.ErrExist)
	})
}

func TestOSFS_Open(t *testing.T) {
	t.Run("opens a file read-only", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f")
		require.NoError(t, os.WriteFile(p, []byte("abc"), 0o644))
		f, err := OSFS{}.Open(p)
		require.NoError(t, err)
		defer f.Close()
		b, err := io.ReadAll(f)
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), b)
		_, err = f.Write([]byte("x"))
		assert.Error(t, err)
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		_, err := OSFS{}.Open(filepath.Join(t.TempDir(), "missing"))
		assert.ErrorIs(t, err, fs.ErrNotExist)
	})
}

func TestOSFS_Rename(t *testing.T) {
	t.Run("moves the file", func(t *testing.T) {
		dir := t.TempDir()
		a, b := filepath.Join(dir, "a"), filepath.Join(dir, "b")
		require.NoError(t, os.WriteFile(a, []byte("x"), 0o644))
		require.NoError(t, OSFS{}.Rename(a, b))
		assert.NoFileExists(t, a)
		assert.FileExists(t, b)
	})

	t.Run("replaces what is at the destination", func(t *testing.T) {
		dir := t.TempDir()
		a, b := filepath.Join(dir, "a"), filepath.Join(dir, "b")
		require.NoError(t, os.WriteFile(a, []byte("new"), 0o644))
		require.NoError(t, os.WriteFile(b, []byte("old"), 0o644))
		require.NoError(t, OSFS{}.Rename(a, b))
		got, err := os.ReadFile(b)
		require.NoError(t, err)
		assert.Equal(t, []byte("new"), got)
	})
}

func TestOSFS_Remove(t *testing.T) {
	t.Run("deletes a file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f")
		require.NoError(t, os.WriteFile(p, nil, 0o644))
		require.NoError(t, OSFS{}.Remove(p))
		assert.NoFileExists(t, p)
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		assert.Error(t, OSFS{}.Remove(filepath.Join(t.TempDir(), "missing")))
	})
}

func TestOSFS_RemoveAll(t *testing.T) {
	t.Run("deletes a directory and everything below it", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "a")
		require.NoError(t, os.MkdirAll(filepath.Join(dir, "b"), 0o755))
		require.NoError(t, os.WriteFile(filepath.Join(dir, "b", "f"), nil, 0o644))
		require.NoError(t, OSFS{}.RemoveAll(dir))
		assert.NoDirExists(t, dir)
	})

	t.Run("a path that is not there is no error", func(t *testing.T) {
		assert.NoError(t, OSFS{}.RemoveAll(filepath.Join(t.TempDir(), "missing")))
	})
}

func TestOSFS_ReadDir(t *testing.T) {
	t.Run("lists the entries sorted by name", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "b"), nil, 0o644))
		require.NoError(t, os.WriteFile(filepath.Join(dir, "a"), nil, 0o644))
		require.NoError(t, os.Mkdir(filepath.Join(dir, "c"), 0o755))
		es, err := OSFS{}.ReadDir(dir)
		require.NoError(t, err)
		assert.Equal(t, []DirEntry{{"a", false}, {"b", false}, {"c", true}}, es)
	})

	t.Run("reports a directory that is not there", func(t *testing.T) {
		_, err := OSFS{}.ReadDir(filepath.Join(t.TempDir(), "missing"))
		assert.Error(t, err)
	})
}

func TestOSFS_SyncFile(t *testing.T) {
	t.Run("syncs a file by name", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f")
		require.NoError(t, os.WriteFile(p, []byte("x"), 0o644))
		assert.NoError(t, OSFS{}.SyncFile(p))
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		assert.Error(t, OSFS{}.SyncFile(filepath.Join(t.TempDir(), "missing")))
	})
}

func TestOSFS_SyncDir(t *testing.T) {
	t.Run("makes the directory entries durable", func(t *testing.T) {
		assert.NoError(t, OSFS{}.SyncDir(t.TempDir()))
	})
}

func TestJoin(t *testing.T) {
	t.Run("joins path elements", func(t *testing.T) {
		assert.Equal(t, filepath.Join("a", "b", "c"), join("a", "b", "c"))
	})
}

func TestReadFile(t *testing.T) {
	bothFS(t, func(t *testing.T, fsys FS, dir string) {
		t.Run("reads the whole file", func(t *testing.T) {
			p := join(dir, "f")
			require.NoError(t, WriteFileSync(fsys, p, []byte("hello")))
			b, err := ReadFile(fsys, p)
			require.NoError(t, err)
			assert.Equal(t, []byte("hello"), b)
		})

		t.Run("an empty file reads as nothing", func(t *testing.T) {
			p := join(dir, "empty")
			require.NoError(t, WriteFileSync(fsys, p, nil))
			b, err := ReadFile(fsys, p)
			require.NoError(t, err)
			assert.Empty(t, b)
		})

		t.Run("reports a file that is not there", func(t *testing.T) {
			_, err := ReadFile(fsys, join(dir, "missing"))
			assert.Error(t, err)
		})
	})
}

func TestWriteFileSync(t *testing.T) {
	bothFS(t, func(t *testing.T, fsys FS, dir string) {
		t.Run("writes and syncs the data", func(t *testing.T) {
			p := join(dir, "f")
			require.NoError(t, WriteFileSync(fsys, p, []byte("abc")))
			b, err := ReadFile(fsys, p)
			require.NoError(t, err)
			assert.Equal(t, []byte("abc"), b)
		})

		t.Run("truncates a file that is there", func(t *testing.T) {
			p := join(dir, "f2")
			require.NoError(t, WriteFileSync(fsys, p, []byte("a long old content")))
			require.NoError(t, WriteFileSync(fsys, p, []byte("new")))
			b, err := ReadFile(fsys, p)
			require.NoError(t, err)
			assert.Equal(t, []byte("new"), b)
		})

		t.Run("reports a path it cannot create", func(t *testing.T) {
			assert.Error(t, WriteFileSync(fsys, join(dir, "no", "such", "f"), nil))
		})
	})
}
