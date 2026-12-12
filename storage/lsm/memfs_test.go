package lsm

import (
	"io"
	"io/fs"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// memWith is a MemFS holding /d/f with the given content, durable.
func memWith(t *testing.T, content string) *MemFS {
	t.Helper()
	m := NewMemFS()
	require.NoError(t, m.MkdirAll("/d"))
	require.NoError(t, WriteFileSync(m, "/d/f", []byte(content)))
	require.NoError(t, m.SyncDir("/d"))
	require.NoError(t, m.SyncDir("/"))
	return m
}

func TestNewMemFS(t *testing.T) {
	t.Run("the root exists and is durable", func(t *testing.T) {
		m := NewMemFS()
		es, err := m.ReadDir("/")
		require.NoError(t, err)
		assert.Empty(t, es)
		m.Crash()
		es, err = m.ReadDir("/")
		require.NoError(t, err)
		assert.Empty(t, es)
	})
}

func TestSplit(t *testing.T) {
	t.Run("splits a slash path", func(t *testing.T) {
		assert.Equal(t, []string{"a", "b"}, split("/a/b"))
	})

	t.Run("normalises a relative path and a backslash one", func(t *testing.T) {
		assert.Equal(t, []string{"a", "b"}, split("a/b"))
		assert.Equal(t, []string{"a", "b"}, split(`a\b`))
		assert.Equal(t, []string{"a", "b"}, split("/a/./c/../b"))
	})

	t.Run("the root is no element", func(t *testing.T) {
		assert.Empty(t, split("/"))
		assert.Empty(t, split(""))
	})
}

func TestMemFS_walk(t *testing.T) {
	m := memWith(t, "x")

	t.Run("finds a node of the tree", func(t *testing.T) {
		n, err := m.walk(split("/d/f"))
		require.NoError(t, err)
		assert.False(t, n.dir)
	})

	t.Run("reports a path that is not there", func(t *testing.T) {
		_, err := m.walk(split("/d/missing"))
		assert.ErrorIs(t, err, fs.ErrNotExist)
	})

	t.Run("refuses to walk through a file", func(t *testing.T) {
		_, err := m.walk(split("/d/f/deeper"))
		assert.ErrorIs(t, err, fs.ErrInvalid)
	})
}

func TestMemFS_parent(t *testing.T) {
	m := memWith(t, "x")

	t.Run("is the directory and the name of the last element", func(t *testing.T) {
		d, name, err := m.parent("/d/f")
		require.NoError(t, err)
		assert.True(t, d.dir)
		assert.Equal(t, "f", name)
	})

	t.Run("the root has no parent", func(t *testing.T) {
		_, _, err := m.parent("/")
		assert.ErrorIs(t, err, fs.ErrInvalid)
	})

	t.Run("reports a directory that is not there", func(t *testing.T) {
		_, _, err := m.parent("/missing/f")
		assert.ErrorIs(t, err, fs.ErrNotExist)
	})

	t.Run("refuses a file as a parent", func(t *testing.T) {
		_, _, err := m.parent("/d/f/g")
		assert.ErrorIs(t, err, fs.ErrInvalid)
	})
}

func TestMemFS_MkdirAll(t *testing.T) {
	t.Run("creates the whole path", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/a/b/c"))
		assert.Equal(t, []string{"b/", "b/c/"}, m.Tree("/a"))
	})

	t.Run("a directory that exists is no error", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/a"))
		assert.NoError(t, m.MkdirAll("/a"))
	})

	t.Run("refuses a path through a file", func(t *testing.T) {
		m := memWith(t, "x")
		assert.ErrorIs(t, m.MkdirAll("/d/f"), fs.ErrExist)
	})
}

func TestMemFS_create(t *testing.T) {
	t.Run("creates a file for writing", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f, err := m.Create("/d/f")
		require.NoError(t, err)
		_, err = f.Write([]byte("abc"))
		require.NoError(t, err)
		require.NoError(t, f.Close())
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), b)
	})

	t.Run("truncates a file that is there", func(t *testing.T) {
		m := memWith(t, "a long old content")
		f, err := m.Create("/d/f")
		require.NoError(t, err)
		defer f.Close()
		n, err := f.Size()
		require.NoError(t, err)
		assert.Zero(t, n)
	})

	t.Run("exclusive creation refuses a file that is there", func(t *testing.T) {
		m := memWith(t, "x")
		_, err := m.CreateExcl("/d/f")
		assert.ErrorIs(t, err, fs.ErrExist)
	})

	t.Run("refuses a directory as a file", func(t *testing.T) {
		m := memWith(t, "x")
		_, err := m.Create("/d")
		assert.ErrorIs(t, err, fs.ErrExist)
	})

	t.Run("reports a parent that is not there", func(t *testing.T) {
		m := NewMemFS()
		_, err := m.Create("/missing/f")
		assert.ErrorIs(t, err, fs.ErrNotExist)
	})
}

func TestMemFS_Create(t *testing.T) {
	t.Run("overwrites rather than refusing", func(t *testing.T) {
		m := memWith(t, "old")
		f, err := m.Create("/d/f")
		require.NoError(t, err)
		require.NoError(t, f.Close())
		assert.NoError(t, err)
	})
}

func TestMemFS_CreateExcl(t *testing.T) {
	t.Run("creates a file that is not there", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f, err := m.CreateExcl("/d/new")
		require.NoError(t, err)
		require.NoError(t, f.Close())
		_, err = m.Open("/d/new")
		assert.NoError(t, err)
	})

	t.Run("refuses one that is", func(t *testing.T) {
		m := memWith(t, "x")
		_, err := m.CreateExcl("/d/f")
		assert.ErrorIs(t, err, fs.ErrExist)
	})
}

func TestMemFS_Open(t *testing.T) {
	m := memWith(t, "abc")

	t.Run("opens a file read-only", func(t *testing.T) {
		f, err := m.Open("/d/f")
		require.NoError(t, err)
		defer f.Close()
		b, err := io.ReadAll(f)
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), b)
		_, err = f.Write([]byte("x"))
		assert.Error(t, err)
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		_, err := m.Open("/d/missing")
		assert.ErrorIs(t, err, fs.ErrNotExist)
	})

	t.Run("refuses a directory", func(t *testing.T) {
		_, err := m.Open("/d")
		assert.ErrorContains(t, err, "is a directory")
	})
}

func TestMemFile_Read(t *testing.T) {
	t.Run("reads from the current offset", func(t *testing.T) {
		m := memWith(t, "abcdef")
		f, err := m.Open("/d/f")
		require.NoError(t, err)
		defer f.Close()
		b := make([]byte, 3)
		n, err := f.Read(b)
		require.NoError(t, err)
		assert.Equal(t, 3, n)
		assert.Equal(t, []byte("abc"), b)
		n, err = f.Read(b)
		require.NoError(t, err)
		assert.Equal(t, []byte("def"), b[:n])
	})

	t.Run("reports the end of the file", func(t *testing.T) {
		m := memWith(t, "")
		f, err := m.Open("/d/f")
		require.NoError(t, err)
		defer f.Close()
		_, err = f.Read(make([]byte, 1))
		assert.ErrorIs(t, err, io.EOF)
	})
}

func TestMemFile_ReadAt(t *testing.T) {
	m := memWith(t, "abcdef")

	t.Run("reads at the offset without moving it", func(t *testing.T) {
		f, err := m.Open("/d/f")
		require.NoError(t, err)
		defer f.Close()
		b := make([]byte, 2)
		_, err = f.ReadAt(b, 2)
		require.NoError(t, err)
		assert.Equal(t, []byte("cd"), b)
		_, err = f.ReadAt(b, 2)
		require.NoError(t, err)
		assert.Equal(t, []byte("cd"), b)
	})

	t.Run("a short read at the end reports the end of the file", func(t *testing.T) {
		f, err := m.Open("/d/f")
		require.NoError(t, err)
		defer f.Close()
		b := make([]byte, 4)
		n, err := f.ReadAt(b, 4)
		assert.ErrorIs(t, err, io.EOF)
		assert.Equal(t, 2, n)
	})

	t.Run("reading past the end reads nothing", func(t *testing.T) {
		f, err := m.Open("/d/f")
		require.NoError(t, err)
		defer f.Close()
		n, err := f.ReadAt(make([]byte, 2), 100)
		assert.ErrorIs(t, err, io.EOF)
		assert.Zero(t, n)
	})
}

func TestMemFile_Write(t *testing.T) {
	t.Run("appends at the current offset", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f, err := m.Create("/d/f")
		require.NoError(t, err)
		_, err = f.Write([]byte("ab"))
		require.NoError(t, err)
		_, err = f.Write([]byte("cd"))
		require.NoError(t, err)
		require.NoError(t, f.Close())
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Equal(t, []byte("abcd"), b)
	})

	t.Run("a read-only handle refuses to write", func(t *testing.T) {
		m := memWith(t, "x")
		f, err := m.Open("/d/f")
		require.NoError(t, err)
		defer f.Close()
		_, err = f.Write([]byte("y"))
		assert.Error(t, err)
	})
}

func TestMemFile_Sync(t *testing.T) {
	t.Run("makes the content written so far durable", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, m.SyncDir("/"))
		f, err := m.Create("/d/f")
		require.NoError(t, err)
		_, err = f.Write([]byte("durable"))
		require.NoError(t, err)
		require.NoError(t, f.Sync())
		require.NoError(t, m.SyncDir("/d"))
		_, err = f.Write([]byte(" and more"))
		require.NoError(t, err)
		require.NoError(t, f.Close())

		m.Crash()
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Equal(t, []byte("durable"), b, "only what was synced survives")
	})
}

func TestMemFile_Size(t *testing.T) {
	t.Run("is the live length", func(t *testing.T) {
		m := memWith(t, "abc")
		f, err := m.Open("/d/f")
		require.NoError(t, err)
		defer f.Close()
		n, err := f.Size()
		require.NoError(t, err)
		assert.Equal(t, int64(3), n)
	})
}

func TestMemFile_Close(t *testing.T) {
	t.Run("closing does not drop the content", func(t *testing.T) {
		m := memWith(t, "abc")
		f, err := m.Open("/d/f")
		require.NoError(t, err)
		require.NoError(t, f.Close())
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), b)
	})
}

func TestMemFS_Rename(t *testing.T) {
	t.Run("moves the file", func(t *testing.T) {
		m := memWith(t, "x")
		require.NoError(t, m.Rename("/d/f", "/d/g"))
		assert.False(t, exists(m, "/d/f"))
		b, err := ReadFile(m, "/d/g")
		require.NoError(t, err)
		assert.Equal(t, []byte("x"), b)
	})

	t.Run("replaces what is at the destination", func(t *testing.T) {
		m := memWith(t, "new")
		require.NoError(t, WriteFileSync(m, "/d/g", []byte("old")))
		require.NoError(t, m.Rename("/d/f", "/d/g"))
		b, err := ReadFile(m, "/d/g")
		require.NoError(t, err)
		assert.Equal(t, []byte("new"), b)
	})

	t.Run("reports a source that is not there", func(t *testing.T) {
		m := memWith(t, "x")
		assert.ErrorIs(t, m.Rename("/d/missing", "/d/g"), fs.ErrNotExist)
	})

	t.Run("moves between directories", func(t *testing.T) {
		m := memWith(t, "x")
		require.NoError(t, m.MkdirAll("/e"))
		require.NoError(t, m.Rename("/d/f", "/e/f"))
		assert.True(t, exists(m, "/e/f"))
	})
}

func TestMemFS_Remove(t *testing.T) {
	t.Run("deletes a file", func(t *testing.T) {
		m := memWith(t, "x")
		require.NoError(t, m.Remove("/d/f"))
		assert.False(t, exists(m, "/d/f"))
	})

	t.Run("deletes an empty directory", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d/e"))
		require.NoError(t, m.Remove("/d/e"))
		assert.False(t, exists(m, "/d/e"))
	})

	t.Run("refuses a directory that is not empty", func(t *testing.T) {
		m := memWith(t, "x")
		assert.Error(t, m.Remove("/d"))
	})

	t.Run("reports a path that is not there", func(t *testing.T) {
		m := memWith(t, "x")
		assert.ErrorIs(t, m.Remove("/d/missing"), fs.ErrNotExist)
	})
}

func TestMemFS_RemoveAll(t *testing.T) {
	t.Run("deletes a directory and everything below it", func(t *testing.T) {
		m := memWith(t, "x")
		require.NoError(t, m.RemoveAll("/d"))
		assert.False(t, exists(m, "/d"))
	})

	t.Run("a path that is not there is no error", func(t *testing.T) {
		m := NewMemFS()
		assert.NoError(t, m.RemoveAll("/missing"))
	})
}

func TestMemFS_ReadDir(t *testing.T) {
	t.Run("lists the entries sorted by name", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d/c"))
		require.NoError(t, WriteFileSync(m, "/d/b", nil))
		require.NoError(t, WriteFileSync(m, "/d/a", nil))
		es, err := m.ReadDir("/d")
		require.NoError(t, err)
		assert.Equal(t, []DirEntry{{"a", false}, {"b", false}, {"c", true}}, es)
	})

	t.Run("reports a directory that is not there", func(t *testing.T) {
		_, err := NewMemFS().ReadDir("/missing")
		assert.ErrorIs(t, err, fs.ErrNotExist)
	})

	t.Run("refuses a file", func(t *testing.T) {
		m := memWith(t, "x")
		_, err := m.ReadDir("/d/f")
		assert.Error(t, err)
	})
}

func TestMemFS_SyncFile(t *testing.T) {
	t.Run("makes the content durable by name", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, m.SyncDir("/"))
		f, err := m.Create("/d/f")
		require.NoError(t, err)
		_, err = f.Write([]byte("x"))
		require.NoError(t, err)
		require.NoError(t, f.Close())
		require.NoError(t, m.SyncFile("/d/f"))
		require.NoError(t, m.SyncDir("/d"))
		m.Crash()
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Equal(t, []byte("x"), b)
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		assert.ErrorIs(t, NewMemFS().SyncFile("/missing"), fs.ErrNotExist)
	})
}

func TestMemFS_SyncDir(t *testing.T) {
	t.Run("makes the directory entries durable", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, m.SyncDir("/"))
		require.NoError(t, WriteFileSync(m, "/d/f", []byte("x")))
		require.NoError(t, m.SyncDir("/d"))
		m.Crash()
		assert.True(t, exists(m, "/d/f"))
	})

	t.Run("without it the entry vanishes, however well the content was synced", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, m.SyncDir("/"))
		require.NoError(t, WriteFileSync(m, "/d/f", []byte("x")))
		m.Crash()
		assert.False(t, exists(m, "/d/f"))
	})

	t.Run("refuses a file", func(t *testing.T) {
		m := memWith(t, "x")
		assert.ErrorIs(t, m.SyncDir("/d/f"), fs.ErrInvalid)
	})

	t.Run("reports a directory that is not there", func(t *testing.T) {
		assert.ErrorIs(t, NewMemFS().SyncDir("/missing"), fs.ErrNotExist)
	})
}

func TestMemFS_Crash(t *testing.T) {
	t.Run("a file whose entry was never synced vanishes", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, m.SyncDir("/"))
		require.NoError(t, WriteFileSync(m, "/d/f", []byte("x")))
		m.Crash()
		assert.False(t, exists(m, "/d/f"))
	})

	t.Run("a file whose entry is durable but whose content is not keeps its name, empty", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, m.SyncDir("/"))
		f, err := m.Create("/d/f")
		require.NoError(t, err)
		_, err = f.Write([]byte("never synced"))
		require.NoError(t, err)
		require.NoError(t, f.Close())
		require.NoError(t, m.SyncDir("/d"))
		m.Crash()
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Empty(t, b)
	})

	t.Run("a rename between directories needs both synced", func(t *testing.T) {
		m := memWith(t, "x")
		require.NoError(t, m.MkdirAll("/e"))
		require.NoError(t, m.SyncDir("/"))
		require.NoError(t, m.Rename("/d/f", "/e/f"))
		require.NoError(t, m.SyncDir("/e"))
		m.Crash()
		assert.True(t, exists(m, "/e/f"), "the new entry is durable")
		assert.True(t, exists(m, "/d/f"), "the old one was never synced away")
	})

	t.Run("crashing twice leaves the same state", func(t *testing.T) {
		m := memWith(t, "x")
		m.Crash()
		first := m.Tree("/")
		m.Crash()
		assert.Equal(t, first, m.Tree("/"))
	})
}

func TestMemFS_Tree(t *testing.T) {
	t.Run("lists everything below a directory, sorted", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d/sub"))
		require.NoError(t, WriteFileSync(m, "/d/a", nil))
		require.NoError(t, WriteFileSync(m, "/d/sub/b", nil))
		assert.Equal(t, []string{"a", "sub/", "sub/b"}, m.Tree("/d"))
	})

	t.Run("a directory that is not there has no tree", func(t *testing.T) {
		assert.Nil(t, NewMemFS().Tree("/missing"))
	})
}

func TestNewFaultFS(t *testing.T) {
	t.Run("starts alive and counts nothing", func(t *testing.T) {
		f := NewFaultFS(NewMemFS())
		assert.Zero(t, f.Ops())
		assert.False(t, f.Dead())
	})
}

func TestFaultFS_CrashAt(t *testing.T) {
	t.Run("the operation and every later one fail", func(t *testing.T) {
		m := NewMemFS()
		f := NewFaultFS(m)
		f.CrashAt(2, false)
		require.NoError(t, f.MkdirAll("/d"))
		assert.ErrorIs(t, f.MkdirAll("/e"), ErrCrash)
		assert.ErrorIs(t, f.MkdirAll("/g"), ErrCrash)
		assert.True(t, f.Dead())
		assert.False(t, exists(m, "/e"), "a crashed operation is not applied")
	})

	t.Run("a read after the crash fails too", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "x"))
		f.CrashAt(1, false)
		require.Error(t, f.Remove("/d/f"))
		_, err := f.Open("/d/f")
		assert.ErrorIs(t, err, ErrCrash)
		_, err = f.ReadDir("/d")
		assert.ErrorIs(t, err, ErrCrash)
	})

	t.Run("a torn crash writes the first half of the buffer", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f := NewFaultFS(m)
		g, err := f.Create("/d/f")
		require.NoError(t, err)
		f.CrashAt(f.Ops()+1, true)
		_, err = g.Write([]byte("abcdef"))
		assert.ErrorIs(t, err, ErrCrash)
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), b)
	})

	t.Run("no crash point means nothing crashes", func(t *testing.T) {
		f := NewFaultFS(NewMemFS())
		require.NoError(t, f.MkdirAll("/d"))
		assert.False(t, f.Dead())
	})
}

func TestFaultFS_FailAt(t *testing.T) {
	t.Run("the operation fails once and the file system carries on", func(t *testing.T) {
		m := NewMemFS()
		f := NewFaultFS(m)
		f.FailAt(1, 1, ErrInjected, "")
		assert.ErrorIs(t, f.MkdirAll("/d"), ErrInjected)
		assert.NoError(t, f.MkdirAll("/d"))
		assert.False(t, f.Dead())
	})

	t.Run("several consecutive operations fail", func(t *testing.T) {
		f := NewFaultFS(NewMemFS())
		f.FailAt(1, 2, ErrInjected, "")
		assert.ErrorIs(t, f.MkdirAll("/a"), ErrInjected)
		assert.ErrorIs(t, f.MkdirAll("/b"), ErrInjected)
		assert.NoError(t, f.MkdirAll("/c"))
	})

	t.Run("a kind filter counts only that kind", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, WriteFileSync(m, "/d/a", nil))
		f := NewFaultFS(m)
		f.FailAt(1, 1, ErrInjected, "rename")
		require.NoError(t, f.MkdirAll("/e"), "a mkdir is not a rename")
		assert.ErrorIs(t, f.Rename("/d/a", "/d/b"), ErrInjected)
		assert.NoError(t, f.Rename("/d/a", "/d/b"))
	})

	t.Run("the count starts where it was armed", func(t *testing.T) {
		f := NewFaultFS(NewMemFS())
		require.NoError(t, f.MkdirAll("/a"))
		require.NoError(t, f.MkdirAll("/b"))
		f.FailAt(2, 1, ErrInjected, "")
		require.NoError(t, f.MkdirAll("/c"))
		assert.ErrorIs(t, f.MkdirAll("/e"), ErrInjected)
	})
}

func TestFaultFS_Ops(t *testing.T) {
	t.Run("counts the mutating operations", func(t *testing.T) {
		m := NewMemFS()
		f := NewFaultFS(m)
		require.NoError(t, f.MkdirAll("/d"))
		g, err := f.Create("/d/f")
		require.NoError(t, err)
		_, err = g.Write([]byte("x"))
		require.NoError(t, err)
		require.NoError(t, g.Sync())
		require.NoError(t, f.SyncDir("/d"))
		assert.Equal(t, 5, f.Ops())
	})

	t.Run("a read is not one", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "x"))
		before := f.Ops()
		g, err := f.Open("/d/f")
		require.NoError(t, err)
		_, err = g.ReadAt(make([]byte, 1), 0)
		require.NoError(t, err)
		_, err = f.ReadDir("/d")
		require.NoError(t, err)
		assert.Equal(t, before, f.Ops())
	})
}

func TestFaultFS_Dead(t *testing.T) {
	t.Run("is false until the crash point is reached", func(t *testing.T) {
		f := NewFaultFS(NewMemFS())
		f.CrashAt(2, false)
		require.NoError(t, f.MkdirAll("/a"))
		assert.False(t, f.Dead())
		require.Error(t, f.MkdirAll("/b"))
		assert.True(t, f.Dead())
	})
}

func TestFaultFS_op(t *testing.T) {
	t.Run("logs every counted operation with its kind", func(t *testing.T) {
		f := NewFaultFS(NewMemFS())
		require.NoError(t, f.MkdirAll("/d"))
		require.NoError(t, f.SyncDir("/d"))
		require.Len(t, f.Log, 2)
		assert.Contains(t, f.Log[0], "mkdir /d")
		assert.Contains(t, f.Log[1], "syncdir /d")
	})
}

func TestFaultFS_read(t *testing.T) {
	t.Run("a read is refused once the process is dead", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "x"))
		f.CrashAt(1, false)
		require.Error(t, f.SyncDir("/d"))
		_, err := f.Open("/d/f")
		assert.ErrorIs(t, err, ErrCrash)
	})

	t.Run("while it is alive a read goes through", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "x"))
		g, err := f.Open("/d/f")
		require.NoError(t, err)
		require.NoError(t, g.Close())
	})
}

func TestFaultFS_MkdirAll(t *testing.T) {
	t.Run("creates the directory and counts the call", func(t *testing.T) {
		m := NewMemFS()
		f := NewFaultFS(m)
		require.NoError(t, f.MkdirAll("/d"))
		assert.True(t, exists(m, "/d"))
		assert.Equal(t, 1, f.Ops())
	})

	t.Run("an injected failure is not applied", func(t *testing.T) {
		m := NewMemFS()
		f := NewFaultFS(m)
		f.FailAt(1, 1, ErrInjected, "")
		assert.ErrorIs(t, f.MkdirAll("/d"), ErrInjected)
		assert.False(t, exists(m, "/d"))
	})
}

func TestFaultFS_Create(t *testing.T) {
	t.Run("creates the file and counts the call", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f := NewFaultFS(m)
		g, err := f.Create("/d/f")
		require.NoError(t, err)
		require.NoError(t, g.Close())
		assert.True(t, exists(m, "/d/f"))
	})

	t.Run("an injected failure creates nothing", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f := NewFaultFS(m)
		f.FailAt(1, 1, ErrInjected, "")
		_, err := f.Create("/d/f")
		assert.ErrorIs(t, err, ErrInjected)
		assert.False(t, exists(m, "/d/f"))
	})

	t.Run("reports what the wrapped file system refuses", func(t *testing.T) {
		f := NewFaultFS(NewMemFS())
		_, err := f.Create("/missing/f")
		assert.ErrorIs(t, err, fs.ErrNotExist)
	})
}

func TestFaultFS_CreateExcl(t *testing.T) {
	t.Run("creates a file that is not there", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f := NewFaultFS(m)
		g, err := f.CreateExcl("/d/f")
		require.NoError(t, err)
		require.NoError(t, g.Close())
		assert.True(t, exists(m, "/d/f"))
	})

	t.Run("refuses one that is", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "x"))
		_, err := f.CreateExcl("/d/f")
		assert.ErrorIs(t, err, fs.ErrExist)
	})
}

func TestFaultFS_Open(t *testing.T) {
	t.Run("opens a file without counting a mutation", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "abc"))
		before := f.Ops()
		g, err := f.Open("/d/f")
		require.NoError(t, err)
		defer g.Close()
		assert.Equal(t, before, f.Ops())
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		f := NewFaultFS(NewMemFS())
		_, err := f.Open("/missing")
		assert.ErrorIs(t, err, fs.ErrNotExist)
	})
}

func TestFaultFS_Rename(t *testing.T) {
	t.Run("moves the file", func(t *testing.T) {
		m := memWith(t, "x")
		f := NewFaultFS(m)
		require.NoError(t, f.Rename("/d/f", "/d/g"))
		assert.True(t, exists(m, "/d/g"))
	})

	t.Run("an injected failure moves nothing", func(t *testing.T) {
		m := memWith(t, "x")
		f := NewFaultFS(m)
		f.FailAt(1, 1, ErrInjected, "")
		assert.ErrorIs(t, f.Rename("/d/f", "/d/g"), ErrInjected)
		assert.True(t, exists(m, "/d/f"))
	})
}

func TestFaultFS_Remove(t *testing.T) {
	t.Run("deletes the file", func(t *testing.T) {
		m := memWith(t, "x")
		f := NewFaultFS(m)
		require.NoError(t, f.Remove("/d/f"))
		assert.False(t, exists(m, "/d/f"))
	})

	t.Run("an injected failure deletes nothing", func(t *testing.T) {
		m := memWith(t, "x")
		f := NewFaultFS(m)
		f.FailAt(1, 1, ErrInjected, "")
		assert.ErrorIs(t, f.Remove("/d/f"), ErrInjected)
		assert.True(t, exists(m, "/d/f"))
	})
}

func TestFaultFS_RemoveAll(t *testing.T) {
	t.Run("deletes the whole subtree", func(t *testing.T) {
		m := memWith(t, "x")
		f := NewFaultFS(m)
		require.NoError(t, f.RemoveAll("/d"))
		assert.False(t, exists(m, "/d"))
	})

	t.Run("an injected failure deletes nothing", func(t *testing.T) {
		m := memWith(t, "x")
		f := NewFaultFS(m)
		f.FailAt(1, 1, ErrInjected, "")
		assert.ErrorIs(t, f.RemoveAll("/d"), ErrInjected)
		assert.True(t, exists(m, "/d/f"))
	})
}

func TestFaultFS_ReadDir(t *testing.T) {
	t.Run("lists without counting a mutation", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "x"))
		before := f.Ops()
		es, err := f.ReadDir("/d")
		require.NoError(t, err)
		assert.Len(t, es, 1)
		assert.Equal(t, before, f.Ops())
	})
}

func TestFaultFS_SyncFile(t *testing.T) {
	t.Run("syncs and counts the call", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "x"))
		before := f.Ops()
		require.NoError(t, f.SyncFile("/d/f"))
		assert.Equal(t, before+1, f.Ops())
	})

	t.Run("an injected failure syncs nothing", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, m.SyncDir("/"))
		f := NewFaultFS(m)
		g, err := f.Create("/d/f")
		require.NoError(t, err)
		_, err = g.Write([]byte("x"))
		require.NoError(t, err)
		require.NoError(t, g.Close())
		require.NoError(t, f.SyncDir("/d"), "the entry is durable, the content is not")
		f.FailAt(1, 1, ErrInjected, "sync")
		assert.ErrorIs(t, f.SyncFile("/d/f"), ErrInjected)
		m.Crash()
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Empty(t, b)
	})
}

func TestFaultFS_SyncDir(t *testing.T) {
	t.Run("syncs and counts the call", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "x"))
		before := f.Ops()
		require.NoError(t, f.SyncDir("/d"))
		assert.Equal(t, before+1, f.Ops())
	})

	t.Run("an injected failure leaves the entries undurable", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, m.SyncDir("/"))
		f := NewFaultFS(m)
		require.NoError(t, WriteFileSync(f, "/d/f", []byte("x")))
		f.FailAt(1, 1, ErrInjected, "syncdir")
		assert.ErrorIs(t, f.SyncDir("/d"), ErrInjected)
		m.Crash()
		assert.False(t, exists(m, "/d/f"))
	})
}

func TestFaultFile_Write(t *testing.T) {
	t.Run("writes and counts the call", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f := NewFaultFS(m)
		g, err := f.Create("/d/f")
		require.NoError(t, err)
		before := f.Ops()
		_, err = g.Write([]byte("abc"))
		require.NoError(t, err)
		assert.Equal(t, before+1, f.Ops())
	})

	t.Run("an injected failure writes nothing", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f := NewFaultFS(m)
		g, err := f.Create("/d/f")
		require.NoError(t, err)
		f.FailAt(1, 1, ErrInjected, "write")
		n, err := g.Write([]byte("abc"))
		assert.ErrorIs(t, err, ErrInjected)
		assert.Zero(t, n)
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Empty(t, b)
	})
}

func TestFaultFile_Sync(t *testing.T) {
	t.Run("syncs and counts the call", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		f := NewFaultFS(m)
		g, err := f.Create("/d/f")
		require.NoError(t, err)
		before := f.Ops()
		require.NoError(t, g.Sync())
		assert.Equal(t, before+1, f.Ops())
	})

	t.Run("an injected failure syncs nothing", func(t *testing.T) {
		m := NewMemFS()
		require.NoError(t, m.MkdirAll("/d"))
		require.NoError(t, m.SyncDir("/"))
		f := NewFaultFS(m)
		g, err := f.Create("/d/f")
		require.NoError(t, err)
		_, err = g.Write([]byte("x"))
		require.NoError(t, err)
		require.NoError(t, f.SyncDir("/d"), "the entry is durable, the content is not")
		f.FailAt(1, 1, ErrInjected, "sync")
		assert.ErrorIs(t, g.Sync(), ErrInjected)
		m.Crash()
		b, err := ReadFile(m, "/d/f")
		require.NoError(t, err)
		assert.Empty(t, b)
	})
}

func TestFaultFile_ReadAt(t *testing.T) {
	t.Run("reads without counting a mutation", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "abc"))
		g, err := f.Open("/d/f")
		require.NoError(t, err)
		defer g.Close()
		before := f.Ops()
		b := make([]byte, 3)
		_, err = g.ReadAt(b, 0)
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), b)
		assert.Equal(t, before, f.Ops())
	})

	t.Run("a read after the crash fails", func(t *testing.T) {
		f := NewFaultFS(memWith(t, "abc"))
		g, err := f.Open("/d/f")
		require.NoError(t, err)
		defer g.Close()
		f.CrashAt(f.Ops()+1, false)
		require.Error(t, f.SyncDir("/d"))
		_, err = g.ReadAt(make([]byte, 1), 0)
		assert.ErrorIs(t, err, ErrCrash)
	})
}
