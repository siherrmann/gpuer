package chunkstore

import (
	"encoding/binary"
	"hash/crc32"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/storage/seglog"
)

// newIndex opens an index in a temporary directory of the test.
func newIndex(t *testing.T) (*index, string) {
	t.Helper()
	dir := t.TempDir()
	ix, err := openIndex(dir)
	require.NoError(t, err)
	t.Cleanup(func() {
		if ix.wal != nil {
			_ = ix.closeClean()
		}
	})
	return ix, dir
}

// crash ends ix as a dying process does: what was flushed stays, the system closes the log, no clean marker is written.
func crash(t *testing.T, ix *index) {
	t.Helper()
	require.NoError(t, ix.flush())
	require.NoError(t, ix.wal.Close())
}

// entryN is an entry with distinct values in every field.
func entryN(n byte) *Entry {
	return &Entry{
		Key: keyN(n), Kind: KindPrefix, Flags: flagState,
		StartPos: uint32(n) * 256, NTok: 256, RingFrom: int32(n),
		Loc:      seglog.Loc{Seg: uint32(n), Off: 4096, Len: 8192},
		StateLoc: seglog.Loc{Seg: uint32(n), Off: 16384, Len: 128},
		Span:     8192, Hits: uint32(n), LastAccess: 1000, Created: 900, Flops: float32(n) * 1e9,
	}
}

func TestPutLoc(t *testing.T) {
	t.Run("getLoc reads back what it wrote", func(t *testing.T) {
		b := make([]byte, 16)
		l := seglog.Loc{Seg: 7, Off: 1 << 40, Len: 4096}
		putLoc(b, l)
		assert.Equal(t, l, getLoc(b))
	})
}

func TestGetLoc(t *testing.T) {
	t.Run("the zero bytes are the zero location", func(t *testing.T) {
		assert.Equal(t, seglog.Loc{}, getLoc(make([]byte, 16)))
	})

	t.Run("the fields are little-endian in order", func(t *testing.T) {
		b := make([]byte, 16)
		binary.LittleEndian.PutUint32(b[0:], 1)
		binary.LittleEndian.PutUint64(b[4:], 2)
		binary.LittleEndian.PutUint32(b[12:], 3)
		assert.Equal(t, seglog.Loc{Seg: 1, Off: 2, Len: 3}, getLoc(b))
	})
}

func TestEntry_marshal(t *testing.T) {
	t.Run("is exactly one entry long", func(t *testing.T) {
		assert.Len(t, entryN(1).marshal(), entrySize)
	})

	t.Run("unmarshalEntry reads back every field", func(t *testing.T) {
		want := entryN(3)
		got, err := unmarshalEntry(want.marshal())
		require.NoError(t, err)
		assert.Equal(t, want, got)
	})

	t.Run("the runtime child count is not stored", func(t *testing.T) {
		e := entryN(1)
		e.children = 5
		got, err := unmarshalEntry(e.marshal())
		require.NoError(t, err)
		assert.Zero(t, got.children)
	})
}

func TestUnmarshalEntry(t *testing.T) {
	t.Run("refuses a short record", func(t *testing.T) {
		_, err := unmarshalEntry(make([]byte, entrySize-1))
		assert.ErrorContains(t, err, "short index entry")
	})

	t.Run("a negative ring position survives", func(t *testing.T) {
		e := entryN(1)
		e.RingFrom = -1
		got, err := unmarshalEntry(e.marshal())
		require.NoError(t, err)
		assert.Equal(t, int32(-1), got.RingFrom)
	})
}

func TestOpenIndex(t *testing.T) {
	t.Run("an empty directory is an empty index", func(t *testing.T) {
		ix, _ := newIndex(t)
		assert.Empty(t, ix.all())
		assert.True(t, ix.clean, "there was no previous process")
	})

	t.Run("creates the write-ahead log", func(t *testing.T) {
		_, dir := newIndex(t)
		assert.FileExists(t, filepath.Join(dir, walName))
	})

	t.Run("reopening finds what a clean shutdown left", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		require.NoError(t, ix.closeClean())

		again, err := openIndex(dir)
		require.NoError(t, err)
		defer again.closeClean()
		require.NotNil(t, again.get(keyN(1)))
		assert.True(t, again.clean)
	})

	t.Run("an unclean shutdown is reported", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		crash(t, ix)

		again, err := openIndex(dir)
		require.NoError(t, err)
		defer again.closeClean()
		assert.False(t, again.clean)
		assert.NotNil(t, again.get(keyN(1)), "the WAL still rebuilt the entry")
	})

	t.Run("a damaged snapshot is dropped, not fatal", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		require.NoError(t, ix.closeClean())
		require.NoError(t, os.WriteFile(filepath.Join(dir, snapName), []byte("garbage"), 0o644))

		again, err := openIndex(dir)
		require.NoError(t, err)
		defer again.closeClean()
		assert.Empty(t, again.all())
		assert.False(t, again.clean, "the log has to rebuild everything")
		assert.NoFileExists(t, filepath.Join(dir, walName+".kept"))
	})
}

func TestIndex_recount(t *testing.T) {
	t.Run("counts the children of every entry", func(t *testing.T) {
		ix, _ := newIndex(t)
		parent := entryN(1)
		child := entryN(2)
		child.Parent = parent.Key
		ix.put(parent)
		ix.put(child)
		ix.recount()
		assert.Equal(t, 1, ix.get(parent.Key).children)
		assert.Zero(t, ix.get(child.Key).children)
	})

	t.Run("a parent that is not indexed counts nothing", func(t *testing.T) {
		ix, _ := newIndex(t)
		child := entryN(2)
		child.Parent = keyN(99)
		ix.put(child)
		ix.recount()
		assert.Zero(t, ix.get(child.Key).children)
	})

	t.Run("the zero parent is no parent", func(t *testing.T) {
		ix, _ := newIndex(t)
		root := entryN(1)
		root.Parent = ChunkKey{}
		ix.put(root)
		ix.recount()
		assert.Zero(t, ix.get(root.Key).children)
	})
}

func TestIndex_openWAL(t *testing.T) {
	t.Run("the open marker clears a previous clean shutdown", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		require.NoError(t, ix.closeClean())
		again, err := openIndex(dir)
		require.NoError(t, err)
		again.put(entryN(1))
		crash(t, again)
		third, err := openIndex(dir)
		require.NoError(t, err)
		defer third.closeClean()
		assert.False(t, third.clean, "the second process never closed cleanly")
	})
}

func TestIndex_appendWAL(t *testing.T) {
	t.Run("every record carries its length and checksum", func(t *testing.T) {
		ix, dir := newIndex(t)
		ix.put(entryN(1))
		ix.flush()
		data, err := os.ReadFile(filepath.Join(dir, walName))
		require.NoError(t, err)
		n := int(binary.LittleEndian.Uint32(data))
		rec := data[8 : 8+n]
		assert.Equal(t, binary.LittleEndian.Uint32(data[4:]), crc32.Checksum(rec, castagnoli))
		assert.Equal(t, opOpen, rec[0], "the first record is the open marker")
	})

	t.Run("an index without a log writes nothing", func(t *testing.T) {
		ix := &index{m: map[ChunkKey]*Entry{}}
		assert.NotPanics(t, func() { ix.appendWAL(opPut, entryN(1).marshal()) })
	})
}

func TestIndex_replayWAL(t *testing.T) {
	t.Run("applies puts, deletes and touches in order", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		ix.put(entryN(2))
		ix.del(keyN(2))
		ix.touch(keyN(1), 12345)
		crash(t, ix)

		again, err := openIndex(dir)
		require.NoError(t, err)
		defer again.closeClean()
		e := again.get(keyN(1))
		require.NotNil(t, e)
		assert.Equal(t, int64(12345), e.LastAccess)
		assert.Equal(t, entryN(1).Hits+1, e.Hits)
		assert.Nil(t, again.get(keyN(2)))
	})

	t.Run("a log without records is a clean start", func(t *testing.T) {
		ix := &index{m: map[ChunkKey]*Entry{}, dir: t.TempDir()}
		assert.True(t, ix.replayWAL())
	})

	t.Run("a torn tail record ends the replay and marks it unclean", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		require.NoError(t, ix.closeClean())
		f, err := os.OpenFile(filepath.Join(dir, walName), os.O_APPEND|os.O_WRONLY, 0o644)
		require.NoError(t, err)
		// A length claiming more than follows it: a write torn mid-record.
		_, err = f.Write([]byte{200, 0, 0, 0, 0, 0, 0, 0, opPut})
		require.NoError(t, err)
		require.NoError(t, f.Close())

		again, err := openIndex(dir)
		require.NoError(t, err)
		defer again.closeClean()
		assert.False(t, again.clean)
		assert.NotNil(t, again.get(keyN(1)), "the records before the tear are kept")
	})

	t.Run("a damaged record ends the replay", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		ix.put(entryN(2))
		require.NoError(t, ix.closeClean())
		data, err := os.ReadFile(filepath.Join(dir, walName))
		require.NoError(t, err)
		data[len(data)-1] ^= 0xff
		require.NoError(t, os.WriteFile(filepath.Join(dir, walName), data, 0o644))

		again, err := openIndex(dir)
		require.NoError(t, err)
		defer again.closeClean()
		assert.False(t, again.clean)
	})

	t.Run("a touch of an entry that is gone is ignored", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		ix.touch(keyN(1), 5)
		ix.del(keyN(1))
		crash(t, ix)
		again, err := openIndex(dir)
		require.NoError(t, err)
		defer again.closeClean()
		assert.Nil(t, again.get(keyN(1)))
	})
}

func TestIndex_loadSnapshot(t *testing.T) {
	t.Run("a directory without a snapshot loads nothing", func(t *testing.T) {
		ix := &index{m: map[ChunkKey]*Entry{}, dir: t.TempDir()}
		require.NoError(t, ix.loadSnapshot())
		assert.Empty(t, ix.m)
	})

	t.Run("loads what checkpoint wrote", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		ix.put(entryN(2))
		require.NoError(t, ix.checkpoint())
		require.NoError(t, ix.closeClean())

		fresh := &index{m: map[ChunkKey]*Entry{}, dir: dir}
		require.NoError(t, fresh.loadSnapshot())
		assert.Len(t, fresh.m, 2)
	})

	t.Run("refuses a file that is not a snapshot", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, snapName), make([]byte, 32), 0o644))
		ix := &index{m: map[ChunkKey]*Entry{}, dir: dir}
		assert.ErrorContains(t, ix.loadSnapshot(), "bad snapshot")
	})

	t.Run("refuses an entry count that does not match the size", func(t *testing.T) {
		for _, n := range []uint64{2, 1 << 63, math.MaxUint64} {
			dir := t.TempDir()
			ix, err := openIndex(dir)
			require.NoError(t, err)
			ix.put(entryN(1))
			require.NoError(t, ix.closeClean())
			data, err := os.ReadFile(filepath.Join(dir, snapName))
			require.NoError(t, err)
			binary.LittleEndian.PutUint64(data[4:], n)
			binary.LittleEndian.PutUint32(data[len(data)-4:], crc32.Checksum(data[:len(data)-4], castagnoli))
			require.NoError(t, os.WriteFile(filepath.Join(dir, snapName), data, 0o600))
			fresh := &index{m: map[ChunkKey]*Entry{}, dir: dir}
			assert.ErrorContains(t, fresh.loadSnapshot(), "length mismatch")
		}
	})

	t.Run("refuses a damaged snapshot", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		require.NoError(t, ix.closeClean())
		data, err := os.ReadFile(filepath.Join(dir, snapName))
		require.NoError(t, err)
		data[20] ^= 0xff
		require.NoError(t, os.WriteFile(filepath.Join(dir, snapName), data, 0o644))
		fresh := &index{m: map[ChunkKey]*Entry{}, dir: dir}
		assert.ErrorContains(t, fresh.loadSnapshot(), "checksum mismatch")
	})

	t.Run("refuses a snapshot whose length disagrees with its count", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		require.NoError(t, ix.closeClean())
		data, err := os.ReadFile(filepath.Join(dir, snapName))
		require.NoError(t, err)
		binary.LittleEndian.PutUint64(data[4:], 5)
		binary.LittleEndian.PutUint32(data[len(data)-4:], crc32.Checksum(data[:len(data)-4], castagnoli))
		require.NoError(t, os.WriteFile(filepath.Join(dir, snapName), data, 0o644))
		fresh := &index{m: map[ChunkKey]*Entry{}, dir: dir}
		assert.ErrorContains(t, fresh.loadSnapshot(), "length mismatch")
	})
}

func TestIndex_checkpoint(t *testing.T) {
	t.Run("writes a snapshot and restarts the log", func(t *testing.T) {
		ix, dir := newIndex(t)
		for i := byte(1); i <= 5; i++ {
			ix.put(entryN(i))
		}
		require.NoError(t, ix.checkpoint())
		after, err := os.Stat(filepath.Join(dir, walName))
		require.NoError(t, err)
		assert.Equal(t, int64(9), after.Size(), "one record")
		assert.FileExists(t, filepath.Join(dir, snapName))
		assert.Zero(t, ix.walN-1, "only the open marker is left in the log")
	})

	t.Run("the snapshot is ordered by key", func(t *testing.T) {
		ix, dir := newIndex(t)
		for _, i := range []byte{5, 1, 3} {
			ix.put(entryN(i))
		}
		require.NoError(t, ix.checkpoint())
		data, err := os.ReadFile(filepath.Join(dir, snapName))
		require.NoError(t, err)
		n := int(binary.LittleEndian.Uint64(data[4:]))
		require.Equal(t, 3, n)
		prev := byte(0)
		for i := 0; i < n; i++ {
			e, err := unmarshalEntry(data[12+i*entrySize:])
			require.NoError(t, err)
			require.Greaterf(t, e.Key[0], prev, "entry %d", i)
			prev = e.Key[0]
		}
	})

	t.Run("leaves no temporary file behind", func(t *testing.T) {
		ix, dir := newIndex(t)
		ix.put(entryN(1))
		require.NoError(t, ix.checkpoint())
		assert.NoFileExists(t, filepath.Join(dir, snapName+".tmp"))
	})

	t.Run("an empty index checkpoints", func(t *testing.T) {
		ix, dir := newIndex(t)
		require.NoError(t, ix.checkpoint())
		assert.FileExists(t, filepath.Join(dir, snapName))
	})
}

func TestIndex_maybeCheckpoint(t *testing.T) {
	t.Run("does nothing before the threshold", func(t *testing.T) {
		ix, dir := newIndex(t)
		ix.put(entryN(1))
		ix.maybeCheckpoint()
		assert.NoFileExists(t, filepath.Join(dir, snapName))
	})

	t.Run("folds the log once it has grown enough", func(t *testing.T) {
		ix, dir := newIndex(t)
		ix.put(entryN(1))
		ix.walN = walCheckpoint
		ix.maybeCheckpoint()
		assert.FileExists(t, filepath.Join(dir, snapName))
		assert.Less(t, ix.walN, walCheckpoint)
	})
}

func TestIndex_get(t *testing.T) {
	t.Run("returns the entry", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(entryN(1))
		e := ix.get(keyN(1))
		require.NotNil(t, e)
		assert.Equal(t, keyN(1), e.Key)
	})

	t.Run("is nil for a key the index does not hold", func(t *testing.T) {
		ix, _ := newIndex(t)
		assert.Nil(t, ix.get(keyN(9)))
	})
}

func TestIndex_put(t *testing.T) {
	t.Run("the entry is findable afterwards", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(entryN(1))
		assert.NotNil(t, ix.get(keyN(1)))
	})

	t.Run("a child raises its parent's count", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(entryN(1))
		child := entryN(2)
		child.Parent = keyN(1)
		ix.put(child)
		assert.Equal(t, 1, ix.get(keyN(1)).children)
	})

	t.Run("replacing an entry keeps its child count", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(entryN(1))
		child := entryN(2)
		child.Parent = keyN(1)
		ix.put(child)
		again := entryN(1)
		ix.put(again)
		assert.Equal(t, 1, ix.get(keyN(1)).children)
	})

	t.Run("replacing an entry does not count its parent twice", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(entryN(1))
		child := entryN(2)
		child.Parent = keyN(1)
		ix.put(child)
		ix.put(child)
		assert.Equal(t, 1, ix.get(keyN(1)).children)
	})
}

func TestIndex_del(t *testing.T) {
	t.Run("returns the entry it removed", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(entryN(1))
		e := ix.del(keyN(1))
		require.NotNil(t, e)
		assert.Equal(t, keyN(1), e.Key)
		assert.Nil(t, ix.get(keyN(1)))
	})

	t.Run("a key the index does not hold is nil", func(t *testing.T) {
		ix, _ := newIndex(t)
		assert.Nil(t, ix.del(keyN(9)))
	})

	t.Run("the parent loses a child", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(entryN(1))
		child := entryN(2)
		child.Parent = keyN(1)
		ix.put(child)
		ix.del(child.Key)
		assert.Zero(t, ix.get(keyN(1)).children)
	})
}

func TestIndex_touch(t *testing.T) {
	t.Run("counts the hit and records the time", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(entryN(1))
		before := ix.get(keyN(1)).Hits
		ix.touch(keyN(1), 999)
		e := ix.get(keyN(1))
		assert.Equal(t, before+1, e.Hits)
		assert.Equal(t, int64(999), e.LastAccess)
	})

	t.Run("a key the index does not hold is ignored", func(t *testing.T) {
		ix, _ := newIndex(t)
		assert.NotPanics(t, func() { ix.touch(keyN(9), 1) })
	})
}

func TestIndex_flush(t *testing.T) {
	t.Run("the buffered records reach the file", func(t *testing.T) {
		ix, dir := newIndex(t)
		ix.put(entryN(1))
		ix.flush()
		st, err := os.Stat(filepath.Join(dir, walName))
		require.NoError(t, err)
		assert.Greater(t, st.Size(), int64(entrySize))
	})

	t.Run("an index without a log flushes nothing", func(t *testing.T) {
		ix := &index{m: map[ChunkKey]*Entry{}}
		assert.NoError(t, ix.flush())
	})
}

func TestIndex_closeClean(t *testing.T) {
	t.Run("the next open finds a clean shutdown", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		ix.put(entryN(1))
		require.NoError(t, ix.closeClean())
		again, err := openIndex(dir)
		require.NoError(t, err)
		defer again.closeClean()
		assert.True(t, again.clean)
	})

	t.Run("the log is closed", func(t *testing.T) {
		dir := t.TempDir()
		ix, err := openIndex(dir)
		require.NoError(t, err)
		require.NoError(t, ix.closeClean())
		assert.Nil(t, ix.wal)
		assert.Nil(t, ix.walBuf)
	})
}

func TestIndex_all(t *testing.T) {
	t.Run("is every entry", func(t *testing.T) {
		ix, _ := newIndex(t)
		for i := byte(1); i <= 3; i++ {
			ix.put(entryN(i))
		}
		assert.Len(t, ix.all(), 3)
	})

	t.Run("an empty index has none", func(t *testing.T) {
		ix, _ := newIndex(t)
		assert.Empty(t, ix.all())
	})
}

func TestIndex_maxSegment(t *testing.T) {
	t.Run("is the highest segment any entry points into", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(entryN(1))
		ix.put(entryN(5))
		got, ok := ix.maxSegment()
		require.True(t, ok)
		assert.Equal(t, uint32(5), got)
	})

	t.Run("a state record counts too", func(t *testing.T) {
		ix, _ := newIndex(t)
		e := entryN(1)
		e.StateLoc = seglog.Loc{Seg: 9, Off: 1, Len: 1}
		ix.put(e)
		got, ok := ix.maxSegment()
		require.True(t, ok)
		assert.Equal(t, uint32(9), got)
	})

	t.Run("an empty index points nowhere", func(t *testing.T) {
		ix, _ := newIndex(t)
		_, ok := ix.maxSegment()
		assert.False(t, ok)
	})

	t.Run("an entry without a location points nowhere", func(t *testing.T) {
		ix, _ := newIndex(t)
		ix.put(&Entry{Key: keyN(1)})
		_, ok := ix.maxSegment()
		assert.False(t, ok)
	})
}
