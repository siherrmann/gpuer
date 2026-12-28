package lsm

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewRunWriter(t *testing.T) {
	t.Run("an empty run still has a footer, an index and a head", func(t *testing.T) {
		fsys := NewMemFS()
		f, err := fsys.Create("/r")
		require.NoError(t, err)
		info, err := NewRunWriter(f, 0).Finish(nil)
		require.NoError(t, err)
		assert.Zero(t, info.Count)
		r := memOpen(t, fsys, "/r")
		assert.Zero(t, r.Count())
		assert.Zero(t, r.Blocks())
	})

	t.Run("a block size of zero or less is the default", func(t *testing.T) {
		fsys := NewMemFS()
		f, err := fsys.Create("/r")
		require.NoError(t, err)
		assert.Equal(t, defaultBlkLen, NewRunWriter(f, 0).blockBytes)
		assert.Equal(t, defaultBlkLen, NewRunWriter(f, -1).blockBytes)
	})
}

func TestRunWriter_Add(t *testing.T) {
	t.Run("appends entries in ascending order", func(t *testing.T) {
		fsys := NewMemFS()
		r := memRun(t, fsys, "/r", map[uint64]uint64{1: 10, 2: 20}, nil, 0)
		assert.Equal(t, int64(2), r.Count())
	})

	t.Run("refuses a duplicate key", func(t *testing.T) {
		fsys := NewMemFS()
		f, err := fsys.Create("/x")
		require.NoError(t, err)
		w := NewRunWriter(f, 64)
		require.NoError(t, w.Add(u64(2), nil))
		assert.ErrorIs(t, w.Add(u64(2), nil), ErrOrder)
	})

	t.Run("refuses a descending key", func(t *testing.T) {
		fsys := NewMemFS()
		f, err := fsys.Create("/x")
		require.NoError(t, err)
		w := NewRunWriter(f, 64)
		require.NoError(t, w.Add(u64(2), nil))
		assert.ErrorIs(t, w.Add(u64(1), nil), ErrOrder)
	})

	t.Run("an empty value is a value", func(t *testing.T) {
		fsys := NewMemFS()
		f, err := fsys.Create("/r")
		require.NoError(t, err)
		w := NewRunWriter(f, 0)
		require.NoError(t, w.Add(u64(1), nil))
		_, err = w.Finish(nil)
		require.NoError(t, err)
		r := memOpen(t, fsys, "/r")
		v, ok, err := r.Get(u64(1))
		require.NoError(t, err)
		assert.True(t, ok)
		assert.Empty(t, v)
	})

	t.Run("reports a write that failed, and keeps reporting it", func(t *testing.T) {
		fsys := NewMemFS()
		ff := NewFaultFS(fsys)
		f, err := ff.Create("/r")
		require.NoError(t, err)
		w := NewRunWriter(f, 16)
		ff.FailAt(1, 1, ErrInjected, "write")
		err = w.Add(u64(1), make([]byte, 64)) // the entry fills the block, so it is flushed
		require.ErrorIs(t, err, ErrInjected)
		assert.ErrorIs(t, w.Add(u64(2), nil), ErrInjected, "the writer stays failed")
	})
}

func TestRunWriter_flush(t *testing.T) {
	t.Run("a full block is written out at once", func(t *testing.T) {
		fsys := NewMemFS()
		kvs := map[uint64]uint64{}
		for i := uint64(0); i < 400; i++ {
			kvs[i*3] = i
		}
		r := memRun(t, fsys, "/r", kvs, nil, 128)
		assert.Greater(t, r.Blocks(), 1, "400 entries at 128 bytes a block span several")
	})

	t.Run("an empty block is not written", func(t *testing.T) {
		fsys := NewMemFS()
		f, err := fsys.Create("/r")
		require.NoError(t, err)
		w := NewRunWriter(f, 64)
		require.NoError(t, w.flush())
		_, err = w.Finish(nil)
		require.NoError(t, err)
		assert.Zero(t, memOpen(t, fsys, "/r").Blocks())
	})

	t.Run("an earlier error stops it", func(t *testing.T) {
		f, err := NewMemFS().Create("/r")
		require.NoError(t, err)
		w := NewRunWriter(f, 64)
		w.err = ErrCorrupt
		require.ErrorIs(t, w.flush(), ErrCorrupt)
	})
}

func TestAppendCRC(t *testing.T) {
	t.Run("appends the checksum of the bytes so far", func(t *testing.T) {
		b := appendCRC([]byte("abc"))
		require.Len(t, b, 7)
		assert.Equal(t, []byte("abc"), b[:3])
		_, err := readCheckedBytes(b)
		assert.NoError(t, err)
	})

	t.Run("of nothing is the checksum of nothing", func(t *testing.T) {
		assert.Len(t, appendCRC(nil), 4)
	})
}

// readCheckedBytes verifies a buffer appendCRC produced, as readChecked does for
// a file range.
func readCheckedBytes(b []byte) ([]byte, error) {
	fsys := NewMemFS()
	if err := WriteFileSync(fsys, "/b", b); err != nil {
		return nil, err
	}
	f, err := fsys.Open("/b")
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return readChecked(f, 0, int64(len(b)))
}

func TestRunWriter_Finish(t *testing.T) {
	t.Run("reports the key range, the count and the head", func(t *testing.T) {
		fsys := NewMemFS()
		f, err := fsys.Create("/r")
		require.NoError(t, err)
		w := NewRunWriter(f, 0)
		require.NoError(t, w.Add(u64(1), u64(10)))
		require.NoError(t, w.Add(u64(9), u64(90)))
		info, err := w.Finish([]byte("head!"))
		require.NoError(t, err)
		assert.Equal(t, int64(2), info.Count)
		assert.Equal(t, u64(1), info.MinKey)
		assert.Equal(t, u64(9), info.MaxKey)
		assert.Equal(t, []byte("head!"), info.Head)
		assert.Positive(t, info.Bytes)
	})

	t.Run("the reported size is the file size", func(t *testing.T) {
		fsys := NewMemFS()
		f, err := fsys.Create("/r")
		require.NoError(t, err)
		w := NewRunWriter(f, 64)
		for i := uint64(0); i < 50; i++ {
			require.NoError(t, w.Add(u64(i), u64(i)))
		}
		info, err := w.Finish(nil)
		require.NoError(t, err)
		assert.Equal(t, info.Bytes, memOpen(t, fsys, "/r").Bytes())
	})

	t.Run("flushes the open block", func(t *testing.T) {
		fsys := NewMemFS()
		r := memRun(t, fsys, "/r", map[uint64]uint64{1: 10}, nil, 1<<20)
		assert.Equal(t, 1, r.Blocks())
		assert.Equal(t, int64(1), r.Count())
	})

	t.Run("reports a write that failed", func(t *testing.T) {
		fsys := NewMemFS()
		ff := NewFaultFS(fsys)
		f, err := ff.Create("/r")
		require.NoError(t, err)
		w := NewRunWriter(f, 0)
		require.NoError(t, w.Add(u64(1), nil))
		ff.FailAt(1, 1, ErrInjected, "write")
		_, err = w.Finish(nil)
		assert.ErrorIs(t, err, ErrInjected)
	})

	t.Run("reports a sync that failed", func(t *testing.T) {
		fsys := NewMemFS()
		ff := NewFaultFS(fsys)
		f, err := ff.Create("/r")
		require.NoError(t, err)
		w := NewRunWriter(f, 0)
		require.NoError(t, w.Add(u64(1), nil))
		ff.FailAt(1, 1, ErrInjected, "sync")
		_, err = w.Finish(nil)
		assert.ErrorIs(t, err, ErrInjected)
	})
}

func TestOpenRun(t *testing.T) {
	t.Run("reads the footer, the index and the head", func(t *testing.T) {
		fsys := NewMemFS()
		kvs := map[uint64]uint64{}
		for i := uint64(0); i < 400; i++ {
			kvs[i*3] = i
		}
		r := memRun(t, fsys, "/r", kvs, []byte{1, 2, 3}, 128)
		assert.Equal(t, int64(400), r.Count())
		assert.Equal(t, []byte{1, 2, 3}, r.Head())
		assert.Greater(t, r.Blocks(), 1)
	})

	t.Run("refuses a file too short for a footer", func(t *testing.T) {
		fsys := NewMemFS()
		require.NoError(t, WriteFileSync(fsys, "/r", make([]byte, footerSize-1)))
		_, err := OpenRun(mustOpen(t, fsys, "/r"))
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("refuses a file that is not a run", func(t *testing.T) {
		fsys := NewMemFS()
		require.NoError(t, WriteFileSync(fsys, "/r", make([]byte, footerSize*2)))
		_, err := OpenRun(mustOpen(t, fsys, "/r"))
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("refuses a run cut short anywhere", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 400, 128)
		for _, cut := range []int{1, 10, footerSize, footerSize + 5, len(raw) / 2} {
			require.NoError(t, WriteFileSync(fsys, "/cut", raw[:len(raw)-cut]))
			_, err := OpenRun(mustOpen(t, fsys, "/cut"))
			require.Errorf(t, err, "truncated by %d", cut)
		}
	})

	t.Run("refuses a damaged footer, index or head", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 400, 128)
		for _, off := range []int{len(raw) - 1, len(raw) - footerSize - 1, len(raw) - footerSize - 8} {
			cp := append([]byte(nil), raw...)
			cp[off] ^= 1
			require.NoError(t, WriteFileSync(fsys, "/dmg", cp))
			_, err := OpenRun(mustOpen(t, fsys, "/dmg"))
			require.Errorf(t, err, "byte %d damaged", off)
		}
	})

	t.Run("refuses a version it does not know", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 10, 0)
		cp := append([]byte(nil), raw...)
		foot := cp[len(cp)-footerSize:]
		binary.LittleEndian.PutUint32(foot[8:], runVersion+1)
		binary.LittleEndian.PutUint32(foot[footerSize-4:], crc32Checksum(foot[:footerSize-4]))
		require.NoError(t, WriteFileSync(fsys, "/ver", cp))
		_, err := OpenRun(mustOpen(t, fsys, "/ver"))
		assert.ErrorContains(t, err, "not supported")
	})

	t.Run("refuses offsets that point outside the file", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 10, 0)
		for _, field := range []int{24, 36} { // the offsets of the index and of the head
			for _, off := range []uint64{math.MaxInt64 - 3, math.MaxUint64} {
				cp := append([]byte(nil), raw...)
				foot := cp[len(cp)-footerSize:]
				binary.LittleEndian.PutUint64(foot[field:], off)
				binary.LittleEndian.PutUint32(foot[footerSize-4:], crc32Checksum(foot[:footerSize-4]))
				require.NoError(t, WriteFileSync(fsys, "/off", cp))
				_, err := OpenRun(mustOpen(t, fsys, "/off"))
				assert.ErrorContains(t, err, "footer offsets")
			}
		}
	})

	t.Run("refuses a key length that wraps around", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 10, 0)
		foot := raw[len(raw)-footerSize:]
		off, n := binary.LittleEndian.Uint64(foot[24:]), uint64(binary.LittleEndian.Uint32(foot[32:]))
		ix := raw[off : off+n]
		require.Greater(t, len(ix), binary.MaxVarintLen64+12)
		binary.PutUvarint(ix, math.MaxUint64-3)
		binary.LittleEndian.PutUint32(ix[len(ix)-4:], crc32Checksum(ix[:len(ix)-4]))
		require.NoError(t, WriteFileSync(fsys, "/len", raw))
		_, err := OpenRun(mustOpen(t, fsys, "/len"))
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("opens a run with a damaged data block: only that block is bad", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 400, 128)
		cp := append([]byte(nil), raw...)
		cp[10] ^= 0xff
		require.NoError(t, WriteFileSync(fsys, "/flip", cp))
		r, err := OpenRun(mustOpen(t, fsys, "/flip"))
		require.NoError(t, err)
		assert.Equal(t, []int{0}, r.Verify())
	})
}

func TestReadChecked(t *testing.T) {
	t.Run("returns the payload without the checksum", func(t *testing.T) {
		got, err := readCheckedBytes(appendCRC([]byte("payload")))
		require.NoError(t, err)
		assert.Equal(t, []byte("payload"), got)
	})

	t.Run("refuses a payload whose checksum does not match", func(t *testing.T) {
		b := appendCRC([]byte("payload"))
		b[2] ^= 1
		_, err := readCheckedBytes(b)
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("a read past the end of the file is not an error by itself", func(t *testing.T) {
		// The footer of the last block runs to the end, so an io.EOF with the
		// whole range read is normal.
		got, err := readCheckedBytes(appendCRC(nil))
		require.NoError(t, err)
		assert.Empty(t, got)
	})
}

func TestRunReader_Count(t *testing.T) {
	t.Run("is the number of entries", func(t *testing.T) {
		fsys := NewMemFS()
		assert.Equal(t, int64(3), memRun(t, fsys, "/r", map[uint64]uint64{1: 1, 2: 2, 3: 3}, nil, 0).Count())
	})

	t.Run("is zero for an empty run", func(t *testing.T) {
		fsys := NewMemFS()
		assert.Zero(t, memRun(t, fsys, "/r", nil, nil, 0).Count())
	})
}

func TestRunReader_Blocks(t *testing.T) {
	t.Run("is one block for a small run", func(t *testing.T) {
		fsys := NewMemFS()
		assert.Equal(t, 1, memRun(t, fsys, "/r", map[uint64]uint64{1: 1}, nil, 0).Blocks())
	})

	t.Run("grows with the entries at a small block size", func(t *testing.T) {
		fsys := NewMemFS()
		kvs := map[uint64]uint64{}
		for i := uint64(0); i < 200; i++ {
			kvs[i] = i
		}
		assert.Greater(t, memRun(t, fsys, "/r", kvs, nil, 128).Blocks(), 5)
	})
}

func TestRunReader_Head(t *testing.T) {
	t.Run("is the blob Finish was given", func(t *testing.T) {
		fsys := NewMemFS()
		assert.Equal(t, []byte("head!"), memRun(t, fsys, "/r", map[uint64]uint64{1: 1}, []byte("head!"), 0).Head())
	})

	t.Run("is empty when there was none", func(t *testing.T) {
		fsys := NewMemFS()
		assert.Empty(t, memRun(t, fsys, "/r", map[uint64]uint64{1: 1}, nil, 0).Head())
	})
}

func TestRunReader_Bytes(t *testing.T) {
	t.Run("is the file size", func(t *testing.T) {
		fsys := NewMemFS()
		r := memRun(t, fsys, "/r", map[uint64]uint64{1: 1}, nil, 0)
		raw, err := ReadFile(fsys, "/r")
		require.NoError(t, err)
		assert.Equal(t, int64(len(raw)), r.Bytes())
	})
}

func TestRunReader_readBlock(t *testing.T) {
	t.Run("returns the verified block", func(t *testing.T) {
		fsys := NewMemFS()
		r := memRun(t, fsys, "/r", map[uint64]uint64{1: 10}, nil, 0)
		blk, err := r.readBlock(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(1), binary.LittleEndian.Uint32(blk))
	})

	t.Run("names the damaged block", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 400, 128)
		cp := append([]byte(nil), raw...)
		cp[10] ^= 0xff
		require.NoError(t, WriteFileSync(fsys, "/flip", cp))
		r, err := OpenRun(mustOpen(t, fsys, "/flip"))
		require.NoError(t, err)
		_, err = r.readBlock(0)
		assert.ErrorIs(t, err, ErrCorrupt)
		assert.ErrorContains(t, err, "block 0")
	})
}

func TestDecodeBlock(t *testing.T) {
	t.Run("walks the entries of a block", func(t *testing.T) {
		fsys := NewMemFS()
		r := memRun(t, fsys, "/r", map[uint64]uint64{1: 10, 2: 20}, nil, 0)
		blk, err := r.readBlock(0)
		require.NoError(t, err)
		var keys []uint64
		require.NoError(t, decodeBlock(blk, func(k, v []byte) bool {
			keys = append(keys, binary.BigEndian.Uint64(k))
			return true
		}))
		assert.Equal(t, []uint64{1, 2}, keys)
	})

	t.Run("stops where the caller asks it to", func(t *testing.T) {
		fsys := NewMemFS()
		r := memRun(t, fsys, "/r", map[uint64]uint64{1: 10, 2: 20, 3: 30}, nil, 0)
		blk, err := r.readBlock(0)
		require.NoError(t, err)
		n := 0
		require.NoError(t, decodeBlock(blk, func([]byte, []byte) bool { n++; return false }))
		assert.Equal(t, 1, n)
	})

	t.Run("refuses a block too short to hold its count", func(t *testing.T) {
		assert.ErrorIs(t, decodeBlock([]byte{1, 2}, func([]byte, []byte) bool { return true }), ErrCorrupt)
	})

	t.Run("refuses a block whose entries run past its end", func(t *testing.T) {
		blk := binary.LittleEndian.AppendUint32(nil, 1)
		blk = binary.AppendUvarint(blk, 100) // a key of 100 bytes that is not there
		blk = binary.AppendUvarint(blk, 0)
		assert.ErrorIs(t, decodeBlock(blk, func([]byte, []byte) bool { return true }), ErrCorrupt)
	})

	t.Run("refuses two lengths whose sum wraps", func(t *testing.T) {
		// Checking the SUM against the remaining bytes passed here, because
		// the sum is unsigned and 2^63 + 2^63 is 0, and the key was then
		// sliced out of a block of a few bytes.
		blk := binary.LittleEndian.AppendUint32(nil, 1)
		blk = binary.AppendUvarint(blk, 1<<63)
		blk = binary.AppendUvarint(blk, 1<<63)
		blk = append(blk, 1, 2, 3, 4)
		assert.ErrorIs(t, decodeBlock(blk, func([]byte, []byte) bool { return true }), ErrCorrupt)
	})
}

func TestRunReader_Get(t *testing.T) {
	t.Run("finds every entry of a run of any size", func(t *testing.T) {
		fsys := NewMemFS()
		rnd := rand.New(rand.NewSource(1))
		for _, n := range []int{0, 1, 2, 100, 5000} {
			kvs := map[uint64]uint64{}
			for len(kvs) < n {
				kvs[rnd.Uint64()%100000] = rnd.Uint64()
			}
			r := memRun(t, fsys, fmt.Sprintf("/r%d", n), kvs, []byte("head!"), 256)
			require.Equalf(t, int64(n), r.Count(), "n=%d", n)
			for k, v := range kvs {
				got, ok, err := r.Get(u64(k))
				require.NoErrorf(t, err, "n=%d key %d", n, k)
				require.Truef(t, ok, "n=%d key %d", n, k)
				require.Equalf(t, u64(v), got, "n=%d key %d", n, k)
			}
		}
	})

	t.Run("does not find a key the run lacks", func(t *testing.T) {
		fsys := NewMemFS()
		r := memRun(t, fsys, "/r", map[uint64]uint64{10: 1, 20: 2}, nil, 0)
		for _, k := range []uint64{0, 15, 99} {
			_, ok, err := r.Get(u64(k))
			require.NoErrorf(t, err, "key %d", k)
			require.Falsef(t, ok, "key %d", k)
		}
	})

	t.Run("an empty run finds nothing", func(t *testing.T) {
		fsys := NewMemFS()
		_, ok, err := memRun(t, fsys, "/r", nil, nil, 0).Get(u64(1))
		require.NoError(t, err)
		assert.False(t, ok)
	})

	t.Run("reports a damaged block instead of a miss", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 400, 128)
		cp := append([]byte(nil), raw...)
		cp[10] ^= 0xff
		require.NoError(t, WriteFileSync(fsys, "/flip", cp))
		r, err := OpenRun(mustOpen(t, fsys, "/flip"))
		require.NoError(t, err)
		_, _, err = r.Get(u64(0))
		assert.ErrorIs(t, err, ErrCorrupt)
		v, ok, err := r.Get(u64(399 * 3))
		require.NoError(t, err, "a good block still answers")
		require.True(t, ok)
		assert.Equal(t, u64(399), v)
	})
}

func TestRunReader_Iter(t *testing.T) {
	t.Run("walks every entry in ascending order", func(t *testing.T) {
		fsys := NewMemFS()
		kvs := map[uint64]uint64{}
		for i := uint64(0); i < 300; i++ {
			kvs[i*2] = i
		}
		r := memRun(t, fsys, "/r", kvs, nil, 128)
		it := r.Iter(nil)
		var prev []byte
		n := 0
		for {
			k, v, ok := it.Next()
			if !ok {
				break
			}
			if prev != nil {
				require.Negative(t, bytes.Compare(prev, k), "not ascending")
			}
			prev = append(prev[:0], k...)
			require.Equal(t, kvs[binary.BigEndian.Uint64(k)], binary.BigEndian.Uint64(v))
			n++
		}
		require.NoError(t, it.Err())
		assert.Equal(t, 300, n)
	})

	t.Run("starts at the first key at or above the start", func(t *testing.T) {
		fsys := NewMemFS()
		kvs := map[uint64]uint64{}
		for i := uint64(0); i < 300; i++ {
			kvs[i*2] = i
		}
		r := memRun(t, fsys, "/r", kvs, nil, 128)
		rnd := rand.New(rand.NewSource(2))
		for i := 0; i < 50; i++ {
			start := uint64(rnd.Intn(600))
			k, _, ok := r.Iter(u64(start)).Next()
			if !ok {
				require.GreaterOrEqual(t, start, uint64(599))
				continue
			}
			got := binary.BigEndian.Uint64(k)
			require.GreaterOrEqualf(t, got, start, "start %d", start)
			require.Lessf(t, got, start+2, "start %d: a closer key was skipped", start)
		}
	})

	t.Run("a start past the last key yields nothing", func(t *testing.T) {
		fsys := NewMemFS()
		r := memRun(t, fsys, "/r", map[uint64]uint64{1: 1, 2: 2}, nil, 0)
		_, _, ok := r.Iter(u64(99)).Next()
		assert.False(t, ok)
	})

	t.Run("an empty run yields nothing", func(t *testing.T) {
		fsys := NewMemFS()
		r := memRun(t, fsys, "/r", nil, nil, 0)
		_, _, ok := r.Iter(nil).Next()
		assert.False(t, ok)
		_, _, ok = r.Iter(u64(1)).Next()
		assert.False(t, ok)
	})
}

func TestIter_load(t *testing.T) {
	t.Run("a damaged block stops the iteration with an error", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 400, 128)
		cp := append([]byte(nil), raw...)
		cp[10] ^= 0xff
		require.NoError(t, WriteFileSync(fsys, "/flip", cp))
		r, err := OpenRun(mustOpen(t, fsys, "/flip"))
		require.NoError(t, err)
		it := r.Iter(nil)
		_, _, ok := it.Next()
		assert.False(t, ok)
		assert.ErrorIs(t, it.Err(), ErrCorrupt)
	})
}

func TestIter_Next(t *testing.T) {
	t.Run("crosses block boundaries", func(t *testing.T) {
		fsys := NewMemFS()
		kvs := map[uint64]uint64{}
		for i := uint64(0); i < 200; i++ {
			kvs[i] = i
		}
		r := memRun(t, fsys, "/r", kvs, nil, 64)
		require.Greater(t, r.Blocks(), 1)
		n := 0
		it := r.Iter(nil)
		for _, _, ok := it.Next(); ok; _, _, ok = it.Next() {
			n++
		}
		assert.Equal(t, 200, n)
	})

	t.Run("past the end it keeps reporting the end", func(t *testing.T) {
		fsys := NewMemFS()
		it := memRun(t, fsys, "/r", map[uint64]uint64{1: 1}, nil, 0).Iter(nil)
		_, _, ok := it.Next()
		require.True(t, ok)
		for i := 0; i < 3; i++ {
			_, _, ok = it.Next()
			require.False(t, ok)
		}
	})
}

func TestIter_Err(t *testing.T) {
	t.Run("is nil for a clean run", func(t *testing.T) {
		fsys := NewMemFS()
		it := memRun(t, fsys, "/r", map[uint64]uint64{1: 1}, nil, 0).Iter(nil)
		it.Next()
		assert.NoError(t, it.Err())
	})

	t.Run("is the corruption it met", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 400, 128)
		cp := append([]byte(nil), raw...)
		cp[10] ^= 0xff
		require.NoError(t, WriteFileSync(fsys, "/flip", cp))
		r, err := OpenRun(mustOpen(t, fsys, "/flip"))
		require.NoError(t, err)
		it := r.Iter(nil)
		it.Next()
		assert.Error(t, it.Err())
	})
}

func TestRunReader_Verify(t *testing.T) {
	t.Run("a clean run reports nothing", func(t *testing.T) {
		fsys := NewMemFS()
		kvs := map[uint64]uint64{}
		for i := uint64(0); i < 400; i++ {
			kvs[i] = i
		}
		assert.Nil(t, memRun(t, fsys, "/r", kvs, nil, 128).Verify())
	})

	t.Run("names the damaged blocks", func(t *testing.T) {
		fsys := NewMemFS()
		raw := rawRun(t, fsys, 400, 128)
		cp := append([]byte(nil), raw...)
		cp[10] ^= 0xff
		require.NoError(t, WriteFileSync(fsys, "/flip", cp))
		r, err := OpenRun(mustOpen(t, fsys, "/flip"))
		require.NoError(t, err)
		assert.Equal(t, []int{0}, r.Verify())
	})

	t.Run("an empty run has no block to check", func(t *testing.T) {
		fsys := NewMemFS()
		assert.Nil(t, memRun(t, fsys, "/r", nil, nil, 0).Verify())
	})
}

// FuzzDecodeBlock feeds the block walker arbitrary bytes: a run block comes off
// disk, so no input may panic, and every key and value it hands out must be a
// range of the block it was given.
func FuzzDecodeBlock(f *testing.F) {
	block := func(pairs ...string) []byte {
		buf := binary.LittleEndian.AppendUint32(nil, uint32(len(pairs)/2))
		for i := 0; i < len(pairs); i += 2 {
			buf = binary.AppendUvarint(buf, uint64(len(pairs[i])))
			buf = binary.AppendUvarint(buf, uint64(len(pairs[i+1])))
			buf = append(buf, pairs[i]...)
			buf = append(buf, pairs[i+1]...)
		}
		return buf
	}
	f.Add(block("a", "1", "b", "2"))
	f.Add(block())
	f.Add([]byte(nil))
	f.Add(bytes.Repeat([]byte{0xff}, 32))
	f.Fuzz(func(t *testing.T, data []byte) {
		lo, hi := uintptr(0), uintptr(0)
		if len(data) > 0 {
			lo = uintptr(unsafe.Pointer(&data[0]))
			hi = lo + uintptr(len(data))
		}
		within := func(b []byte) bool {
			if len(b) == 0 {
				return true
			}
			p := uintptr(unsafe.Pointer(&b[0]))
			return p >= lo && p+uintptr(len(b)) <= hi
		}
		seen := 0
		err := decodeBlock(data, func(k, v []byte) bool {
			require.True(t, within(k), "key %d points outside the block", seen)
			require.True(t, within(v), "value %d points outside the block", seen)
			seen++
			return true
		})
		if err != nil {
			require.ErrorIs(t, err, ErrCorrupt)
			return
		}
		require.LessOrEqual(t, seen, len(data), "a block cannot hold more entries than it has bytes")
	})
}
