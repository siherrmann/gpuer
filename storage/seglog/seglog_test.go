package seglog

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoc_Span(t *testing.T) {
	t.Run("is the header plus the payload, rounded up", func(t *testing.T) {
		assert.Equal(t, int64(PageSize), Loc{Len: 100}.Span(PageSize))
		assert.Equal(t, int64(2*PageSize), Loc{Len: PageSize}.Span(PageSize))
	})

	t.Run("without padding it is exactly header plus payload", func(t *testing.T) {
		assert.Equal(t, int64(headerSize+100), Loc{Len: 100}.Span(1))
	})

	t.Run("an empty record still costs its header", func(t *testing.T) {
		assert.Equal(t, int64(headerSize), Loc{}.Span(1))
	})
}

func TestLoc_String(t *testing.T) {
	t.Run("names the segment, the offset and the length", func(t *testing.T) {
		assert.Equal(t, "3:8192+77", Loc{Seg: 3, Off: 8192, Len: 77}.String())
	})
}

func TestOptions_fill(t *testing.T) {
	t.Run("fills in the defaults", func(t *testing.T) {
		var o Options
		o.fill()
		assert.Equal(t, int64(1<<30), o.SegmentBytes)
		assert.Equal(t, PageSize, o.Align)
	})

	t.Run("keeps what was set", func(t *testing.T) {
		o := Options{SegmentBytes: 4096, Align: 1}
		o.fill()
		assert.Equal(t, int64(4096), o.SegmentBytes)
		assert.Equal(t, 1, o.Align)
	})
}

func TestSegName(t *testing.T) {
	t.Run("is the zero-padded number with the suffix", func(t *testing.T) {
		assert.Equal(t, "00000000.seg", segName(0))
		assert.Equal(t, "00000042.seg", segName(42))
	})

	t.Run("sorts in segment order as a string", func(t *testing.T) {
		assert.Less(t, segName(9), segName(10))
	})
}

func TestParseSegName(t *testing.T) {
	t.Run("reads back what segName wrote", func(t *testing.T) {
		for _, n := range []uint32{0, 7, 12345678} {
			got, ok := parseSegName(segName(n))
			require.Truef(t, ok, "segment %d", n)
			require.Equalf(t, n, got, "segment %d", n)
		}
	})

	t.Run("rejects a name that is not a segment", func(t *testing.T) {
		for _, name := range []string{"index.db", "00000001.seg.tmp", "abc.seg", ".seg", "-1.seg"} {
			_, ok := parseSegName(name)
			require.Falsef(t, ok, "name %q", name)
		}
	})
}

func TestRecordSpan(t *testing.T) {
	t.Run("rounds the header plus the payload up to the alignment", func(t *testing.T) {
		assert.Equal(t, int64(512), recordSpan(100, 512))
		assert.Equal(t, int64(1024), recordSpan(512, 512))
	})

	t.Run("an alignment of one is no padding", func(t *testing.T) {
		assert.Equal(t, int64(headerSize+100), recordSpan(100, 1))
	})
}

func TestOpen(t *testing.T) {
	t.Run("creates the directory and starts empty", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "new", "log")
		l, err := Open(dir, Options{})
		require.NoError(t, err)
		defer l.Close()
		assert.DirExists(t, dir)
		assert.Empty(t, l.Segments())
	})

	t.Run("keeps the segments of an earlier run", func(t *testing.T) {
		dir := t.TempDir()
		l, err := Open(dir, Options{SegmentBytes: 32 << 10})
		require.NoError(t, err)
		fill(t, l, 20)
		segs := len(l.Segments())
		require.NoError(t, l.Close())

		again, err := Open(dir, Options{SegmentBytes: 32 << 10})
		require.NoError(t, err)
		defer again.Close()
		assert.Len(t, again.Segments(), segs)
	})

	t.Run("a reopened segment counts as sealed and fully live", func(t *testing.T) {
		// The owner has not replayed its index yet, so nothing may be reclaimed
		// until ResetLive says what is dead.
		dir := t.TempDir()
		l, err := Open(dir, Options{SegmentBytes: 32 << 10})
		require.NoError(t, err)
		fill(t, l, 20)
		require.NoError(t, l.Close())

		again, err := Open(dir, Options{SegmentBytes: 32 << 10})
		require.NoError(t, err)
		defer again.Close()
		for _, si := range again.Segments() {
			require.True(t, si.Sealed)
			require.Equal(t, si.Size, si.Live)
			require.Equal(t, 1.0, si.LiveFraction())
		}
	})

	t.Run("the next append goes behind the segments it found", func(t *testing.T) {
		dir := t.TempDir()
		l, err := Open(dir, Options{SegmentBytes: 32 << 10})
		require.NoError(t, err)
		locs := fill(t, l, 20)
		last := locs[len(locs)-1].Seg
		require.NoError(t, l.Close())

		again, err := Open(dir, Options{SegmentBytes: 32 << 10})
		require.NoError(t, err)
		defer again.Close()
		loc, err := again.Append(1, []byte("late"))
		require.NoError(t, err)
		assert.Equal(t, last+1, loc.Seg)
		assert.Zero(t, loc.Off)
	})

	t.Run("ignores files that are not segments", func(t *testing.T) {
		dir := t.TempDir()
		require.NoError(t, os.WriteFile(filepath.Join(dir, "index.db"), []byte("x"), 0o644))
		l, err := Open(dir, Options{})
		require.NoError(t, err)
		defer l.Close()
		assert.Empty(t, l.Segments())
	})
}

func TestLog_openSegment(t *testing.T) {
	t.Run("creates the segment file", func(t *testing.T) {
		l := newLog(t, Options{})
		s, err := l.openSegment(7, true)
		require.NoError(t, err)
		defer s.f.Close()
		assert.FileExists(t, filepath.Join(l.dir, segName(7)))
		assert.Zero(t, s.size)
	})

	t.Run("refuses to create a segment that exists", func(t *testing.T) {
		l := newLog(t, Options{})
		s, err := l.openSegment(7, true)
		require.NoError(t, err)
		require.NoError(t, s.f.Close())
		_, err = l.openSegment(7, true)
		assert.ErrorIs(t, err, os.ErrExist)
	})

	t.Run("opens an existing segment at its size", func(t *testing.T) {
		l := newLog(t, Options{})
		locs := fill(t, l, 3)
		s, err := l.openSegment(locs[0].Seg, false)
		require.NoError(t, err)
		defer s.f.Close()
		assert.Equal(t, 3*int64(PageSize), s.size)
	})

	t.Run("reports a segment that is not there", func(t *testing.T) {
		l := newLog(t, Options{})
		_, err := l.openSegment(99, false)
		assert.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("an alignment below a page rules Direct out", func(t *testing.T) {
		l := newLog(t, Options{Direct: true, Align: 512})
		fill(t, l, 1)
		s, err := l.segment(0)
		require.NoError(t, err)
		assert.Nil(t, s.rd, "an unbuffered read needs page-aligned offsets")
	})

	t.Run("Direct changes nothing a reader can observe", func(t *testing.T) {
		// Where the platform has no unbuffered mode the option silently has none,
		// so the records must come back the same either way.
		var got [2][]byte
		for i, direct := range []bool{false, true} {
			l := newLog(t, Options{Direct: direct})
			loc, err := l.Append(1, bytes.Repeat([]byte{9}, 9000))
			require.NoError(t, err)
			got[i], _, err = l.Read(loc)
			require.NoError(t, err)
		}
		assert.Equal(t, got[0], got[1])
	})
}

func TestLog_Append(t *testing.T) {
	t.Run("returns the location of the record", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(3, []byte("hello"))
		require.NoError(t, err)
		assert.Zero(t, loc.Seg)
		assert.Zero(t, loc.Off)
		assert.Equal(t, uint32(5), loc.Len)
	})

	t.Run("every record starts on an aligned offset", func(t *testing.T) {
		l := newLog(t, Options{})
		for _, loc := range fill(t, l, 10) {
			require.Zerof(t, loc.Off%PageSize, "record at %v", loc)
		}
	})

	t.Run("records follow one another in one segment", func(t *testing.T) {
		l := newLog(t, Options{Align: 1})
		a, err := l.Append(1, []byte("first"))
		require.NoError(t, err)
		b, err := l.Append(1, []byte("second"))
		require.NoError(t, err)
		assert.Equal(t, a.Off+uint64(a.Span(1)), b.Off)
		assert.Equal(t, a.Seg, b.Seg)
	})

	t.Run("a full segment is sealed and a new one opened", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 3 * PageSize})
		locs := fill(t, l, 7)
		assert.Equal(t, uint32(0), locs[2].Seg)
		assert.Equal(t, uint32(1), locs[3].Seg)
		segs := l.Segments()
		require.Len(t, segs, 3)
		assert.True(t, segs[0].Sealed)
		assert.False(t, segs[2].Sealed, "the last one is still being written")
	})

	t.Run("a record larger than a segment gets a segment of its own", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 2 * PageSize})
		loc, err := l.Append(1, bytes.Repeat([]byte{7}, 10*PageSize))
		require.NoError(t, err)
		got, _, err := l.Read(loc)
		require.NoError(t, err)
		assert.Len(t, got, 10*PageSize)
	})

	t.Run("an empty payload is a record", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(9, nil)
		require.NoError(t, err)
		got, kind, err := l.Read(loc)
		require.NoError(t, err)
		assert.Empty(t, got)
		assert.Equal(t, uint8(9), kind)
	})

	t.Run("counts the payload bytes it wrote", func(t *testing.T) {
		l := newLog(t, Options{})
		_, err := l.Append(1, make([]byte, 700))
		require.NoError(t, err)
		assert.Equal(t, int64(700), l.Stats().AppendedBytes)
	})

	t.Run("fsyncs every record when Sync is set", func(t *testing.T) {
		l := newLog(t, Options{Sync: true})
		loc, err := l.Append(1, []byte("durable"))
		require.NoError(t, err)
		got, _, err := l.Read(loc)
		require.NoError(t, err)
		assert.Equal(t, []byte("durable"), got)
	})

	t.Run("a closed log appends nothing", func(t *testing.T) {
		l := newLog(t, Options{})
		require.NoError(t, l.Close())
		_, err := l.Append(1, []byte("x"))
		assert.ErrorIs(t, err, os.ErrClosed)
	})
}

func TestLog_segment(t *testing.T) {
	t.Run("returns the segment of the number", func(t *testing.T) {
		l := newLog(t, Options{})
		fill(t, l, 1)
		s, err := l.segment(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(0), s.num)
	})

	t.Run("reports a segment the log does not hold", func(t *testing.T) {
		l := newLog(t, Options{})
		_, err := l.segment(5)
		assert.ErrorContains(t, err, "no segment 5")
	})

	t.Run("reports a closed log", func(t *testing.T) {
		l := newLog(t, Options{})
		fill(t, l, 1)
		require.NoError(t, l.Close())
		_, err := l.segment(0)
		assert.ErrorIs(t, err, os.ErrClosed)
	})
}

func TestLog_Read(t *testing.T) {
	for _, direct := range []bool{false, true} {
		name := "buffered"
		if direct {
			name = "unbuffered"
		}

		t.Run("returns the payload and the kind, "+name, func(t *testing.T) {
			l := newLog(t, Options{SegmentBytes: 64 << 10, Direct: direct})
			var locs []Loc
			var want [][]byte
			for i := 0; i < 50; i++ {
				p := bytes.Repeat([]byte{byte(i)}, 1000+i*137)
				loc, err := l.Append(uint8(i%3), p)
				require.NoError(t, err)
				locs, want = append(locs, loc), append(want, p)
			}
			require.GreaterOrEqual(t, len(l.Segments()), 2, "the records must span segments")
			for i, loc := range locs {
				got, kind, err := l.Read(loc)
				require.NoErrorf(t, err, "record %d", i)
				require.Equalf(t, uint8(i%3), kind, "record %d", i)
				require.Equalf(t, want[i], got, "record %d", i)
			}
		})
	}

	t.Run("reports a damaged payload", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, []byte("hello world"))
		require.NoError(t, err)
		s, err := l.segment(loc.Seg)
		require.NoError(t, err)
		_, err = s.f.WriteAt([]byte{0xff}, int64(loc.Off)+headerSize+2)
		require.NoError(t, err)
		_, _, err = l.Read(loc)
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("reports a damaged header", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, []byte("hello world"))
		require.NoError(t, err)
		s, err := l.segment(loc.Seg)
		require.NoError(t, err)
		_, err = s.f.WriteAt([]byte{0xff}, int64(loc.Off)+4)
		require.NoError(t, err)
		_, _, err = l.Read(loc)
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("reports a location of a segment that is gone", func(t *testing.T) {
		l := newLog(t, Options{})
		_, _, err := l.Read(Loc{Seg: 9, Len: 4})
		assert.ErrorContains(t, err, "no segment 9")
	})

	t.Run("counts the reads", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, []byte("x"))
		require.NoError(t, err)
		before := l.Stats().Reads
		_, _, err = l.Read(loc)
		require.NoError(t, err)
		assert.Equal(t, before+1, l.Stats().Reads)
	})
}

func TestLog_ReadRange(t *testing.T) {
	for _, direct := range []bool{false, true} {
		name := "buffered"
		if direct {
			name = "unbuffered"
		}

		t.Run("returns the slice of the payload, "+name, func(t *testing.T) {
			l := newLog(t, Options{SegmentBytes: 64 << 10, Direct: direct})
			for i := 0; i < 20; i++ {
				p := bytes.Repeat([]byte{byte(i)}, 1000+i*137)
				loc, err := l.Append(1, p)
				require.NoError(t, err)
				got, err := l.ReadRange(loc, 10, 500)
				require.NoErrorf(t, err, "record %d", i)
				require.Equalf(t, p[10:510], got, "record %d", i)
			}
		})
	}

	t.Run("reads the last byte of the payload", func(t *testing.T) {
		l := newLog(t, Options{})
		p := []byte("abcdef")
		loc, err := l.Append(1, p)
		require.NoError(t, err)
		got, err := l.ReadRange(loc, 5, 1)
		require.NoError(t, err)
		assert.Equal(t, []byte("f"), got)
	})

	t.Run("an empty range reads nothing", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, []byte("abc"))
		require.NoError(t, err)
		got, err := l.ReadRange(loc, 1, 0)
		require.NoError(t, err)
		assert.Empty(t, got)
	})

	t.Run("refuses a range outside the record", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, []byte("abc"))
		require.NoError(t, err)
		for _, c := range [][2]int{{0, 4}, {3, 1}, {-1, 1}, {0, -1}} {
			_, err := l.ReadRange(loc, c[0], c[1])
			require.ErrorContainsf(t, err, "outside record", "range %d+%d", c[0], c[1])
		}
	})

	t.Run("counts only the bytes it returned", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, make([]byte, 4000))
		require.NoError(t, err)
		before := l.Stats().ReadBytes
		_, err = l.ReadRange(loc, 0, 100)
		require.NoError(t, err)
		assert.Equal(t, before+100, l.Stats().ReadBytes)
	})
}

func TestLog_readRaw(t *testing.T) {
	t.Run("reads the whole span of the record", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(2, []byte("payload"))
		require.NoError(t, err)
		buf := make([]byte, loc.Span(PageSize))
		require.NoError(t, l.readRaw(loc, buf))
		assert.Equal(t, recMagic, binary.LittleEndian.Uint32(buf))
		assert.Equal(t, byte(2), buf[12])
	})

	t.Run("reports a segment that is gone", func(t *testing.T) {
		l := newLog(t, Options{})
		assert.Error(t, l.readRaw(Loc{Seg: 3}, make([]byte, PageSize)))
	})

	t.Run("the last record of a segment is read despite the end of the file", func(t *testing.T) {
		l := newLog(t, Options{Align: 1})
		loc, err := l.Append(1, []byte("tail"))
		require.NoError(t, err)
		buf := make([]byte, loc.Span(1))
		assert.NoError(t, l.readRaw(loc, buf))
	})
}

func TestDecode(t *testing.T) {
	// encode is Append's header layout, so a test can damage one field at a time.
	encode := func(kind uint8, payload []byte) []byte {
		buf := make([]byte, headerSize+len(payload))
		binary.LittleEndian.PutUint32(buf[0:], recMagic)
		binary.LittleEndian.PutUint32(buf[4:], uint32(len(payload)))
		binary.LittleEndian.PutUint32(buf[8:], crc32.Checksum(payload, crcTable))
		buf[12] = kind
		copy(buf[headerSize:], payload)
		binary.LittleEndian.PutUint32(buf[16:], crc32.Checksum(buf[:16], crcTable))
		return buf
	}

	t.Run("returns the payload and the kind", func(t *testing.T) {
		p, kind, err := decode(encode(5, []byte("abc")), Loc{Len: 3})
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), p)
		assert.Equal(t, uint8(5), kind)
	})

	t.Run("rejects a buffer shorter than a header", func(t *testing.T) {
		_, _, err := decode(make([]byte, headerSize-1), Loc{})
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("rejects a buffer that is not a record", func(t *testing.T) {
		_, _, err := decode(make([]byte, headerSize), Loc{})
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("rejects a torn header", func(t *testing.T) {
		b := encode(1, []byte("abc"))
		b[12] = 9 // the kind is covered by the header checksum
		_, _, err := decode(b, Loc{Len: 3})
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("rejects a length the location disagrees with", func(t *testing.T) {
		_, _, err := decode(encode(1, []byte("abc")), Loc{Len: 2})
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("rejects a damaged payload", func(t *testing.T) {
		b := encode(1, []byte("abc"))
		b[headerSize] ^= 1
		_, _, err := decode(b, Loc{Len: 3})
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("rejects a payload the buffer cannot hold", func(t *testing.T) {
		b := encode(1, []byte("abc"))
		_, _, err := decode(b[:headerSize+2], Loc{Len: 3})
		assert.ErrorIs(t, err, ErrCorrupt)
	})
}

func TestLog_Free(t *testing.T) {
	t.Run("takes the span of the record off the live bytes", func(t *testing.T) {
		l := newLog(t, Options{})
		locs := fill(t, l, 4)
		before := l.Segments()[0].Live
		l.Free(locs[0])
		assert.Equal(t, before-locs[0].Span(PageSize), l.Segments()[0].Live)
	})

	t.Run("a location of a segment that is gone is ignored", func(t *testing.T) {
		l := newLog(t, Options{})
		fill(t, l, 1)
		assert.NotPanics(t, func() { l.Free(Loc{Seg: 9, Len: 10}) })
	})

	t.Run("the record is still readable: Free is accounting only", func(t *testing.T) {
		l := newLog(t, Options{})
		locs := fill(t, l, 2)
		l.Free(locs[0])
		got, _, err := l.Read(locs[0])
		require.NoError(t, err)
		assert.Equal(t, recPayload(0), got)
	})
}

func TestLog_ResetLive(t *testing.T) {
	t.Run("sets the counters from the recovered index", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 2 * PageSize})
		fill(t, l, 6)
		l.ResetLive(map[uint32]int64{0: 10, 1: 20})
		segs := l.Segments()
		require.Len(t, segs, 3)
		assert.Equal(t, int64(10), segs[0].Live)
		assert.Equal(t, int64(20), segs[1].Live)
		assert.Zero(t, segs[2].Live, "a segment the index does not mention holds nothing live")
	})
}

func TestLog_Scan(t *testing.T) {
	t.Run("walks every record in write order", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 32 << 10})
		fill(t, l, 20)
		got := scanAll(t, l)
		require.Len(t, got, 20)
		for i, s := range got {
			require.Equalf(t, string(recPayload(i)), s, "record %d", i)
		}
	})

	t.Run("walks the segments of a reopened log", func(t *testing.T) {
		dir := t.TempDir()
		l, err := Open(dir, Options{SegmentBytes: 32 << 10})
		require.NoError(t, err)
		fill(t, l, 20)
		require.NoError(t, l.Close())
		again, err := Open(dir, Options{SegmentBytes: 32 << 10})
		require.NoError(t, err)
		defer again.Close()
		assert.Len(t, scanAll(t, again), 20)
	})

	t.Run("stops where the caller asks it to", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 32 << 10})
		fill(t, l, 20)
		n := 0
		require.NoError(t, l.Scan(func(Record) bool { n++; return n < 5 }))
		assert.Equal(t, 5, n)
	})

	t.Run("stops a segment at its first torn record", func(t *testing.T) {
		// A crash can only damage the tail, so the records before it stay
		// readable and everything behind it is dropped.
		l := newLog(t, Options{Align: 1})
		locs := fill(t, l, 10)
		s, err := l.segment(0)
		require.NoError(t, err)
		_, err = s.f.WriteAt([]byte{0xff}, int64(locs[5].Off)+4)
		require.NoError(t, err)
		assert.Len(t, scanAll(t, l), 5)
	})

	t.Run("an empty log scans nothing", func(t *testing.T) {
		assert.Empty(t, scanAll(t, newLog(t, Options{})))
	})
}

func TestLog_scanSegment(t *testing.T) {
	t.Run("walks the records of that segment only", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 2 * PageSize})
		fill(t, l, 6)
		s, err := l.segment(1)
		require.NoError(t, err)
		var got []string
		assert.True(t, l.scanSegment(s, func(r Record) bool {
			got = append(got, string(r.Payload))
			return true
		}))
		assert.Equal(t, []string{string(recPayload(2)), string(recPayload(3))}, got)
	})

	t.Run("reports that the caller asked to stop", func(t *testing.T) {
		l := newLog(t, Options{})
		fill(t, l, 4)
		s, err := l.segment(0)
		require.NoError(t, err)
		assert.False(t, l.scanSegment(s, func(Record) bool { return false }))
	})
}

func TestLog_scanSegmentFrom(t *testing.T) {
	t.Run("starts at the record boundary it is given", func(t *testing.T) {
		l := newLog(t, Options{})
		locs := fill(t, l, 5)
		s, err := l.segment(0)
		require.NoError(t, err)
		var got []string
		l.scanSegmentFrom(s, int64(locs[3].Off), func(r Record) bool {
			got = append(got, string(r.Payload))
			return true
		})
		assert.Equal(t, []string{string(recPayload(3)), string(recPayload(4))}, got)
	})

	t.Run("a start behind the last record reads nothing", func(t *testing.T) {
		l := newLog(t, Options{})
		fill(t, l, 2)
		s, err := l.segment(0)
		require.NoError(t, err)
		n := 0
		assert.True(t, l.scanSegmentFrom(s, s.size, func(Record) bool { n++; return true }))
		assert.Zero(t, n)
	})
}

func TestSegmentInfo_LiveFraction(t *testing.T) {
	t.Run("is the live share of the segment", func(t *testing.T) {
		assert.Equal(t, 0.25, SegmentInfo{Size: 400, Live: 100}.LiveFraction())
	})

	t.Run("an empty segment counts as fully live, so it is not compacted", func(t *testing.T) {
		assert.Equal(t, 1.0, SegmentInfo{}.LiveFraction())
	})
}

func TestLog_Segments(t *testing.T) {
	t.Run("lists every segment, oldest first", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 2 * PageSize})
		fill(t, l, 6)
		segs := l.Segments()
		require.Len(t, segs, 3)
		for i, si := range segs {
			require.Equalf(t, uint32(i), si.Seg, "entry %d", i)
			require.Equalf(t, 2*int64(PageSize), si.Size, "entry %d", i)
		}
	})

	t.Run("an empty log has no segment", func(t *testing.T) {
		assert.Empty(t, newLog(t, Options{}).Segments())
	})
}

func TestLog_CompactSegment(t *testing.T) {
	t.Run("rewrites the live records and deletes the segment", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 4 * PageSize})
		locs := fill(t, l, 8)
		l.Seal()
		live := map[Loc]bool{locs[1]: true, locs[3]: true}
		moved := map[Loc]Loc{}
		require.NoError(t, l.CompactSegment(0,
			func(r Record) bool { return live[r.Loc] },
			func(old, new Loc) error { moved[old] = new; return nil }))

		assert.NoFileExists(t, filepath.Join(l.dir, segName(0)))
		require.Len(t, moved, 2)
		for old, new := range moved {
			got, _, err := l.Read(new)
			require.NoError(t, err)
			require.Equal(t, old.Len, new.Len)
			require.NotEmpty(t, got)
		}
	})

	t.Run("a segment that is still active is refused", func(t *testing.T) {
		l := newLog(t, Options{})
		fill(t, l, 2)
		err := l.CompactSegment(0, func(Record) bool { return true }, func(Loc, Loc) error { return nil })
		assert.ErrorContains(t, err, "still active")
	})

	t.Run("a segment that is not there is refused", func(t *testing.T) {
		l := newLog(t, Options{})
		err := l.CompactSegment(5, func(Record) bool { return true }, func(Loc, Loc) error { return nil })
		assert.ErrorContains(t, err, "no segment 5")
	})

	t.Run("an error from relocate stops it and keeps the segment", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 4 * PageSize})
		fill(t, l, 8)
		l.Seal()
		want := fmt.Errorf("index is gone")
		err := l.CompactSegment(0, func(Record) bool { return true }, func(Loc, Loc) error { return want })
		assert.ErrorIs(t, err, want)
		assert.FileExists(t, filepath.Join(l.dir, segName(0)))
	})

	t.Run("a segment with nothing live is just dropped", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 4 * PageSize})
		fill(t, l, 8)
		l.Seal()
		moved := 0
		require.NoError(t, l.CompactSegment(0,
			func(Record) bool { return false },
			func(Loc, Loc) error { moved++; return nil }))
		assert.Zero(t, moved)
		assert.NoFileExists(t, filepath.Join(l.dir, segName(0)))
	})
}

func TestLog_dropSegment(t *testing.T) {
	t.Run("closes and removes the segment", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 2 * PageSize})
		fill(t, l, 4)
		require.NoError(t, l.dropSegment(0))
		assert.NoFileExists(t, filepath.Join(l.dir, segName(0)))
		_, err := l.segment(0)
		assert.Error(t, err)
	})

	t.Run("a segment that is not there is no error", func(t *testing.T) {
		assert.NoError(t, newLog(t, Options{}).dropSegment(9))
	})
}

func TestLog_Compact(t *testing.T) {
	t.Run("reclaims the sealed segments below the threshold", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 16 << 10, Align: 512})
		index := map[int]Loc{}
		for i := 0; i < 40; i++ {
			loc, err := l.Append(1, []byte(fmt.Sprintf("%04d%s", i, bytes.Repeat([]byte("x"), 1500))))
			require.NoError(t, err)
			index[i] = loc
		}
		l.Seal()
		for i := 0; i < 40; i++ {
			if i%5 != 0 { // keep one in five live
				l.Free(index[i])
				delete(index, i)
			}
		}
		byLoc := map[Loc]int{}
		for k, v := range index {
			byLoc[v] = k
		}
		n, err := l.Compact(0.5,
			func(r Record) bool { _, ok := byLoc[r.Loc]; return ok },
			func(old, nw Loc) error { index[byLoc[old]] = nw; return nil })
		require.NoError(t, err)
		assert.Positive(t, n)
		for k, loc := range index {
			p, _, err := l.Read(loc)
			require.NoErrorf(t, err, "key %d", k)
			require.Equalf(t, fmt.Sprintf("%04d", k), string(p[:4]), "key %d", k)
		}
	})

	t.Run("leaves a segment above the threshold alone", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 4 * PageSize})
		fill(t, l, 8)
		l.Seal()
		n, err := l.Compact(0.5, func(Record) bool { return true }, func(Loc, Loc) error { return nil })
		require.NoError(t, err)
		assert.Zero(t, n)
		assert.FileExists(t, filepath.Join(l.dir, segName(0)))
	})

	t.Run("never compacts the segment it is appending to", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 4 * PageSize})
		locs := fill(t, l, 2)
		l.Free(locs[0])
		l.Free(locs[1])
		n, err := l.Compact(0.5, func(Record) bool { return false }, func(Loc, Loc) error { return nil })
		require.NoError(t, err)
		assert.Zero(t, n)
	})

	t.Run("an empty log reclaims nothing", func(t *testing.T) {
		n, err := newLog(t, Options{}).Compact(0.5, func(Record) bool { return true }, func(Loc, Loc) error { return nil })
		require.NoError(t, err)
		assert.Zero(t, n)
	})
}

func TestLog_Seal(t *testing.T) {
	t.Run("the next record starts a new segment", func(t *testing.T) {
		l := newLog(t, Options{})
		a, err := l.Append(1, []byte("before"))
		require.NoError(t, err)
		l.Seal()
		b, err := l.Append(1, []byte("after"))
		require.NoError(t, err)
		assert.Equal(t, a.Seg+1, b.Seg)
	})

	t.Run("the sealed segment becomes compactable", func(t *testing.T) {
		l := newLog(t, Options{})
		fill(t, l, 2)
		require.False(t, l.Segments()[0].Sealed)
		l.Seal()
		assert.True(t, l.Segments()[0].Sealed)
	})

	t.Run("sealing nothing is harmless", func(t *testing.T) {
		l := newLog(t, Options{})
		assert.NotPanics(t, l.Seal)
		assert.NotPanics(t, l.Seal)
	})
}

func TestLog_Sync(t *testing.T) {
	t.Run("flushes the active segment", func(t *testing.T) {
		l := newLog(t, Options{})
		fill(t, l, 1)
		assert.NoError(t, l.Sync())
	})

	t.Run("without an active segment there is nothing to flush", func(t *testing.T) {
		l := newLog(t, Options{})
		assert.NoError(t, l.Sync())
		fill(t, l, 1)
		l.Seal()
		assert.NoError(t, l.Sync())
	})
}

func TestLog_Stats(t *testing.T) {
	t.Run("counts what was appended and read", func(t *testing.T) {
		l := newLog(t, Options{})
		locs := fill(t, l, 3)
		_, _, err := l.Read(locs[0])
		require.NoError(t, err)
		st := l.Stats()
		assert.Equal(t, int64(3*len(recPayload(0))), st.AppendedBytes)
		assert.Equal(t, int64(1), st.Reads)
		assert.Equal(t, int64(PageSize), st.ReadBytes)
	})

	t.Run("sums the disk and live bytes of the segments", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 2 * PageSize})
		locs := fill(t, l, 4)
		st := l.Stats()
		assert.Equal(t, int64(4*PageSize), st.DiskBytes)
		assert.Equal(t, st.DiskBytes, st.LiveBytes)
		l.Free(locs[0])
		assert.Equal(t, st.LiveBytes-int64(PageSize), l.Stats().LiveBytes)
	})

	t.Run("an empty log counts nothing", func(t *testing.T) {
		assert.Equal(t, Stats{}, newLog(t, Options{}).Stats())
	})
}

func TestLog_Close(t *testing.T) {
	t.Run("closes the log and refuses further work", func(t *testing.T) {
		l := newLog(t, Options{})
		locs := fill(t, l, 1)
		require.NoError(t, l.Close())
		_, _, err := l.Read(locs[0])
		assert.ErrorIs(t, err, os.ErrClosed)
	})

	t.Run("closing twice is harmless", func(t *testing.T) {
		l := newLog(t, Options{})
		require.NoError(t, l.Close())
		assert.NoError(t, l.Close())
	})

	t.Run("the records stay on disk", func(t *testing.T) {
		dir := t.TempDir()
		l, err := Open(dir, Options{})
		require.NoError(t, err)
		fill(t, l, 5)
		require.NoError(t, l.Close())
		again, err := Open(dir, Options{})
		require.NoError(t, err)
		defer again.Close()
		assert.Len(t, scanAll(t, again), 5)
	})
}

func TestLog_After(t *testing.T) {
	t.Run("is the position right behind the record", func(t *testing.T) {
		l := newLog(t, Options{Align: 1})
		loc, err := l.Append(1, []byte("abc"))
		require.NoError(t, err)
		assert.Equal(t, Loc{Seg: loc.Seg, Off: loc.Off + uint64(headerSize+3)}, l.After(loc))
	})

	t.Run("is where the next record of the segment starts", func(t *testing.T) {
		l := newLog(t, Options{})
		locs := fill(t, l, 2)
		assert.Equal(t, locs[1].Off, l.After(locs[0]).Off)
	})
}

func TestLog_ScanFrom(t *testing.T) {
	t.Run("resumes after the last handled record", func(t *testing.T) {
		l := newLog(t, Options{Align: 1, SegmentBytes: 200})
		locs := fill(t, l, 30)
		require.NotZero(t, locs[len(locs)-1].Seg, "the log must span several segments")

		read := func(from Loc) (out []string) {
			require.NoError(t, l.ScanFrom(from, func(r Record) bool {
				out = append(out, string(r.Payload))
				return true
			}))
			return
		}
		require.Len(t, read(Loc{}), 30, "the zero position is the beginning")
		for _, i := range []int{0, 7, 14, 28, 29} {
			got := read(l.After(locs[i]))
			require.Lenf(t, got, 29-i, "after record %d", i)
			if len(got) > 0 {
				require.Equalf(t, string(recPayload(i+1)), got[0], "after record %d", i)
			}
		}

		// The position behind the last record is a valid watermark: nothing new,
		// then exactly the record that arrives after it.
		end := l.After(locs[29])
		require.Empty(t, read(end))
		_, err := l.Append(1, []byte("late"))
		require.NoError(t, err)
		assert.Equal(t, []string{"late"}, read(end))
	})

	t.Run("stops where the caller asks it to", func(t *testing.T) {
		l := newLog(t, Options{Align: 1, SegmentBytes: 200})
		fill(t, l, 30)
		n := 0
		require.NoError(t, l.ScanFrom(Loc{}, func(Record) bool { n++; return n < 3 }))
		assert.Equal(t, 3, n)
	})

	t.Run("skips the segments before the position", func(t *testing.T) {
		l := newLog(t, Options{SegmentBytes: 2 * PageSize})
		locs := fill(t, l, 6)
		var got []string
		require.NoError(t, l.ScanFrom(Loc{Seg: locs[4].Seg}, func(r Record) bool {
			got = append(got, string(r.Payload))
			return true
		}))
		assert.Equal(t, []string{string(recPayload(4)), string(recPayload(5))}, got)
	})
}

// FuzzDecode feeds the record decoder arbitrary segment bytes with an arbitrary
// length claim: a segment is read back after a crash or a torn write, so no
// input may panic, and a record the decoder accepts must be the length its Loc
// claims and lie inside the buffer it came from.
func FuzzDecode(f *testing.F) {
	rec := func(kind uint8, payload []byte) []byte {
		buf := make([]byte, headerSize+len(payload))
		binary.LittleEndian.PutUint32(buf[0:], recMagic)
		binary.LittleEndian.PutUint32(buf[4:], uint32(len(payload)))
		binary.LittleEndian.PutUint32(buf[8:], crc32.Checksum(payload, crcTable))
		buf[12] = kind
		copy(buf[headerSize:], payload)
		binary.LittleEndian.PutUint32(buf[16:], crc32.Checksum(buf[:16], crcTable))
		return buf
	}
	f.Add(rec(1, []byte("abc")), uint32(3))
	f.Add(rec(0, nil), uint32(0))
	f.Add([]byte(nil), uint32(0))
	f.Add(make([]byte, headerSize), uint32(0))
	f.Add(bytes.Repeat([]byte{0xff}, 4*headerSize), uint32(1<<31))
	f.Fuzz(func(t *testing.T, data []byte, length uint32) {
		payload, _, err := decode(data, Loc{Len: length})
		if err != nil {
			require.ErrorIs(t, err, ErrCorrupt, "the only failure a damaged record may report")
			return
		}
		require.Len(t, payload, int(length))
		require.LessOrEqual(t, headerSize+len(payload), len(data))
	})
}
