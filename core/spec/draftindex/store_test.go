package draftindex

import (
	"encoding/binary"
	"encoding/json"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/storage/seglog"
)

func TestOpenStore(t *testing.T) {
	t.Run("a RAM-only store has no logs", func(t *testing.T) {
		st := newMemStore(t, nil)
		assert.Nil(t, st.data)
		assert.Nil(t, st.meta)
		assert.Equal(t, uint64(1), st.nextID)
	})

	t.Run("a persistent store opens both logs and a page cache", func(t *testing.T) {
		st := newDiskStore(t, nil)
		assert.NotNil(t, st.data)
		assert.NotNil(t, st.meta)
		assert.NotNil(t, st.pc)
	})

	t.Run("reopens the segments the manifest names", func(t *testing.T) {
		dir := t.TempDir()
		o := Options{Dir: dir}
		o.fill()
		first, err := openStore(o)
		require.NoError(t, err)
		stream := randText(rand.New(rand.NewSource(1)), 600, 20, false)
		seg, err := first.add("t", stream, 0)
		require.NoError(t, err)
		require.NoError(t, first.close())

		again, err := openStore(o)
		require.NoError(t, err)
		defer again.close()
		segs := again.snapshot("t")
		require.Len(t, segs, 1)
		assert.Equal(t, seg.ID, segs[0].ID)
		assert.Equal(t, seg.N, segs[0].N)
		assert.Equal(t, seg.ID+1, again.nextID)
		assert.Zero(t, again.corrupt.Load())
	})

	t.Run("a directory without a manifest is an empty store", func(t *testing.T) {
		st := newDiskStore(t, nil)
		assert.Empty(t, st.segs)
	})

	t.Run("drops a segment it cannot load and rewrites the manifest", func(t *testing.T) {
		dir := t.TempDir()
		o := Options{Dir: dir, RAMSegmentTokens: 1 << 20}
		o.fill()
		st, err := openStore(o)
		require.NoError(t, err)
		_, err = st.add("t", randText(rand.New(rand.NewSource(1)), 600, 20, false), 0)
		require.NoError(t, err)
		require.NoError(t, st.close())

		files, err := filepath.Glob(filepath.Join(dir, "data", "*.seg"))
		require.NoError(t, err)
		require.NotEmpty(t, files)
		damageFile(t, files[0])

		broken, err := openStore(o)
		require.NoError(t, err)
		assert.Positive(t, broken.corrupt.Load())
		assert.Empty(t, broken.snapshot("t"))
		require.NoError(t, broken.close())

		healed, err := openStore(o)
		require.NoError(t, err)
		defer healed.close()
		assert.Zero(t, healed.corrupt.Load())
	})
}

func TestStore_loadSegment(t *testing.T) {
	t.Run("keeps a small segment resident", func(t *testing.T) {
		dir := t.TempDir()
		o := Options{Dir: dir, RAMSegmentTokens: 1 << 20}
		o.fill()
		st, err := openStore(o)
		require.NoError(t, err)
		stream := randText(rand.New(rand.NewSource(1)), 600, 20, false)
		require.NotNil(t, mustAdd(t, st, "t", stream))
		require.NoError(t, st.close())

		again, err := openStore(o)
		require.NoError(t, err)
		defer again.close()
		seg := again.snapshot("t")[0]
		assert.NotNil(t, seg.tok)
		assert.NotNil(t, seg.sa)
	})

	t.Run("leaves a large segment on disk", func(t *testing.T) {
		dir := t.TempDir()
		o := Options{Dir: dir, RAMSegmentTokens: -1}
		o.fill()
		st, err := openStore(o)
		require.NoError(t, err)
		mustAdd(t, st, "t", randText(rand.New(rand.NewSource(1)), 600, 20, false))
		require.NoError(t, st.close())

		again, err := openStore(o)
		require.NoError(t, err)
		defer again.close()
		seg := again.snapshot("t")[0]
		assert.Nil(t, seg.tok)
		assert.Nil(t, seg.sa)
		assert.NotEmpty(t, seg.samLen, "the samples are always resident")
	})

	t.Run("refuses a manifest entry whose record sizes disagree with N", func(t *testing.T) {
		st := newDiskStore(t, nil)
		seg := mustAdd(t, st, "t", randText(rand.New(rand.NewSource(1)), 600, 20, false))
		ms := mseg{ID: seg.ID, Tenant: "t", N: seg.N + 1, Tok: seg.loc.Tok, SA: seg.loc.SA, Samp: seg.loc.Samp}
		_, err := st.loadSegment(ms)
		assert.ErrorContains(t, err, "record sizes disagree")
	})
}

// mustAdd adds a segment and fails the test if it cannot.
func mustAdd(t *testing.T, st *store, tenant string, stream []uint32) *Segment {
	t.Helper()
	seg, err := st.add(tenant, stream, 0)
	require.NoError(t, err)
	require.NotNil(t, seg)
	return seg
}

func TestSegment_encodeSamples(t *testing.T) {
	t.Run("decodeSamples reads back what it wrote", func(t *testing.T) {
		src := BuildSegment(randText(rand.New(rand.NewSource(2)), 900, 20, false))
		dst := &Segment{N: src.N}
		require.NoError(t, dst.decodeSamples(src.encodeSamples()))
		assert.Equal(t, src.samLen, dst.samLen)
		assert.Equal(t, src.samples, dst.samples)
	})

	t.Run("names the sample count and the token count", func(t *testing.T) {
		s := BuildSegment(randText(rand.New(rand.NewSource(2)), 900, 20, false))
		b := s.encodeSamples()
		assert.Equal(t, uint32(len(s.samLen)), binary.LittleEndian.Uint32(b))
		assert.Equal(t, uint32(s.N), binary.LittleEndian.Uint32(b[4:]))
	})
}

func TestSegment_decodeSamples(t *testing.T) {
	src := BuildSegment(randText(rand.New(rand.NewSource(2)), 900, 20, false))

	t.Run("refuses a record shorter than its header", func(t *testing.T) {
		dst := &Segment{N: src.N}
		assert.ErrorContains(t, dst.decodeSamples(make([]byte, 4)), "short sample record")
	})

	t.Run("refuses a record of another segment", func(t *testing.T) {
		dst := &Segment{N: src.N + 1}
		assert.ErrorContains(t, dst.decodeSamples(src.encodeSamples()), "does not match segment")
	})

	t.Run("refuses a record of the wrong size", func(t *testing.T) {
		dst := &Segment{N: src.N}
		b := src.encodeSamples()
		assert.ErrorContains(t, dst.decodeSamples(b[:len(b)-4]), "wrong size")
	})
}

func TestStore_writeManifestLocked(t *testing.T) {
	t.Run("a RAM-only store writes nothing", func(t *testing.T) {
		st := newMemStore(t, nil)
		st.mu.Lock()
		defer st.mu.Unlock()
		assert.NoError(t, st.writeManifestLocked())
	})

	t.Run("names every segment of every tenant, tenants in order", func(t *testing.T) {
		st := newDiskStore(t, nil)
		r := rand.New(rand.NewSource(3))
		mustAdd(t, st, "b", randText(r, 400, 20, false))
		mustAdd(t, st, "a", randText(r, 400, 20, false))

		var last *manifest
		require.NoError(t, st.meta.Scan(func(rec seglog.Record) bool {
			if rec.Kind != kindManifest {
				return true
			}
			var m manifest
			require.NoError(t, json.Unmarshal(rec.Payload, &m))
			last = &m
			return true
		}))
		require.NotNil(t, last)
		require.Len(t, last.Segments, 2)
		assert.Equal(t, "a", last.Segments[0].Tenant)
		assert.Equal(t, "b", last.Segments[1].Tenant)
		assert.Equal(t, 1, last.Version)
		assert.Equal(t, st.nextID, last.NextID)
	})
}

// FuzzSegment_decodeSamples feeds the sample-record decoder arbitrary bytes: a record
// comes back out of the cold tier's log, so no input may panic, and one it
// accepts must hold exactly the samples the segment's token count implies.
func FuzzSegment_decodeSamples(f *testing.F) {
	src := BuildSegment(randText(rand.New(rand.NewSource(2)), 900, 20, false))
	f.Add(src.encodeSamples(), src.N)
	f.Add([]byte(nil), 0)
	f.Add(make([]byte, 8), 0)
	f.Add(binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(nil, 1<<31), 1<<31), 1<<20)
	f.Fuzz(func(t *testing.T, data []byte, n int) {
		dst := &Segment{N: n}
		if err := dst.decodeSamples(data); err != nil {
			return
		}
		want := (n + sampleEvery - 1) / sampleEvery
		require.Len(t, dst.samLen, want)
		require.Len(t, dst.samples, want*sampleKey)
	})
}
