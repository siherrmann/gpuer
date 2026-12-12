package chunkstore

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/storage/seglog"
)

func TestStore_LoadState(t *testing.T) {
	g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)

	// withState stores a prefix whose last chunk carries a checkpoint.
	withState := func(t *testing.T, dir string, state []byte) (*Store, ModelID, []int32) {
		t.Helper()
		m := testModel(g, "state")
		m.Hybrid = true
		s := openTest(t, dir, nil)
		t.Cleanup(func() { s.Close() })
		toks := randTokens(1, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true, State: state}))
		return s, m, toks
	}

	t.Run("returns the checkpoint byte for byte", func(t *testing.T) {
		state := make([]byte, 50000)
		for i := range state {
			state[i] = byte(i * 7)
		}
		s, m, toks := withState(t, t.TempDir(), state)
		pm := s.LookupPrefix(m, toks, 599)
		require.NotEmpty(t, pm.Hits)
		got, err := s.LoadState(pm.Hits[len(pm.Hits)-1])
		require.NoError(t, err)
		assert.Equal(t, state, got)
	})

	t.Run("is a copy, so a caller may keep it", func(t *testing.T) {
		s, m, toks := withState(t, t.TempDir(), []byte("abc"))
		pm := s.LookupPrefix(m, toks, 599)
		a, err := s.LoadState(pm.Hits[len(pm.Hits)-1])
		require.NoError(t, err)
		a[0] = 'x'
		b, err := s.LoadState(pm.Hits[len(pm.Hits)-1])
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), b)
	})

	t.Run("refuses a chunk without a checkpoint", func(t *testing.T) {
		s, m, toks := withState(t, t.TempDir(), []byte("abc"))
		keys := PrefixKeys(m.FP, toks[:512])
		_, err := s.LoadState(ChunkHit{Key: keys[0]})
		assert.ErrorContains(t, err, "has no state checkpoint")
	})

	t.Run("refuses a chunk the store does not hold", func(t *testing.T) {
		s, _, _ := withState(t, t.TempDir(), []byte("abc"))
		_, err := s.LoadState(ChunkHit{Key: keyN(99)})
		assert.ErrorContains(t, err, "has no state checkpoint")
	})

	t.Run("a damaged checkpoint is reported as corruption", func(t *testing.T) {
		dir := t.TempDir()
		state := make([]byte, 20000)
		for i := range state {
			state[i] = byte(i)
		}
		s, m, toks := withState(t, dir, state)
		pm := s.LookupPrefix(m, toks, 599)
		hit := pm.Hits[len(pm.Hits)-1]
		loc := s.ix.get(hit.Key).StateLoc
		require.NoError(t, s.Close())

		p := filepath.Join(dir, segName0())
		data, err := os.ReadFile(p)
		require.NoError(t, err)
		// the state payload begins behind its header; flip a byte of the data
		off := int(loc.Off) + 20 + payloadBase + 64
		data[off] ^= 0xff
		require.NoError(t, os.WriteFile(p, data, 0o644))

		again := openTest(t, dir, nil)
		defer again.Close()
		pm = again.LookupPrefix(m, toks, 599)
		require.NotEmpty(t, pm.Hits)
		// The log's own record checksum catches it first; the store's per-block
		// checksum is the second line of defence behind it.
		_, err = again.LoadState(pm.Hits[len(pm.Hits)-1])
		assert.ErrorIs(t, err, seglog.ErrCorrupt)
	})
}
