package lsm

import (
	"encoding/json"
	"hash/crc32"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// twoRuns is a manifest of two runs with caller state, for a test to vary.
func twoRuns() *Manifest {
	return &Manifest{
		Gen: 3, Epoch: 7, NextID: 10,
		Runs: []Run{
			{ID: 1, Level: 0, Lo: 1, Hi: 2, Files: []string{"data"}, Count: 5, Bytes: 100, Meta: json.RawMessage(`{"a":1}`)},
			{ID: 2, Level: 1, Lo: 3, Hi: 4, Files: []string{"data", "head"}, Count: 6, Bytes: 200},
		},
		Extra: json.RawMessage(`{"wal":12}`),
	}
}

func TestManifest_Clone(t *testing.T) {
	t.Run("copies every field", func(t *testing.T) {
		m := twoRuns()
		assert.Equal(t, m, m.Clone())
	})

	t.Run("the copy shares no slice with the original", func(t *testing.T) {
		m := twoRuns()
		c := m.Clone()
		c.Runs[0].Files[0] = "other"
		c.Runs[0].Meta[1] = 'x'
		c.Extra[1] = 'x'
		c.Runs = append(c.Runs, Run{ID: 9})
		assert.Equal(t, "data", m.Runs[0].Files[0])
		assert.Equal(t, json.RawMessage(`{"a":1}`), m.Runs[0].Meta)
		assert.Equal(t, json.RawMessage(`{"wal":12}`), m.Extra)
		assert.Len(t, m.Runs, 2)
	})

	t.Run("an empty manifest clones to an empty one", func(t *testing.T) {
		c := (&Manifest{}).Clone()
		assert.Empty(t, c.Runs)
		assert.Empty(t, c.Extra)
	})
}

func TestManifest_Run(t *testing.T) {
	m := twoRuns()

	t.Run("finds a run by id", func(t *testing.T) {
		r, ok := m.Run(2)
		require.True(t, ok)
		assert.Equal(t, 1, r.Level)
	})

	t.Run("does not find one the manifest lacks", func(t *testing.T) {
		_, ok := m.Run(99)
		assert.False(t, ok)
	})
}

func TestManifest_has(t *testing.T) {
	t.Run("agrees with Run", func(t *testing.T) {
		m := twoRuns()
		assert.True(t, m.has(1))
		assert.False(t, m.has(99))
	})
}

func TestManifest_normalize(t *testing.T) {
	t.Run("orders the runs by epoch range, then by id", func(t *testing.T) {
		m := &Manifest{Runs: []Run{
			{ID: 3, Lo: 5, Hi: 6},
			{ID: 2, Lo: 1, Hi: 4},
			{ID: 1, Lo: 1, Hi: 2},
			{ID: 4, Lo: 1, Hi: 2},
		}}
		m.normalize()
		assert.Equal(t, []uint64{1, 4, 2, 3}, runIDs(m))
	})

	t.Run("a manifest that is already ordered is unchanged", func(t *testing.T) {
		m := twoRuns()
		want := m.Clone()
		m.normalize()
		assert.Equal(t, want, m)
	})

	t.Run("an empty manifest normalises", func(t *testing.T) {
		m := &Manifest{}
		assert.NotPanics(t, m.normalize)
	})
}

// runIDs is the run ids of a manifest, in order.
func runIDs(m *Manifest) []uint64 {
	out := make([]uint64, len(m.Runs))
	for i, r := range m.Runs {
		out[i] = r.ID
	}
	return out
}

func TestManifest_equalState(t *testing.T) {
	t.Run("the generation is not part of the state", func(t *testing.T) {
		a, b := twoRuns(), twoRuns()
		b.Gen, b.NextID = 99, 99
		assert.True(t, a.equalState(b))
	})

	t.Run("the epoch is", func(t *testing.T) {
		a, b := twoRuns(), twoRuns()
		b.Epoch++
		assert.False(t, a.equalState(b))
	})

	t.Run("the runs are", func(t *testing.T) {
		a, b := twoRuns(), twoRuns()
		b.Runs[0].Count++
		assert.False(t, a.equalState(b))
	})

	t.Run("the caller's own state is", func(t *testing.T) {
		a, b := twoRuns(), twoRuns()
		b.Extra = json.RawMessage(`{"wal":13}`)
		assert.False(t, a.equalState(b))
	})
}

func TestManifestName(t *testing.T) {
	t.Run("is the zero-padded generation", func(t *testing.T) {
		assert.Equal(t, "manifest-00000000.json", manifestName(0))
		assert.Equal(t, "manifest-00000042.json", manifestName(42))
	})

	t.Run("sorts in generation order as a string", func(t *testing.T) {
		assert.Less(t, manifestName(9), manifestName(10))
	})
}

func TestParseManifestName(t *testing.T) {
	t.Run("reads back what manifestName wrote", func(t *testing.T) {
		for _, g := range []uint64{0, 7, 12345678} {
			got, ok := parseManifestName(manifestName(g))
			require.Truef(t, ok, "generation %d", g)
			require.Equalf(t, g, got, "generation %d", g)
		}
	})

	t.Run("rejects a name that is not a manifest", func(t *testing.T) {
		for _, n := range []string{"CURRENT", "manifest-00000001.json.tmp", "manifest-x.json", "manifest-.json", "runs"} {
			_, ok := parseManifestName(n)
			require.Falsef(t, ok, "name %q", n)
		}
	})
}

func TestEncodeManifest(t *testing.T) {
	t.Run("decodeManifest reads back what it wrote", func(t *testing.T) {
		b, err := encodeManifest(twoRuns())
		require.NoError(t, err)
		got, err := decodeManifest(b)
		require.NoError(t, err)
		assert.Equal(t, twoRuns(), got)
	})

	t.Run("the header names the format, the checksum and the length", func(t *testing.T) {
		m := twoRuns()
		b, err := encodeManifest(m)
		require.NoError(t, err)
		js, err := json.Marshal(m)
		require.NoError(t, err)
		nl := len(b) - len(js)
		assert.Contains(t, string(b[:nl]), manifestMagic)
		assert.Contains(t, string(b[:nl]), "len=")
		assert.Equal(t, js, b[nl:])
		assert.NotZero(t, crc32.Checksum(js, crcTable))
	})

	t.Run("an empty manifest encodes", func(t *testing.T) {
		b, err := encodeManifest(&Manifest{})
		require.NoError(t, err)
		got, err := decodeManifest(b)
		require.NoError(t, err)
		assert.Zero(t, got.Gen)
	})
}

func TestDecodeManifest(t *testing.T) {
	good := func(t *testing.T) []byte {
		t.Helper()
		b, err := encodeManifest(twoRuns())
		require.NoError(t, err)
		return b
	}

	t.Run("refuses a file without a header line", func(t *testing.T) {
		_, err := decodeManifest([]byte("no newline here"))
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("refuses a header of another format", func(t *testing.T) {
		_, err := decodeManifest([]byte("something else\n{}"))
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("refuses a body whose checksum does not match", func(t *testing.T) {
		b := good(t)
		b[len(b)-3] ^= 0xff
		_, err := decodeManifest(b)
		assert.ErrorIs(t, err, ErrCorrupt)
		assert.ErrorContains(t, err, "torn or damaged")
	})

	t.Run("refuses a body cut short by a torn write", func(t *testing.T) {
		b := good(t)
		_, err := decodeManifest(b[:len(b)-10])
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("refuses a body that is not the manifest JSON", func(t *testing.T) {
		js := []byte(`["not an object"]`)
		hdr := manifestMagic + " crc=" + hexCRC(js) + " len=" + itoa(len(js)) + "\n"
		_, err := decodeManifest(append([]byte(hdr), js...))
		assert.ErrorIs(t, err, ErrCorrupt)
		assert.ErrorContains(t, err, "json")
	})
}

// hexCRC is the CRC of b as encodeManifest writes it.
func hexCRC(b []byte) string {
	const hex = "0123456789abcdef"
	v := crc32.Checksum(b, crcTable)
	out := make([]byte, 8)
	for i := 7; i >= 0; i-- {
		out[i] = hex[v&0xf]
		v >>= 4
	}
	return string(out)
}

// itoa is strconv.Itoa without the import.
func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b []byte
	for n > 0 {
		b = append([]byte{byte('0' + n%10)}, b...)
		n /= 10
	}
	return string(b)
}

// FuzzDecodeManifest feeds the manifest parser arbitrary bytes: the manifest is
// the file a store reads before it trusts anything else, so no input may panic,
// and one it accepts must name no run twice.
func FuzzDecodeManifest(f *testing.F) {
	good, err := encodeManifest(twoRuns())
	if err != nil {
		f.Fatal(err)
	}
	f.Add(good)
	f.Add([]byte(nil))
	f.Add([]byte("LSMMANIFEST1 crc=00000000 len=0\n"))
	f.Add([]byte("LSMMANIFEST1 crc=ffffffff len=99999\n{}"))
	f.Fuzz(func(t *testing.T, data []byte) {
		m, err := decodeManifest(data)
		if err != nil {
			require.ErrorIs(t, err, ErrCorrupt)
			return
		}
		require.NotNil(t, m)
		seen := map[uint64]bool{}
		for _, r := range m.Runs {
			require.Falsef(t, seen[r.ID], "run %d listed twice", r.ID)
			seen[r.ID] = true
		}
	})
}
