package chunkstore

import (
	"encoding/binary"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestChunkKey_String(t *testing.T) {
	t.Run("is the first eight bytes in hex", func(t *testing.T) {
		var k ChunkKey
		k[0], k[7] = 0xab, 0xcd
		assert.Equal(t, "ab000000000000cd", k.String())
	})

	t.Run("is short enough for a log line", func(t *testing.T) {
		assert.Len(t, ChunkKey{}.String(), 16)
	})
}

func TestChunkKey_Hex(t *testing.T) {
	t.Run("is the whole key", func(t *testing.T) {
		var k ChunkKey
		k[31] = 1
		assert.Len(t, k.Hex(), 64)
		assert.Equal(t, hex.EncodeToString(k[:]), k.Hex())
	})
}

func TestChunkKey_IsZero(t *testing.T) {
	t.Run("the zero key is zero", func(t *testing.T) {
		assert.True(t, ChunkKey{}.IsZero())
	})

	t.Run("any other key is not", func(t *testing.T) {
		var k ChunkKey
		k[31] = 1
		assert.False(t, k.IsZero())
	})
}

func TestFingerprint_String(t *testing.T) {
	t.Run("is the first eight bytes in hex", func(t *testing.T) {
		var f Fingerprint
		f[0] = 0xff
		assert.Equal(t, "ff00000000000000", f.String())
	})
}

func TestNewFingerprint(t *testing.T) {
	t.Run("the version is part of the fingerprint", func(t *testing.T) {
		assert.NotEqual(t, NewFingerprint("v1").Sum(), NewFingerprint("v2").Sum())
	})

	t.Run("the same version gives the same fingerprint", func(t *testing.T) {
		assert.Equal(t, NewFingerprint("v1").Sum(), NewFingerprint("v1").Sum())
	})
}

func TestFingerprintBuilder_field(t *testing.T) {
	t.Run("the field name is part of the fingerprint", func(t *testing.T) {
		a := NewFingerprint("v").Str("a", "x").Sum()
		b := NewFingerprint("v").Str("b", "x").Sum()
		assert.NotEqual(t, a, b)
	})

	t.Run("two field sets never collide by concatenation", func(t *testing.T) {
		// The lengths are hashed too, so "ab" + "c" cannot look like "a" + "bc".
		a := NewFingerprint("v").Str("x", "ab").Str("y", "c").Sum()
		b := NewFingerprint("v").Str("x", "a").Str("y", "bc").Sum()
		assert.NotEqual(t, a, b)
	})

	t.Run("the order of the fields matters", func(t *testing.T) {
		a := NewFingerprint("v").Str("x", "1").Str("y", "2").Sum()
		b := NewFingerprint("v").Str("y", "2").Str("x", "1").Sum()
		assert.NotEqual(t, a, b)
	})
}

func TestFingerprintBuilder_Str(t *testing.T) {
	t.Run("another value gives another fingerprint", func(t *testing.T) {
		assert.NotEqual(t,
			NewFingerprint("v").Str("arch", "gemma").Sum(),
			NewFingerprint("v").Str("arch", "llama").Sum())
	})

	t.Run("an empty value is a value", func(t *testing.T) {
		assert.NotEqual(t, NewFingerprint("v").Str("a", "").Sum(), NewFingerprint("v").Sum())
	})
}

func TestFingerprintBuilder_Int(t *testing.T) {
	t.Run("another value gives another fingerprint", func(t *testing.T) {
		assert.NotEqual(t,
			NewFingerprint("v").Int("layers", 32).Sum(),
			NewFingerprint("v").Int("layers", 33).Sum())
	})

	t.Run("a negative value is a value", func(t *testing.T) {
		assert.NotEqual(t, NewFingerprint("v").Int("a", -1).Sum(), NewFingerprint("v").Int("a", 1).Sum())
	})
}

func TestFingerprintBuilder_Float(t *testing.T) {
	t.Run("the exact bits matter, so a RoPE theta change invalidates the KV", func(t *testing.T) {
		assert.NotEqual(t,
			NewFingerprint("v").Float("theta", 10000).Sum(),
			NewFingerprint("v").Float("theta", 10000.0000001).Sum())
	})
}

func TestFingerprintBuilder_Bytes(t *testing.T) {
	t.Run("another value gives another fingerprint", func(t *testing.T) {
		assert.NotEqual(t,
			NewFingerprint("v").Bytes("weights", []byte{1}).Sum(),
			NewFingerprint("v").Bytes("weights", []byte{2}).Sum())
	})

	t.Run("an empty value is a value", func(t *testing.T) {
		assert.NotEqual(t, NewFingerprint("v").Bytes("a", nil).Sum(), NewFingerprint("v").Sum())
	})

	t.Run("it is the same field encoding as the typed helpers", func(t *testing.T) {
		assert.Equal(t,
			NewFingerprint("v").Str("a", "xy").Sum(),
			NewFingerprint("v").Bytes("a", []byte("xy")).Sum())
	})
}

func TestFingerprintBuilder_Sum(t *testing.T) {
	t.Run("may be taken more than once", func(t *testing.T) {
		b := NewFingerprint("v").Str("a", "1")
		assert.Equal(t, b.Sum(), b.Sum())
	})

	t.Run("a field added afterwards changes it", func(t *testing.T) {
		b := NewFingerprint("v")
		first := b.Sum()
		b.Str("a", "1")
		assert.NotEqual(t, first, b.Sum())
	})
}

func TestFileIdentity(t *testing.T) {
	// write builds a file of n bytes whose content depends on seed.
	write := func(t *testing.T, name string, n int, seed byte) string {
		t.Helper()
		p := filepath.Join(t.TempDir(), name)
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(i) ^ seed
		}
		require.NoError(t, os.WriteFile(p, b, 0o644))
		return p
	}

	t.Run("the same file hashes the same", func(t *testing.T) {
		p := write(t, "w", 1<<20, 1)
		a, err := FileIdentity(p, 1<<10)
		require.NoError(t, err)
		b, err := FileIdentity(p, 1<<10)
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("a copy hashes the same, so copying keeps the cache valid", func(t *testing.T) {
		src := write(t, "a", 1<<20, 1)
		dst := filepath.Join(t.TempDir(), "b")
		raw, err := os.ReadFile(src)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(dst, raw, 0o644))
		a, err := FileIdentity(src, 1<<10)
		require.NoError(t, err)
		b, err := FileIdentity(dst, 1<<10)
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("a different size hashes differently", func(t *testing.T) {
		a, err := FileIdentity(write(t, "a", 1<<20, 1), 1<<10)
		require.NoError(t, err)
		b, err := FileIdentity(write(t, "b", 1<<20+1, 1), 1<<10)
		require.NoError(t, err)
		assert.NotEqual(t, a, b)
	})

	t.Run("a change inside the head region is caught", func(t *testing.T) {
		p := write(t, "a", 1<<20, 1)
		a, err := FileIdentity(p, 1<<10)
		require.NoError(t, err)
		raw, err := os.ReadFile(p)
		require.NoError(t, err)
		raw[10] ^= 0xff
		require.NoError(t, os.WriteFile(p, raw, 0o644))
		b, err := FileIdentity(p, 1<<10)
		require.NoError(t, err)
		assert.NotEqual(t, a, b)
	})

	t.Run("a change inside a sampled block is caught", func(t *testing.T) {
		p := write(t, "a", 8<<20, 1)
		a, err := FileIdentity(p, 1<<10)
		require.NoError(t, err)
		raw, err := os.ReadFile(p)
		require.NoError(t, err)
		raw[1<<10+5] ^= 0xff // inside the first sampled block
		require.NoError(t, os.WriteFile(p, raw, 0o644))
		b, err := FileIdentity(p, 1<<10)
		require.NoError(t, err)
		assert.NotEqual(t, a, b)
	})

	t.Run("a head size of zero or less is the default", func(t *testing.T) {
		p := write(t, "a", 1<<20, 1)
		a, err := FileIdentity(p, 0)
		require.NoError(t, err)
		b, err := FileIdentity(p, 16<<20)
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("a head larger than the file hashes the whole file", func(t *testing.T) {
		p := write(t, "a", 100, 1)
		a, err := FileIdentity(p, 1<<20)
		require.NoError(t, err)
		b, err := FileIdentity(p, 100)
		require.NoError(t, err)
		assert.Equal(t, a, b)
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		_, err := FileIdentity(filepath.Join(t.TempDir(), "missing"), 1<<10)
		assert.Error(t, err)
	})
}

func TestTokBytes(t *testing.T) {
	t.Run("encodes the tokens little-endian", func(t *testing.T) {
		b := tokBytes([]int32{1, 256})
		require.Len(t, b, 8)
		assert.Equal(t, uint32(1), binary.LittleEndian.Uint32(b))
		assert.Equal(t, uint32(256), binary.LittleEndian.Uint32(b[4:]))
	})

	t.Run("of nothing is nothing", func(t *testing.T) {
		assert.Empty(t, tokBytes(nil))
	})

	t.Run("a negative token keeps its bits", func(t *testing.T) {
		b := tokBytes([]int32{-1})
		assert.Equal(t, uint32(0xffffffff), binary.LittleEndian.Uint32(b))
	})
}

func TestPrefixKey(t *testing.T) {
	fp := NewFingerprint("v").Sum()
	other := NewFingerprint("w").Sum()
	toks := randTokens(1, ChunkTokens)

	t.Run("the first chunk of a sequence is keyed by the fingerprint", func(t *testing.T) {
		assert.NotEqual(t, PrefixKey(fp, ChunkKey{}, toks), PrefixKey(other, ChunkKey{}, toks))
	})

	t.Run("the same inputs give the same key", func(t *testing.T) {
		assert.Equal(t, PrefixKey(fp, ChunkKey{}, toks), PrefixKey(fp, ChunkKey{}, toks))
	})

	t.Run("the chain hashes the predecessor, so a different prefix is a different key", func(t *testing.T) {
		prev := PrefixKey(fp, ChunkKey{}, toks)
		assert.NotEqual(t, PrefixKey(fp, prev, toks), PrefixKey(fp, ChunkKey{}, toks))
	})

	t.Run("a different token changes the key", func(t *testing.T) {
		alt := append([]int32(nil), toks...)
		alt[7]++
		assert.NotEqual(t, PrefixKey(fp, ChunkKey{}, toks), PrefixKey(fp, ChunkKey{}, alt))
	})

	t.Run("an exact key is not a free key of the same tokens", func(t *testing.T) {
		assert.NotEqual(t, PrefixKey(fp, ChunkKey{}, toks), FreeKey(fp, toks))
	})
}

func TestPrefixKeys(t *testing.T) {
	fp := NewFingerprint("v").Sum()

	t.Run("is the chain of every complete chunk", func(t *testing.T) {
		toks := randTokens(2, 3*ChunkTokens)
		keys := PrefixKeys(fp, toks)
		require.Len(t, keys, 3)
		var prev ChunkKey
		for i := range keys {
			prev = PrefixKey(fp, prev, toks[i*ChunkTokens:(i+1)*ChunkTokens])
			require.Equalf(t, prev, keys[i], "chunk %d", i)
		}
	})

	t.Run("an incomplete tail chunk is left out", func(t *testing.T) {
		assert.Len(t, PrefixKeys(fp, randTokens(2, 3*ChunkTokens+5)), 3)
		assert.Empty(t, PrefixKeys(fp, randTokens(2, ChunkTokens-1)))
	})

	t.Run("a longer prompt extends the chain of a shorter one", func(t *testing.T) {
		toks := randTokens(3, 4*ChunkTokens)
		short := PrefixKeys(fp, toks[:2*ChunkTokens])
		long := PrefixKeys(fp, toks)
		require.Len(t, long, 4)
		assert.Equal(t, short, long[:2], "the shared prefix keeps its keys")
	})
}

func TestFreeKey(t *testing.T) {
	fp := NewFingerprint("v").Sum()
	toks := randTokens(4, 100)

	t.Run("depends on the model and the tokens only", func(t *testing.T) {
		assert.Equal(t, FreeKey(fp, toks), FreeKey(fp, toks))
		assert.NotEqual(t, FreeKey(fp, toks), FreeKey(NewFingerprint("w").Sum(), toks))
	})

	t.Run("a different token changes the key", func(t *testing.T) {
		alt := append([]int32(nil), toks...)
		alt[0]++
		assert.NotEqual(t, FreeKey(fp, toks), FreeKey(fp, alt))
	})

	t.Run("an empty span has a key", func(t *testing.T) {
		assert.False(t, FreeKey(fp, nil).IsZero())
	})
}

func TestStateKey(t *testing.T) {
	fp := NewFingerprint("v").Sum()
	k := PrefixKey(fp, ChunkKey{}, randTokens(5, ChunkTokens))

	t.Run("is derived from the chunk key", func(t *testing.T) {
		assert.Equal(t, StateKey(k), StateKey(k))
		assert.NotEqual(t, k, StateKey(k))
	})

	t.Run("two chunks have two state keys", func(t *testing.T) {
		other := PrefixKey(fp, k, randTokens(6, ChunkTokens))
		assert.NotEqual(t, StateKey(k), StateKey(other))
	})
}
