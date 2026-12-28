// Package chunkstore is the content-addressed, persistent KV-chunk store of the
// storage-as-compute design (storage-as-compute.md, section 1).
//
// It keeps the KV cache of token spans on NVMe (through gpuer/storage/seglog),
// addressed by a hash of their content, so a request whose prompt contains a
// known span loads that span's KV instead of prefilling it.
//
// Two kinds of chunk exist:
//
//   - exact prefix chunks: fixed 256-token spans chain-hashed from the start of
//     the prompt (key_i = H(key_{i-1} || tokens_i), key_-1 = the model
//     fingerprint). Their KV was computed at its real position with its real
//     context, so reuse is bit-exact. K is stored POST-RoPE and needs no rotation.
//   - free chunks: any span (document, file, tool spec, content-defined chunk)
//     computed standalone at position 0, key = H(fingerprint || tokens). It is
//     reused at any offset by rotating K by the position delta (RoPE is a
//     rotation, so R(p+s) = R(s)R(p)) and then repairing the seam (CacheBlend).
//
// The package is pure Go with no GPU dependency: the device side is reached
// through the KVReader / KVWriter interfaces the integrating runner implements.
package chunkstore

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"io"
	"os"

	"github.com/siherrmann/gpuer/core/intconv"
)

// ChunkTokens is the length of an exact prefix chunk.
const ChunkTokens = 256

// ChunkKey addresses one chunk.
type ChunkKey [32]byte

// String is the hex form of the key (first 8 bytes, enough for logs).
func (k ChunkKey) String() string { return hex.EncodeToString(k[:8]) }

// Hex is the full hex form.
func (k ChunkKey) Hex() string { return hex.EncodeToString(k[:]) }

// IsZero reports the zero key.
func (k ChunkKey) IsZero() bool { return k == ChunkKey{} }

// Fingerprint identifies everything that makes stored KV valid for a model: its
// weights, tokenizer, RoPE configuration and KV dtype/quantization. It is part of
// every key, so a model change never serves stale KV.
type Fingerprint [32]byte

// String is the short hex form.
func (f Fingerprint) String() string { return hex.EncodeToString(f[:8]) }

// FingerprintBuilder accumulates named fields into a Fingerprint. Field names
// and lengths are hashed too, so no two different field sets collide by
// concatenation.
type FingerprintBuilder struct {
	h interface {
		io.Writer
		Sum([]byte) []byte
	}
}

// NewFingerprint starts a fingerprint. version is bumped whenever the numerics
// of the KV producing code change in a way that makes old KV unusable.
func NewFingerprint(version string) *FingerprintBuilder {
	b := &FingerprintBuilder{h: sha256.New()}
	b.Str("chunkstore/fingerprint", version)
	return b
}

func (b *FingerprintBuilder) field(name string, v []byte) *FingerprintBuilder {
	var l [8]byte
	binary.LittleEndian.PutUint32(l[0:], intconv.To[uint32](len(name)))
	binary.LittleEndian.PutUint32(l[4:], intconv.To[uint32](len(v)))
	_, _ = b.h.Write(l[:])
	_, _ = b.h.Write([]byte(name))
	_, _ = b.h.Write(v)
	return b
}

// Str adds a string field.
func (b *FingerprintBuilder) Str(name, v string) *FingerprintBuilder { return b.field(name, []byte(v)) }

// Int adds an integer field.
func (b *FingerprintBuilder) Int(name string, v int64) *FingerprintBuilder {
	var x [8]byte
	binary.LittleEndian.PutUint64(x[:], uint64(v))
	return b.field(name, x[:])
}

// Float adds a float field (exact bits).
func (b *FingerprintBuilder) Float(name string, v float64) *FingerprintBuilder {
	return b.Int(name, intconv.Wrap[int64](floatBits(v)))
}

// Bytes adds a raw field.
func (b *FingerprintBuilder) Bytes(name string, v []byte) *FingerprintBuilder {
	return b.field(name, v)
}

// Sum finishes the fingerprint.
func (b *FingerprintBuilder) Sum() Fingerprint {
	var f Fingerprint
	copy(f[:], b.h.Sum(nil))
	return f
}

// FileIdentity hashes the identity of a weights file without reading all of it:
// its size, the first headBytes (a GGUF's metadata -- architecture, hyper
// parameters, vocabulary, RoPE config -- lives there) and three sampled 1 MiB
// blocks of the rest (start, middle and end of the tensor data, which differ for
// any two different checkpoints or quantizations). The modification time is NOT
// part of it, so copying or touching the file keeps its cache valid, while any
// re-quantization changes the size or the sampled bytes.
func FileIdentity(path string, headBytes int64) ([32]byte, error) {
	var out [32]byte
	f, err := os.Open(path) // #nosec G304 -- the caller names the file
	if err != nil {
		return out, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return out, err
	}
	size := st.Size()
	h := sha256.New()
	var sz [8]byte
	binary.LittleEndian.PutUint64(sz[:], uint64(size))
	h.Write(sz[:])
	if headBytes <= 0 {
		headBytes = 16 << 20
	}
	if headBytes > size {
		headBytes = size
	}
	if _, err := io.Copy(h, io.NewSectionReader(f, 0, headBytes)); err != nil {
		return out, err
	}
	const blk = 1 << 20
	rest := size - headBytes
	if rest > 0 {
		for _, frac := range []int64{0, 1, 2} {
			off := headBytes + (rest-min(rest, blk))*frac/2
			if _, err := io.Copy(h, io.NewSectionReader(f, off, min(rest, blk))); err != nil {
				return out, err
			}
		}
	}
	copy(out[:], h.Sum(nil))
	return out, nil
}

func tokBytes(toks []int32) []byte {
	b := make([]byte, 4*len(toks))
	for i, t := range toks {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(t))
	}
	return b
}

// PrefixKey is the key of the exact chunk holding toks that follows prev. For
// the first chunk of a sequence prev is the zero key and the model fingerprint
// takes its place.
func PrefixKey(fp Fingerprint, prev ChunkKey, toks []int32) ChunkKey {
	h := sha256.New()
	h.Write([]byte{'P'})
	if prev.IsZero() {
		h.Write(fp[:])
	} else {
		h.Write(prev[:])
	}
	h.Write(tokBytes(toks))
	var k ChunkKey
	copy(k[:], h.Sum(nil))
	return k
}

// PrefixKeys returns the chain keys of every complete ChunkTokens span of toks.
func PrefixKeys(fp Fingerprint, toks []int32) []ChunkKey {
	n := len(toks) / ChunkTokens
	keys := make([]ChunkKey, 0, n)
	var prev ChunkKey
	for i := 0; i < n; i++ {
		prev = PrefixKey(fp, prev, toks[i*ChunkTokens:(i+1)*ChunkTokens])
		keys = append(keys, prev)
	}
	return keys
}

// FreeKey is the position-independent key of a span: it does not depend on what
// precedes the span, only on the model and the tokens.
func FreeKey(fp Fingerprint, toks []int32) ChunkKey {
	h := sha256.New()
	h.Write([]byte{'F'})
	h.Write(fp[:])
	h.Write(tokBytes(toks))
	var k ChunkKey
	copy(k[:], h.Sum(nil))
	return k
}

// StateKey is the key of the recurrent-state checkpoint belonging to chunk k.
func StateKey(k ChunkKey) ChunkKey {
	h := sha256.New()
	h.Write([]byte{'S'})
	h.Write(k[:])
	var s ChunkKey
	copy(s[:], h.Sum(nil))
	return s
}
