package chunkstore

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// headerFor lays out a chunk of nTok tokens and returns the header the writer
// would encode.
func headerFor(g *Geometry, startPos, nTok, ringFrom int, toks []int32) *Header {
	blocks, hdrLen := Layout(g, startPos, nTok, ringFrom, len(toks))
	return &Header{
		Kind: KindPrefix, Quant: g.Quant, StartPos: startPos, NTok: nTok, RingFrom: ringFrom,
		NumGeom: len(g.Layers), Blocks: blocks, Tokens: toks, HdrLen: hdrLen,
	}
}

func TestQuantCode(t *testing.T) {
	t.Run("every format has a code", func(t *testing.T) {
		assert.Equal(t, uint8(0), quantCode(QuantFP32))
		assert.Equal(t, uint8(1), quantCode(QuantQ8_0))
		assert.Equal(t, uint8(2), quantCode(QuantQ4_1))
	})

	t.Run("an unknown format is stored as fp32", func(t *testing.T) {
		assert.Equal(t, uint8(0), quantCode("q2_k"))
	})
}

func TestQuantFromCode(t *testing.T) {
	t.Run("round trips quantCode", func(t *testing.T) {
		for _, q := range []string{QuantFP32, QuantQ8_0, QuantQ4_1} {
			require.Equalf(t, q, quantFromCode(quantCode(q)), "format %q", q)
		}
	})

	t.Run("an unknown code reads as fp32", func(t *testing.T) {
		assert.Equal(t, QuantFP32, quantFromCode(99))
	})
}

func TestLayout(t *testing.T) {
	t.Run("one block per KV layer, holding K and V", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 3, 2, 64, 1024, 0, 0)
		blocks, _ := Layout(g, 0, 100, 0, 0)
		require.Len(t, blocks, 3)
		for i, b := range blocks {
			require.Equalf(t, 2*b.Heads*100*g.VecBytes(b.Layer), b.Len, "block %d", i)
			require.Equalf(t, 0, b.PosLo, "block %d", i)
			require.Equalf(t, 100, b.PosHi, "block %d", i)
		}
	})

	t.Run("a layer without KV gets no block", func(t *testing.T) {
		g := &Geometry{Slots: 64, Layers: []LayerGeom{
			{Has: true, Heads: 1, HeadDim: 32, Stride: 64},
			{},
			{Has: true, Heads: 1, HeadDim: 32, Stride: 64},
		}}
		blocks, _ := Layout(g, 0, 10, 0, 0)
		require.Len(t, blocks, 2)
		assert.Equal(t, 0, blocks[0].Layer)
		assert.Equal(t, 2, blocks[1].Layer)
	})

	t.Run("every block starts on a page of the file", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 2, 2, 2, 64, 1024, 256, 128)
		blocks, hdrLen := Layout(g, 0, 300, 0, 300)
		assert.Zero(t, (hdrLen+20)%layerAlign, "the header ends where a page begins")
		for i, b := range blocks {
			require.Zerof(t, (b.Off+20)%layerAlign, "block %d at payload offset %d", i, b.Off)
			require.Zerof(t, b.Padded%layerAlign, "block %d", i)
			require.GreaterOrEqualf(t, b.Padded, b.Len, "block %d", i)
		}
	})

	t.Run("the blocks do not overlap", func(t *testing.T) {
		g := testGeom(QuantFP32, 1, 2, 2, 64, 1024, 256, 128)
		blocks, hdrLen := Layout(g, 0, 200, 0, 0)
		prev := hdrLen
		for i, b := range blocks {
			require.Equalf(t, prev, b.Off, "block %d", i)
			prev = b.Off + b.Padded
		}
	})

	t.Run("a ring layer stores only the positions it still holds", func(t *testing.T) {
		g := testGeom(QuantFP32, 1, 1, 2, 64, 1024, 256, 128)
		blocks, _ := Layout(g, 0, 300, 200, 0)
		require.Len(t, blocks, 2)
		ring, lin := blocks[0], blocks[1]
		require.True(t, g.Layers[ring.Layer].Ring)
		assert.Equal(t, 200, ring.PosLo, "the ring dropped everything before position 200")
		assert.Equal(t, 300, ring.PosHi)
		assert.Equal(t, 0, lin.PosLo, "the linear layer keeps all of them")
	})

	t.Run("a ring that holds nothing of the span gets an empty block", func(t *testing.T) {
		g := testGeom(QuantFP32, 1, 0, 2, 64, 1024, 256, 128)
		blocks, _ := Layout(g, 0, 100, 500, 0)
		require.Len(t, blocks, 1)
		assert.Zero(t, blocks[0].PosLo)
		assert.Zero(t, blocks[0].PosHi)
		assert.Zero(t, blocks[0].Len)
	})

	t.Run("the tokens in the header make it longer", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 1, 1, 32, 1024, 0, 0)
		_, short := Layout(g, 0, 10, 0, 0)
		_, long := Layout(g, 0, 10, 0, 100000)
		assert.Greater(t, long, short)
	})
}

func TestPayloadSize(t *testing.T) {
	t.Run("is the end of the last block", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 64, 1024, 0, 0)
		blocks, hdrLen := Layout(g, 0, 100, 0, 0)
		last := blocks[len(blocks)-1]
		assert.Equal(t, last.Off+last.Padded, PayloadSize(blocks, hdrLen))
	})

	t.Run("without a block it is the header", func(t *testing.T) {
		assert.Equal(t, 4096, PayloadSize(nil, 4096))
	})
}

func TestEncodeHeader(t *testing.T) {
	g := testGeom(QuantQ8_0, 1, 2, 2, 64, 1024, 256, 128)

	t.Run("DecodeHeader reads back what it wrote", func(t *testing.T) {
		h := headerFor(g, 512, 256, 600, randTokens(1, 256))
		h.Key = PrefixKey(NewFingerprint("v").Sum(), ChunkKey{}, h.Tokens)
		h.Parent = StateKey(h.Key)
		h.FP = NewFingerprint("v").Sum()
		crcs := make([]uint32, len(h.Blocks))
		for i := range crcs {
			crcs[i] = uint32(i + 1)
		}
		got, gotCRC, err := DecodeHeader(EncodeHeader(h, crcs))
		require.NoError(t, err)
		assert.Equal(t, h.Kind, got.Kind)
		assert.Equal(t, h.Key, got.Key)
		assert.Equal(t, h.Parent, got.Parent)
		assert.Equal(t, h.FP, got.FP)
		assert.Equal(t, h.StartPos, got.StartPos)
		assert.Equal(t, h.NTok, got.NTok)
		assert.Equal(t, h.RingFrom, got.RingFrom)
		assert.Equal(t, h.Quant, got.Quant)
		assert.Equal(t, h.NumGeom, got.NumGeom)
		assert.Equal(t, h.HdrLen, got.HdrLen)
		assert.Equal(t, h.Tokens, got.Tokens)
		assert.Equal(t, h.Blocks, got.Blocks)
		assert.Equal(t, crcs, gotCRC)
	})

	t.Run("is exactly the header length", func(t *testing.T) {
		h := headerFor(g, 0, 100, 0, nil)
		assert.Len(t, EncodeHeader(h, nil), h.HdrLen)
	})

	t.Run("a block without a checksum given stores zero", func(t *testing.T) {
		h := headerFor(g, 0, 100, 0, nil)
		_, crcs, err := DecodeHeader(EncodeHeader(h, nil))
		require.NoError(t, err)
		for i, c := range crcs {
			require.Zerof(t, c, "block %d", i)
		}
	})

	t.Run("a negative ring position survives the round trip", func(t *testing.T) {
		h := headerFor(g, 0, 100, 0, nil)
		h.RingFrom = -1
		got, _, err := DecodeHeader(EncodeHeader(h, nil))
		require.NoError(t, err)
		assert.Equal(t, -1, got.RingFrom)
	})
}

func TestDecodeHeader(t *testing.T) {
	g := testGeom(QuantFP32, 0, 2, 2, 64, 1024, 0, 0)
	good := func(t *testing.T) []byte {
		t.Helper()
		return EncodeHeader(headerFor(g, 0, 100, 0, randTokens(2, 100)), []uint32{1, 2})
	}

	t.Run("refuses a payload too short for a header", func(t *testing.T) {
		_, _, err := DecodeHeader(make([]byte, fixedHeader-1))
		assert.ErrorContains(t, err, "bad record header")
	})

	t.Run("refuses a payload that is not a chunk record", func(t *testing.T) {
		_, _, err := DecodeHeader(make([]byte, 4096))
		assert.ErrorContains(t, err, "bad record header")
	})

	t.Run("refuses a version it does not know", func(t *testing.T) {
		b := good(t)
		binary.LittleEndian.PutUint16(b[4:], recVersion+1)
		_, _, err := DecodeHeader(b)
		assert.ErrorContains(t, err, "bad record header")
	})

	t.Run("refuses a header whose tables run past the buffer", func(t *testing.T) {
		b := good(t)
		binary.LittleEndian.PutUint32(b[120:], 1<<20) // a million blocks
		binary.LittleEndian.PutUint32(b[156:], crc32.Checksum(b[:156], castagnoli))
		_, _, err := DecodeHeader(b)
		assert.ErrorContains(t, err, "overruns its buffer")
	})

	t.Run("refuses a damaged header", func(t *testing.T) {
		b := good(t)
		b[10] ^= 0xff
		_, _, err := DecodeHeader(b)
		assert.ErrorContains(t, err, "checksum mismatch")
	})

	t.Run("refuses a damaged block table", func(t *testing.T) {
		b := good(t)
		b[fixedHeader+4] ^= 0xff
		_, _, err := DecodeHeader(b)
		assert.ErrorContains(t, err, "checksum mismatch")
	})

	t.Run("refuses a damaged token list", func(t *testing.T) {
		h := headerFor(g, 0, 100, 0, randTokens(2, 100))
		b := EncodeHeader(h, nil)
		b[fixedHeader+len(h.Blocks)*blockEntry+4] ^= 0xff
		_, _, err := DecodeHeader(b)
		assert.ErrorContains(t, err, "checksum mismatch")
	})
}

func TestChecksumBlock(t *testing.T) {
	t.Run("is stable for the data", func(t *testing.T) {
		assert.Equal(t, ChecksumBlock([]byte("abc")), ChecksumBlock([]byte("abc")))
	})

	t.Run("a changed byte changes it", func(t *testing.T) {
		assert.NotEqual(t, ChecksumBlock([]byte("abc")), ChecksumBlock([]byte("abd")))
	})

	t.Run("of nothing is the checksum of nothing", func(t *testing.T) {
		assert.Equal(t, crc32.Checksum(nil, castagnoli), ChecksumBlock(nil))
	})
}

// FuzzDecodeHeader feeds arbitrary bytes to the record header parser: a record
// comes off a disk that may have been truncated, reordered or corrupted under
// the store, so no input may panic, and one that is accepted must describe
// nothing outside the buffer it came from.
func FuzzDecodeHeader(f *testing.F) {
	g := testGeom(QuantFP32, 0, 2, 2, 64, 1024, 0, 0)
	f.Add(EncodeHeader(headerFor(g, 0, 100, 0, randTokens(2, 100)), []uint32{1, 2}))
	f.Add([]byte(nil))
	f.Add(make([]byte, fixedHeader))
	f.Add(bytes.Repeat([]byte{0xff}, fixedHeader+4*blockEntry))
	f.Fuzz(func(t *testing.T, data []byte) {
		h, crcs, err := DecodeHeader(data)
		if err != nil {
			return
		}
		require.NotNil(t, h)
		require.Len(t, crcs, len(h.Blocks))
		require.LessOrEqual(t, fixedHeader+len(h.Blocks)*blockEntry+len(h.Tokens)*4, len(data))
		require.GreaterOrEqual(t, h.HdrLen, fixedHeader)
		for i, b := range h.Blocks {
			require.GreaterOrEqualf(t, b.Len, 0, "block %d", i)
			require.GreaterOrEqualf(t, b.Padded, 0, "block %d", i)
			require.GreaterOrEqualf(t, b.Off, 0, "block %d", i)
		}
	})
}
