package chunkstore

import (
	"encoding/binary"
	"fmt"
	"hash/crc32"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/storage/seglog"
)

// Record format (the payload of one seglog record; seglog adds its own 20-byte
// header, so payload offset 4076 is file offset 4096):
//
//	[ chunk header | zero padding up to payload offset 4076 + k*4096 ]
//	[ layer block 0 | pad to 4 KiB ] [ layer block 1 | pad ] ...
//
// Every layer block starts on a 4 KiB boundary of the file and holds K then V of
// that layer: K as [head][position][vector], then V the same. One layer is
// therefore one contiguous, aligned read (one ReadRange), which is what lets the
// load pipeline overlap reading layer l+1 with installing layer l.
const (
	recMagic    = 0x314b4843 // "CHK1"
	recVersion  = 2
	fixedHeader = 160
	blockEntry  = 32
)

// Record kinds stored in the log (seglog record kind byte).
const (
	KindPrefix uint8 = 1 // exact prefix chunk
	KindFree   uint8 = 2 // position-independent chunk
	KindState  uint8 = 3 // recurrent-state checkpoint belonging to a chunk
)

// layerAlign is the alignment of every layer block.
const layerAlign = seglog.PageSize

// payloadBase is the payload offset of the first aligned byte: seglog's record
// header is 20 bytes, so the first block must start 20 bytes before a page.
const payloadBase = seglog.PageSize - 20

// BlockSpec locates one layer block inside a record payload.
type BlockSpec struct {
	Layer   int
	PosLo   int // first stored position, relative to the chunk start
	PosHi   int // one past the last stored position
	Heads   int // KV heads of the layer
	HeadDim int // elements per head vector
	Off     int // payload offset of the block (4 KiB aligned in the file)
	Len     int // data bytes (K then V), without padding
	Padded  int // bytes the block occupies including padding
}

// Header is the decoded chunk header.
type Header struct {
	Kind     uint8
	Key      ChunkKey
	Parent   ChunkKey
	FP       Fingerprint
	StartPos int
	NTok     int
	RingFrom int // absolute first position ring layers hold (StartPos when they hold all)
	Quant    string
	NumGeom  int // layers in the geometry (including those without KV)
	Blocks   []BlockSpec
	Tokens   []int32
	HdrLen   int // payload bytes before the first block
}

func quantCode(q string) uint8 {
	switch q {
	case QuantQ8_0:
		return 1
	case QuantQ4_1:
		return 2
	}
	return 0
}

func quantFromCode(c uint8) string {
	switch c {
	case 1:
		return QuantQ8_0
	case 2:
		return QuantQ4_1
	}
	return QuantFP32
}

// Layout computes the layer blocks of a chunk of nTok tokens starting at
// startPos, whose ring layers hold positions >= ringFrom. It is the single place
// that decides block sizes, so the writer, the reader and recovery agree.
func Layout(g *Geometry, startPos, nTok, ringFrom, tokensInHeader int) (blocks []BlockSpec, hdrLen int) {
	nb := 0
	for _, lg := range g.Layers {
		if lg.Has {
			nb++
		}
	}
	raw := fixedHeader + nb*blockEntry + tokensInHeader*4
	hdrLen = payloadBase + roundUp(raw-payloadBase, layerAlign)
	if raw <= payloadBase {
		hdrLen = payloadBase
	}
	off := hdrLen
	for l, lg := range g.Layers {
		if !lg.Has {
			continue
		}
		lo, hi := 0, nTok
		if lg.Ring && ringFrom > startPos {
			lo = ringFrom - startPos
		}
		if lo >= hi {
			lo, hi = 0, 0
		}
		n := 2 * lg.Heads * (hi - lo) * g.VecBytes(l)
		pad := roundUp(n, layerAlign)
		blocks = append(blocks, BlockSpec{Layer: l, PosLo: lo, PosHi: hi, Heads: lg.Heads, HeadDim: lg.HeadDim, Off: off, Len: n, Padded: pad})
		off += pad
	}
	return blocks, hdrLen
}

// PayloadSize is the total payload bytes of a record with the given blocks.
func PayloadSize(blocks []BlockSpec, hdrLen int) int {
	if len(blocks) == 0 {
		return hdrLen
	}
	b := blocks[len(blocks)-1]
	return b.Off + b.Padded
}

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// EncodeHeader serializes h (whose Blocks and HdrLen are already laid out) into
// HdrLen bytes. blockCRC[i] is the checksum of block i's data.
func EncodeHeader(h *Header, blockCRC []uint32) []byte {
	buf := make([]byte, h.HdrLen)
	le := binary.LittleEndian
	le.PutUint32(buf[0:], recMagic)
	le.PutUint16(buf[4:], recVersion)
	buf[6] = h.Kind
	buf[7] = quantCode(h.Quant)
	copy(buf[8:40], h.Key[:])
	copy(buf[40:72], h.Parent[:])
	copy(buf[72:104], h.FP[:])
	le.PutUint32(buf[104:], intconv.To[uint32](h.StartPos))
	le.PutUint32(buf[108:], intconv.To[uint32](h.NTok))
	le.PutUint32(buf[112:], uint32(intconv.To[int32](h.RingFrom)))
	le.PutUint32(buf[116:], intconv.To[uint32](h.NumGeom))
	le.PutUint32(buf[120:], intconv.To[uint32](len(h.Blocks)))
	le.PutUint32(buf[124:], intconv.To[uint32](len(h.Tokens)))
	le.PutUint32(buf[128:], intconv.To[uint32](h.HdrLen))
	// buf[132:156] reserved
	o := fixedHeader
	for i, b := range h.Blocks {
		le.PutUint32(buf[o:], intconv.To[uint32](b.Layer))
		le.PutUint32(buf[o+4:], intconv.To[uint32](b.PosLo))
		le.PutUint32(buf[o+8:], intconv.To[uint32](b.PosHi))
		le.PutUint32(buf[o+12:], intconv.To[uint32](b.Off))
		le.PutUint32(buf[o+16:], intconv.To[uint32](b.Len))
		le.PutUint32(buf[o+20:], intconv.To[uint32](b.Padded))
		var c uint32
		if i < len(blockCRC) {
			c = blockCRC[i]
		}
		le.PutUint16(buf[o+24:], intconv.To[uint16](b.Heads))
		le.PutUint16(buf[o+26:], intconv.To[uint16](b.HeadDim))
		le.PutUint32(buf[o+28:], c)
		o += blockEntry
	}
	for _, t := range h.Tokens {
		le.PutUint32(buf[o:], uint32(t))
		o += 4
	}
	le.PutUint32(buf[156:], crc32.Checksum(buf[:156], castagnoli)^crc32.Checksum(buf[fixedHeader:o], castagnoli))
	return buf
}

// DecodeHeader parses the header at the start of a record payload and returns
// the per-block checksums too.
func DecodeHeader(p []byte) (*Header, []uint32, error) {
	le := binary.LittleEndian
	if len(p) < fixedHeader || le.Uint32(p[0:]) != recMagic || le.Uint16(p[4:]) != recVersion {
		return nil, nil, fmt.Errorf("chunkstore: bad record header")
	}
	h := &Header{Kind: p[6], Quant: quantFromCode(p[7])}
	copy(h.Key[:], p[8:40])
	copy(h.Parent[:], p[40:72])
	copy(h.FP[:], p[72:104])
	h.StartPos = int(le.Uint32(p[104:]))
	h.NTok = int(le.Uint32(p[108:]))
	h.RingFrom = int(int32(le.Uint32(p[112:])))
	h.NumGeom = int(le.Uint32(p[116:]))
	nb := int(le.Uint32(p[120:]))
	nt := int(le.Uint32(p[124:]))
	h.HdrLen = int(le.Uint32(p[128:]))
	end := fixedHeader + nb*blockEntry + nt*4
	if nb < 0 || nt < 0 || end > len(p) || h.HdrLen < end {
		return nil, nil, fmt.Errorf("chunkstore: header overruns its buffer")
	}
	if le.Uint32(p[156:]) != crc32.Checksum(p[:156], castagnoli)^crc32.Checksum(p[fixedHeader:end], castagnoli) {
		return nil, nil, fmt.Errorf("chunkstore: header checksum mismatch")
	}
	crcs := make([]uint32, nb)
	o := fixedHeader
	for i := 0; i < nb; i++ {
		h.Blocks = append(h.Blocks, BlockSpec{
			Layer: int(le.Uint32(p[o:])), PosLo: int(le.Uint32(p[o+4:])), PosHi: int(le.Uint32(p[o+8:])),
			Off: int(le.Uint32(p[o+12:])), Len: int(le.Uint32(p[o+16:])), Padded: int(le.Uint32(p[o+20:])),
		})
		b := &h.Blocks[len(h.Blocks)-1]
		b.Heads, b.HeadDim = int(le.Uint16(p[o+24:])), int(le.Uint16(p[o+26:]))
		crcs[i] = le.Uint32(p[o+28:])
		o += blockEntry
	}
	for i := 0; i < nt; i++ {
		h.Tokens = append(h.Tokens, int32(le.Uint32(p[o:])))
		o += 4
	}
	return h, crcs, nil
}

// ChecksumBlock is the checksum stored for a block's data.
func ChecksumBlock(data []byte) uint32 { return crc32.Checksum(data, castagnoli) }
