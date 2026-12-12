package fixtures

import (
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

// BatchedShape describes one flash-decode attention geometry (heads, head dim, KV length, sliding window) for the batched-decode tests and benchmarks.
type BatchedShape struct {
	Name             string
	NHeads, NKVHeads uint32
	HeadDim          uint32
	TokenPos         uint32
	MaxSeqLen        uint32
	WindowSize       uint32
}

var BatchedSWA = BatchedShape{"swa_hd256", 8, 2, 256, 1000, 1024, 512}

var BatchedGlobal = BatchedShape{"global_hd512", 8, 2, 512, 1000, 1024, 1 << 20}

// BatchedGQA128 is Qwen3-0.6B's attention (16 query heads over 8 KV heads, head dim 128): a tile of several rows of it
// takes the matrix-unit path of flash_decode_partial_kernel (head dim <= 128, eight or more queries per KV head).
var BatchedGQA128 = BatchedShape{"gqa_hd128", 16, 8, 128, 1000, 1024, 1 << 20}

// QElems is the number of query floats for B sequences.
func (s BatchedShape) QElems(B int) int64 { return int64(B) * int64(s.NHeads*s.HeadDim) }

// KvSeq is the per-sequence K (or V) plane size in floats.
func (s BatchedShape) KvSeq() int64 { return int64(s.NKVHeads * s.MaxSeqLen * s.HeadDim) }

// Scratch is the split-K partials scratch size in floats for B sequences.
func (s BatchedShape) Scratch(B int) int64 {
	return int64(B) * int64(s.NHeads) * 16 * int64(s.HeadDim+2)
}

// MkBatchedInputs returns deterministic query and KV bytes for B sequences of shape s.
func MkBatchedInputs(s BatchedShape, B int) (qData, kvData []byte) {
	qN := int(s.QElems(B))
	kvN := B * int(s.KvSeq())
	qData = make([]byte, qN*4)
	qf := unsafe.Slice((*float32)(unsafe.Pointer(&qData[0])), qN)
	for i := range qf {
		qf[i] = float32(0.15 * math.Tanh(float64(i%23-11)*0.19))
	}
	kvData = make([]byte, 2*kvN*4)
	kvf := unsafe.Slice((*float32)(unsafe.Pointer(&kvData[0])), 2*kvN)
	for i := range kvf {
		x := float64(i%41-20)*0.11 + float64((i/41)%9-4)*0.03
		kvf[i] = float32(0.12 * math.Tanh(x))
	}
	return qData, kvData
}

// MkC uploads a single uint32 constant to a fresh device buffer.
func MkC(tb testing.TB, bh *harness.Raw, v uint32) backend.DevicePtr {
	tb.Helper()
	p, err := bh.D.Alloc(4)
	require.NoError(tb, err)
	require.NoError(tb, bh.D.MemcpyH2D(p, unsafe.Slice((*byte)(unsafe.Pointer(&v)), 4)))
	return p
}

// MkCF uploads a single float32 constant to a fresh device buffer.
func MkCF(tb testing.TB, bh *harness.Raw, v float32) backend.DevicePtr {
	tb.Helper()
	p, err := bh.D.Alloc(4)
	require.NoError(tb, err)
	require.NoError(tb, bh.D.MemcpyH2D(p, unsafe.Slice((*byte)(unsafe.Pointer(&v)), 4)))
	return p
}

// FlashGridTG returns the grid and threadgroup size flash-decode kernels launch with on bh.
func FlashGridTG(bh *harness.Raw) (grid, tg [3]uint32) {
	g := uint32(bh.D.CoreCount())
	if g == 0 {
		g = 16
	}
	return [3]uint32{g, 1, 1}, [3]uint32{256, 1, 1}
}
