package bench

import (
	"encoding/binary"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
	"github.com/stretchr/testify/require"
)

// moeTierShape is T-Qwen4's routed expert: hidden 2048, expert intermediate 512, 256 experts, top-8.
const (
	moeTierH = 2048
	moeTierI = 512
	moeTierE = 256
	moeTierK = 8
)

// moeTierUnits uploads moeTierE tiered units whose matrices are all of format qt into one slab and returns the slab
// and the expert address table pointing into it.
func moeTierUnits(b *testing.B, bh *harness.Raw, qt backend.QuantType) (slab, table backend.DevicePtr) {
	hdr, size, err := backend.MoETierUnit(qt, qt, moeTierH, moeTierI)
	require.NoError(b, err)
	blob := make([]byte, size*moeTierE)
	fixtures.FillPseudoRandom(blob)
	_, bytes, _ := backend.QuantBlock(qt)
	for e := 0; e < moeTierE; e++ {
		unit := blob[int64(e)*size : int64(e+1)*size]
		copy(unit, hdr[:])
		if qt == backend.QUANT_P_5_1 {
			// a finite fp16 scale in every block; T3_2's scale codes are a fixed table and need nothing
			for o := backend.MOE_TIER_HEADER_BYTES; o+bytes <= len(unit); o += bytes {
				binary.LittleEndian.PutUint16(unit[o+38:], 0x2C00)
			}
		}
	}
	slab, err = bh.D.Alloc(int64(len(blob)))
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(slab, blob))
	if r, ok := bh.D.(backend.AddressableResidency); ok {
		r.AddResidentBuffers([]backend.DevicePtr{slab})
		b.Cleanup(func() { r.RemoveResidentBuffers([]backend.DevicePtr{slab}) })
	}
	base := slab.RawPointer()
	if g, ok := slab.(interface{ GPUAddress() uintptr }); ok && g.GPUAddress() != 0 {
		base = g.GPUAddress()
	}
	ptrs := make([]uint64, moeTierE)
	for e := range ptrs {
		ptrs[e] = uint64(base) + uint64(e)*uint64(size)
	}
	table, err = bh.D.Alloc(int64(len(ptrs) * 8))
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(table, unsafe.Slice((*byte)(unsafe.Pointer(&ptrs[0])), len(ptrs)*8)))
	return slab, table
}

// moeTierRouting uploads a routing that gives every expert exactly p pairs: pair t*K + k goes to expert
// (t*K + k) % E, so nTok = p * E / K tokens.
func moeTierRouting(b *testing.B, bh *harness.Raw, p int) (nTok int, counts, pairs, active, nActive backend.DevicePtr) {
	nTok = p * moeTierE / moeTierK
	c, a := make([]int32, moeTierE), make([]int32, moeTierE)
	pl := make([]int32, moeTierE*nTok)
	for e := 0; e < moeTierE; e++ {
		c[e], a[e] = int32(p), int32(e)
		for j := 0; j < p; j++ {
			pl[e*nTok+j] = int32(e + j*moeTierE)
		}
	}
	up := func(v []int32) backend.DevicePtr {
		ptr, err := bh.D.Alloc(int64(len(v) * 4))
		require.NoError(b, err)
		require.NoError(b, bh.D.MemcpyH2D(ptr, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)))
		return ptr
	}
	return nTok, up(c), up(pl), up(a), up([]int32{moeTierE})
}
