package fixtures

import (
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

const (
	FUSED_PLE_DIM = 256
)

// FusedLayerWeightPool is one device buffer holding every weight of a fused decode layer (attention, MLP, PLE) at aligned offsets.
type FusedLayerWeightPool struct {
	Buf                                                      backend.DevicePtr
	OffAttnNorm, OffQ, OffK, OffV, OffQNorm, OffKNorm, OffWo int64
	OffPostAttnNorm, OffMLPNorm, OffGate, OffUp, OffDown     int64
	OffInpGate, OffProj                                      int64
}

// NewFusedLayerWeightPool allocates and fills a FusedLayerWeightPool on bh.
func NewFusedLayerWeightPool(t testing.TB, bh *harness.Raw) *FusedLayerWeightPool {
	qDim := ATTN_N_HEADS * ATTN_HEAD_DIM
	kvDim := ATTN_NKV_HEADS * ATTN_HEAD_DIM
	qBytes := Q4KBytes(qDim, ATTN_HIDDEN_DIM)
	kvBytes := Q4KBytes(kvDim, ATTN_HIDDEN_DIM)
	woBytes := Q4KBytes(ATTN_HIDDEN_DIM, qDim)
	gateBytes := Q4KBytes(MLP_INTER_DIM, MLP_HIDDEN_DIM)
	downBytes := Q4KBytes(MLP_HIDDEN_DIM, MLP_INTER_DIM)
	inpGateBytes := Q4KBytes(FUSED_PLE_DIM, ATTN_HIDDEN_DIM)
	projBytes := Q4KBytes(ATTN_HIDDEN_DIM, FUSED_PLE_DIM)
	normBytes := int64(ATTN_HIDDEN_DIM * 4)
	qnBytes := int64(ATTN_HEAD_DIM * 4)

	offAttnNorm := int64(0)
	offQ := AlignUp256(offAttnNorm + normBytes)
	offK := AlignUp256(offQ + qBytes)
	offV := AlignUp256(offK + kvBytes)
	offQNorm := AlignUp256(offV + kvBytes)
	offKNorm := AlignUp256(offQNorm + qnBytes)
	offWo := AlignUp256(offKNorm + qnBytes)
	offPostAttnNorm := AlignUp256(offWo + woBytes)
	offMLPNorm := AlignUp256(offPostAttnNorm + normBytes)
	offGate := AlignUp256(offMLPNorm + normBytes)
	offUp := AlignUp256(offGate + gateBytes)
	offDown := AlignUp256(offUp + gateBytes)
	offInpGate := AlignUp256(offDown + downBytes)
	offProj := AlignUp256(offInpGate + inpGateBytes)
	total := offProj + projBytes

	pool := make([]byte, total)

	FillPseudoRandomQ4K(pool[offQ : offQ+qBytes])
	FillPseudoRandomQ4K(pool[offK : offK+kvBytes])
	FillPseudoRandomQ4K(pool[offV : offV+kvBytes])
	FillPseudoRandomQ4K(pool[offWo : offWo+woBytes])
	FillPseudoRandomQ4K(pool[offGate : offGate+gateBytes])
	FillPseudoRandomQ4K(pool[offUp : offUp+gateBytes])
	FillPseudoRandomQ4K(pool[offDown : offDown+downBytes])
	FillPseudoRandomQ4K(pool[offInpGate : offInpGate+inpGateBytes])
	FillPseudoRandomQ4K(pool[offProj : offProj+projBytes])
	onesish := func(n int) []float32 {
		f := make([]float32, n)
		for i := range f {
			f[i] = 1.0 + 0.01*float32(i%7-3)
		}
		return f
	}
	putF := func(off int64, f []float32) {
		copy(pool[off:off+int64(len(f)*4)], unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4))
	}
	putF(offAttnNorm, onesish(ATTN_HIDDEN_DIM))
	putF(offQNorm, onesish(ATTN_HEAD_DIM))
	putF(offKNorm, onesish(ATTN_HEAD_DIM))
	putF(offPostAttnNorm, onesish(ATTN_HIDDEN_DIM))
	putF(offMLPNorm, onesish(MLP_HIDDEN_DIM))

	buf, err := bh.D.Alloc(total)
	require.NoError(t, err)
	require.NoError(t, bh.D.MemcpyH2D(buf, pool))

	return &FusedLayerWeightPool{
		Buf: buf, OffAttnNorm: offAttnNorm, OffQ: offQ, OffK: offK, OffV: offV,
		OffQNorm: offQNorm, OffKNorm: offKNorm, OffWo: offWo,
		OffPostAttnNorm: offPostAttnNorm, OffMLPNorm: offMLPNorm,
		OffGate: offGate, OffUp: offUp, OffDown: offDown,
		OffInpGate: offInpGate, OffProj: offProj,
	}
}
