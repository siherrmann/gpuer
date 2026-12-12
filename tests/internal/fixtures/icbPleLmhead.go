package fixtures

import (
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

const (
	PLE_LM_TEST_VOCAB_SIZE = 1024
	PLE_LM_TEST_TOK_ID     = 7
)

// PleLMWeightPool is one device buffer holding the PLE tables, the LM head and the token embedding.
type PleLMWeightPool struct {
	// NumLayers is the layer count the PLE tables were sized for.
	NumLayers                                    int
	Buf                                          backend.DevicePtr
	OffPLETokenEmbd, OffPLEModelProj, OffPLENorm int64
	OffLMHead, OffTokenEmbd                      int64
	SzPLETokenEmbd, SzPLEModelProj, SzPLENorm    int64
	SzLMHead, SzTokenEmbd                        int64
}

// NewPLELMWeightPool allocates and fills a PleLMWeightPool on bh. The PLE token-embedding table and
// model projection are sized for numLayers layers: a program that runs PLE for N layers reads N*FUSED_PLE_DIM
// columns per token, so a smaller pool makes the PLE kernels read past the allocation (HIP error 719).
func NewPLELMWeightPool(t testing.TB, bh *harness.Raw, numLayers int) *PleLMWeightPool {
	pleLMTestNumLayers := numLayers
	const pleLMTestPLEDim = FUSED_PLE_DIM
	const pleLMTestHiddenDim = ATTN_HIDDEN_DIM
	totalElements := pleLMTestNumLayers * pleLMTestPLEDim
	pleEmbdBytes := Q4KBytes(PLE_LM_TEST_VOCAB_SIZE, totalElements)
	pleProjBytes := int64(totalElements) * int64(pleLMTestHiddenDim) * 4
	pleNormBytes := int64(pleLMTestPLEDim) * 4
	lmHeadBytes := Q4KBytes(PLE_LM_TEST_VOCAB_SIZE, pleLMTestHiddenDim)
	tokEmbdBytes := Q4KBytes(PLE_LM_TEST_VOCAB_SIZE, pleLMTestHiddenDim)

	offPLETokenEmbd := int64(0)
	offPLEModelProj := AlignUp256(offPLETokenEmbd + pleEmbdBytes)
	offPLENorm := AlignUp256(offPLEModelProj + pleProjBytes)
	offLMHead := AlignUp256(offPLENorm + pleNormBytes)
	offTokenEmbd := AlignUp256(offLMHead + lmHeadBytes)
	total := offTokenEmbd + tokEmbdBytes

	pool := make([]byte, total)

	FillPseudoRandomQ4K(pool[offPLETokenEmbd : offPLETokenEmbd+pleEmbdBytes])
	FillPseudoRandom(pool[offPLEModelProj : offPLEModelProj+pleProjBytes])
	FillPseudoRandomQ4K(pool[offLMHead : offLMHead+lmHeadBytes])
	FillPseudoRandomQ4K(pool[offTokenEmbd : offTokenEmbd+tokEmbdBytes])

	gamma := make([]float32, pleLMTestPLEDim)
	for i := range gamma {
		gamma[i] = 1.0 + 0.01*float32(i%7-3)
	}
	copy(pool[offPLENorm:offPLENorm+int64(len(gamma)*4)], unsafe.Slice((*byte)(unsafe.Pointer(&gamma[0])), len(gamma)*4))

	buf, err := bh.D.Alloc(total)
	require.NoError(t, err)
	require.NoError(t, bh.D.MemcpyH2D(buf, pool))

	return &PleLMWeightPool{
		NumLayers:       numLayers,
		Buf:             buf,
		OffPLETokenEmbd: offPLETokenEmbd, OffPLEModelProj: offPLEModelProj, OffPLENorm: offPLENorm,
		OffLMHead: offLMHead, OffTokenEmbd: offTokenEmbd,
		SzPLETokenEmbd: pleEmbdBytes, SzPLEModelProj: pleProjBytes, SzPLENorm: pleNormBytes,
		SzLMHead: lmHeadBytes, SzTokenEmbd: tokEmbdBytes,
	}
}
