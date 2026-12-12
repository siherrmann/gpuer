package kvcache

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/core/engine/program"
)

// hotBlob returns a blob whose byte i is byte(i%251) and the three matrix
// specs (8 rows each, 144/210/176 B per row) laid out back to back in it.
func hotBlob() ([]byte, PinnedMatSpec, PinnedMatSpec, PinnedMatSpec) {
	blob := make([]byte, 144*8+210*8+176*8)
	for i := range blob {
		blob[i] = byte(i % 251)
	}
	gate := PinnedMatSpec{SrcOff: 0, RowBytes: 144, Rows: 8}
	up := PinnedMatSpec{SrcOff: 144 * 8, RowBytes: 210, Rows: 8}
	down := PinnedMatSpec{SrcOff: 144*8 + 210*8, RowBytes: 176, Rows: 8}
	return blob, gate, up, down
}

func TestQuantRowBytes(t *testing.T) {
	tests := []struct {
		name string
		k    int
		q    program.VMQuantType
		want int64
	}{
		{"Q4_K one super-block", 256, program.QUANT_Q_4_K, 144},
		{"Q4_K partial super-block rounds up", 257, program.QUANT_Q_4_K, 288},
		{"Q6_K one super-block", 256, program.QUANT_Q_6_K, 210},
		{"Q5_K one super-block", 256, program.QUANT_Q_5_K, 176},
		{"Q8_0 one block", 32, program.QUANT_Q_8_0, 34},
		{"Q8_0 partial block rounds up", 33, program.QUANT_Q_8_0, 68},
		{"Q4_0 one block", 32, program.QUANT_Q_4_0, 18},
		{"PQ2_0 one block", 128, program.QUANT_PQ_2_0, 34},
		{"PQ2_0 row of 5120", 5120, program.QUANT_PQ_2_0, 1360},
		{"Q4_0 row of 5120", 5120, program.QUANT_Q_4_0, 2880},
		{"FP16", 100, program.QUANT_FP_16, 200},
		{"BF16", 100, program.QUANT_BF_16, 200},
		{"FP32 default", 100, program.QUANT_FP_32, 400},
		{"zero columns", 0, program.QUANT_Q_4_K, 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, QuantRowBytes(tc.k, tc.q))
		})
	}
}

func TestPinnedMatSpec_bytes(t *testing.T) {
	tests := []struct {
		name string
		spec PinnedMatSpec
		want int64
	}{
		{"rows times row size", PinnedMatSpec{RowBytes: 144, Rows: 8}, 1152},
		{"zero rows", PinnedMatSpec{RowBytes: 144}, 0},
		{"zero row size", PinnedMatSpec{Rows: 8}, 0},
		{"source offset does not count", PinnedMatSpec{SrcOff: 99, RowBytes: 10, Rows: 3}, 30},
		{"does not overflow 32 bit", PinnedMatSpec{RowBytes: 1 << 20, Rows: 1 << 14}, 1 << 34},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, tc.spec.bytes())
		})
	}
}

func TestNewPinnedRows(t *testing.T) {
	t.Run("a nil driver errors", func(t *testing.T) {
		specs := []PinnedLayerSpec{{Gate: PinnedMatSpec{RowBytes: 144, Rows: 8}}}
		h, err := NewPinnedRows(nil, specs)
		assert.ErrorContains(t, err, "nil driver")
		assert.Nil(t, h)
	})

	t.Run("no specs produce no store", func(t *testing.T) {
		h, err := NewPinnedRows(newCPUDriver(t), nil)
		assert.NoError(t, err)
		assert.Nil(t, h)
	})

	t.Run("specs pinning zero rows everywhere produce no store", func(t *testing.T) {
		specs := []PinnedLayerSpec{{Layer: 0, Blob: make([]byte, 100)}}
		h, err := NewPinnedRows(newCPUDriver(t), specs)
		assert.NoError(t, err)
		assert.Nil(t, h)
	})

	t.Run("copies the pinned rows and records their offsets", func(t *testing.T) {
		d := newCPUDriver(t)
		blob, gate, up, down := hotBlob()
		h, err := NewPinnedRows(d, []PinnedLayerSpec{{Layer: 5, Blob: blob, Gate: gate, Up: up, Down: down}})
		require.NoError(t, err)
		require.NotNil(t, h)
		defer h.Close()

		wantBytes := gate.bytes() + up.bytes() + down.bytes()
		assert.Equal(t, wantBytes, h.Bytes())

		gateOff, gateRows, upOff, upRows, downOff, downRows, ok := h.Layer(5)
		require.True(t, ok)
		assert.Equal(t, uint64(0), gateOff)
		assert.Equal(t, 8, gateRows)
		assert.Equal(t, uint64(gate.bytes()), upOff)
		assert.Equal(t, 8, upRows)
		assert.Equal(t, uint64(gate.bytes()+up.bytes()), downOff)
		assert.Equal(t, 8, downRows)

		got := make([]byte, wantBytes)
		require.NoError(t, d.MemcpyD2H(got, h.Buffer()))
		assert.Equal(t, blob[:wantBytes], got)

		_, _, _, _, _, _, ok = h.Layer(99)
		assert.False(t, ok)
	})

	t.Run("copies only the pinned prefix of a matrix at its source offset", func(t *testing.T) {
		d := newCPUDriver(t)
		blob := make([]byte, 64)
		for i := range blob {
			blob[i] = byte(i + 1)
		}
		h, err := NewPinnedRows(d, []PinnedLayerSpec{{Layer: 0, Blob: blob, Gate: PinnedMatSpec{SrcOff: 8, RowBytes: 4, Rows: 2}}})
		require.NoError(t, err)
		require.NotNil(t, h)
		defer h.Close()
		assert.Equal(t, int64(8), h.Bytes())
		got := make([]byte, 8)
		require.NoError(t, d.MemcpyD2H(got, h.Buffer()))
		assert.Equal(t, blob[8:16], got)
	})

	t.Run("several layers share one buffer back to back", func(t *testing.T) {
		d := newCPUDriver(t)
		blob, gate, _, _ := hotBlob()
		h, err := NewPinnedRows(d, []PinnedLayerSpec{
			{Layer: 1, Blob: blob, Gate: gate},
			{Layer: 7, Blob: blob, Gate: gate},
		})
		require.NoError(t, err)
		require.NotNil(t, h)
		defer h.Close()
		assert.Equal(t, 2*gate.bytes(), h.Bytes())

		off1, _, _, _, _, _, ok1 := h.Layer(1)
		off7, rows7, _, _, _, _, ok7 := h.Layer(7)
		require.True(t, ok1)
		require.True(t, ok7)
		assert.Equal(t, uint64(0), off1)
		assert.Equal(t, uint64(gate.bytes()), off7)
		assert.Equal(t, 8, rows7)
	})

	t.Run("a matrix reaching past the blob errors for each of gate, up and down", func(t *testing.T) {
		okMat := PinnedMatSpec{SrcOff: 0, RowBytes: 4, Rows: 2}
		bad := PinnedMatSpec{SrcOff: 0, RowBytes: 144, Rows: 8}
		negative := PinnedMatSpec{SrcOff: -1, RowBytes: 4, Rows: 2}
		cases := map[string]PinnedLayerSpec{
			"gate":     {Blob: make([]byte, 10), Gate: bad},
			"up":       {Blob: make([]byte, 10), Gate: okMat, Up: bad},
			"down":     {Blob: make([]byte, 10), Gate: okMat, Down: bad},
			"negative": {Blob: make([]byte, 10), Gate: negative},
		}
		for name, spec := range cases {
			t.Run(name, func(t *testing.T) {
				h, err := NewPinnedRows(newCPUDriver(t), []PinnedLayerSpec{spec})
				assert.ErrorContains(t, err, "out of blob")
				assert.Nil(t, h)
			})
		}
	})

	t.Run("an allocation failure is wrapped", func(t *testing.T) {
		boom := errors.New("out of memory")
		d := mocks.NewMockGPUDriver(t)
		d.EXPECT().Alloc(int64(1152)).Return(nil, boom)
		h, err := NewPinnedRows(d, []PinnedLayerSpec{{Gate: PinnedMatSpec{RowBytes: 144, Rows: 8}}})
		assert.ErrorIs(t, err, boom)
		assert.Nil(t, h)
	})

	t.Run("a failing host-to-device copy frees the buffer and errors", func(t *testing.T) {
		boom := errors.New("h2d failed")
		buf, err := newCPUDriver(t).Alloc(1152)
		require.NoError(t, err)

		d := mocks.NewMockGPUDriver(t)
		d.EXPECT().Alloc(int64(1152)).Return(buf, nil)
		d.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(boom)
		d.EXPECT().Free(buf).Return(nil).Once()

		blob, gate, _, _ := hotBlob()
		h, err := NewPinnedRows(d, []PinnedLayerSpec{{Blob: blob, Gate: gate}})
		assert.ErrorIs(t, err, boom)
		assert.Nil(t, h)
	})

	t.Run("a Pack spec defers the copy until the layer is looked up", func(t *testing.T) {
		buf, err := newCPUDriver(t).Alloc(1152)
		require.NoError(t, err)
		d := mocks.NewMockGPUDriver(t) // no MemcpyH2D expected: nothing may be copied yet
		d.EXPECT().Alloc(int64(1152)).Return(buf, nil)
		d.EXPECT().Free(buf).Return(nil).Once()

		packed := false
		_, gate, _, _ := hotBlob()
		h, err := NewPinnedRows(d, []PinnedLayerSpec{{Layer: 3, Pack: func() ([]byte, error) { packed = true; return nil, nil }, Gate: gate}})
		require.NoError(t, err)
		require.NotNil(t, h)
		assert.False(t, packed)
		assert.Contains(t, h.pending, 3)
		h.Close()
	})
}

func TestPinnedRows_Buffer(t *testing.T) {
	t.Run("nil receiver returns nil", func(t *testing.T) {
		var h *PinnedRows
		assert.Nil(t, h.Buffer())
	})

	t.Run("returns the backing device buffer", func(t *testing.T) {
		blob, gate, _, _ := hotBlob()
		h, err := NewPinnedRows(newCPUDriver(t), []PinnedLayerSpec{{Blob: blob, Gate: gate}})
		require.NoError(t, err)
		require.NotNil(t, h)
		defer h.Close()
		require.NotNil(t, h.Buffer())
		assert.Equal(t, gate.bytes(), h.Buffer().Size())
	})

	t.Run("is nil after Close", func(t *testing.T) {
		blob, gate, _, _ := hotBlob()
		h, err := NewPinnedRows(newCPUDriver(t), []PinnedLayerSpec{{Blob: blob, Gate: gate}})
		require.NoError(t, err)
		h.Close()
		assert.Nil(t, h.Buffer())
	})
}

func TestPinnedRows_Bytes(t *testing.T) {
	t.Run("nil receiver is zero", func(t *testing.T) {
		var h *PinnedRows
		assert.Zero(t, h.Bytes())
	})

	t.Run("a store without a buffer is zero", func(t *testing.T) {
		assert.Zero(t, (&PinnedRows{}).Bytes())
	})

	t.Run("sums the three matrices of every layer", func(t *testing.T) {
		blob, gate, up, down := hotBlob()
		h, err := NewPinnedRows(newCPUDriver(t), []PinnedLayerSpec{
			{Layer: 0, Blob: blob, Gate: gate, Up: up, Down: down},
			{Layer: 1, Blob: blob, Gate: gate},
		})
		require.NoError(t, err)
		require.NotNil(t, h)
		defer h.Close()
		assert.Equal(t, 2*gate.bytes()+up.bytes()+down.bytes(), h.Bytes())
	})
}

func TestPinnedRows_Layer(t *testing.T) {
	t.Run("nil receiver reports not found", func(t *testing.T) {
		var h *PinnedRows
		_, _, _, _, _, _, ok := h.Layer(0)
		assert.False(t, ok)
	})

	t.Run("an unknown layer reports not found with zero values", func(t *testing.T) {
		blob, gate, _, _ := hotBlob()
		h, err := NewPinnedRows(newCPUDriver(t), []PinnedLayerSpec{{Layer: 1, Blob: blob, Gate: gate}})
		require.NoError(t, err)
		defer h.Close()
		gOff, gRows, uOff, uRows, dOff, dRows, ok := h.Layer(2)
		assert.False(t, ok)
		assert.Zero(t, gOff+uOff+dOff)
		assert.Zero(t, gRows+uRows+dRows)
	})

	t.Run("a lazy layer is packed and copied on first lookup, once", func(t *testing.T) {
		d := newCPUDriver(t)
		blob, gate, up, down := hotBlob()
		calls := 0
		h, err := NewPinnedRows(d, []PinnedLayerSpec{{
			Layer: 4, Gate: gate, Up: up, Down: down,
			Pack: func() ([]byte, error) { calls++; return blob, nil },
		}})
		require.NoError(t, err)
		require.NotNil(t, h)
		defer h.Close()
		require.Zero(t, calls)

		_, gateRows, upOff, _, _, _, ok := h.Layer(4)
		require.True(t, ok)
		assert.Equal(t, 8, gateRows)
		assert.Equal(t, uint64(gate.bytes()), upOff)
		assert.Equal(t, 1, calls)

		want := gate.bytes() + up.bytes() + down.bytes()
		got := make([]byte, want)
		require.NoError(t, d.MemcpyD2H(got, h.Buffer()))
		assert.Equal(t, blob[:want], got)

		_, _, _, _, _, _, ok = h.Layer(4)
		assert.True(t, ok)
		assert.Equal(t, 1, calls, "a filled layer must not be packed again")
	})

	t.Run("a failing lazy pack falls back to not found and is retried later", func(t *testing.T) {
		blob, gate, _, _ := hotBlob()
		fail := true
		calls := 0
		h, err := NewPinnedRows(newCPUDriver(t), []PinnedLayerSpec{{
			Layer: 2, Gate: gate,
			Pack: func() ([]byte, error) {
				calls++
				if fail {
					return nil, errors.New("pack failed")
				}
				return blob, nil
			},
		}})
		require.NoError(t, err)
		defer h.Close()

		_, rows, _, _, _, _, ok := h.Layer(2)
		assert.False(t, ok)
		assert.Zero(t, rows)

		fail = false
		_, rows, _, _, _, _, ok = h.Layer(2)
		assert.True(t, ok)
		assert.Equal(t, 8, rows)
		assert.Equal(t, 2, calls)
	})

	t.Run("a layer after Close reports not found", func(t *testing.T) {
		blob, gate, _, _ := hotBlob()
		h, err := NewPinnedRows(newCPUDriver(t), []PinnedLayerSpec{{Layer: 1, Blob: blob, Gate: gate}})
		require.NoError(t, err)
		h.Close()
		_, _, _, _, _, _, ok := h.Layer(1)
		assert.False(t, ok)
	})
}

func TestPinnedRows_fillPendingLocked(t *testing.T) {
	newPending := func(t *testing.T, pack func() ([]byte, error)) (*PinnedRows, pendingPinnedLayer) {
		t.Helper()
		_, gate, up, down := hotBlob()
		h, err := NewPinnedRows(newCPUDriver(t), []PinnedLayerSpec{{Layer: 0, Gate: gate, Up: up, Down: down, Pack: pack}})
		require.NoError(t, err)
		require.NotNil(t, h)
		t.Cleanup(h.Close)
		return h, h.pending[0]
	}

	t.Run("copies all three matrices and clears the pending entry", func(t *testing.T) {
		blob, gate, up, down := hotBlob()
		h, p := newPending(t, func() ([]byte, error) { return blob, nil })
		require.NoError(t, h.fillPendingLocked(0, p))
		assert.NotContains(t, h.pending, 0)

		want := gate.bytes() + up.bytes() + down.bytes()
		got := make([]byte, want)
		require.NoError(t, h.driver.MemcpyD2H(got, h.Buffer()))
		assert.Equal(t, blob[:want], got)
	})

	t.Run("a pack error is wrapped and the entry stays pending", func(t *testing.T) {
		boom := errors.New("pack failed")
		h, p := newPending(t, func() ([]byte, error) { return nil, boom })
		err := h.fillPendingLocked(0, p)
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, "pack")
		assert.Contains(t, h.pending, 0)
	})

	t.Run("a blob shorter than a matrix errors", func(t *testing.T) {
		h, p := newPending(t, func() ([]byte, error) { return make([]byte, 10), nil })
		assert.ErrorContains(t, h.fillPendingLocked(0, p), "out of blob")
		assert.Contains(t, h.pending, 0)
	})

	t.Run("a blob that holds gate but not up errors", func(t *testing.T) {
		_, gate, _, _ := hotBlob()
		h, p := newPending(t, func() ([]byte, error) { return make([]byte, gate.bytes()), nil })
		assert.ErrorContains(t, h.fillPendingLocked(0, p), "out of blob")
	})

	t.Run("a failing device copy is returned", func(t *testing.T) {
		boom := errors.New("h2d failed")
		buf, err := newCPUDriver(t).Alloc(1152)
		require.NoError(t, err)
		d := mocks.NewMockGPUDriver(t)
		d.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(boom)

		blob, gate, _, _ := hotBlob()
		h := &PinnedRows{driver: d, buf: buf, layers: map[int]pinnedLayerOffsets{0: {}}, pending: map[int]pendingPinnedLayer{}}
		err = h.fillPendingLocked(0, pendingPinnedLayer{pack: func() ([]byte, error) { return blob, nil }, gate: gate})
		assert.ErrorIs(t, err, boom)
	})

	t.Run("matrices without rows are skipped", func(t *testing.T) {
		h := &PinnedRows{layers: map[int]pinnedLayerOffsets{0: {}}, pending: map[int]pendingPinnedLayer{0: {}}}
		err := h.fillPendingLocked(0, pendingPinnedLayer{pack: func() ([]byte, error) { return nil, nil }})
		assert.NoError(t, err)
		assert.NotContains(t, h.pending, 0)
	})
}

func TestPinnedRows_Close(t *testing.T) {
	t.Run("nil receiver is a no-op", func(t *testing.T) {
		var h *PinnedRows
		assert.NotPanics(t, h.Close)
	})

	t.Run("a store without a buffer is a no-op", func(t *testing.T) {
		assert.NotPanics(t, (&PinnedRows{}).Close)
	})

	t.Run("frees the buffer exactly once and drops the bookkeeping", func(t *testing.T) {
		buf, err := newCPUDriver(t).Alloc(1152)
		require.NoError(t, err)
		d := mocks.NewMockGPUDriver(t)
		d.EXPECT().Alloc(int64(1152)).Return(buf, nil)
		d.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(nil)
		d.EXPECT().Free(buf).Return(nil).Once()

		blob, gate, _, _ := hotBlob()
		h, err := NewPinnedRows(d, []PinnedLayerSpec{{Layer: 0, Blob: blob, Gate: gate}})
		require.NoError(t, err)
		require.NotNil(t, h)

		h.Close()
		assert.Nil(t, h.Buffer())
		assert.Zero(t, h.Bytes())
		assert.Nil(t, h.layers)
		assert.Nil(t, h.pending)
		assert.NotPanics(t, h.Close, "a second Close must not free again")
	})

	t.Run("a driver Free error is ignored", func(t *testing.T) {
		buf, err := newCPUDriver(t).Alloc(16)
		require.NoError(t, err)
		d := mocks.NewMockGPUDriver(t)
		d.EXPECT().Free(buf).Return(errors.New("free failed")).Once()
		h := &PinnedRows{driver: d, buf: buf}
		assert.NotPanics(t, h.Close)
		assert.Nil(t, h.Buffer())
	})
}
