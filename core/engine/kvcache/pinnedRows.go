package kvcache

import (
	"fmt"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// QuantRowBytes is the byte size of one row of k weights in the quantised format q.
func QuantRowBytes(k int, q program.VMQuantType) int64 {
	switch q {
	case program.QUANT_Q_4_K:
		return int64((k+255)/256) * 144
	case program.QUANT_Q_6_K:
		return int64((k+255)/256) * 210
	case program.QUANT_Q_5_K:
		return int64((k+255)/256) * 176
	case program.QUANT_Q_8_0:
		return int64((k+31)/32) * 34
	case program.QUANT_Q_4_0:
		return int64((k+31)/32) * 18
	case program.QUANT_Q_4_1:
		return int64((k+31)/32) * 20
	case program.QUANT_PQ_2_0:
		return int64((k+127)/128) * 34
	case program.QUANT_FP_16, program.QUANT_BF_16:
		return int64(k) * 2
	default:
		return int64(k) * 4
	}
}

// PinnedMatSpec names the leading rows of one matrix of a streamed layer that
// stay on the device: Rows rows of RowBytes each, starting at SrcOff in the
// layer blob.
type PinnedMatSpec struct {
	SrcOff   int64
	RowBytes int64
	Rows     int
}

// bytes is the device size of the pinned rows.
func (m PinnedMatSpec) bytes() int64 { return int64(m.Rows) * m.RowBytes }

// PinnedLayerSpec is the pinned FFN rows of one streamed layer. Blob, when set,
// is copied at once; otherwise Pack builds the blob on the first Layer call.
type PinnedLayerSpec struct {
	Layer          int
	Blob           []byte
	Pack           func() ([]byte, error)
	Gate, Up, Down PinnedMatSpec
}

// PinnedRows keeps the leading rows of every streamed layer's FFN matrices on
// the device. It is not activation sparsity: every row is still multiplied,
// the pinned ones are only read from this store instead of being streamed in
// with their layer. The split GEMV (program.ProgramBuilder.QuantizedGEMVPinnedSplit)
// reads rows [0, Rows) from here and the rest from the streamed weights, so the
// result is the same as a plain GEMV.
type PinnedRows struct {
	driver backend.GPUDriver
	buf    backend.DevicePtr

	mu      sync.Mutex
	layers  map[int]pinnedLayerOffsets
	pending map[int]pendingPinnedLayer
}

// pinnedLayerOffsets is where one layer's matrices start in the store.
type pinnedLayerOffsets struct {
	gateOff, upOff, downOff    uint64
	gateRows, upRows, downRows int
}

// pendingPinnedLayer is a layer whose rows are reserved but not yet copied.
type pendingPinnedLayer struct {
	pack           func() ([]byte, error)
	gate, up, down PinnedMatSpec
}

// NewPinnedRows allocates one device buffer for all specs and fills the ones
// that carry a blob. It returns nil when no spec pins a row.
func NewPinnedRows(driver backend.GPUDriver, specs []PinnedLayerSpec) (*PinnedRows, error) {
	if driver == nil {
		return nil, fmt.Errorf("pinned-row store: nil driver")
	}
	var total int64
	for _, s := range specs {
		total += s.Gate.bytes() + s.Up.bytes() + s.Down.bytes()
	}
	if total == 0 {
		return nil, nil
	}
	buf, err := driver.Alloc(total)
	if err != nil {
		return nil, fmt.Errorf("pinned-row store: alloc %d MB: %w", total>>20, err)
	}
	h := &PinnedRows{
		driver:  driver,
		buf:     buf,
		layers:  make(map[int]pinnedLayerOffsets, len(specs)),
		pending: make(map[int]pendingPinnedLayer),
	}

	var cur int64
	reserve := func(m PinnedMatSpec) uint64 {
		off := cur
		cur += m.bytes()
		return intconv.To[uint64](off)
	}
	fillNow := func(blob []byte, off uint64, m PinnedMatSpec) error {
		n := m.bytes()
		if n == 0 {
			return nil
		}
		if m.SrcOff < 0 || m.SrcOff+n > int64(len(blob)) {
			return fmt.Errorf("pinned-row store: matrix [%d,%d) out of blob (%d B)", m.SrcOff, m.SrcOff+n, len(blob))
		}
		if err := driver.MemcpyH2D(buf.Offset(intconv.To[int64](off), n), blob[m.SrcOff:m.SrcOff+n]); err != nil {
			return fmt.Errorf("pinned-row store: copy: %w", err)
		}
		return nil
	}

	for _, s := range specs {
		var lo pinnedLayerOffsets
		lo.gateOff = reserve(s.Gate)
		lo.upOff = reserve(s.Up)
		lo.downOff = reserve(s.Down)
		lo.gateRows, lo.upRows, lo.downRows = s.Gate.Rows, s.Up.Rows, s.Down.Rows
		h.layers[s.Layer] = lo

		switch {
		case s.Blob != nil:
			if err := fillNow(s.Blob, lo.gateOff, s.Gate); err != nil {
				h.Close()
				return nil, err
			}
			if err := fillNow(s.Blob, lo.upOff, s.Up); err != nil {
				h.Close()
				return nil, err
			}
			if err := fillNow(s.Blob, lo.downOff, s.Down); err != nil {
				h.Close()
				return nil, err
			}
		case s.Pack != nil:
			h.pending[s.Layer] = pendingPinnedLayer{pack: s.Pack, gate: s.Gate, up: s.Up, down: s.Down}
		}
	}
	return h, nil
}

// Buffer is the device buffer a compiled program binds as its pinned rows.
func (h *PinnedRows) Buffer() backend.DevicePtr {
	if h == nil {
		return nil
	}
	return h.buf
}

// Bytes is the device size of the store.
func (h *PinnedRows) Bytes() int64 {
	if h == nil || h.buf == nil {
		return 0
	}
	return h.buf.Size()
}

// Layer returns where the pinned rows of layer's gate, up and down matrices
// start and how many there are, packing a pending layer first; ok is false
// when the layer has none, and the caller then streams the whole matrix.
func (h *PinnedRows) Layer(layer int) (gateOff uint64, gateRows int, upOff uint64, upRows int, downOff uint64, downRows int, ok bool) {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()

	if p, isPending := h.pending[layer]; isPending {
		if err := h.fillPendingLocked(layer, p); err != nil {
			fmt.Printf("pinned-row store: lazy pack of layer %d failed, decoding it without pinned-row acceleration: %v\n", layer, err)
			return gateOff, gateRows, upOff, upRows, downOff, downRows, false
		}
	}

	lo, present := h.layers[layer]
	if !present {
		return
	}
	return lo.gateOff, lo.gateRows, lo.upOff, lo.upRows, lo.downOff, lo.downRows, true
}

// fillPendingLocked packs a pending layer and copies its rows; h.mu is held.
func (h *PinnedRows) fillPendingLocked(layer int, p pendingPinnedLayer) error {
	blob, err := p.pack()
	if err != nil {
		return fmt.Errorf("pack: %w", err)
	}
	lo := h.layers[layer]
	copyOne := func(off uint64, m PinnedMatSpec) error {
		n := m.bytes()
		if n == 0 {
			return nil
		}
		if m.SrcOff < 0 || m.SrcOff+n > int64(len(blob)) {
			return fmt.Errorf("matrix [%d,%d) out of blob (%d B)", m.SrcOff, m.SrcOff+n, len(blob))
		}
		return h.driver.MemcpyH2D(h.buf.Offset(intconv.To[int64](off), n), blob[m.SrcOff:m.SrcOff+n])
	}
	if err := copyOne(lo.gateOff, p.gate); err != nil {
		return err
	}
	if err := copyOne(lo.upOff, p.up); err != nil {
		return err
	}
	if err := copyOne(lo.downOff, p.down); err != nil {
		return err
	}
	delete(h.pending, layer)
	return nil
}

// Close frees the device buffer.
func (h *PinnedRows) Close() {
	if h == nil || h.buf == nil {
		return
	}
	if h.driver != nil {
		_ = h.driver.Free(h.buf)
	}
	h.buf = nil
	h.layers = nil
	h.pending = nil
}
