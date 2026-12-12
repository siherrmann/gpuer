package engine

import (
	"bytes"

	"github.com/siherrmann/gpuer/backend"
)

// stateRingSlots bounds how many state uploads can be in flight before a slot is
// reused. Far more than the dispatches between the runner's syncs.

// stateRing is a pinned host ring of runtime-state snapshots.
type stateRing struct {
	buf      []byte
	free     func() // releases buf (driver-owned pinned memory)
	slotSize int
	next     int
}

// uploadState writes state to the device state buffer unless the device already
// holds exactly those bytes: no program changes the state on the GPU, so the
// last upload is still what is there.
func (r *VMRunner) uploadState(ctx backend.DriverContext, stateBuf backend.DevicePtr, state []byte) error {
	if bytes.Equal(r.lastState, state) {
		return nil
	}
	if err := r.uploadStateBytes(ctx, stateBuf, state); err != nil {
		return err
	}
	r.lastState = append(r.lastState[:0], state...)
	return nil
}

func (r *VMRunner) uploadStateBytes(ctx backend.DriverContext, stateBuf backend.DevicePtr, state []byte) error {
	const stateRingSlots = 4096
	_, ok := r.driver.(backend.AsyncCopier)
	if !ok || ctx.Stream == nil {
		return r.driver.MemcpyH2D(stateBuf, state)
	}
	if r.stateRing == nil {
		ring := &stateRing{slotSize: (len(state) + 63) &^ 63}
		var pinned bool
		ring.buf, ring.free, pinned = backend.AllocHostBuffer(r.driver, int64(ring.slotSize*stateRingSlots))
		if !pinned {
			ring.free()
			return r.driver.MemcpyH2D(stateBuf, state)
		}
		r.stateRing = ring
	}
	ring := r.stateRing
	off := ring.next * ring.slotSize
	ring.next = (ring.next + 1) % stateRingSlots
	slot := ring.buf[off : off+len(state)]
	copy(slot, state)
	return r.driver.MemcpyH2DAsync(stateBuf, slot, ctx.Stream)
}
