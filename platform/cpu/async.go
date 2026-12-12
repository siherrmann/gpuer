package cpu

import (
	"fmt"
	"sync"
	"time"

	"github.com/siherrmann/gpuer/backend"
)

// The CPU platform's optional driver capabilities with their defined (synchronous) semantics, so a caller that overlaps copy and
// compute through backend.AsyncCopier / backend.StreamGraphCapturer runs on the CPU with the same code:
//
//   - AsyncCopier: every copy and every kernel launch of this driver completes before the call returns, so PinHost is a
//     no-op (host memory IS device memory), events are completed the moment they are recorded, waits return at once and
//     EventElapsedMs is the wall time between the two RecordEvent calls.
//   - StreamGraphCapturer: a "captured graph" is the recording function itself; Launch replays it (the CPU analogue of the
//     registry replay that stands in for ICB execution, see runPlanned).
//   - HostMapper: the kernels address host memory directly, so a mapped range is the range itself.
//
// NOT implemented, on purpose (a caller treats absence as "unified memory, nothing to budget"): backend.MemoryInfoer and
// backend.PinnedAllocator. Reporting host RAM as device memory would make the VRAM-budgeting callers (expert cache, weight arena,
// KV pool) size caches against host RAM on top of the very same host memory, and a pinned allocator would put the MoE expert
// store under the Windows pinned-memory cap although nothing is pinned. Metal (unified memory) has the same two absences.

var (
	_ backend.AsyncCopier         = (*Driver)(nil)
	_ backend.StreamGraphCapturer = (*Driver)(nil)
	_ backend.HostMapper          = (*Driver)(nil)
)

// MapHost wraps host as a device pointer: the CPU kernels address host memory directly.
func (d *Driver) MapHost(host []byte) (backend.DevicePtr, error) {
	if len(host) == 0 {
		return nil, fmt.Errorf("MapHost: empty host range")
	}
	return WrapBytes(host), nil
}

// UnmapHost has nothing to release: MapHost took no driver resource.
func (d *Driver) UnmapHost(dev backend.DevicePtr) error { return nil }

var (
	eventMu    sync.Mutex
	eventSeq   uintptr
	eventTimes = map[uintptr]time.Time{}
)

// PinHost: host memory already is device memory.
func (d *Driver) PinHost(b []byte) error { return nil }

func (d *Driver) NewEvent() (uintptr, error) {
	eventMu.Lock()
	defer eventMu.Unlock()
	eventSeq++
	eventTimes[eventSeq] = time.Time{}
	return eventSeq, nil
}

func (d *Driver) DestroyEvent(ev uintptr) {
	eventMu.Lock()
	defer eventMu.Unlock()
	delete(eventTimes, ev)
}

// RecordEvent: all work queued so far has already completed; the event carries the time it was recorded.
func (d *Driver) RecordEvent(ev uintptr, s backend.Stream) error {
	eventMu.Lock()
	defer eventMu.Unlock()
	if _, ok := eventTimes[ev]; !ok {
		return fmt.Errorf("cpu: unknown event %d", ev)
	}
	eventTimes[ev] = time.Now()
	return nil
}

// StreamWaitEvent: every event is complete at once, so a stream never waits.
func (d *Driver) StreamWaitEvent(s backend.Stream, ev uintptr) error { return d.checkEvent(ev) }

func (d *Driver) EventSynchronize(ev uintptr) error { return d.checkEvent(ev) }

func (d *Driver) SynchronizeStream(s backend.Stream) error { return nil }

func (d *Driver) checkEvent(ev uintptr) error {
	eventMu.Lock()
	defer eventMu.Unlock()
	if _, ok := eventTimes[ev]; !ok {
		return fmt.Errorf("cpu: unknown event %d", ev)
	}
	return nil
}

func (d *Driver) EventElapsedMs(start, stop uintptr) (float32, error) {
	eventMu.Lock()
	defer eventMu.Unlock()
	a, okA := eventTimes[start]
	b, okB := eventTimes[stop]
	if !okA || !okB || a.IsZero() || b.IsZero() {
		return 0, fmt.Errorf("cpu: event %d or %d not recorded", start, stop)
	}
	return float32(b.Sub(a).Seconds() * 1000), nil
}

type capturedGraph struct {
	record func() error
}

// Launch replays the recording on the (synchronous) driver.
func (g *capturedGraph) Launch(stream backend.Stream) error {
	if g.record == nil {
		return fmt.Errorf("cpu: captured graph released")
	}
	return g.record()
}

func (g *capturedGraph) Release() { g.record = nil }

// CaptureStream stores record as the graph; nothing runs during the capture (a launch on this driver would execute at once),
// every Launch runs it.
func (d *Driver) CaptureStream(stream backend.Stream, record func() error) (backend.CapturedGraph, error) {
	if record == nil {
		return nil, fmt.Errorf("cpu: CaptureStream needs a record function")
	}
	return &capturedGraph{record: record}, nil
}
