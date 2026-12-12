package seglog

import (
	"bytes"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newReader starts a reader over l and closes it when the test ends.
func newReader(t *testing.T, l *Log, workers, bgCap int) *Reader {
	t.Helper()
	r := NewReader(l, workers, bgCap)
	t.Cleanup(r.Close)
	return r
}

func TestNewReader(t *testing.T) {
	t.Run("caps the background classes at bgCap", func(t *testing.T) {
		r := newReader(t, newLog(t, Options{}), 4, 2)
		assert.Equal(t, 2, r.caps[PrioWriteBehind])
		assert.Equal(t, 2, r.caps[PrioCompaction])
		assert.Zero(t, r.caps[PrioForeground], "foreground reads are not capped")
	})

	t.Run("fills in the defaults", func(t *testing.T) {
		r := newReader(t, newLog(t, Options{}), 0, 0)
		assert.Equal(t, 1, r.caps[PrioCompaction])
		loc, err := r.log.Append(1, []byte("x"))
		require.NoError(t, err)
		assert.NoError(t, (<-r.Read(loc, PrioForeground)).Err, "the workers are running")
	})
}

func TestReader_Read(t *testing.T) {
	t.Run("returns the whole record", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(5, bytes.Repeat([]byte{7}, 9000))
		require.NoError(t, err)
		res := <-newReader(t, l, 4, 1).Read(loc, PrioForeground)
		require.NoError(t, res.Err)
		assert.Len(t, res.Payload, 9000)
		assert.Equal(t, uint8(5), res.Kind)
		assert.Equal(t, loc, res.Loc)
	})

	t.Run("serves many reads of every class", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, bytes.Repeat([]byte{7}, 9000))
		require.NoError(t, err)
		r := newReader(t, l, 4, 1)
		var chans []<-chan Result
		for i := 0; i < 32; i++ {
			chans = append(chans, r.Read(loc, i%numPrio))
		}
		for i, c := range chans {
			res := <-c
			require.NoErrorf(t, res.Err, "read %d", i)
			require.Lenf(t, res.Payload, 9000, "read %d", i)
		}
	})

	t.Run("passes a read error on", func(t *testing.T) {
		res := <-newReader(t, newLog(t, Options{}), 2, 1).Read(Loc{Seg: 9, Len: 4}, PrioForeground)
		assert.ErrorContains(t, res.Err, "no segment 9")
	})

	t.Run("a closed reader refuses the read", func(t *testing.T) {
		r := NewReader(newLog(t, Options{}), 2, 1)
		r.Close()
		res := <-r.Read(Loc{}, PrioForeground)
		assert.ErrorIs(t, res.Err, errReaderClosed)
	})
}

func TestReader_ReadRange(t *testing.T) {
	t.Run("returns the slice of the payload", func(t *testing.T) {
		l := newLog(t, Options{})
		p := bytes.Repeat([]byte{3}, 5000)
		loc, err := l.Append(1, p)
		require.NoError(t, err)
		res := <-newReader(t, l, 2, 1).ReadRange(loc, 100, 400, PrioDraft)
		require.NoError(t, res.Err)
		assert.Equal(t, p[100:500], res.Payload)
	})

	t.Run("passes a range error on", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, []byte("abc"))
		require.NoError(t, err)
		res := <-newReader(t, l, 2, 1).ReadRange(loc, 0, 99, PrioDraft)
		assert.ErrorContains(t, res.Err, "outside record")
	})

	t.Run("a closed reader refuses the read", func(t *testing.T) {
		r := NewReader(newLog(t, Options{}), 2, 1)
		r.Close()
		res := <-r.ReadRange(Loc{}, 0, 0, PrioDraft)
		assert.ErrorIs(t, res.Err, errReaderClosed)
	})
}

func TestClampPrio(t *testing.T) {
	t.Run("keeps a class that exists", func(t *testing.T) {
		for p := 0; p < numPrio; p++ {
			require.Equal(t, p, clampPrio(p))
		}
	})

	t.Run("a class below the first is the first", func(t *testing.T) {
		assert.Equal(t, PrioForeground, clampPrio(-3))
	})

	t.Run("a class past the last is the last", func(t *testing.T) {
		assert.Equal(t, numPrio-1, clampPrio(numPrio))
		assert.Equal(t, numPrio-1, clampPrio(1000))
	})
}

func TestReader_enqueue(t *testing.T) {
	t.Run("queues the job in its class", func(t *testing.T) {
		r := &Reader{log: newLog(t, Options{})} // no workers: the job stays queued
		r.cond = sync.NewCond(&r.mu)
		r.enqueue(&job{prio: PrioDraft})
		assert.Len(t, r.queues[PrioDraft], 1)
		assert.Empty(t, r.queues[PrioForeground])
	})

	t.Run("the channel it returns holds one result", func(t *testing.T) {
		r := &Reader{log: newLog(t, Options{})}
		r.cond = sync.NewCond(&r.mu)
		c := r.enqueue(&job{prio: PrioDraft})
		assert.Equal(t, 1, cap(c), "a worker must never block on a caller that stopped listening")
	})

	t.Run("a closed reader answers at once", func(t *testing.T) {
		r := &Reader{log: newLog(t, Options{}), closed: true}
		r.cond = sync.NewCond(&r.mu)
		res := <-r.enqueue(&job{loc: Loc{Seg: 2}})
		assert.ErrorIs(t, res.Err, errReaderClosed)
		assert.Equal(t, Loc{Seg: 2}, res.Loc)
	})
}

func TestReader_next(t *testing.T) {
	newIdle := func(t *testing.T) *Reader {
		t.Helper()
		r := &Reader{log: newLog(t, Options{})}
		r.cond = sync.NewCond(&r.mu)
		r.caps[PrioWriteBehind], r.caps[PrioCompaction] = 1, 1
		return r
	}

	t.Run("nothing queued is nothing to do", func(t *testing.T) {
		assert.Nil(t, newIdle(t).next())
	})

	t.Run("takes the most urgent class first", func(t *testing.T) {
		r := newIdle(t)
		bg := &job{prio: PrioCompaction}
		fg := &job{prio: PrioForeground}
		r.queues[PrioCompaction] = []*job{bg}
		r.queues[PrioForeground] = []*job{fg}
		assert.Same(t, fg, r.next())
	})

	t.Run("takes a class in queue order", func(t *testing.T) {
		r := newIdle(t)
		a, b := &job{}, &job{}
		r.queues[PrioForeground] = []*job{a, b}
		assert.Same(t, a, r.next())
		assert.Same(t, b, r.next())
		assert.Nil(t, r.next())
	})

	t.Run("counts the job as running", func(t *testing.T) {
		r := newIdle(t)
		r.queues[PrioForeground] = []*job{{}}
		r.next()
		assert.Equal(t, 1, r.running[PrioForeground])
	})

	t.Run("a capped class at its cap is skipped", func(t *testing.T) {
		r := newIdle(t)
		bg := &job{prio: PrioCompaction}
		r.queues[PrioCompaction] = []*job{bg, {prio: PrioCompaction}}
		assert.Same(t, bg, r.next())
		assert.Nil(t, r.next(), "one compaction read at a time")
	})

	t.Run("an uncapped class runs as wide as there are workers", func(t *testing.T) {
		r := newIdle(t)
		r.queues[PrioForeground] = []*job{{}, {}, {}}
		for i := 0; i < 3; i++ {
			require.NotNilf(t, r.next(), "job %d", i)
		}
	})
}

func TestReader_worker(t *testing.T) {
	t.Run("a background class never runs wider than its cap", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, bytes.Repeat([]byte{1}, 20000))
		require.NoError(t, err)
		r := newReader(t, l, 8, 2)
		var chans []<-chan Result
		for i := 0; i < 40; i++ {
			chans = append(chans, r.Read(loc, PrioCompaction))
		}
		for i, c := range chans {
			require.NoErrorf(t, (<-c).Err, "read %d", i)
		}
		r.mu.Lock()
		running := r.running[PrioCompaction]
		r.mu.Unlock()
		assert.Zero(t, running, "every job released its slot")
	})

	t.Run("frees the slot of a job that failed", func(t *testing.T) {
		r := newReader(t, newLog(t, Options{}), 2, 1)
		for i := 0; i < 5; i++ {
			require.Error(t, (<-r.Read(Loc{Seg: 9}, PrioCompaction)).Err)
		}
		r.mu.Lock()
		running := r.running[PrioCompaction]
		r.mu.Unlock()
		assert.Zero(t, running)
	})
}

func TestReader_Close(t *testing.T) {
	t.Run("the queued reads finish first", func(t *testing.T) {
		l := newLog(t, Options{})
		loc, err := l.Append(1, bytes.Repeat([]byte{4}, 8000))
		require.NoError(t, err)
		r := NewReader(l, 4, 1)
		var chans []<-chan Result
		for i := 0; i < 16; i++ {
			chans = append(chans, r.Read(loc, i%numPrio))
		}
		r.Close()
		for i, c := range chans {
			res := <-c
			require.NoErrorf(t, res.Err, "read %d", i)
			require.Lenf(t, res.Payload, 8000, "read %d", i)
		}
	})

	t.Run("closing twice is harmless", func(t *testing.T) {
		r := NewReader(newLog(t, Options{}), 2, 1)
		r.Close()
		assert.NotPanics(t, r.Close)
	})
}
