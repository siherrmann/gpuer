package chunkstore

import (
	"fmt"
	"time"
)

// stageKV reads positions [lo,hi) of every KV layer into host buffers (one per
// layer, plane and head); ring layers are cut to the positions their ring still
// holds.
func (s *Store) stageKV(job *putJob, kv KVReader, lo, hi int) error {
	g := job.m.Geom
	job.stage = make([][2][][]byte, len(g.Layers))
	job.stage0 = make([]int, len(g.Layers))
	for l, lg := range g.Layers {
		if !lg.Has {
			continue
		}
		p0 := lo
		if lg.Ring && job.rf > p0 {
			p0 = job.rf
		}
		job.stage0[l] = p0
		if p0 >= hi {
			continue
		}
		if pf, ok := kv.(KVLayerPrefetcher); ok {
			if err := pf.PrefetchLayer(l, p0, hi); err != nil {
				return fmt.Errorf("chunkstore: prefetch KV layer %d: %w", l, err)
			}
		}
		vb := g.VecBytes(l)
		for pl := Plane(0); pl < 2; pl++ {
			job.stage[l][pl] = make([][]byte, lg.Heads)
			for h := 0; h < lg.Heads; h++ {
				buf := make([]byte, (hi-p0)*vb)
				if err := kv.ReadKV(l, pl, h, p0, hi, buf); err != nil {
					return fmt.Errorf("chunkstore: read KV layer %d: %w", l, err)
				}
				job.stage[l][pl][h] = buf
			}
		}
	}
	return nil
}

func (s *Store) enqueue(job *putJob) {
	s.pending.Add(1)
	for {
		select {
		case s.wq <- job:
			return
		default:
		}
		// Queue full: drop the oldest pending job rather than stall the caller.
		select {
		case old := <-s.wq:
			s.st.putDropped.Add(1)
			if old.done != nil {
				old.done <- fmt.Errorf("chunkstore: write-behind queue full, job dropped")
			}
			s.pending.Add(-1)
		default:
		}
	}
}

func (s *Store) writer() {
	defer s.wwg.Done()
	for job := range s.wq {
		err := s.writeJob(job)
		if job.done != nil {
			job.done <- err
		}
		s.pending.Add(-1)
	}
}

// yield makes background writes wait (bounded) while a foreground load runs.
func (s *Store) yield() {
	for i := 0; i < 200 && s.loadsActive.Load() > 0; i++ {
		time.Sleep(time.Millisecond)
	}
}

func (s *Store) throttle(n int, started time.Time) {
	if s.cfg.WriteBytesPerSec <= 0 {
		return
	}
	want := time.Duration(float64(n) / float64(s.cfg.WriteBytesPerSec) * float64(time.Second))
	if d := want - time.Since(started); d > 0 {
		time.Sleep(d)
	}
}
