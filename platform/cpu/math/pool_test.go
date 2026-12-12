package math

import (
	"fmt"
	"math/rand"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParallelFor(t *testing.T) {
	t.Run("covers the range exactly once", func(t *testing.T) {
		for _, total := range []int{1, 2, 7, 100, 12345, 1 << 20} {
			for _, grain := range []int{1, 3, 1000} {
				hits := make([]int32, total)
				parallelFor(total, grain, func(lo, hi int) {
					for i := lo; i < hi; i++ {
						atomic.AddInt32(&hits[i], 1)
					}
				})
				for i, h := range hits {
					require.Falsef(t, h != 1, "total=%d grain=%d index %d visited %d times", total, grain, i, h)
				}
			}
		}
	})
	t.Run("concurrent callers", func(t *testing.T) {
		done := make(chan struct{})
		for g := 0; g < 8; g++ {
			go func() {
				defer func() { done <- struct{}{} }()
				for it := 0; it < 200; it++ {
					var sum atomic.Int64
					parallelFor(10000, 100, func(lo, hi int) { sum.Add(int64(hi - lo)) })
					assert.EqualValues(t, 10000, sum.Load())
				}
			}()
		}
		for g := 0; g < 8; g++ {
			<-done
		}
	})
}

func TestParallelForT(t *testing.T) {
	t.Run("park wake and caps stress", func(t *testing.T) {
		const callers = 4
		done := make(chan error, callers)
		for g := 0; g < callers; g++ {
			go func(g int) {
				r := rand.New(rand.NewSource(int64(g)))
				for it := 0; it < 300; it++ {
					total := 1 + r.Intn(50000)
					grain := 1 + r.Intn(500)
					threads := r.Intn(9)
					hits := make([]int32, total)
					parallelForT(total, grain, threads, func(lo, hi int) {
						for i := lo; i < hi; i++ {
							atomic.AddInt32(&hits[i], 1)
						}
					})
					for i, h := range hits {
						if h != 1 {
							done <- fmt.Errorf("caller %d iter %d: index %d visited %d times (total=%d grain=%d threads=%d)", g, it, i, h, total, grain, threads)
							return
						}
					}
					if it%25 == 0 {
						time.Sleep(300 * time.Microsecond)
					}
				}
				done <- nil
			}(g)
		}
		for g := 0; g < callers; g++ {
			require.NoError(t, <-done)
		}
	})
	t.Run("non-positive total never calls fn", func(t *testing.T) {
		called := false
		parallelForT(0, 1, 0, func(lo, hi int) { called = true })
		parallelForT(-5, 1, 0, func(lo, hi int) { called = true })
		assert.False(t, called)
	})
	t.Run("total within the grain runs inline as one range", func(t *testing.T) {
		var ranges [][2]int
		parallelForT(10, 10, 0, func(lo, hi int) { ranges = append(ranges, [2]int{lo, hi}) })
		assert.Equal(t, [][2]int{{0, 10}}, ranges)
	})
	t.Run("a grain below one is treated as one", func(t *testing.T) {
		hits := make([]int32, 50)
		parallelForT(50, 0, 0, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				atomic.AddInt32(&hits[i], 1)
			}
		})
		for i, h := range hits {
			require.EqualValues(t, 1, h, "index %d", i)
		}
	})
	t.Run("a single thread runs inline as one range", func(t *testing.T) {
		var ranges [][2]int
		parallelForT(100000, 1, 1, func(lo, hi int) { ranges = append(ranges, [2]int{lo, hi}) })
		assert.Equal(t, [][2]int{{0, 100000}}, ranges)
	})
	t.Run("chunks are at least one grain wide", func(t *testing.T) {
		var mu sync.Mutex
		small := 0
		parallelForT(10000, 500, 0, func(lo, hi int) {
			if hi-lo < 500 && hi != 10000 {
				mu.Lock()
				small++
				mu.Unlock()
			}
		})
		assert.Zero(t, small)
	})
	t.Run("concurrency is capped by maxThreads", func(t *testing.T) {
		var active, peak atomic.Int64
		parallelForT(64, 1, 2, func(lo, hi int) {
			n := active.Add(1)
			for {
				p := peak.Load()
				if n <= p || peak.CompareAndSwap(p, n) {
					break
				}
			}
			time.Sleep(200 * time.Microsecond)
			active.Add(-1)
		})
		assert.LessOrEqual(t, peak.Load(), int64(2))
	})

}

func TestPoolJob_run(t *testing.T) {
	mk := func(total, chunk int, limit int64) (*poolJob, *[][2]int, *sync.Mutex) {
		var mu sync.Mutex
		var got [][2]int
		j := &poolJob{
			total:   total,
			chunk:   chunk,
			nChunks: int64((total + chunk - 1) / chunk),
			limit:   limit,
			fn: func(lo, hi int) {
				mu.Lock()
				got = append(got, [2]int{lo, hi})
				mu.Unlock()
			},
		}
		return j, &got, &mu
	}
	t.Run("caller runs every chunk in order and clips the last", func(t *testing.T) {
		j, got, _ := mk(10, 3, 1)
		j.run(false)
		assert.Equal(t, [][2]int{{0, 3}, {3, 6}, {6, 9}, {9, 10}}, *got)
		assert.EqualValues(t, 4, j.done.Load())
	})
	t.Run("helper within the limit claims chunks", func(t *testing.T) {
		j, got, _ := mk(6, 2, 1)
		j.run(true)
		assert.Len(t, *got, 3)
		assert.EqualValues(t, 3, j.done.Load())
	})
	t.Run("helper beyond the limit does nothing", func(t *testing.T) {
		j, got, _ := mk(6, 2, 0)
		j.run(true)
		assert.Empty(t, *got)
		assert.EqualValues(t, 0, j.done.Load())
		j.run(false)
		assert.Len(t, *got, 3)
	})
	t.Run("the caller ignores the helper limit", func(t *testing.T) {
		j, got, _ := mk(4, 2, 0)
		j.run(false)
		assert.Len(t, *got, 2)
	})
	t.Run("concurrent claimants process each chunk exactly once", func(t *testing.T) {
		const total = 1000
		hits := make([]int32, total)
		j := &poolJob{total: total, chunk: 7, nChunks: (total + 6) / 7, limit: 8, fn: func(lo, hi int) {
			for i := lo; i < hi; i++ {
				atomic.AddInt32(&hits[i], 1)
			}
		}}
		var wg sync.WaitGroup
		for g := 0; g < 4; g++ {
			wg.Add(1)
			go func() { defer wg.Done(); j.run(g != 0) }()
		}
		wg.Wait()
		for i, h := range hits {
			require.EqualValues(t, 1, h, "index %d", i)
		}
	})

}

func TestThreadCount(t *testing.T) {
	t.Run("is GOMAXPROCS", func(t *testing.T) {
		assert.Equal(t, runtime.GOMAXPROCS(0), threadCount())
	})
}

func TestGetPool(t *testing.T) {
	t.Run("returns a singleton", func(t *testing.T) {
		p := getPool()
		require.NotNil(t, p)
		assert.Same(t, p, getPool())
	})
	t.Run("helper bookkeeping is consistent", func(t *testing.T) {
		p := getPool()
		assert.GreaterOrEqual(t, p.helpers, 0)
		assert.Len(t, p.wake, p.helpers)
		assert.Len(t, p.parked, p.helpers)
	})

}

func TestWorkerPool_worker(t *testing.T) {
	newPool := func() *workerPool {
		return &workerPool{
			helpers: 1,
			wake:    []chan struct{}{make(chan struct{}, 1)},
			parked:  make([]atomic.Bool, 1),
		}
	}
	publish := func(t *testing.T, p *workerPool, limit int64) (*poolJob, *atomic.Int64) {
		t.Helper()
		var hits atomic.Int64
		j := &poolJob{total: 100, chunk: 10, nChunks: 10, limit: limit, fn: func(lo, hi int) { hits.Add(int64(hi - lo)) }}
		p.cur.Store(j)
		p.gen.Add(1)
		if p.parked[0].CompareAndSwap(true, false) {
			p.wake[0] <- struct{}{}
		}
		return j, &hits
	}
	t.Run("spinning worker picks up a published job", func(t *testing.T) {
		p := newPool()
		go p.worker(0)
		j, hits := publish(t, p, 1)
		require.Eventually(t, func() bool { return j.done.Load() == 10 }, 5*time.Second, time.Millisecond)
		assert.EqualValues(t, 100, hits.Load())
	})
	t.Run("parked worker is woken for the next job", func(t *testing.T) {
		p := newPool()
		go p.worker(0)
		j1, _ := publish(t, p, 1)
		require.Eventually(t, func() bool { return j1.done.Load() == 10 }, 5*time.Second, time.Millisecond)
		require.Eventually(t, func() bool { return p.parked[0].Load() }, 5*time.Second, time.Millisecond, "worker should park after spinning")
		j2, hits := publish(t, p, 1)
		require.Eventually(t, func() bool { return j2.done.Load() == 10 }, 5*time.Second, time.Millisecond)
		assert.EqualValues(t, 100, hits.Load())
	})
	t.Run("worker over the job limit leaves the work to the caller", func(t *testing.T) {
		p := newPool()
		go p.worker(0)
		j, hits := publish(t, p, 0)
		time.Sleep(20 * time.Millisecond)
		assert.EqualValues(t, 0, hits.Load())
		j.run(false)
		assert.EqualValues(t, 100, hits.Load())
	})

}

func TestParallelMACs(t *testing.T) {
	t.Run("small work stays inline", func(t *testing.T) {
		var ranges [][2]int
		parallelMACs(4, 1, func(lo, hi int) { ranges = append(ranges, [2]int{lo, hi}) })
		assert.Equal(t, [][2]int{{0, 4}}, ranges)
	})
	t.Run("large work covers the range exactly once", func(t *testing.T) {
		hits := make([]int32, 1<<18)
		parallelMACs(len(hits), 1, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				atomic.AddInt32(&hits[i], 1)
			}
		})
		for i, h := range hits {
			require.EqualValues(t, 1, h, "index %d", i)
		}
	})
	t.Run("non-positive MACs per item are treated as one", func(t *testing.T) {
		var sum atomic.Int64
		parallelMACs(1000, 0, func(lo, hi int) { sum.Add(int64(hi - lo)) })
		parallelMACs(1000, -3, func(lo, hi int) { sum.Add(int64(hi - lo)) })
		assert.EqualValues(t, 2000, sum.Load())
	})

}

func TestParallelMACsT(t *testing.T) {
	t.Run("a single thread runs inline", func(t *testing.T) {
		var ranges [][2]int
		parallelMACsT(1<<20, 1, 1, func(lo, hi int) { ranges = append(ranges, [2]int{lo, hi}) })
		assert.Equal(t, [][2]int{{0, 1 << 20}}, ranges)
	})
	t.Run("heavy items split into many chunks", func(t *testing.T) {
		var calls atomic.Int64
		var sum atomic.Int64
		parallelMACsT(64, 1<<20, 0, func(lo, hi int) { calls.Add(1); sum.Add(int64(hi - lo)) })
		assert.EqualValues(t, 64, sum.Load())
		if getPool().helpers > 0 {
			assert.Greater(t, calls.Load(), int64(1))
		}
	})

}

func TestMemThreads(t *testing.T) {
	t.Run("is at least one and cached", func(t *testing.T) {
		n := memThreads()
		assert.GreaterOrEqual(t, n, 1)
		assert.Equal(t, n, memThreads())
		assert.Equal(t, memThreadsCached, n)
	})

}

// BenchmarkParallelFor measures the read bandwidth parallelFor reaches over a
// buffer far larger than the last-level cache: the ceiling any streaming
// kernel of this package can reach.
func BenchmarkParallelFor(b *testing.B) {
	const total = 512 << 20
	buf := make([]float32, total/4*4)
	for i := range buf {
		buf[i] = 1
	}
	b.SetBytes(int64(len(buf)) * 4)
	b.ResetTimer()
	var sink float32
	for i := 0; i < b.N; i++ {
		parts := make([]float32, 256)
		parallelFor(len(parts), 1, func(lo, hi int) {
			n := len(buf) / len(parts)
			for p := lo; p < hi; p++ {
				parts[p] = dotF32(buf[p*n:(p+1)*n], buf[p*n:(p+1)*n])
			}
		})
		sink += parts[0]
	}
	_ = sink
}
