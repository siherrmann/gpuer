package chunkstore

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
)

func TestCostModel_PrefillFlops(t *testing.T) {
	c := CostModel{FlopsPerToken: 2, AttnFlopsPerTokenPerPos: 1}

	t.Run("is the weight cost plus the attention over the context", func(t *testing.T) {
		// 4 tokens at position 0: 4*2 weight plus 4*(0+2) attention.
		assert.Equal(t, 8.0+8.0, c.PrefillFlops(0, 4))
	})

	t.Run("a span further into the context costs more", func(t *testing.T) {
		assert.Greater(t, c.PrefillFlops(1000, 4), c.PrefillFlops(0, 4))
	})

	t.Run("no token costs nothing", func(t *testing.T) {
		assert.Zero(t, c.PrefillFlops(100, 0))
	})

	t.Run("the attention term grows with the square of the span", func(t *testing.T) {
		attn := CostModel{AttnFlopsPerTokenPerPos: 1}
		assert.Equal(t, 4*attn.PrefillFlops(0, 100), attn.PrefillFlops(0, 200))
	})
}

func TestEwma(t *testing.T) {
	t.Run("with no prior the first measurement is taken as it is", func(t *testing.T) {
		assert.Equal(t, 5.0, ewma(0, 0, 5))
		assert.Equal(t, 5.0, ewma(-1, 3, 5))
	})

	t.Run("a prior is blended, so one noisy measurement cannot flip the rule", func(t *testing.T) {
		assert.InDelta(t, 0.7*10+0.3*20, ewma(10, 1, 20), 1e-9)
	})

	t.Run("repeated measurements converge on the new value", func(t *testing.T) {
		v := 10.0
		for i := 0; i < 50; i++ {
			v = ewma(v, i+1, 20)
		}
		assert.InDelta(t, 20.0, v, 0.01)
	})
}

func TestPerf_observePrefill(t *testing.T) {
	t.Run("records the GPU throughput", func(t *testing.T) {
		var p perf
		p.observePrefill(1e12, time.Second)
		gpu, _, _ := p.snapshot()
		assert.Equal(t, 1e12, gpu)
	})

	t.Run("a measurement without work or time is no measurement", func(t *testing.T) {
		var p perf
		p.observePrefill(0, time.Second)
		p.observePrefill(1e12, 0)
		gpu, _, _ := p.snapshot()
		assert.Zero(t, gpu)
	})

	t.Run("later measurements are blended into the first", func(t *testing.T) {
		var p perf
		p.observePrefill(1e12, time.Second)
		p.observePrefill(2e12, time.Second)
		gpu, _, _ := p.snapshot()
		assert.InDelta(t, 0.7*1e12+0.3*2e12, gpu, 1)
	})
}

func TestPerf_observeRead(t *testing.T) {
	t.Run("the host and the disk tier are measured apart", func(t *testing.T) {
		var p perf
		p.observeRead(TierHost, 1<<20, time.Millisecond)
		p.observeRead(TierDisk, 1<<20, 10*time.Millisecond)
		_, disk, host := p.snapshot()
		assert.Greater(t, host, disk)
	})

	t.Run("a measurement without bytes or time is no measurement", func(t *testing.T) {
		var p perf
		p.observeRead(TierDisk, 0, time.Second)
		p.observeRead(TierDisk, 100, 0)
		_, disk, _ := p.snapshot()
		assert.Zero(t, disk)
	})

	t.Run("the GPU tier counts as a disk read", func(t *testing.T) {
		var p perf
		p.observeRead(TierGPU, 1<<20, time.Millisecond)
		_, disk, host := p.snapshot()
		assert.Positive(t, disk)
		assert.Zero(t, host)
	})
}

func TestPerf_snapshot(t *testing.T) {
	t.Run("a fresh model knows nothing", func(t *testing.T) {
		var p perf
		gpu, disk, host := p.snapshot()
		assert.Zero(t, gpu)
		assert.Zero(t, disk)
		assert.Zero(t, host)
	})

	t.Run("is what was observed", func(t *testing.T) {
		var p perf
		p.observePrefill(1e12, time.Second)
		p.observeRead(TierDisk, 1e9, time.Second)
		p.observeRead(TierHost, 1e10, time.Second)
		gpu, disk, host := p.snapshot()
		assert.Equal(t, 1e12, gpu)
		assert.Equal(t, 1e9, disk)
		assert.Equal(t, 1e10, host)
	})
}

func TestPerf_Admit(t *testing.T) {
	t.Run("admits everything while a number is unknown", func(t *testing.T) {
		var p perf
		assert.True(t, p.Admit(TierDisk, 1<<30, 1))
		p.observePrefill(1e12, time.Second)
		assert.True(t, p.Admit(TierDisk, 1<<30, 1), "the disk speed is still unknown")
	})

	t.Run("a chunk whose load is quicker than its prefill is admitted", func(t *testing.T) {
		var p perf
		p.observePrefill(1e12, time.Second) // 1 TFLOP/s
		p.observeRead(TierDisk, 3e9, time.Second)
		assert.True(t, p.Admit(TierDisk, 1<<20, 1e12), "a megabyte against a second of prefill")
	})

	t.Run("a chunk whose load is slower is refused", func(t *testing.T) {
		var p perf
		p.observePrefill(1e15, time.Second)
		p.observeRead(TierDisk, 1e3, time.Second)
		assert.False(t, p.Admit(TierDisk, 1<<20, 1e9))
	})

	t.Run("the host tier is judged by the host bandwidth", func(t *testing.T) {
		var p perf
		p.observePrefill(1e15, time.Second)
		p.observeRead(TierDisk, 1e3, time.Second)
		p.observeRead(TierHost, 1e12, time.Second)
		assert.False(t, p.Admit(TierDisk, 1<<20, 1e10))
		assert.True(t, p.Admit(TierHost, 1<<20, 1e10), "the same chunk is worth loading from RAM")
	})

	t.Run("a chunk that saves no work is admitted: nothing to compare", func(t *testing.T) {
		var p perf
		p.observePrefill(1e12, time.Second)
		p.observeRead(TierDisk, 1e9, time.Second)
		assert.True(t, p.Admit(TierDisk, 1<<20, 0))
	})
}

func TestEvictScore(t *testing.T) {
	now := int64(1_000_000)
	base := &Entry{Span: 1000, Flops: 1e9, Hits: 0, LastAccess: now}

	t.Run("more hits score higher", func(t *testing.T) {
		hot := *base
		hot.Hits = 10
		assert.Greater(t, evictScore(&hot, now, time.Hour), evictScore(base, now, time.Hour))
	})

	t.Run("more saved work per byte scores higher", func(t *testing.T) {
		big := *base
		big.Span = 10000
		assert.Greater(t, evictScore(base, now, time.Hour), evictScore(&big, now, time.Hour))
	})

	t.Run("an older access scores lower", func(t *testing.T) {
		old := *base
		old.LastAccess = now - int64(time.Hour/time.Millisecond)
		assert.Greater(t, evictScore(base, now, time.Hour), evictScore(&old, now, time.Hour))
	})

	t.Run("one half life halves the score", func(t *testing.T) {
		old := *base
		old.LastAccess = now - int64(time.Hour/time.Millisecond)
		assert.InDelta(t, evictScore(base, now, time.Hour)/2, evictScore(&old, now, time.Hour), 1e-6)
	})

	t.Run("an entry without a span is not a division by zero", func(t *testing.T) {
		e := *base
		e.Span = 0
		assert.Positive(t, evictScore(&e, now, time.Hour))
	})

	t.Run("an access in the future does not boost the score", func(t *testing.T) {
		future := *base
		future.LastAccess = now + 10_000
		assert.Equal(t, evictScore(base, now, time.Hour), evictScore(&future, now, time.Hour))
	})
}
