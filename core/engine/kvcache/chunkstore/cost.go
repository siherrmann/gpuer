package chunkstore

import (
	"math"
	"sync"
	"time"
)

// CostModel turns a token span into prefill FLOPs, the "value" side of the
// store's admission and eviction decisions.
type CostModel struct {
	// FlopsPerToken is the weight-matmul cost of one token (about 2 x active
	// parameters).
	FlopsPerToken float64
	// AttnFlopsPerTokenPerPos is the attention cost of one token per attended
	// position: about 4 x layers x heads x head dim for QK^T and PV.
	AttnFlopsPerTokenPerPos float64
}

// PrefillFlops is the cost of prefilling n tokens that start at startPos.
func (c CostModel) PrefillFlops(startPos, n int) float64 {
	return float64(n)*c.FlopsPerToken + c.AttnFlopsPerTokenPerPos*float64(n)*(float64(startPos)+float64(n)/2)
}

// perf holds the throughputs the admission rule compares:
//
//	load a chunk iff bytes / B_tier < prefill FLOPs / C_GPU
//
// B_tier is measured from the loads the store itself performs (EWMA), or taken
// from configuration; C_GPU is measured from the prefills the runner reports
// (ObservePrefill) or configured. While a number is unknown the rule uses the
// configured default, and with no default admits everything.
type perf struct {
	mu       sync.Mutex
	gpuFlops float64 // C_GPU, FLOP/s
	diskBps  float64 // B_disk, bytes/s
	hostBps  float64 // B_host, bytes/s (host RAM -> device)
	gpuObs   int
	diskObs  int
	hostObs  int
}

func ewma(old float64, obs int, v float64) float64 {
	// A configured prior (old > 0) is blended from the first observation on, so one noisy measurement cannot flip the admission rule;
	// with no prior the first measurement is taken as is.
	if old <= 0 {
		return v
	}
	return 0.7*old + 0.3*v
}

func (p *perf) observePrefill(flops float64, d time.Duration) {
	if flops <= 0 || d <= 0 {
		return
	}
	p.mu.Lock()
	p.gpuFlops = ewma(p.gpuFlops, p.gpuObs, flops/d.Seconds())
	p.gpuObs++
	p.mu.Unlock()
}

func (p *perf) observeRead(t Tier, bytes int64, d time.Duration) {
	if bytes <= 0 || d <= 0 {
		return
	}
	bps := float64(bytes) / d.Seconds()
	p.mu.Lock()
	if t == TierHost {
		p.hostBps = ewma(p.hostBps, p.hostObs, bps)
		p.hostObs++
	} else {
		p.diskBps = ewma(p.diskBps, p.diskObs, bps)
		p.diskObs++
	}
	p.mu.Unlock()
}

func (p *perf) snapshot() (gpu, disk, host float64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.gpuFlops, p.diskBps, p.hostBps
}

// Admit applies the load-vs-recompute rule to one chunk.
func (p *perf) Admit(t Tier, bytes int64, flops float64) bool {
	gpu, disk, host := p.snapshot()
	b := disk
	if t == TierHost {
		b = host
	}
	if gpu <= 0 || b <= 0 || flops <= 0 {
		return true
	}
	return float64(bytes)/b < flops/gpu
}

// evictScore is hits x prefill FLOPs saved per byte, decayed by age with the
// given half life: the chunks that save the most work per byte of storage, used
// recently, score highest and are evicted last.
func evictScore(e *Entry, nowMs int64, halfLife time.Duration) float64 {
	span := float64(e.Span)
	if span <= 0 {
		span = 1
	}
	age := float64(nowMs-e.LastAccess) / 1000
	if age < 0 {
		age = 0
	}
	decay := math.Exp2(-age / halfLife.Seconds())
	return (float64(e.Hits) + 1) * float64(e.Flops) / span * decay
}
