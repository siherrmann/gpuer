package draftindex

import (
	"context"
	"math/rand"
	"sort"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// codeLike makes a stream with Zipf tokens and many repeated phrases: the
// traffic the draft index is for.
func codeLike(r *rand.Rand, n int) []uint32 {
	z := rand.NewZipf(r, 1.15, 4, 32000)
	phrases := make([][]uint32, 2000)
	for i := range phrases {
		p := make([]uint32, 8+r.Intn(24))
		for j := range p {
			p[j] = uint32(z.Uint64())
		}
		phrases[i] = p
	}
	out := make([]uint32, 0, n)
	for len(out) < n {
		if r.Intn(2) == 0 {
			out = append(out, phrases[int(z.Uint64())%len(phrases)]...)
		} else {
			out = append(out, uint32(z.Uint64()))
		}
		if r.Intn(400) == 0 {
			out = append(out, Sep)
		}
	}
	return out[:n]
}

// queries draws n context windows of 16 tokens out of the stream.
func queries(r *rand.Rand, stream []uint32, n int) [][]uint32 {
	qs := make([][]uint32, n)
	for i := range qs {
		s := r.Intn(len(stream) - 40)
		q := append([]uint32(nil), stream[s:s+16]...)
		for j, v := range q {
			if v == Sep {
				q[j] = 1
			}
		}
		qs[i] = q
	}
	return qs
}

// reportLatency reports the median and the 99th percentile of a benchmark's
// per-operation latencies.
func reportLatency(b *testing.B, lat []time.Duration) {
	sort.Slice(lat, func(i, j int) bool { return lat[i] < lat[j] })
	b.ReportMetric(float64(lat[len(lat)/2].Nanoseconds()), "p50-ns")
	b.ReportMetric(float64(lat[len(lat)*99/100].Nanoseconds()), "p99-ns")
}

// i32 is a token stream as the index takes it.
func i32(u []uint32) []int32 {
	out := make([]int32, len(u))
	for i, v := range u {
		out[i] = int32(v)
	}
	return out
}

// corpus makes documents sharing phrases out of a small alphabet, so a context
// window of a document really does occur more than once.
func corpus(r *rand.Rand, docs, docLen int) [][]uint32 {
	phrases := make([][]uint32, 30)
	for i := range phrases {
		phrases[i] = randText(r, 6+r.Intn(10), 40, false)
	}
	out := make([][]uint32, 0, docs)
	for d := 0; d < docs; d++ {
		var doc []uint32
		for len(doc) < docLen {
			if r.Intn(3) == 0 {
				doc = append(doc, randText(r, 3, 40, false)...)
			} else {
				doc = append(doc, phrases[r.Intn(len(phrases))]...)
			}
		}
		out = append(out, doc)
	}
	return out
}

// newDiskStore opens a cold-tier store on disk in a temporary directory of the
// test and closes it at the end.
func newDiskStore(t *testing.T, mut func(*Options)) *store {
	t.Helper()
	o := Options{Dir: t.TempDir()}
	if mut != nil {
		mut(&o)
	}
	o.fill()
	st, err := openStore(o)
	require.NoError(t, err)
	t.Cleanup(func() { _ = st.close() })
	return st
}

// newMemStore opens a RAM-only cold-tier store.
func newMemStore(t *testing.T, mut func(*Options)) *store {
	t.Helper()
	o := Options{MemoryCold: true}
	if mut != nil {
		mut(&o)
	}
	o.fill()
	st, err := openStore(o)
	require.NoError(t, err)
	t.Cleanup(func() { _ = st.close() })
	return st
}

// testCtx is the context a lookup gets in a test.
func testCtx() context.Context { return context.Background() }

// repeated is a history whose last three tokens occurred once before, so a
// proposal has exactly one continuation to offer.
var repeated = []int32{1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 1, 2, 3}

// repeatedLong repeats six tokens, which is long enough for the reliability
// estimate to carry a chain of several tokens.
var repeatedLong = []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6}

// cancelled is a context that is already done.
func cancelled() (context.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	return ctx, cancel
}
