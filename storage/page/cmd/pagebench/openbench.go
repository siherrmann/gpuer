package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"time"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/storage/page"
)

// openbench writes a paged record file of n nodes (arrival layout) and measures what "open without rebuild" costs:
// open time, first lookup (cold segment map + page, unbuffered) and the median / p99 of random cold lookups.
func openbench(n int, dir string, pageKiB int) {
	pb := pageKiB << 10
	rng := rand.New(rand.NewSource(1)) // #nosec G404 -- seeded so that a run can be repeated, not security
	size := make([]uint32, n)
	sz12 := make([]uint32, n)
	var tot int64
	for i := range size {
		size[i] = uint32(math.Min(math.Max(math.Exp(rng.NormFloat64()*0.7)*600/math.Exp(0.245), 64), 8000)) + 100
		sz12[i] = size[i] + 12
		tot += int64(size[i])
	}
	l := page.PackOrder(page.ArrivalOrder(n), sz12, pb-2)
	buf := make([]byte, 16<<10)
	path := dir + string(os.PathSeparator) + fmt.Sprintf("openbench_%d", n)
	t0 := time.Now()
	if err := page.WriteFile(path, l, pb, 1<<20, func(v int32) []byte { return buf[:size[v]] }); err != nil {
		panic(err)
	}
	fmt.Printf("n=%d nodes, %.1f GiB of records, %d pages of %d KiB, written in %.1fs\n", n, float64(tot)/(1<<30), l.NPages, pageKiB, time.Since(t0).Seconds())
	defer func() {
		for _, e := range []string{".pages", ".map", ".top"} {
			_ = os.Remove(path + e)
		}
	}()
	if f0, err := page.OpenFile(path, true); err == nil { // first open right after the write pays for the OS flushing dirty pages
		_ = f0.Close()
	}
	time.Sleep(3 * time.Second)
	t1 := time.Now()
	f, err := page.OpenFile(path, true)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	fmt.Printf("open (top directory only): %.3f ms\n", float64(time.Since(t1).Microseconds())/1000)
	pbuf := page.AlignedBuf(pb)
	t2 := time.Now()
	if _, err := f.Get(intconv.To[int32](rng.Intn(n)), pbuf); err != nil {
		panic(err)
	}
	fmt.Printf("first lookup (segment map 4 MiB + page, cold): %.2f ms\n", float64(time.Since(t2).Microseconds())/1000)
	var lat []float64
	for i := 0; i < 3000; i++ {
		v := intconv.To[int32](rng.Intn(n))
		t := time.Now()
		if _, err := f.Get(v, pbuf); err != nil {
			panic(err)
		}
		lat = append(lat, float64(time.Since(t).Nanoseconds())/1e3)
	}
	sort.Float64s(lat)
	fmt.Printf("random lookup (segment maps warm after a few): p50 %.0f us, p90 %.0f us, p99 %.0f us (timer resolution ~0.5 ms on Windows: use mean %.0f us)\n", lat[len(lat)/2], lat[len(lat)*9/10], lat[len(lat)*99/100], mean(lat))
	// throughput of a batch of 3000 lookups for a stable mean
	t3 := time.Now()
	for i := 0; i < 3000; i++ {
		_, _ = f.Get(intconv.To[int32](rng.Intn(n)), pbuf)
	}
	fmt.Printf("3000 random lookups: %.1f us each (batch mean)\n", float64(time.Since(t3).Microseconds())/3000)
}

func mean(x []float64) float64 {
	var s float64
	for _, v := range x {
		s += v
	}
	return s / float64(len(x))
}
