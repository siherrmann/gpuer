// diskbench measures random-read latency and throughput of a drive with unbuffered I/O (bypasses the OS cache on
// Windows) to translate "pages per query" into milliseconds. It writes one scratch file, reads it, deletes it.
package main

import (
	"errors"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"sort"
	"sync"
	"time"
)

func main() {
	dir := flag.String("dir", "", "directory on the drive to test")
	sizeMB := flag.Int("size-mb", 8192, "scratch file size")
	secs := flag.Float64("secs", 3, "seconds per measurement point")
	flag.Parse()
	path := *dir + string(os.PathSeparator) + "diskbench.tmp"
	f, err := os.Create(path) // #nosec G304 -- the developer names the file
	if err != nil {
		panic(err)
	}
	defer os.Remove(path)
	buf := make([]byte, 1<<20)
	rng := rand.New(rand.NewSource(1)) // #nosec G404 -- seeded so that a run can be repeated, not security
	_, _ = rng.Read(buf)               // never fails
	for i := 0; i < *sizeMB; i++ {
		buf[0] = byte(i)
		if _, err := f.Write(buf); err != nil {
			panic(err)
		}
	}
	if err := errors.Join(f.Sync(), f.Close()); err != nil {
		panic(err)
	}
	total := int64(*sizeMB) << 20
	fmt.Printf("# %s  scratch %d MiB, unbuffered reads, %.0f s per point\n", *dir, *sizeMB, *secs)
	fmt.Println("size_KiB  threads  IOPS      MiB/s     lat_p50_us  lat_p99_us")
	for _, sz := range []int{4 << 10, 64 << 10, 1 << 20} {
		for _, th := range []int{1, 4, 16} {
			run(path, total, sz, th, *secs)
		}
	}
	// sequential 1 MiB
	seq(path, total, *secs)
}

func run(path string, total int64, sz, threads int, secs float64) {
	var mu sync.Mutex
	var lats []time.Duration
	var bytes int64
	var wg sync.WaitGroup
	stop := time.Now().Add(time.Duration(secs * float64(time.Second)))
	for t := 0; t < threads; t++ {
		wg.Add(1)
		go func(t int) {
			defer wg.Done()
			f, err := openDirect(path)
			if err != nil {
				panic(err)
			}
			defer f.Close()
			b := aligned(sz)
			rng := rand.New(rand.NewSource(int64(t) + 7)) // #nosec G404 -- seeded so that a run can be repeated, not security
			var local []time.Duration
			var n int64
			for time.Now().Before(stop) {
				off := (rng.Int63n(total/int64(sz)) * int64(sz))
				t0 := time.Now()
				if _, err := f.ReadAt(b, off); err != nil {
					panic(err)
				}
				local = append(local, time.Since(t0))
				n += int64(sz)
			}
			mu.Lock()
			lats = append(lats, local...)
			bytes += n
			mu.Unlock()
		}(t)
	}
	wg.Wait()
	sort.Slice(lats, func(i, j int) bool { return lats[i] < lats[j] })
	n := len(lats)
	fmt.Printf("%-9d %-8d %-9.0f %-9.0f %-11d %d\n", sz>>10, threads, float64(n)/secs, float64(bytes)/secs/(1<<20), lats[n/2].Microseconds(), lats[n*99/100].Microseconds())
}

func seq(path string, total int64, secs float64) {
	f, err := openDirect(path)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	b := aligned(1 << 20)
	stop := time.Now().Add(time.Duration(secs * float64(time.Second)))
	var off, n int64
	for time.Now().Before(stop) {
		if _, err := f.ReadAt(b, off); err != nil {
			off = 0
			continue
		}
		off += 1 << 20
		n += 1 << 20
	}
	fmt.Printf("sequential 1 MiB single thread: %.0f MiB/s\n", float64(n)/secs/(1<<20))
}
