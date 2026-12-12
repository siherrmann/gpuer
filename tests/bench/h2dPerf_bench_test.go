package bench

// Host to device transfer bandwidth benchmarks: pageable against pinned,
// synchronous against asynchronous, and out of a mapped cold-store file.

import (
	crand "crypto/rand"
	"path/filepath"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/gpuer/platform/rocm"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

// BenchmarkDriver_MemcpyH2D measures the host to device bandwidth of a large
// transfer, pageable against pinned and synchronous against asynchronous.
func BenchmarkDriver_MemcpyH2D(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	const sz = 256 << 20
	buf := make([]byte, sz)
	for i := range buf {
		buf[i] = byte(i)
	}
	dev, err := d.Alloc(sz)
	require.NoError(b, err)
	defer d.Free(dev)

	time1 := func(name string, f func()) {
		f()
		const n = 8
		t0 := time.Now()
		for i := 0; i < n; i++ {
			f()
		}
		el := time.Since(t0)
		b.Logf("%-28s %6.1f GB/s", name, float64(sz)*n/el.Seconds()/1e9)
	}
	time1("pageable sync MemcpyH2D", func() { require.NoError(b, d.MemcpyH2D(dev, buf)) })

	require.Equal(b, 0, rocm.HipHostRegister(unsafe.Pointer(&buf[0]), sz, 0))
	defer rocm.HipHostUnregister(unsafe.Pointer(&buf[0]))
	time1("pinned sync MemcpyH2D", func() { require.NoError(b, d.MemcpyH2D(dev, buf)) })
	time1("pinned async + sync", func() {
		require.NoError(b, d.MemcpyH2DAsync(dev, buf, bh.Ctx.Stream))
		require.NoError(b, d.SynchronizeDevice())
	})
}

// BenchmarkDriver_MemcpyH2DAsync measures layer streaming on its own copy
// stream, alone and while the compute stream is busy, which is the question
// streaming a model larger than device memory turns on.
func BenchmarkDriver_MemcpyH2DAsync(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	ac, ok := d.(backend.AsyncCopier)
	require.True(b, ok)
	const layers, sz = 10, 250 << 20
	blobs := make([][]byte, layers)
	for i := range blobs {
		blobs[i] = make([]byte, sz)
		for j := 0; j < sz; j += 4096 {
			blobs[i][j] = byte(i + j)
		}
		require.NoError(b, ac.PinHost(blobs[i]))
	}
	slots := [2]backend.DevicePtr{}
	for i := range slots {
		p, err := d.Alloc(sz)
		require.NoError(b, err)
		defer d.Free(p)
		slots[i] = p
	}
	cs, err := d.CreateStream()
	require.NoError(b, err)
	defer d.DestroyStream(cs)

	w := make([]byte, 1<<30)
	dW, err := d.Alloc(int64(len(w)))
	require.NoError(b, err)
	defer d.Free(dW)
	x := harness.GenerateRandomFloats(3, 5120, -1, 1)
	dX := bh.AllocFloats(b, x)
	defer d.Free(dX)
	dY, err := d.Alloc(17408 * 4)
	require.NoError(b, err)
	defer d.Free(dY)

	copyAll := func(withCompute bool) time.Duration {
		require.NoError(b, d.SynchronizeDevice())
		t0 := time.Now()
		for i := 0; i < layers; i++ {
			require.NoError(b, d.MemcpyH2DAsync(slots[i%2], blobs[i], cs))
			if withCompute {
				for k := 0; k < 12; k++ {
					require.NoError(b, bh.Me.QuantizedMatMul(bh.Ctx, dX, dW.Offset(int64(k)*50<<20, 50<<20), dY, 1, 17408, 5120, false, false, backend.QUANT_Q_4_0))
				}
			}
		}
		require.NoError(b, ac.SynchronizeStream(cs))
		el := time.Since(t0)
		require.NoError(b, d.SynchronizeDevice())
		return el
	}
	copyAll(false)
	alone := copyAll(false)
	withCompute := copyAll(true)
	b.Logf("copy alone      : %v  = %.1f GB/s", alone.Round(time.Millisecond), float64(layers*sz)/alone.Seconds()/1e9)
	b.Logf("copy + compute  : %v  = %.1f GB/s", withCompute.Round(time.Millisecond), float64(layers*sz)/withCompute.Seconds()/1e9)
}

// BenchmarkColdStore_MapLayer measures reading a cold layer out of its mapped
// file into pinned host memory at several thread counts, and the transfer of
// that buffer to the device.
func BenchmarkColdStore_MapLayer(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	ac := d.(backend.AsyncCopier)
	const sz = 250 << 20
	path := filepath.Join(b.TempDir(), "cold.bin")
	pack := func(l int) ([]byte, error) {
		b := make([]byte, sz)
		for j := 0; j < sz; j += 4096 {
			b[j] = byte(l + j)
		}
		return b, nil
	}
	cs, err := kvcache.NewColdStoreLazy(d, 4, 1, path, func(l int) int64 { return sz }, pack)
	require.NoError(b, err)
	require.NotNil(b, cs)
	defer cs.Close()
	view, unmap, err := cs.MapLayer(1)
	require.NoError(b, err)
	defer unmap()

	scratch := make([]byte, sz)
	require.NoError(b, ac.PinHost(scratch))
	for _, th := range []int{1, 4, 8, 16} {
		copyOnce := func() {
			chunk := (sz/th + 4095) &^ 4095
			var wg sync.WaitGroup
			for lo := 0; lo < sz; lo += chunk {
				hi := min(lo+chunk, sz)
				wg.Add(1)
				go func(lo, hi int) { defer wg.Done(); copy(scratch[lo:hi], view[lo:hi]) }(lo, hi)
			}
			wg.Wait()
		}
		copyOnce()
		const reps = 8
		t1 := time.Now()
		for i := 0; i < reps; i++ {
			copyOnce()
		}
		el := time.Since(t1)
		b.Logf("mapped view -> pinned scratch, %2d threads: %.1f ms/layer = %.1f GB/s", th, float64(el.Microseconds())/1000/reps, float64(sz)*reps/el.Seconds()/1e9)
	}
	view = scratch
	dev, err := d.Alloc(sz)
	require.NoError(b, err)
	defer d.Free(dev)
	cs2, err := d.CreateStream()
	require.NoError(b, err)
	defer d.DestroyStream(cs2)
	copyN := func(n int) time.Duration {
		require.NoError(b, d.SynchronizeDevice())
		t1 := time.Now()
		for i := 0; i < n; i++ {
			require.NoError(b, d.MemcpyH2DAsync(dev, view, cs2))
		}
		require.NoError(b, ac.SynchronizeStream(cs2))
		return time.Since(t1)
	}
	copyN(2)
	el := copyN(10)
	b.Logf("DMA from registered file view: %.1f GB/s", float64(sz)*10/el.Seconds()/1e9)
}

// BenchmarkDriver_Alloc measures the bandwidth a GEMV still gets once device
// memory is filled with chunks of the size a weight pool is split at, so the
// cost of a nearly full device shows up.
func BenchmarkDriver_Alloc(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	mi := d.(backend.MemoryInfoer)
	const chunk = int64(3500) << 20
	free0, total := mi.FreeMemory()
	b.Logf("start: free %d MB of %d MB", free0>>20, total>>20)
	pat := make([]byte, 64<<20)
	_, _ = crand.Read(pat)
	var chunks []backend.DevicePtr
	for {
		free, _ := mi.FreeMemory()
		if free < chunk+(300<<20) {
			break
		}
		p, err := d.Alloc(chunk)
		if err != nil {
			b.Logf("alloc failed after %d chunks: %v", len(chunks), err)
			break
		}
		for off := int64(0); off < chunk; off += int64(len(pat)) {
			n := int64(len(pat))
			if chunk-off < n {
				n = chunk - off
			}
			require.NoError(b, d.MemcpyH2D(p.Offset(off, n), pat[:n]))
		}
		chunks = append(chunks, p)
		defer d.Free(p)
	}
	free1, _ := mi.FreeMemory()
	b.Logf("allocated %d chunks (%.1f GB), free now %d MB", len(chunks), float64(len(chunks))*3.5, free1>>20)
	x := harness.GenerateRandomFloats(3, 5120, -1, 1)
	dX := bh.AllocFloats(b, x)
	defer d.Free(dX)
	dY, err := d.Alloc(17408 * 4)
	require.NoError(b, err)
	defer d.Free(dY)
	const matBytes = int64(17408) * (5120 / 32 * 18)
	for ci, c := range chunks {
		nm := int(chunk / matBytes)
		call := func(i int) {
			require.NoError(b, bh.Me.QuantizedMatMul(bh.Ctx, dX, c.Offset(int64(i%nm)*matBytes, matBytes), dY, 1, 17408, 5120, false, false, backend.QUANT_Q_4_0))
		}
		for i := 0; i < 3; i++ {
			call(i)
		}
		require.NoError(b, d.SynchronizeDevice())
		const iters = 60
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			call(i)
		}
		require.NoError(b, d.SynchronizeDevice())
		per := time.Since(t0) / iters
		b.Logf("chunk %d: %.0f us/gemv = %.0f GB/s", ci, float64(per.Nanoseconds())/1000, float64(matBytes)/per.Seconds()/1e9)
	}
}
