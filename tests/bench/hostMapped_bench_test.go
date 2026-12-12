package bench

// Zero-copy host-mapped weight read benchmark.

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

// BenchmarkMathEngine_QuantizedMatMulHostMapped compares a GEMV over weights
// in device memory against the same GEMV over zero-copy host-mapped weights,
// the form a streamed expert takes. The two alternate, so thermal drift shows
// up as a difference between the repeats rather than between the two forms.
func BenchmarkMathEngine_QuantizedMatMulHostMapped(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	ac, ok := d.(backend.AsyncCopier)
	require.True(b, ok)
	hp, ok := d.(interface {
		HostDevicePtr(b []byte) (backend.DevicePtr, bool)
	})
	require.True(b, ok)

	const n, k = 17408, 5120
	rowBytes := k / 32 * 18
	matBytes := int64(n) * int64(rowBytes)
	const regions = 8
	host := make([]byte, int64(regions)*matBytes)
	for i := range host {
		host[i] = byte(i * 7)
	}
	require.NoError(b, ac.PinHost(host))
	hdp, ok := hp.HostDevicePtr(host)
	require.True(b, ok)
	dev, err := d.Alloc(int64(regions) * matBytes)
	require.NoError(b, err)
	require.NoError(b, d.MemcpyH2D(dev, host))
	x := harness.GenerateRandomFloats(7, k, -1, 1)
	dX := bh.AllocFloats(b, x)
	dY, err := d.Alloc(n * 4)
	require.NoError(b, err)
	for _, tc := range []struct {
		name string
		base backend.DevicePtr
	}{{"device", dev}, {"hostmapped", hdp}, {"device", dev}, {"hostmapped", hdp}} {
		call := func(i int) error {
			b := tc.base.Offset(int64(i%regions)*matBytes, matBytes)
			return bh.Me.QuantizedMatMul(bh.Ctx, dX, b, dY, 1, n, k, false, false, backend.QUANT_Q_4_0)
		}
		for i := 0; i < 3; i++ {
			require.NoError(b, call(i))
		}
		require.NoError(b, d.SynchronizeDevice())
		const iters = 24
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			require.NoError(b, call(i))
		}
		require.NoError(b, d.CommitDeferred(bh.Ctx.Stream))
		require.NoError(b, d.SynchronizeDevice())
		per := time.Since(t0) / iters
		b.Logf("%-10s %8.1f us  %6.1f GB/s", tc.name, float64(per.Nanoseconds())/1000, float64(matBytes)/per.Seconds()/1e9)
	}
}
