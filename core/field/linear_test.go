package field

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// allocLayer gives every buffer of l a distinct fake pointer.
func allocLayer(l *linear, n int) {
	for i, b := range l.buffers(n) {
		*b.p = fakePtr{uintptr(100 + i), int64(b.bytes)}
	}
}

func TestNewLinear(t *testing.T) {
	t.Run("keeps shape and activation", func(t *testing.T) {
		l := newLinear(32, 64, true)
		assert.Equal(t, 32, l.in)
		assert.Equal(t, 64, l.out)
		assert.True(t, l.act)
	})
}

func TestKsplit(t *testing.T) {
	for _, tc := range []struct {
		name string
		n    int
		want int
	}{{"one split up to a slice", 4096, 1}, {"a partial slice is a split", 4097, 2}, {"default batch", 4096 * 64, 64}} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, ksplit(tc.n))
		})
	}
}

func TestLinear_buffers(t *testing.T) {
	t.Run("activation layers keep the output and its gradient", func(t *testing.T) {
		bufs := newLinear(16, 8, true).buffers(5000)
		assert.Len(t, bufs, 15)
		total := 0
		for _, b := range bufs {
			total += b.bytes
		}
		wn := 16 * 8
		assert.Equal(t, 8*wn*4/2+8*4*4+wn*2+5000*16*2+5000*8*2+5000*8*4*3+2*wn*4, total)
	})
	t.Run("linear layers alias the output to the pre-activation", func(t *testing.T) {
		assert.Len(t, newLinear(16, 8, false).buffers(10), 13)
	})
}

func TestLinear_output(t *testing.T) {
	t.Run("the activation output", func(t *testing.T) {
		l := newLinear(8, 8, true)
		allocLayer(l, 1)
		assert.Equal(t, l.y, l.output())
	})
	t.Run("the pre-activation without activation", func(t *testing.T) {
		l := newLinear(8, 8, false)
		allocLayer(l, 1)
		assert.Equal(t, l.pre, l.output())
	})
}

func TestRunner_cast(t *testing.T) {
	t.Run("four elements per thread, count as long long", func(t *testing.T) {
		disp := &fakeDispatcher{}
		require.NoError(t, runner{disp: disp}.cast(fakePtr{1, 1}, fakePtr{2, 1}, 4096))
		assert.Equal(t, backend.KERNEL_CAST_F32_BF16, disp.calls[0].kernel)
		assert.Equal(t, [3]uint32{4, 1, 1}, disp.calls[0].grid)
		assert.Equal(t, []any{uint64(4096)}, disp.calls[0].args)
	})
}

func TestLinear_forward(t *testing.T) {
	t.Run("casts, multiplies x by W transposed, adds the bias and applies ReLU", func(t *testing.T) {
		disp := &fakeDispatcher{}
		l := newLinear(16, 24, true)
		allocLayer(l, 100)
		x := fakePtr{1, 1}
		require.NoError(t, l.forward(runner{disp: disp, tile: 128, threads: 256}, x, 100))
		assert.Equal(t, []string{backend.KERNEL_CAST_F32_BF16, backend.KERNEL_CAST_F32_BF16, backend.KERNEL_GEMM_BF16_NT,
			backend.KERNEL_BIAS_ADD_ROWS, backend.KERNEL_ACTIVATION_FWD}, disp.kernels())
		assert.Equal(t, []backend.DevicePtr{x, l.xb}, disp.calls[1].bufs)
		gemm := disp.calls[2]
		assert.Equal(t, []backend.DevicePtr{l.xb, l.wb, l.pre}, gemm.bufs)
		assert.Equal(t, []any{int32(100), int32(24), int32(16), int32(16), int32(16), int32(24)}, gemm.args[:6])
		assert.Equal(t, []any{int32(100), int32(24)}, disp.calls[3].args)
		assert.Equal(t, []any{int32(2400), int32(actReLU)}, disp.calls[4].args)
	})
	t.Run("stops after the bias without activation", func(t *testing.T) {
		disp := &fakeDispatcher{}
		l := newLinear(16, 8, false)
		allocLayer(l, 10)
		require.NoError(t, l.forward(runner{disp: disp, tile: 128, threads: 256}, fakePtr{1, 1}, 10))
		assert.Equal(t, backend.KERNEL_BIAS_ADD_ROWS, disp.kernels()[len(disp.calls)-1])
	})
	for _, k := range []string{backend.KERNEL_CAST_F32_BF16, backend.KERNEL_GEMM_BF16_NT, backend.KERNEL_BIAS_ADD_ROWS, backend.KERNEL_ACTIVATION_FWD} {
		t.Run("reports a failed "+k, func(t *testing.T) {
			l := newLinear(8, 8, true)
			allocLayer(l, 1)
			assert.ErrorIs(t, l.forward(runner{disp: &fakeDispatcher{failOn: k}, tile: 128, threads: 256}, fakePtr{1, 1}, 1), errBoom)
		})
	}
}

func TestLinear_backward(t *testing.T) {
	t.Run("weight gradient through split-K, bias gradient by column sums, input gradient by dy W", func(t *testing.T) {
		disp := &fakeDispatcher{}
		l := newLinear(32, 16, true)
		const n = 9000
		allocLayer(l, n)
		dy, dx := fakePtr{1, 1}, fakePtr{2, 1}
		require.NoError(t, l.backward(runner{disp: disp, tile: 128, threads: 256}, dy, dx, 16, 16, true, n))
		assert.Equal(t, []string{backend.KERNEL_ACTIVATION_BWD, backend.KERNEL_CAST_F32_BF16, backend.KERNEL_GEMM_BF16_TN, backend.KERNEL_GEMM_SPLITK_REDUCE,
			backend.KERNEL_FILL, backend.KERNEL_COLSUM_ACC, backend.KERNEL_GEMM_BF16_NN}, disp.kernels())
		assert.Equal(t, []backend.DevicePtr{l.pre, dy, l.dpre}, disp.calls[0].bufs)
		assert.Equal(t, []backend.DevicePtr{l.dpre, l.db16}, disp.calls[1].bufs)

		tn := disp.calls[2]
		assert.Equal(t, []backend.DevicePtr{l.db16, l.xb, l.ws}, tn.bufs)
		assert.Equal(t, [3]uint32{1, 3, 1}, tn.grid)
		assert.Equal(t, []any{int32(16), int32(32), int32(n), int32(16), int32(32), int32(32), int32(0),
			uint64(0), uint64(0), uint64(0), int32(1), int32(3), int32(kSlice), uint64(16 * 32)}, tn.args)

		reduce := disp.calls[3]
		assert.Equal(t, []backend.DevicePtr{l.ws, l.gw}, reduce.bufs)
		assert.Equal(t, []any{int32(16), int32(32), int32(32), uint64(512), uint64(512), int32(32), uint64(512), int32(0), int32(3), int32(1)}, reduce.args)

		assert.Equal(t, []backend.DevicePtr{l.gb}, disp.calls[4].bufs)
		assert.Equal(t, []backend.DevicePtr{l.dpre, l.gb}, disp.calls[5].bufs)
		assert.Equal(t, []any{int32(n), int32(16)}, disp.calls[5].args)

		nn := disp.calls[6]
		assert.Equal(t, []backend.DevicePtr{l.db16, l.wb, dx}, nn.bufs)
		assert.Equal(t, []any{int32(n), int32(16), int32(16), int32(16), int32(32), int32(16), int32(1)}, nn.args[:7])
	})
	t.Run("without activation the output gradient is used directly", func(t *testing.T) {
		disp := &fakeDispatcher{}
		l := newLinear(8, 16, false)
		allocLayer(l, 10)
		dy := fakePtr{1, 1}
		require.NoError(t, l.backward(runner{disp: disp, tile: 128, threads: 256}, dy, fakePtr{2, 1}, 8, 8, false, 10))
		assert.Equal(t, backend.KERNEL_CAST_F32_BF16, disp.calls[0].kernel)
		assert.Equal(t, []backend.DevicePtr{dy, l.db16}, disp.calls[0].bufs)
		assert.Equal(t, []backend.DevicePtr{dy, l.gb}, disp.calls[4].bufs)
	})
	for _, k := range []string{backend.KERNEL_ACTIVATION_BWD, backend.KERNEL_CAST_F32_BF16, backend.KERNEL_GEMM_BF16_TN, backend.KERNEL_GEMM_SPLITK_REDUCE,
		backend.KERNEL_FILL, backend.KERNEL_COLSUM_ACC, backend.KERNEL_GEMM_BF16_NN} {
		t.Run("reports a failed "+k, func(t *testing.T) {
			l := newLinear(8, 8, true)
			allocLayer(l, 1)
			assert.ErrorIs(t, l.backward(runner{disp: &fakeDispatcher{failOn: k}, tile: 128, threads: 256}, fakePtr{1, 1}, fakePtr{2, 1}, 8, 8, false, 1), errBoom)
		})
	}
}

func TestLinear_adam(t *testing.T) {
	t.Run("steps the weight and the bias", func(t *testing.T) {
		disp := &fakeDispatcher{}
		l := newLinear(8, 16, true)
		allocLayer(l, 1)
		require.NoError(t, l.adam(runner{disp: disp}, 0.1, 0.5, 0.25))
		require.Len(t, disp.calls, 2)
		assert.Equal(t, []backend.DevicePtr{l.w, l.gw, l.mw, l.vw}, disp.calls[0].bufs)
		assert.Equal(t, int32(128), disp.calls[0].args[0])
		assert.Equal(t, []backend.DevicePtr{l.b, l.gb, l.mb, l.vb}, disp.calls[1].bufs)
		assert.Equal(t, int32(16), disp.calls[1].args[0])
	})
	t.Run("reports a failed step", func(t *testing.T) {
		l := newLinear(8, 8, true)
		allocLayer(l, 1)
		assert.ErrorIs(t, l.adam(runner{disp: &fakeDispatcher{failOn: backend.KERNEL_ADAMW_STEP}}, 0.1, 1, 1), errBoom)
	})
}

func TestRunner_adam(t *testing.T) {
	t.Run("AdamW without weight decay", func(t *testing.T) {
		disp := &fakeDispatcher{}
		require.NoError(t, runner{disp: disp}.adam(fakePtr{1, 1}, fakePtr{2, 1}, fakePtr{3, 1}, fakePtr{4, 1}, 10, 0.01, 0.1, 0.01))
		assert.Equal(t, backend.KERNEL_ADAMW_STEP, disp.calls[0].kernel)
		assert.Equal(t, []any{int32(10), float32(0.01), float32(0.9), float32(0.99), float32(1e-15), float32(0), float32(0.1), float32(0.01)}, disp.calls[0].args)
	})
}
