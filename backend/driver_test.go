package backend_test

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
)

func TestGPUQoS_String(t *testing.T) {
	tests := []struct {
		name string
		qos  backend.GPUQoS
		want string
	}{
		{"background", backend.QO_S_BACKGROUND, "background"},
		{"default", backend.QO_S_DEFAULT, "default"},
		{"high", backend.QO_S_HIGH, "high"},
		{"unknown", backend.GPUQoS(99), "background"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.qos.String())
		})
	}
}

func TestParseGPUQoS(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		want      backend.GPUQoS
		expectErr bool
	}{
		{"empty string", "", backend.QO_S_BACKGROUND, false},
		{"background", "background", backend.QO_S_BACKGROUND, false},
		{"default", "default", backend.QO_S_DEFAULT, false},
		{"high", "high", backend.QO_S_HIGH, false},
		{"trimmed and case insensitive", "  HIGH  ", backend.QO_S_HIGH, false},
		{"invalid", "ultra", backend.QO_S_BACKGROUND, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := backend.ParseGPUQoS(tt.input)
			if tt.expectErr {
				assert.Error(t, err)
			} else {
				require.NoError(t, err)
				assert.Equal(t, tt.want, got)
			}
		})
	}
}

func TestAllocSlice(t *testing.T) {
	drv := cpu.NewDriver()
	require.NoError(t, drv.Init())
	defer drv.Close()

	t.Run("empty slice returns nil DevicePtr", func(t *testing.T) {
		buf, err := backend.AllocSlice[float32](drv, []float32{})
		require.NoError(t, err)
		assert.Nil(t, buf)
	})

	t.Run("non-empty float32 slice allocation", func(t *testing.T) {
		data := []float32{1.0, 2.0, 3.0, 4.0}
		buf, err := backend.AllocSlice[float32](drv, data)
		require.NoError(t, err)
		require.NotNil(t, buf)
		defer drv.Free(buf)

		assert.Equal(t, int64(len(data)*4), buf.Size())
	})

	t.Run("struct DriverContext carries decode settings", func(t *testing.T) {
		ctx := backend.DriverContext{
			StartPos:      10,
			MaxSeqLen:     2048,
			SlidingWindow: 512,
			KVQuantType:   backend.QUANT_FP_16,
			NumKVHeads:    8,
		}
		require.Equal(t, 10, ctx.StartPos)
		assert.Equal(t, 2048, ctx.MaxSeqLen)
		assert.Equal(t, 512, ctx.SlidingWindow)
		assert.Equal(t, backend.QUANT_FP_16, ctx.KVQuantType)
		assert.Equal(t, 8, ctx.NumKVHeads)
		assert.Nil(t, ctx.Driver)
		assert.Nil(t, ctx.Stream)
	})

	t.Run("QuantType constants keep their numeric values", func(t *testing.T) {
		want := map[backend.QuantType]int{
			backend.QUANT_Q_4_0: 0, backend.QUANT_Q_8_0: 1, backend.QUANT_FP_8: 2, backend.QUANT_FP_32: 3,
			backend.QUANT_FP_16: 4, backend.QUANT_TURBO_3_BIT: 5, backend.QUANT_TURBO_4_BIT: 6,
			backend.QUANT_UNKNOWN: 7, backend.QUANT_Q_4_K: 12, backend.QUANT_Q_5_K: 13,
			backend.QUANT_Q_6_K: 14, backend.QUANT_BF_16: 30,
		}
		for qt, v := range want {
			assert.Equal(t, backend.QuantType(v), qt)
		}
	})

	t.Run("4D permute reference [1,4,2,3] perm 0,2,1,3", func(t *testing.T) {
		shapeIn := []int{1, 4, 2, 3}
		shapeOut := []int{1, 2, 4, 3}
		total := 24
		in := make([]float32, total)
		for i := range in {
			in[i] = float32(i)
		}
		ref := make([]float32, total)
		for o1 := 0; o1 < shapeOut[1]; o1++ {
			for o2 := 0; o2 < shapeOut[2]; o2++ {
				for o3 := 0; o3 < shapeOut[3]; o3++ {
					inIdx := o2*(shapeIn[2]*shapeIn[3]) + o1*shapeIn[3] + o3
					outIdx := o1*(shapeOut[2]*shapeOut[3]) + o2*shapeOut[3] + o3
					ref[outIdx] = in[inIdx]
				}
			}
		}
		expected := []float32{
			0, 1, 2, 6, 7, 8, 12, 13, 14, 18, 19, 20,
			3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23,
		}
		assert.Equal(t, expected, ref)
	})

	t.Run("multiple element types", func(t *testing.T) {
		buf, err := backend.AllocSlice[int32](drv, []int32{1, 2, 3})
		require.NoError(t, err)
		require.NotNil(t, buf)
		defer drv.Free(buf)
		assert.Equal(t, int64(12), buf.Size())
	})
}

func TestReadSlice(t *testing.T) {
	drv := cpu.NewDriver()
	require.NoError(t, drv.Init())
	defer drv.Close()

	t.Run("read empty slice returns no error", func(t *testing.T) {
		err := backend.ReadSlice[float32](drv, nil, []float32{})
		require.NoError(t, err)
	})

	t.Run("read nil buffer returns no error", func(t *testing.T) {
		dst := make([]float32, 4)
		err := backend.ReadSlice[float32](drv, nil, dst)
		require.NoError(t, err)
	})

	t.Run("alloc and read roundtrip", func(t *testing.T) {
		src := []float32{10.5, 20.25, 30.125, 40.0625}
		buf, err := backend.AllocSlice[float32](drv, src)
		require.NoError(t, err)
		require.NotNil(t, buf)
		defer drv.Free(buf)

		dst := make([]float32, len(src))
		err = backend.ReadSlice[float32](drv, buf, dst)
		require.NoError(t, err)
		assert.Equal(t, src, dst)
	})
}
