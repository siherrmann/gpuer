package math

import (
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDequantPQ2_0(t *testing.T) {
	mkBlock := func(d uint16, code byte) []byte {
		b := make([]byte, PQ_2_0_BLOCK_BYTES)
		b[0], b[1] = byte(d), byte(d>>8)
		for i := 2; i < len(b); i++ {
			b[i] = code
		}
		return b
	}
	t.Run("full block maps the four codes to -d 0 d 2d", func(t *testing.T) {
		out := make([]float32, 128)
		dequantPQ2_0(mkBlock(0x3c00, 0xE4), out, 128)
		for i := 0; i < 128; i += 4 {
			assert.Equal(t, []float32{-1, 0, 1, 2}, out[i:i+4], "values %d..%d", i, i+3)
		}
	})
	t.Run("scale multiplies every code", func(t *testing.T) {
		out := make([]float32, 128)
		dequantPQ2_0(mkBlock(0x4000, 0xE4), out, 128)
		assert.Equal(t, []float32{-2, 0, 2, 4}, out[:4])
	})
	t.Run("partial block agrees with the full block prefix", func(t *testing.T) {
		blk := mkBlock(0x3c00, 0xE4)
		full := make([]float32, 128)
		dequantPQ2_0(blk, full, 128)
		part := make([]float32, 6)
		dequantPQ2_0(blk, part, 6)
		assert.Equal(t, full[:6], part)
	})
	t.Run("two blocks use their own scale", func(t *testing.T) {
		in := append(mkBlock(0x3c00, 0xE4), mkBlock(0x4000, 0xE4)...)
		out := make([]float32, 256)
		dequantPQ2_0(in, out, 256)
		assert.Equal(t, float32(2), out[128+2])
		assert.Equal(t, float32(1), out[2])
	})
	t.Run("zero elements writes nothing", func(t *testing.T) {
		out := []float32{9}
		dequantPQ2_0(nil, out, 0)
		assert.Equal(t, []float32{9}, out)
	})

}

func TestHadamardRows(t *testing.T) {
	h4 := func(in []float32, mode, perm uint32, signs []float32) []float32 {
		out := make([]float32, len(in))
		require.NoError(t, hadamardRows(in, out, signs, 1, 4, 4, mode, perm))
		return out
	}
	t.Run("basis vector spreads evenly", func(t *testing.T) {
		assert.Equal(t, []float32{.5, .5, .5, .5}, h4([]float32{1, 0, 0, 0}, 0, 0, nil))
	})
	t.Run("constant vector collapses to the first coefficient", func(t *testing.T) {
		assert.Equal(t, []float32{2, 0, 0, 0}, h4([]float32{1, 1, 1, 1}, 0, 0, nil))
	})
	t.Run("transform is orthonormal and self inverse", func(t *testing.T) {
		r := rand.New(rand.NewSource(81))
		in := randFloats(r, 64, 1)
		mid := make([]float32, 64)
		out := make([]float32, 64)
		require.NoError(t, hadamardRows(in, mid, nil, 1, 64, 64, 0, 0))
		require.NoError(t, hadamardRows(mid, out, nil, 1, 64, 64, 0, 0))
		assertClose(t, "round trip", out, in, 1e-5, 1e-5)
	})
	t.Run("signs before the transform", func(t *testing.T) {
		assert.Equal(t, []float32{0, 2, 0, 0}, h4([]float32{1, 1, 1, 1}, 1, 0, []float32{1, -1, 1, -1}))
	})
	t.Run("signs after the transform", func(t *testing.T) {
		assert.Equal(t, []float32{6, 0, 0, 0}, h4([]float32{1, 1, 1, 1}, 2, 0, []float32{3, 1, 1, 1}))
	})
	t.Run("signs before and after", func(t *testing.T) {
		got := h4([]float32{1, 1, 1, 1}, 3, 0, []float32{1, -1, 1, -1})
		assert.Equal(t, []float32{0, -2, 0, 0}, got)
	})
	t.Run("rows and blocks are transformed independently", func(t *testing.T) {
		in := []float32{1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2}
		out := make([]float32, 16)
		require.NoError(t, hadamardRows(in, out, nil, 2, 8, 4, 0, 0))
		assert.Equal(t, []float32{2, 0, 0, 0, .5, .5, .5, .5}, out[:8])
		assert.Equal(t, []float32{.5, -.5, -.5, .5}, out[8:12])
		assert.Equal(t, []float32{4, 0, 0, 0}, out[12:])
	})
	t.Run("permutation gathers before the transform", func(t *testing.T) {
		perm := uint32(1 | 2<<12 | 2<<22) // hd=1 nk=2 rep=2: source order 0,2,1,3
		in := []float32{0, 0, 1, 0}
		out := make([]float32, 4)
		require.NoError(t, hadamardRows(in, out, nil, 1, 4, 4, 0, perm))
		assert.Equal(t, []float32{.5, -.5, .5, -.5}, out)
	})
	t.Run("permuted transform cannot run in place", func(t *testing.T) {
		perm := uint32(1 | 2<<12 | 2<<22)
		buf := make([]float32, 4)
		err := hadamardRows(buf, buf, nil, 1, 4, 4, 0, perm)
		assert.ErrorContains(t, err, "in place")
	})
	t.Run("plain transform may run in place", func(t *testing.T) {
		buf := []float32{1, 1, 1, 1}
		require.NoError(t, hadamardRows(buf, buf, nil, 1, 4, 4, 0, 0))
		assert.Equal(t, []float32{2, 0, 0, 0}, buf)
	})
	t.Run("bad geometry errors", func(t *testing.T) {
		buf := make([]float32, 12)
		assert.ErrorContains(t, hadamardRows(buf, buf, nil, 1, 12, 3, 0, 0), "bad geometry")
		assert.ErrorContains(t, hadamardRows(buf, buf, nil, 1, 4, 8, 0, 0), "bad geometry")
		assert.ErrorContains(t, hadamardRows(buf, buf, nil, 1, 12, 8, 0, 0), "bad geometry")
		assert.ErrorContains(t, hadamardRows(buf, buf, nil, 1, 4, 0, 0, 0), "bad geometry")
	})
	t.Run("short buffers error", func(t *testing.T) {
		err := hadamardRows(make([]float32, 3), make([]float32, 4), nil, 1, 4, 4, 0, 0)
		assert.ErrorContains(t, err, "buffers hold")
		err = hadamardRows(make([]float32, 4), make([]float32, 3), nil, 1, 4, 4, 0, 0)
		assert.ErrorContains(t, err, "buffers hold")
	})
	t.Run("missing signs error only when a sign mode is used", func(t *testing.T) {
		in, out := make([]float32, 4), make([]float32, 4)
		assert.ErrorContains(t, hadamardRows(in, out, make([]float32, 2), 1, 4, 4, 1, 0), "signs hold")
		assert.NoError(t, hadamardRows(in, out, nil, 1, 4, 4, 0, 0))
	})
	t.Run("registered kernel runs the transform", func(t *testing.T) {
		in, out, signs := devF([]float32{1, 1, 1, 1}), devF(make([]float32, 4)), devF([]float32{1, 1, 1, 1})
		require.NoError(t, callKernel(t, backend.KERNEL_HADAMARD_TRANSFORM, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			in, out, signs, int32(1), int32(4), int32(4), uint32(0), uint32(0)))
		assert.Equal(t, []float32{2, 0, 0, 0}, toFloat32Slice(out))
	})
	t.Run("registered kernel reports bad geometry", func(t *testing.T) {
		buf := devF(make([]float32, 4))
		err := callKernel(t, backend.KERNEL_HADAMARD_TRANSFORM, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			buf, buf, buf, int32(1), int32(4), int32(3), uint32(0), uint32(0))
		assert.ErrorContains(t, err, "bad geometry")
	})

}
