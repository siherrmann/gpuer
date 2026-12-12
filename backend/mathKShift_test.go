package backend

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// kshiftPlane is a device pointer standing in for a K plane; Check never reads it.
type kshiftPlane struct{}

func (kshiftPlane) Uintptr() uintptr                          { return 1 }
func (kshiftPlane) Size() int64                               { return 1 << 20 }
func (kshiftPlane) Offset(offset int64, size int64) DevicePtr { return kshiftPlane{} }
func (kshiftPlane) RawPointer() uintptr                       { return 1 }

// okShift is a shift Check accepts, for a test to vary one field of.
func okShift() KShiftParams {
	return KShiftParams{Plane: kshiftPlane{}, N: 4, Heads: 2, HeadStrideVecs: 64, HeadDim: 128, Delta: 3}
}

func TestKShiftParams_Check(t *testing.T) {
	t.Run("accepts a shift of an fp32 plane", func(t *testing.T) {
		rot, code, ok, err := okShift().Check()
		require.NoError(t, err)
		assert.True(t, ok)
		assert.Equal(t, 128, rot, "no rotary width given: the whole vector")
		assert.Equal(t, int32(0), code)
	})

	t.Run("a q8_0 plane has its own format code", func(t *testing.T) {
		p := okShift()
		p.Quant = KV_QUANT_Q_8_0
		_, code, ok, err := p.Check()
		require.NoError(t, err)
		assert.True(t, ok)
		assert.Equal(t, int32(1), code)
	})

	t.Run("keeps a rotary width inside the vector", func(t *testing.T) {
		p := okShift()
		p.Rot = 64
		rot, _, _, err := p.Check()
		require.NoError(t, err)
		assert.Equal(t, 64, rot)
	})

	t.Run("a rotary width outside the vector is the whole vector", func(t *testing.T) {
		for _, r := range []int{0, -1, 129} {
			p := okShift()
			p.Rot = r
			rot, _, _, err := p.Check()
			require.NoErrorf(t, err, "rot %d", r)
			require.Equalf(t, p.HeadDim, rot, "rot %d", r)
		}
	})

	t.Run("an empty range or a zero shift is a no-op, not an error", func(t *testing.T) {
		for _, p := range []KShiftParams{{N: 0, Delta: 3}, {N: 4, Delta: 0}} {
			_, _, ok, err := p.Check()
			require.NoError(t, err)
			require.False(t, ok)
		}
	})

	t.Run("refuses a KV format it has no arithmetic for", func(t *testing.T) {
		p := okShift()
		p.Quant = KV_QUANT_Q_4_1
		_, _, ok, err := p.Check()
		assert.ErrorContains(t, err, "is not supported")
		assert.False(t, ok)
	})

	t.Run("refuses a head wider than one threadgroup holds", func(t *testing.T) {
		p := okShift()
		p.HeadDim = KShiftMaxHeadDim + 1
		_, _, _, err := p.Check()
		assert.ErrorContains(t, err, "bad head dim")
	})

	t.Run("refuses a head dim of zero or less", func(t *testing.T) {
		p := okShift()
		p.HeadDim = 0
		_, _, _, err := p.Check()
		assert.ErrorContains(t, err, "bad head dim")
	})

	t.Run("a quantised plane needs whole blocks", func(t *testing.T) {
		p := okShift()
		p.Quant, p.HeadDim = KV_QUANT_Q_8_0, 100
		_, _, _, err := p.Check()
		assert.ErrorContains(t, err, "bad head dim")
	})

	t.Run("refuses a shift with nothing to shift", func(t *testing.T) {
		p := okShift()
		p.Plane = nil
		_, _, _, err := p.Check()
		assert.ErrorContains(t, err, "no plane or no heads")

		p = okShift()
		p.Heads = 0
		_, _, _, err = p.Check()
		assert.ErrorContains(t, err, "no plane or no heads")
	})

	t.Run("a backward shift is a shift", func(t *testing.T) {
		p := okShift()
		p.Delta = -5
		_, _, ok, err := p.Check()
		require.NoError(t, err)
		assert.True(t, ok)
	})
}

// FuzzKShiftParams_Check feeds the parameter check arbitrary kernel arguments:
// they come from a caller, and a shift it lets through must name a rotary width
// the kernel can address inside the vector, and a format code the kernel knows.
func FuzzKShiftParams_Check(f *testing.F) {
	f.Add(4, 2, 64, 128, 0, 3, true, "")
	f.Add(0, 0, 0, 0, 0, 0, false, "")
	f.Add(1, 1, 1, KShiftMaxHeadDim+1, -7, -1, false, "q8_0")
	f.Add(1<<30, 1<<30, 1<<30, 32, 1<<30, 1<<30, true, "q4_1")
	f.Fuzz(func(t *testing.T, n, heads, stride, headDim, rot, delta int, plane bool, quant string) {
		p := KShiftParams{N: n, Heads: heads, HeadStrideVecs: stride, HeadDim: headDim, Rot: rot, Delta: delta, Quant: quant}
		if plane {
			p.Plane = kshiftPlane{}
		}
		gotRot, code, ok, err := p.Check()
		if err != nil {
			require.False(t, ok, "a rejected shift is never also a shift to run")
			return
		}
		if !ok {
			return
		}
		require.NotNil(t, p.Plane)
		require.Positive(t, gotRot)
		require.LessOrEqual(t, gotRot, p.HeadDim)
		require.Contains(t, []int32{0, 1}, code)
		if quant == KV_QUANT_Q_8_0 {
			require.Zero(t, p.HeadDim%32, "a quantised plane is addressed in blocks of 32")
		}
	})
}
