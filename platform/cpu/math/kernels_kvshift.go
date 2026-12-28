package math

import (
	leb "encoding/binary"
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// kernels_kvshift.go: RoPE shift of a K plane range in place (kv_shift_k_kernel; the GPU sources are in
// rocm/shaders/kv_cache.hip, cuda/shaders/kv_cache.cu, metal/math/shaders/kv_cache.metal). Same contract as
// gpubase.MathEngineBase.KShift; see backend.KShiftParams. The angle is computed in float64 (the GPU kernels use float32),
// the rotation and the q8_0 requantisation (scale = amax/127, round half away from zero) match the GPU formulas.

// KShift implements backend.KShiftOps.
func (e *MathEngine) KShift(ctx backend.DriverContext, p backend.KShiftParams) error {
	rot, fmtCode, ok, err := p.Check()
	if err != nil || !ok {
		return err
	}
	d, isCPU := p.Plane.(*cpu.DevicePtr)
	if !isCPU || d == nil || d.Size() == 0 {
		return fmt.Errorf("kv_shift_k: plane is not a cpu buffer")
	}
	neox := 0
	if p.NeoX {
		neox = 1
	}
	return kvShiftK(d.Bytes()[:d.Size()], p.Slot0, p.N, p.Heads, p.HeadStrideVecs, p.HeadDim, rot, neox, p.Theta, p.Delta, int(fmtCode))
}

// kvShiftKKernel is the registry form: args = plane, slot0, n, headStrideVecs, hd, rot, neox, theta, delta, fmt.
func kvShiftKKernel(a *kargs) error {
	plane := a.bytes(0)
	slot0, n, stride, hd, rot, neox := a.n(1), a.n(2), a.n(3), a.n(4), a.n(5), a.n(6)
	theta, delta, fmtCode := a.fl(7), a.n(8), a.n(9)
	if a.err != nil {
		return a.err
	}
	// launch grid as on the GPU: x = slots (>= n), y = heads
	return kvShiftK(plane, slot0, n, int(a.kc.Grid[1]), stride, hd, rot, neox, theta, delta, fmtCode)
}

func kvShiftVecBytes(hd, fmtCode int) int {
	if fmtCode == 0 {
		return hd * 4
	}
	return hd / 32 * 36
}

func kvShiftK(plane []byte, slot0, n, heads, stride, hd, rot, neox int, theta float32, delta, fmtCode int) error {
	if n <= 0 || delta == 0 {
		return nil
	}
	if hd <= 0 || hd > backend.KShiftMaxHeadDim || (fmtCode != 0 && hd%32 != 0) {
		return fmt.Errorf("kv_shift_k: bad head dim %d", hd)
	}
	if rot <= 0 || rot > hd {
		rot = hd
	}
	vb := kvShiftVecBytes(hd, fmtCode)
	if need := ((heads-1)*stride + slot0 + n) * vb; need > len(plane) {
		return fmt.Errorf("kv_shift_k: plane holds %d bytes, the range needs %d", len(plane), need)
	}
	half, halfHead := rot/2, hd/2
	// the rotation angles depend on (delta, i) only: once per call, not per vector
	cs, sn := make([]float32, half), make([]float32, half)
	for i := range cs {
		s, c := math.Sincos(float64(delta) / math.Pow(float64(theta), float64(2*i)/float64(rot)))
		cs[i], sn[i] = float32(c), float32(s)
	}
	parallelFor(n*heads, 8, func(lo, hi int) {
		v := make([]float32, hd)
		for w := lo; w < hi; w++ {
			slot, head := w%n, w/n
			p := plane[(head*stride+slot0+slot)*vb:][:vb]
			if fmtCode == 0 {
				for i := range v {
					v[i] = math.Float32frombits(leb.LittleEndian.Uint32(p[4*i:]))
				}
			} else {
				for b := 0; b < hd/32; b++ {
					blk := p[b*36:]
					scale := math.Float32frombits(leb.LittleEndian.Uint32(blk))
					for l := 0; l < 32; l++ {
						v[b*32+l] = float32(intconv.Wrap[int8](blk[4+l])) * scale
					}
				}
			}
			for i := 0; i < half; i++ {
				ia, ib := 2*i, 2*i+1
				if neox != 0 {
					ia, ib = i, i+halfHead
				}
				x, y := v[ia], v[ib]
				v[ia] = x*cs[i] - y*sn[i]
				v[ib] = x*sn[i] + y*cs[i]
			}
			if fmtCode == 0 {
				for i, f := range v {
					leb.LittleEndian.PutUint32(p[4*i:], math.Float32bits(f))
				}
				continue
			}
			for b := 0; b < hd/32; b++ {
				var amax float32
				for _, f := range v[b*32 : b*32+32] {
					amax = max(amax, float32(math.Abs(float64(f))))
				}
				scale := amax / 127
				var inv float32
				if scale > 0 {
					inv = 1 / scale
				}
				blk := p[b*36:]
				for l := 0; l < 32; l++ {
					q := int(math.Round(float64(v[b*32+l] * inv)))
					blk[4+l] = intconv.Wrap[byte](int8(max(-127, min(127, q))))
				}
				leb.LittleEndian.PutUint32(blk, math.Float32bits(scale))
			}
		}
	})
	return nil
}

var _ backend.KShiftOps = (*MathEngine)(nil)
