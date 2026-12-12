package backend

import "fmt"

// KShiftParams describes one RoPE shift of a K plane: rotate N consecutive slots of every head forward by Delta
// positions, in place, in the pool format (fp32 or q8_0 blocks).
//
// RoPE is a rotation of every (a, b) dimension pair by an angle proportional to the position, so K stored post-RoPE at
// position p becomes K at position p+Delta by one more rotation by Delta (R(p+s) = R(s) R(p)). The chunk store uses it to
// reuse a free chunk (KV computed standalone at position 0) at any later offset. Arithmetic mirrors the model RoPE
// kernels (freq = pos / theta^(2i/rot); NeoX pairs dimension i with i + headDim/2, interleaved pairs 2i with 2i+1) and the
// q8_0 store (scale = amax/127, round half away from zero), so a shifted vector is what the model would have written at
// the new position up to the requantization of the rotated values.
type KShiftParams struct {
	Plane          DevicePtr // K plane of one layer of one sequence region (heads x HeadStrideVecs vectors)
	Slot0, N       int       // first slot and number of consecutive slots
	Heads          int       // KV heads
	HeadStrideVecs int       // vectors between the first slots of consecutive heads (ring length or context ceiling)
	HeadDim, Rot   int       // vector width; rotary width (<= 0 or > HeadDim: the whole vector)
	NeoX           bool      // NeoX (half-split) pairing; false: interleaved pairing
	Theta          float32
	Delta          int    // positions to rotate forward (may be negative)
	Quant          string // "" (fp32) or "q8_0"
}

// KShiftMaxHeadDim is the widest head the kernel handles (one threadgroup holds a whole vector).
const KShiftMaxHeadDim = 1024

// KShiftOps is the RoPE-shift operation of the KV pool (kernel kv_shift_k_kernel). Every platform's math engine implements it.
type KShiftOps interface {
	KShift(ctx DriverContext, p KShiftParams) error
}

// Check validates the parameters and returns the effective rotary width and the format code (0 fp32, 1 q8_0). A zero
// shift or an empty range is a no-op: ok is false.
func (p KShiftParams) Check() (rot int, fmtCode int32, ok bool, err error) {
	if p.N <= 0 || p.Delta == 0 {
		return 0, 0, false, nil
	}
	if p.Quant != "" && p.Quant != KV_QUANT_Q_8_0 {
		return 0, 0, false, fmt.Errorf("kv_shift_k: %q KV is not supported", p.Quant)
	}
	if p.HeadDim <= 0 || p.HeadDim > KShiftMaxHeadDim || (p.Quant != "" && p.HeadDim%32 != 0) {
		return 0, 0, false, fmt.Errorf("kv_shift_k: bad head dim %d", p.HeadDim)
	}
	if p.Plane == nil || p.Heads <= 0 {
		return 0, 0, false, fmt.Errorf("kv_shift_k: no plane or no heads")
	}
	rot = p.Rot
	if rot <= 0 || rot > p.HeadDim {
		rot = p.HeadDim
	}
	if p.Quant == KV_QUANT_Q_8_0 {
		fmtCode = 1
	}
	return rot, fmtCode, true, nil
}
