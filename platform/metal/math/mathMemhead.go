//go:build metal || darwin

package math

import (
	"errors"

	"github.com/siherrmann/gpuer/backend"
)

// mathMemhead.go: backend.MemHeadOps on Metal (shaders/memhead.metal, port of rocm/shaders/memhead.hip). UNTESTED ON APPLE HARDWARE.

var _ backend.MemHeadOps = (*MathEngine)(nil)
var _ backend.KernelSupport = (*MathEngine)(nil)

func (e *MathEngine) memheadKernel(name string) (uintptr, error) {
	if err := e.initLoader(); err != nil {
		return 0, err
	}
	ps := e.getKernelPS(name)
	if ps == 0 {
		return 0, errors.New(name + " not loaded")
	}
	return ps, nil
}

// MemHeadScatter: grid (ceil(n/256), m); R[r,tok_i] += wt_i exp(kb (scores[r,i] - 1)), Ze[r] += the same.
func (e *MathEngine) MemHeadScatter(ctx backend.DriverContext, scores, tok, wt, R, Ze backend.DevicePtr, m, n, vocab int, kb float32) error {
	ps, err := e.memheadKernel(backend.KERNEL_MEMHEAD_SCATTER)
	if err != nil {
		return err
	}
	if m <= 0 || n <= 0 {
		return nil
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32((n + 255) / 256), uint32(m), 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{scores, tok, wt, R, Ze}, []any{int32(m), int32(n), int32(vocab), kb}, e.getQueue(ctx))
}

// MemHeadDictAdd: S[dict_i] += sign phi_i and S[0] += sign phi_i for n rows with dict id >= 1.
func (e *MathEngine) MemHeadDictAdd(ctx backend.DriverContext, S, phi, didx backend.DevicePtr, sign float32, n, dp int) error {
	ps, err := e.memheadKernel(backend.KERNEL_MEMHEAD_DICT_ADD)
	if err != nil {
		return err
	}
	if n <= 0 || dp <= 0 {
		return nil
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32((dp + 255) / 256), uint32(n), 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{S, phi, didx}, []any{sign, int32(n), int32(dp)}, e.getQueue(ctx))
}

// MemHeadMix: one 512-thread threadgroup per row.
func (e *MathEngine) MemHeadMix(ctx backend.DriverContext, logits, R, Ze, N, dictIdx, params, stats backend.DevicePtr, m, vocab, dictCap int) error {
	ps, err := e.memheadKernel(backend.KERNEL_MEMHEAD_MIX)
	if err != nil {
		return err
	}
	if m <= 0 {
		return nil
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32(m), 1, 1}, [3]uint32{512, 1, 1},
		[]backend.DevicePtr{logits, R, Ze, N, dictIdx, params, stats}, []any{int32(m), int32(vocab), int32(dictCap)}, e.getQueue(ctx))
}
