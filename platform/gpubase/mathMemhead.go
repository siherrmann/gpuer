package gpubase

import (
	"errors"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

var _ backend.MemHeadOps = (*MathEngineBase)(nil)

// MemHeadScatter: grid (ceil(n/256), m); R[r,tok_i] += wt_i exp(kb (scores[r,i] - 1)), Ze[r] += the same.
func (e *MathEngineBase) MemHeadScatter(ctx backend.DriverContext, scores, tok, wt, R, Ze backend.DevicePtr, m, n, vocab int, kb float32) error {
	fn := e.getKernel(backend.KERNEL_MEMHEAD_SCATTER)
	if fn == nil {
		return errors.New("memhead_scatter_kernel not loaded (rebuild the platform kernel library)")
	}
	return e.Driver.LaunchKernel(fn, (n+255)/256, m, 1, 256, 1, 1, 0, ctx.Stream,
		scores, tok, wt, R, Ze, intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](vocab), kb)
}

// MemHeadDictAdd: S[dict_i] += sign phi_i and S[0] += sign phi_i for n rows with dict id >= 1.
func (e *MathEngineBase) MemHeadDictAdd(ctx backend.DriverContext, S, phi, didx backend.DevicePtr, sign float32, n, dp int) error {
	fn := e.getKernel(backend.KERNEL_MEMHEAD_DICT_ADD)
	if fn == nil {
		return errors.New("memhead_dict_add_kernel not loaded (rebuild the platform kernel library)")
	}
	return e.Driver.LaunchKernel(fn, (dp+255)/256, n, 1, 256, 1, 1, 0, ctx.Stream, S, phi, didx, sign, intconv.To[int32](n), intconv.To[int32](dp))
}

// MemHeadMix: one 512-thread block per row.
func (e *MathEngineBase) MemHeadMix(ctx backend.DriverContext, logits, R, Ze, N, dictIdx, params, stats backend.DevicePtr, m, vocab, dictCap int) error {
	fn := e.getKernel(backend.KERNEL_MEMHEAD_MIX)
	if fn == nil {
		return errors.New("memhead_mix_kernel not loaded (rebuild the platform kernel library)")
	}
	return e.Driver.LaunchKernel(fn, m, 1, 1, 512, 1, 1, 0, ctx.Stream,
		logits, R, Ze, N, dictIdx, params, stats, intconv.To[int32](m), intconv.To[int32](vocab), intconv.To[int32](dictCap))
}
