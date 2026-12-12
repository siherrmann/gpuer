//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathElementwise.go: the Metal implementations of backend.Elementwise.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

func (e *MathEngine) ResidualAdd(ctx backend.DriverContext, accum, residual backend.DevicePtr, size int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_ADD_SCALED)
	buffers := []backend.DevicePtr{accum, residual, accum}
	args := []any{uint32(size), float32(1.0)}
	return e.dispatch1D(ctx, ps, size, buffers, args)
}

func (e *MathEngine) TransposePermute(ctx backend.DriverContext, in, out backend.DevicePtr, shape, perm []int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_TRANSPOSE_PERMUTE)

	ndims := len(shape)
	totalSize := 1
	for _, s := range shape {
		totalSize *= s
	}

	sh4 := []int{1, 1, 1, 1}
	p4 := []int{0, 1, 2, 3}
	offset := 4 - ndims
	for i := 0; i < ndims; i++ {
		sh4[offset+i] = shape[i]
		p4[offset+i] = perm[i] + offset
	}

	inStridesArr := [4]int32{0, 0, 0, 1}
	inStridesArr[2] = int32(sh4[3])
	inStridesArr[1] = inStridesArr[2] * int32(sh4[2])
	inStridesArr[0] = inStridesArr[1] * int32(sh4[1])

	outShape := [4]int32{
		int32(sh4[p4[0]]),
		int32(sh4[p4[1]]),
		int32(sh4[p4[2]]),
		int32(sh4[p4[3]]),
	}

	outStridesArr := [4]int32{0, 0, 0, 1}
	outStridesArr[2] = outShape[3]
	outStridesArr[1] = outStridesArr[2] * outShape[2]
	outStridesArr[0] = outStridesArr[1] * outShape[1]

	permArr := [4]int32{
		int32(p4[0]),
		int32(p4[1]),
		int32(p4[2]),
		int32(p4[3]),
	}

	buffers := []backend.DevicePtr{in, out}
	args := []any{
		int32(4),
		int32(totalSize),
		inStridesArr,
		outStridesArr,
		permArr,
	}
	return e.dispatch1D(ctx, ps, totalSize, buffers, args)
}

func (e *MathEngine) ElementwiseMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_MUL)
	buffers := []backend.DevicePtr{A, B, C}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, numElements, buffers, args)
}

func (e *MathEngine) ElementwiseAdd(ctx backend.DriverContext, A, B, C backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_ADD)
	buffers := []backend.DevicePtr{A, B, C}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, numElements, buffers, args)
}

func (e *MathEngine) Scale(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, factor float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_SCALE)
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(numElements), factor}
	return e.dispatch1D(ctx, ps, numElements, buffers, args)
}

func (e *MathEngine) BiasAdd(ctx backend.DriverContext, in, bias, out backend.DevicePtr, numRows, numCols int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_BIAS_ADD)
	buffers := []backend.DevicePtr{in, bias, out}
	args := []any{int32(numRows), int32(numCols)}
	return e.dispatch2D(ctx, ps, numRows, numCols, buffers, args)
}

func (e *MathEngine) Concat(ctx backend.DriverContext, A, B, out backend.DevicePtr, outerDim, innerDimA, innerDimB int) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_CONCAT); ps != 0 {
			buffers := []backend.DevicePtr{A, B, out}
			args := []any{int32(outerDim), int32(innerDimA), int32(innerDimB)}
			return e.dispatch1D(ctx, ps, outerDim*(innerDimA+innerDimB), buffers, args)
		}
	}
	return fmt.Errorf("concat_kernel missing")
}

func (e *MathEngine) TensorConcat(ctx backend.DriverContext, dInputs []backend.DevicePtr, dOut backend.DevicePtr, dim int, shapes [][]int) error {
	if len(dInputs) == 0 {
		return nil
	}
	if len(dInputs) == 1 {
		return ctx.Driver.MemcpyD2D(dOut, 0, dInputs[0], 0, dInputs[0].Size())
	}
	if len(shapes) < len(dInputs) {
		return fmt.Errorf("TensorConcat: shapes length mismatch")
	}

	outerDim := 1
	for i := 0; i < dim; i++ {
		outerDim *= shapes[0][i]
	}

	inInnerDims := make([]int, len(dInputs))
	totalInner := 0
	for idx, sh := range shapes {
		inner := 1
		for i := dim; i < len(sh); i++ {
			inner *= sh[i]
		}
		inInnerDims[idx] = inner
		totalInner += inner
	}

	if len(dInputs) == 2 {
		return e.Concat(ctx, dInputs[0], dInputs[1], dOut, outerDim, inInnerDims[0], inInnerDims[1])
	}

	for b := 0; b < outerDim; b++ {
		currOffset := int64(b * totalInner * 4)
		for i, dIn := range dInputs {
			inBytes := int64(inInnerDims[i] * 4)
			srcOffset := int64(b * inInnerDims[i] * 4)
			if err := ctx.Driver.MemcpyD2D(dOut, currOffset, dIn, srcOffset, inBytes); err != nil {
				return err
			}
			currOffset += inBytes
		}
	}
	return nil
}

func (e *MathEngine) Slice(ctx backend.DriverContext, in, out backend.DevicePtr, outerDim, innerDim, sliceStart, sliceLen int) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_SLICE); ps != 0 {
			buffers := []backend.DevicePtr{in, out}
			args := []any{int32(outerDim), int32(innerDim), int32(sliceStart), int32(sliceLen)}
			return e.dispatch1D(ctx, ps, outerDim*sliceLen, buffers, args)
		}
	}
	return fmt.Errorf("slice_kernel missing")
}

func (e *MathEngine) Sqrt(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_SQRT); ps != 0 {
			buffers := []backend.DevicePtr{in, out}
			args := []any{int32(numElements)}
			return e.dispatch1D(ctx, ps, numElements, buffers, args)
		}
	}
	return fmt.Errorf("sqrt_kernel missing")
}

func (e *MathEngine) Exp(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_EXP); ps != 0 {
			buffers := []backend.DevicePtr{in, out}
			args := []any{int32(numElements)}
			return e.dispatch1D(ctx, ps, numElements, buffers, args)
		}
	}
	return fmt.Errorf("exp_kernel missing")
}

func (e *MathEngine) LogEpsilon(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, floorVal float32) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_LOG_EPSILON); ps != 0 {
			buffers := []backend.DevicePtr{in, out}
			args := []any{floorVal, int32(numElements)}
			return e.dispatch1D(ctx, ps, numElements, buffers, args)
		}
	}
	return fmt.Errorf("log_epsilon_kernel missing")
}

func (e *MathEngine) Clamp(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, minVal, maxVal float32) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_CLAMP); ps != 0 {
			buffers := []backend.DevicePtr{in, out}
			args := []any{minVal, maxVal, int32(numElements)}
			return e.dispatch1D(ctx, ps, numElements, buffers, args)
		}
	}
	return fmt.Errorf("clamp_kernel missing")
}

func (e *MathEngine) NearestUpsample2D(ctx backend.DriverContext, in, out backend.DevicePtr, batch, channels, inH, inW, scaleFactor int) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_NEAREST_UPSAMPLE2D); ps != 0 {
			outH := inH * scaleFactor
			outW := inW * scaleFactor
			totalElements := batch * channels * outH * outW
			buffers := []backend.DevicePtr{in, out}
			args := []any{
				int32(batch),
				int32(channels),
				int32(inH),
				int32(inW),
				int32(scaleFactor),
			}
			return e.dispatch1D(ctx, ps, totalElements, buffers, args)
		}
	}
	return fmt.Errorf("nearest_upsample2d_kernel missing")
}

func (e *MathEngine) ConcatDualEmb(ctx backend.DriverContext, emb1, emb2, out backend.DevicePtr, contextLen, dim1, dim2 int) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_CONCAT_DUAL_EMB); ps != 0 {
			buffers := []backend.DevicePtr{emb1, emb2, out}
			args := []any{
				int32(contextLen),
				int32(dim1),
				int32(dim2),
			}
			return e.dispatch2D(ctx, ps, contextLen, dim1+dim2, buffers, args)
		}
	}
	return fmt.Errorf("concat_dual_emb_kernel missing")
}

func (e *MathEngine) BiasAddNCHW(ctx backend.DriverContext, in, bias, out backend.DevicePtr, batch, channels, spatial int) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_BIAS_ADD_NCHW); ps != 0 {
			buffers := []backend.DevicePtr{in, bias, out}
			args := []any{
				int32(batch),
				int32(channels),
				int32(spatial),
			}
			return e.dispatch1D(ctx, ps, batch*channels*spatial, buffers, args)
		}
	}
	return fmt.Errorf("bias_add_nchw_kernel missing")
}

func (e *MathEngine) AddAndScale(ctx backend.DriverContext, A, B, out backend.DevicePtr, scale float32, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_ADD_AND_SCALE)
	buffers := []backend.DevicePtr{A, B, out}
	args := []any{scale, int32(numElements)}
	return e.dispatch1D(ctx, ps, numElements, buffers, args)
}

func (e *MathEngine) TransposePLE(ctx backend.DriverContext, in, out backend.DevicePtr, seqLen, numLayers, pleDim int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_TRANSPOSE_PLE)
	totalElements := seqLen * numLayers * pleDim
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(seqLen), int32(numLayers), int32(pleDim)}
	return e.dispatch1D(ctx, ps, totalElements, buffers, args)
}

// RowScale multiplies each row of in (rows x cols) by its corresponding entry in scale, writing the result to out.
func (e *MathEngine) RowScale(ctx backend.DriverContext, in, scale, out backend.DevicePtr, rows, cols int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_ROW_SCALE)
	buffers := []backend.DevicePtr{in, scale, out}
	args := []any{int32(rows), int32(cols)}
	return e.dispatch1D(ctx, ps, (rows*cols+3)/4, buffers, args)
}
