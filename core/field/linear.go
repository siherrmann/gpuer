package field

import (
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// actReLU is the ReLU code of activation_fwd_kernel and activation_bwd_kernel.
const actReLU = 3

// kSlice is the K range of one split of the weight-gradient GEMM: the batch is long (rays * samples) and the weight
// small, so the few output tiles are filled by splitting K and summing the partials with gemm_splitk_reduce_kernel.
const kSlice = 4096

// linear is a fully connected layer y = act(x W^T + b) with its gradients, Adam moments and the activations the
// backward pass reads.
type linear struct {
	in, out int
	act     bool

	w, b, gw, gb, mw, vw, mb, vb backend.DevicePtr
	wb, xb, db16                 backend.DevicePtr // bf16: weight [out, in], input [n, in], output gradient [n, out]
	pre, y, dpre, ws             backend.DevicePtr // pre-activation, output, its gradient [n, out]; split-K partials
}

// newLinear is a layer from in to out features, with ReLU when act is set.
func newLinear(in, out int, act bool) *linear {
	return &linear{in: in, out: out, act: act}
}

// ksplit is the number of K splits of the weight gradient over n rows.
func ksplit(n int) int { return (n + kSlice - 1) / kSlice }

// buffers are the allocations of the layer for batches of up to n rows. Without activation y is pre and the output
// gradient needs no buffer of its own.
func (l *linear) buffers(n int) []buffer {
	wn := l.in * l.out
	bufs := []buffer{
		{&l.w, wn * 4}, {&l.gw, wn * 4}, {&l.mw, wn * 4}, {&l.vw, wn * 4},
		{&l.b, l.out * 4}, {&l.gb, l.out * 4}, {&l.mb, l.out * 4}, {&l.vb, l.out * 4},
		{&l.wb, wn * 2}, {&l.xb, n * l.in * 2}, {&l.db16, n * l.out * 2},
		{&l.pre, n * l.out * 4}, {&l.ws, ksplit(n) * wn * 4},
	}
	if l.act {
		bufs = append(bufs, buffer{&l.y, n * l.out * 4}, buffer{&l.dpre, n * l.out * 4})
	}
	return bufs
}

// output is the buffer forward writes the layer's result to.
func (l *linear) output() backend.DevicePtr {
	if l.act {
		return l.y
	}
	return l.pre
}

// cast converts n floats of src to bf16 in dst.
func (r runner) cast(src, dst backend.DevicePtr, n int) error {
	return r.run1(backend.KERNEL_CAST_F32_BF16, (n+3)/4, []backend.DevicePtr{src, dst}, intconv.To[uint64](n))
}

// forward computes output() from x [n, in] and keeps the bf16 input and the pre-activation for backward.
func (l *linear) forward(r runner, x backend.DevicePtr, n int) error {
	if err := r.cast(l.w, l.wb, l.in*l.out); err != nil {
		return err
	}
	if err := r.cast(x, l.xb, n*l.in); err != nil {
		return err
	}
	if err := r.gemm(backend.KERNEL_GEMM_BF16_NT, l.xb, l.wb, l.pre, n, l.out, l.in, l.in, l.in, l.out, false, 1, l.in); err != nil {
		return err
	}
	if err := r.run1(backend.KERNEL_BIAS_ADD_ROWS, n*l.out, []backend.DevicePtr{l.pre, l.b}, intconv.To[int32](n), intconv.To[int32](l.out)); err != nil {
		return err
	}
	if !l.act {
		return nil
	}
	return r.run1(backend.KERNEL_ACTIVATION_FWD, n*l.out, []backend.DevicePtr{l.pre, l.y}, intconv.To[int32](n*l.out), int32(actReLU))
}

// backward turns the output gradient dy [n, out] into the weight and bias gradients and writes the input gradient of
// the first dxCols input columns to dx (row stride ldx), adding to it when accumulate is set.
func (l *linear) backward(r runner, dy, dx backend.DevicePtr, dxCols, ldx int, accumulate bool, n int) error {
	g := dy
	if l.act {
		if err := r.run1(backend.KERNEL_ACTIVATION_BWD, n*l.out, []backend.DevicePtr{l.pre, dy, l.dpre}, intconv.To[int32](n*l.out), int32(actReLU)); err != nil {
			return err
		}
		g = l.dpre
	}
	if err := r.cast(g, l.db16, n*l.out); err != nil {
		return err
	}
	wn, ks := l.in*l.out, ksplit(n)
	if err := r.gemm(backend.KERNEL_GEMM_BF16_TN, l.db16, l.xb, l.ws, l.out, l.in, n, l.out, l.in, l.in, false, ks, kSlice); err != nil {
		return err
	}
	if err := r.run1(backend.KERNEL_GEMM_SPLITK_REDUCE, wn, []backend.DevicePtr{l.ws, l.gw},
		intconv.To[int32](l.out), intconv.To[int32](l.in), intconv.To[int32](l.in), intconv.To[uint64](wn), intconv.To[uint64](wn), intconv.To[int32](l.in), intconv.To[uint64](wn), int32(0), intconv.To[int32](ks), int32(1)); err != nil {
		return err
	}
	if err := r.fill(l.gb, l.out, 0); err != nil {
		return err
	}
	if err := r.run(backend.KERNEL_COLSUM_ACC, [3]uint32{intconv.To[uint32]((l.out + 255) / 256), 1, 1}, 256, []backend.DevicePtr{g, l.gb}, intconv.To[int32](n), intconv.To[int32](l.out)); err != nil {
		return err
	}
	return r.gemm(backend.KERNEL_GEMM_BF16_NN, l.db16, l.wb, dx, n, dxCols, l.out, l.out, l.in, ldx, accumulate, 1, l.out)
}

// adam applies one AdamW step to the weight and bias.
func (l *linear) adam(r runner, lr, bc1, bc2 float32) error {
	if err := r.adam(l.w, l.gw, l.mw, l.vw, l.in*l.out, lr, bc1, bc2); err != nil {
		return err
	}
	return r.adam(l.b, l.gb, l.mb, l.vb, l.out, lr, bc1, bc2)
}

// Adam hyperparameters of the field: no weight decay, and an epsilon small enough for the sparse table gradients.
const (
	adamBeta1 = 0.9
	adamBeta2 = 0.99
	adamEps   = 1e-15
)

// adam applies one AdamW step to n parameters w with gradient g and moments m, v.
func (r runner) adam(w, g, m, v backend.DevicePtr, n int, lr, bc1, bc2 float32) error {
	return r.run1(backend.KERNEL_ADAMW_STEP, n, []backend.DevicePtr{w, g, m, v},
		intconv.To[int32](n), lr, float32(adamBeta1), float32(adamBeta2), float32(adamEps), float32(0), bc1, bc2)
}
