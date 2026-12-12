#ifndef TRAINING_ROPE_HIP
#define TRAINING_ROPE_HIP

#include "common.hip"

// Rotary position embedding for training; one thread per (row, pair) loops the heads, the elements past rot copy through.
// style 0 = NeoX pairs (i, i + rot/2); style 1 = interleaved pairs (2i, 2i + 1). inverse != 0 rotates by -angle (the backward). The angle is computed in double once per row and pair.
// x: [rows, nheads, headDim] f32 read; y: [rows, nheads, headDim] f32 write; rows: row count; nheads: heads per row; headDim: head width; rot: rotated width (even, <= headDim); theta: RoPE base; style: 0 NeoX / 1 interleaved; posOffset: position of row 0; inverse: nonzero for the backward.
// Launch: 1D, any grid size, 256 threads per block; grid-stride over rows * rot/2 pairs.
extern "C" __global__ void rope_train_kernel(const float* x, float* y, int rows, int nheads, int headDim, int rot,
                                             float theta, int style, int posOffset, int inverse) {
    int half = rot / 2;
    // sin/cos/pow in fp64 are slow on consumer GPUs, so the angle is computed once per (row, pair) and applied to every head.
    size_t pairs = (size_t)rows * half;
    for (size_t rp = (size_t)blockIdx.x * blockDim.x + threadIdx.x; rp < pairs; rp += (size_t)gridDim.x * blockDim.x) {
        size_t row = rp / half;
        int pair = (int)(rp % half);
        int c0 = style == 1 ? 2 * pair : pair;
        int c1 = style == 1 ? 2 * pair + 1 : pair + half;
        double ang = (double)(posOffset + (int)row) * pow((double)theta, -2.0 * (double)pair / (double)rot);
        float c = (float)cos(ang), s = (float)sin(ang);
        if (inverse) s = -s;
        for (int h = 0; h < nheads; h++) {
            size_t base = (row * nheads + h) * (size_t)headDim;
            float a = x[base + c0], b = x[base + c1];
            y[base + c0] = a * c - b * s;
            y[base + c1] = a * s + b * c;
        }
    }
    int rest = headDim - rot;
    if (rest > 0) {
        size_t total = (size_t)rows * nheads * rest;
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
            size_t head = i / rest;
            size_t idx = head * headDim + rot + (i % rest);
            y[idx] = x[idx];
        }
    }
}

#endif // TRAINING_ROPE_HIP
