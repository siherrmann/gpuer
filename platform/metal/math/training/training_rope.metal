#include <metal_stdlib>
using namespace metal;

// Rotary position embedding for training. Port of platform/rocm/shaders/training_rope.hip: one thread
// per (row, pair), looping the heads. style 0 = NeoX pairs (i, i+rot/2) (Gemma, Qwen); style 1 =
// interleaved pairs (2i, 2i+1) (original LLaMA / Mistral). The first `rot` elements of each head rotate,
// the rest copy through; inverse != 0 applies the transpose (rotation by -angle), i.e. the backward.
// HIP/CUDA form the angle pos * theta^(-2*pair/rot) in double; Metal has no fp64, so the position *
// inverse-frequency product is formed as a compensated fp32 pair (fma) and reduced mod 2pi with a
// two-part constant before sin/cos; the remaining fp32 rounding error (grows with position) is bounded
// by trainer/gpu TestDevOpsRopeAndHadamard.
// Reference: trainer/ops/rope.go; PyTorch autograd in trainer/ops/torch_test.go.
kernel void rope_train_kernel(CF x [[buffer(0)]], DF y [[buffer(1)]], KI rows [[buffer(2)]], KI nheads [[buffer(3)]],
                              KI headDim [[buffer(4)]], KI rot [[buffer(5)]], KF theta [[buffer(6)]], KI style [[buffer(7)]],
                              KI posOffset [[buffer(8)]], KI inverse [[buffer(9)]], MGT_IDS) {
    int half_ = rot / 2;
    ulong pairs = (ulong)rows * half_;
    const float TWO_PI_HI = 6.28318548202514648f; // float(2 pi)
    const float TWO_PI_LO = -1.7484556025237907e-7f; // 2 pi - float(2 pi)
    for (ulong rp = (ulong)blockIdx.x * blockDim.x + threadIdx.x; rp < pairs; rp += (ulong)gridDim.x * blockDim.x) {
        ulong row = rp / half_;
        int pair = (int)(rp % half_);
        int c0 = style == 1 ? 2 * pair : pair;
        int c1 = style == 1 ? 2 * pair + 1 : pair + half_;
        float f = precise::exp(-2.0f * (float)pair / (float)rot * precise::log(theta));
        float pos = (float)(posOffset + (int)row);
        float ang = pos * f;
        float err = fma(pos, f, -ang); // pos * f = ang + err exactly
        float k = rint(ang / TWO_PI_HI);
        float rem = fma(-k, TWO_PI_HI, ang) - k * TWO_PI_LO + err;
        float c = precise::cos(rem), s = precise::sin(rem);
        if (inverse) s = -s;
        for (int h = 0; h < nheads; h++) {
            ulong base = (row * nheads + h) * (ulong)headDim;
            float a = x[base + c0], b = x[base + c1];
            y[base + c0] = a * c - b * s;
            y[base + c1] = a * s + b * c;
        }
    }
    // the elements past the rotated part copy through
    int rest = headDim - rot;
    if (rest > 0) {
        ulong total = (ulong)rows * nheads * rest;
        for (ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (ulong)gridDim.x * blockDim.x) {
            ulong head = i / rest;
            ulong idx = head * headDim + rot + (i % rest);
            y[idx] = x[idx];
        }
    }
}
