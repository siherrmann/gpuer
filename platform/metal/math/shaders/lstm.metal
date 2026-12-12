#include <metal_stdlib>
using namespace metal;

// One LSTM step with state in device buffers: gate pre-activations = gx + W_hh^T . hIn, then cell and hidden update.
// gx: [4H] f32 read (gate order i,f,g,o); hhT: [H, 4H] f32 read (W_hh transposed); hIn, cIn: [H] f32 read; hOut, cOut: [H] f32 write; H: hidden size, multiple of 4.
// Launch: ceil(H/32) threadgroups of 128 threads (4 gates x 32 units), (H + 128) floats of threadgroup memory (buffer index threadgroup(0)).
// Each threadgroup owns 32 hidden units; the recurrent product accumulates in groups of four, left to right, like packed_bilstm_kernel, so a token-by-token run reproduces the whole-sequence kernel.
kernel void lstm_step_kernel(
    device const float* gx [[buffer(0)]],
    device const float* hhT [[buffer(1)]],
    device const float* hIn [[buffer(2)]],
    device const float* cIn [[buffer(3)]],
    device float* hOut [[buffer(4)]],
    device float* cOut [[buffer(5)]],
    constant int32_t& H [[buffer(6)]],
    threadgroup float* sm [[threadgroup(0)]],
    uint blockIdx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float* hs = sm;
    threadgroup float* pre = sm + H;
    const int H4 = 4 * H;
    for (int u = (int)tid; u < H; u += 128) hs[u] = hIn[u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int gate = (int)(tid >> 5), ul = (int)(tid & 31);
    const int u = (int)blockIdx * 32 + ul;
    if (u < H) {
        const int r = gate * H + u;
        float acc = 0.f;
        for (int k = 0; k < H; k += 4) {
            const float w0 = hhT[(size_t)k * H4 + r], w1 = hhT[(size_t)(k + 1) * H4 + r];
            const float w2 = hhT[(size_t)(k + 2) * H4 + r], w3 = hhT[(size_t)(k + 3) * H4 + r];
            const float4 hv = float4(hs[k], hs[k + 1], hs[k + 2], hs[k + 3]);
            acc += w0 * hv.x + w1 * hv.y + w2 * hv.z + w3 * hv.w;
        }
        pre[gate * 32 + ul] = gx[r] + acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32 && u < H) {
        const float ig = 1.f / (1.f + exp(-pre[ul]));
        const float fg = 1.f / (1.f + exp(-pre[32 + ul]));
        const float gg = tanh(pre[64 + ul]);
        const float og = 1.f / (1.f + exp(-pre[96 + ul]));
        const float cn = fg * cIn[u] + ig * gg;
        cOut[u] = cn;
        hOut[u] = og * tanh(cn);
    }
}
