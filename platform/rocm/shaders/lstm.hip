#ifndef LSTM_HIP
#define LSTM_HIP

#include "common.hip"

// One LSTM step with state in device buffers: gate pre-activations = gx + W_hh^T . hIn, then cell and hidden update.
// gx: [4H] f32 read (gate order i,f,g,o); hhT: [H, 4H] f32 read (W_hh transposed); hIn, cIn: [H] f32 read; hOut, cOut: [H] f32 write; H: hidden size, multiple of 4.
// Launch: ceil(H/32) blocks of 128 threads (4 gates x 32 units), (H + 128) floats of shared memory.
// Each block owns 32 hidden units; the recurrent product accumulates in groups of four, left to right, like packed_bilstm_kernel, so a token-by-token run reproduces the whole-sequence kernel.
extern "C" __global__ void lstm_step_kernel(
    const float* gx, const float* hhT, const float* hIn, const float* cIn, float* hOut, float* cOut, int H)
{
    extern __shared__ float sm[];
    float* hs = sm;
    float* pre = sm + H;
    const int tid = threadIdx.x, H4 = 4 * H;
    for (int u = tid; u < H; u += 128) hs[u] = hIn[u];
    __syncthreads();
    const int gate = tid >> 5, ul = tid & 31;
    const int u = blockIdx.x * 32 + ul;
    if (u < H) {
        const int r = gate * H + u;
        float acc = 0.f;
        for (int k = 0; k < H; k += 4) {
            const float w0 = hhT[(size_t)k * H4 + r], w1 = hhT[(size_t)(k + 1) * H4 + r];
            const float w2 = hhT[(size_t)(k + 2) * H4 + r], w3 = hhT[(size_t)(k + 3) * H4 + r];
            const float4 hv = *(const float4*)(hs + k);
            acc += w0 * hv.x + w1 * hv.y + w2 * hv.z + w3 * hv.w;
        }
        pre[gate * 32 + ul] = gx[r] + acc;
    }
    __syncthreads();
    if (tid < 32 && u < H) {
        const float ig = 1.f / (1.f + expf(-pre[ul]));
        const float fg = 1.f / (1.f + expf(-pre[32 + ul]));
        const float gg = tanhf(pre[64 + ul]);
        const float og = 1.f / (1.f + expf(-pre[96 + ul]));
        const float cn = fg * cIn[u] + ig * gg;
        cOut[u] = cn;
        hOut[u] = og * tanhf(cn);
    }
}

#endif // LSTM_HIP
