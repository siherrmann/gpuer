#include <metal_stdlib>
using namespace metal;

// Decodes one packed perm index into the source column mgt_perm_src(k) reads from (delta-net
// grouped value heads): perm = hd | nk<<12 | rep<<22, 0 = identity.
inline int mgt_perm_src(int k, uint perm) {
    int hd = (int)(perm & 0xFFFu), nk = (int)((perm >> 12) & 0x3FFu), rep = (int)((perm >> 22) & 0x3FFu);
    if (perm == 0 || hd <= 0 || nk <= 0 || rep <= 1) return k;
    int r2 = k / hd;
    return k % hd + hd * (r2 / rep + nk * (r2 % rep));
}

// Normalised Walsh-Hadamard activation rotation (Hadamard-folded checkpoints) and its exact
// transpose (H is symmetric and orthogonal), for training. Port of training_transform.hip: one
// threadgroup per (row, block of `block` columns).
//   forward  (bwd==0): v = in[row,perm(k)]; mode&1 ? v*=s[k]; v = H v / sqrt(block); mode&2 ? v*=s[k];
//                      out[row,k] = v
//   backward (bwd!=0): g = in[row,k]; mode&2 ? g*=s[k]; g = H g / sqrt(block); mode&1 ? g*=s[k];
//                      out[row,perm(k)] = g
// width must be a multiple of block, block a power of two <= 1024; in-place (in == out) is only
// valid when perm == 0.
// Reference: trainer/ops/hadamard.go; PyTorch in trainer/ops/torch_test.go.
kernel void hadamard_train_kernel(CF in [[buffer(0)]], DF out [[buffer(1)]], CF signs [[buffer(2)]], KI width [[buffer(3)]],
                                  KI block [[buffer(4)]], KU mode [[buffer(5)]], KU perm [[buffer(6)]], KI bwd [[buffer(7)]],
                                  MGT_IDS) {
    threadgroup float sh[1024];
    int nb = width / block;
    int row = (int)blockIdx.x / nb, b = (int)blockIdx.x % nb;
    ulong rowBase = (ulong)row * width;
    for (int i = threadIdx.x; i < block; i += blockDim.x) {
        int k = b * block + i;
        float v;
        if (!bwd) {
            v = in[rowBase + mgt_perm_src(k, perm)];
            if (mode & 1u) v *= signs[k];
        } else {
            v = in[rowBase + k];
            if (mode & 2u) v *= signs[k];
        }
        sh[i] = v;
    }
    MGT_BARRIER();
    for (int step = 1; step < block; step <<= 1) {
        for (int t = threadIdx.x; t < block / 2; t += blockDim.x) {
            int i = (t / step) * (step << 1) + (t % step);
            float a = sh[i], c = sh[i + step];
            sh[i] = a + c;
            sh[i + step] = a - c;
        }
        MGT_BARRIER();
    }
    float scale = precise::rsqrt((float)block);
    for (int i = threadIdx.x; i < block; i += blockDim.x) {
        int k = b * block + i;
        float v = sh[i] * scale;
        if (!bwd) {
            if (mode & 2u) v *= signs[k];
            out[rowBase + k] = v;
        } else {
            if (mode & 1u) v *= signs[k];
            out[rowBase + mgt_perm_src(k, perm)] = v;
        }
    }
}
