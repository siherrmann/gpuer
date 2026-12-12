#include <metal_stdlib>
using namespace metal;

// Fused LM-head loss: optional softcap, log-softmax cross-entropy against a target id, and the gradient
// wrt the raw (pre-softcap) logits, in one pass per row. Port of platform/rocm/shaders/training_loss.hip.
// The logits buffer is OVERWRITTEN with the gradient:
//   z = cap>0 ? cap*tanh(x/cap) : x;  loss = w*(logsumexp(z) - z[target])
//   dx_j = w*seed*(softmax(z)_j - [j==target]) * (cap>0 ? 1-(z_j/cap)^2 : 1)
// One threadgroup per row (rows are the active, weight != 0 positions), strided over the vocabulary.
// loss_rows/correct_rows get the per-row loss and the weight of a correct argmax (the host sums them);
// ties in the argmax resolve to the lowest index, matching the host op.
// Reference: trainer/ops/headloss.go; PyTorch autograd in trainer/ops/torch_test.go.
kernel void ce_rows_kernel(DF logits [[buffer(0)]], CF tgt [[buffer(1)]], CF w [[buffer(2)]], DF loss_rows [[buffer(3)]],
                           DF correct_rows [[buffer(4)]], KI V [[buffer(5)]], KF cap [[buffer(6)]], KF seed [[buffer(7)]],
                           MGT_IDS) {
    MGT_PART
    ulong base = (ulong)blockIdx.x * V;
    int target = (int)tgt[blockIdx.x];
    float wi = w[blockIdx.x];
    threadgroup float argv[1024];
    threadgroup int argi[1024];

    // pass 1: max, argmax and the sum of exp(z - max) of z in one read (online softmax: a thread's sum is rescaled when its max grows)
    float best = -INFINITY, tsum = 0.0f;
    int bestIdx = 0;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float x = logits[base + j];
        float z = cap > 0.0f ? cap * precise::tanh(x / cap) : x;
        if (z > best) {
            tsum = tsum * precise::exp(best - z) + 1.0f;
            best = z;
            bestIdx = j;
        } else if (z != -INFINITY) {
            tsum += precise::exp(z - best);
        }
    }
    argv[threadIdx.x] = best;
    argi[threadIdx.x] = bestIdx;
    MGT_BARRIER();
    for (uint s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = argv[threadIdx.x + s];
            int oi = argi[threadIdx.x + s];
            if (ov > argv[threadIdx.x] || (ov == argv[threadIdx.x] && oi < argi[threadIdx.x])) {
                argv[threadIdx.x] = ov;
                argi[threadIdx.x] = oi;
            }
        }
        MGT_BARRIER();
    }
    float mx = argv[0];
    int arg = argi[0];
    MGT_BARRIER();
    float sum = MGT_BLOCK_SUM(best == -INFINITY ? 0.0f : tsum * precise::exp(best - mx));
    float lse = mx + precise::log(sum);

    float xt = logits[base + target];
    float zt = cap > 0.0f ? cap * precise::tanh(xt / cap) : xt;
    if (threadIdx.x == 0) {
        loss_rows[blockIdx.x] = wi * (lse - zt);
        correct_rows[blockIdx.x] = (arg == target) ? wi : 0.0f;
    }
    MGT_BARRIER(); // every thread has read logits[target] before pass 3 overwrites it

    if (seed == 0.0f) return; // forward only: the logits are left as they are (as in the HIP/CUDA kernels)

    // pass 3: gradient into the logits buffer
    float ws = wi * seed;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float x = logits[base + j];
        float z = cap > 0.0f ? cap * precise::tanh(x / cap) : x;
        float p = precise::exp(z - lse);
        if (j == target) p -= 1.0f;
        float g = ws * p;
        if (cap > 0.0f) {
            float r = z / cap;
            g *= 1.0f - r * r;
        }
        logits[base + j] = g;
    }
}
