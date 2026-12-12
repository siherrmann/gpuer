#include <metal_stdlib>
using namespace metal;

// Activation kind codes shared by the act_*/glu_* kernels below.
#define MGT_ACT_SILU 0
#define MGT_ACT_GELU 1
#define MGT_ACT_GELU_TANH 2
#define MGT_ACT_RELU 3
#define MGT_ACT_SIGMOID 4

// Activation forward value for code `kind`: silu, gelu (erf), gelu_tanh, relu, else sigmoid.
// Elementwise forward/backward kernels of the trainer (this file) are all eager-only, row-major
// fp32, use a grid-stride loop for 1-D launches, and write gradients (not accumulate) except the
// parameter gradients a kernel's own comment documents as "+=". Port of platform/rocm/shaders/
// training_elementwise.hip.
// Reference: trainer/ops/pointwise.go (host); PyTorch autograd in trainer/ops/torch_test.go.
inline float mgt_act_fwd(float x, int kind) {
    switch (kind) {
    case MGT_ACT_SILU: return x / (1.0f + precise::exp(-x));
    case MGT_ACT_GELU: return 0.5f * x * (1.0f + mgt_erf(x * 0.70710678118654752f));
    case MGT_ACT_GELU_TANH: {
        float u = 0.79788456080286536f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + precise::tanh(u));
    }
    case MGT_ACT_RELU: return x > 0.0f ? x : 0.0f;
    default: return 1.0f / (1.0f + precise::exp(-x));
    }
}

// d act(x) / dx
inline float mgt_act_grad(float x, int kind) {
    switch (kind) {
    case MGT_ACT_SILU: {
        float s = 1.0f / (1.0f + precise::exp(-x));
        return s * (1.0f + x * (1.0f - s));
    }
    case MGT_ACT_GELU: {
        float cdf = 0.5f * (1.0f + mgt_erf(x * 0.70710678118654752f));
        float pdf = precise::exp(-0.5f * x * x) * 0.39894228040143268f;
        return cdf + x * pdf;
    }
    case MGT_ACT_GELU_TANH: {
        const float c = 0.79788456080286536f;
        float u = c * (x + 0.044715f * x * x * x);
        float th = precise::tanh(u);
        float du = c * (1.0f + 3.0f * 0.044715f * x * x);
        return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du;
    }
    case MGT_ACT_RELU: return x > 0.0f ? 1.0f : 0.0f;
    default: {
        float s = 1.0f / (1.0f + precise::exp(-x));
        return s * (1.0f - s);
    }
    }
}

// Activation forward: y = act(x).
// x: [n] f32 read; y: [n] f32 write; n: element count; kind: MGT_ACT_* code.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void activation_fwd_kernel(CF x [[buffer(0)]], DF y [[buffer(1)]], KI n [[buffer(2)]], KI kind [[buffer(3)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) y[i] = mgt_act_fwd(x[i], kind);
}

// Activation backward: dx = dy * act'(x).
// x: [n] f32 read (forward input); dy: [n] f32 read; dx: [n] f32 write; n: element count; kind: MGT_ACT_* code.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void activation_bwd_kernel(CF x [[buffer(0)]], CF dy [[buffer(1)]], DF dx [[buffer(2)]], KI n [[buffer(3)]],
                           KI kind [[buffer(4)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) dx[i] = dy[i] * mgt_act_grad(x[i], kind);
}

// out = act(gate) * up
kernel void glu_fwd_kernel(CF gate [[buffer(0)]], CF up [[buffer(1)]], DF y [[buffer(2)]], KI n [[buffer(3)]],
                           KI kind [[buffer(4)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) y[i] = mgt_act_fwd(gate[i], kind) * up[i];
}

// Gated linear unit backward: dgate = dy * up * act'(gate), dup = dy * act(gate).
// gate: [n] f32 read; up: [n] f32 read; dy: [n] f32 read; dgate: [n] f32 write; dup: [n] f32 write; n: element count; kind: MGT_ACT_* code.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void glu_bwd_kernel(CF gate [[buffer(0)]], CF up [[buffer(1)]], CF dy [[buffer(2)]], DF dgate [[buffer(3)]],
                           DF dup [[buffer(4)]], KI n [[buffer(5)]], KI kind [[buffer(6)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) {
        float g = gate[i];
        dgate[i] = dy[i] * up[i] * mgt_act_grad(g, kind);
        dup[i] = dy[i] * mgt_act_fwd(g, kind);
    }
}

// y = cap * tanh(x / cap); the backward reads the OUTPUT: dx = dy * (1 - (y/cap)^2)
kernel void softcap_fwd_kernel(CF x [[buffer(0)]], DF y [[buffer(1)]], KI n [[buffer(2)]], KF cap [[buffer(3)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) y[i] = cap * precise::tanh(x[i] / cap);
}

// Soft-cap backward from the OUTPUT y: dx = dy * (1 - (y / cap)^2).
// y: [n] f32 read (forward output); dy: [n] f32 read; dx: [n] f32 write; n: element count; cap: cap > 0.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void softcap_bwd_kernel(CF y [[buffer(0)]], CF dy [[buffer(1)]], DF dx [[buffer(2)]], KI n [[buffer(3)]],
                               KF cap [[buffer(4)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) {
        float r = y[i] / cap;
        dx[i] = dy[i] * (1.0f - r * r);
    }
}

// Elementwise product: y = a * b.
// a: [n] f32 read; b: [n] f32 read; y: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void mul_fwd_kernel(CF a [[buffer(0)]], CF b [[buffer(1)]], DF y [[buffer(2)]], KI n [[buffer(3)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) y[i] = a[i] * b[i];
}

// Elementwise product backward: da = dy * b, db = dy * a.
// a: [n] f32 read; b: [n] f32 read; dy: [n] f32 read; da: [n] f32 write; db: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void mul_bwd_kernel(CF a [[buffer(0)]], CF b [[buffer(1)]], CF dy [[buffer(2)]], DF da [[buffer(3)]],
                           DF db [[buffer(4)]], KI n [[buffer(5)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) {
        da[i] = dy[i] * b[i];
        db[i] = dy[i] * a[i];
    }
}

// Fills a buffer with a constant: x[i] = value.
// x: [n] f32 write; n: element count; value: fill value.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void fill_kernel(DF x [[buffer(0)]], KI n [[buffer(1)]], KF value [[buffer(2)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) x[i] = value;
}

// y[r, c] = x[r, start + c]   (rows x xcols -> rows x len)
kernel void slice_cols_fwd_kernel(CF x [[buffer(0)]], DF y [[buffer(1)]], KI rows [[buffer(2)]], KI xcols [[buffer(3)]],
                                  KI start [[buffer(4)]], KI len [[buffer(5)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)rows * len) {
        ulong r = i / len, c = i % len;
        y[i] = x[r * xcols + start + c];
    }
}

// dx[r, c] = (start <= c < start+len) ? dy[r, c-start] : 0   (writes every element)
kernel void slice_cols_bwd_kernel(CF dy [[buffer(0)]], DF dx [[buffer(1)]], KI rows [[buffer(2)]], KI xcols [[buffer(3)]],
                                  KI start [[buffer(4)]], KI len [[buffer(5)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)rows * xcols) {
        ulong r = i / xcols;
        int c = (int)(i % xcols);
        dx[i] = (c >= start && c < start + len) ? dy[r * len + (c - start)] : 0.0f;
    }
}

// y[r, h*len + j] = x[r, h*stride + offset + j]
kernel void head_slice_fwd_kernel(CF x [[buffer(0)]], DF y [[buffer(1)]], KI rows [[buffer(2)]], KI nheads [[buffer(3)]],
                                  KI stride [[buffer(4)]], KI offset [[buffer(5)]], KI len [[buffer(6)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)rows * nheads * len) {
        ulong r = i / ((ulong)nheads * len);
        int rem = (int)(i % ((ulong)nheads * len));
        int h = rem / len, j = rem % len;
        y[i] = x[r * nheads * stride + (ulong)h * stride + offset + j];
    }
}

// dx[r, h*stride + c] = dy[r, h*len + c-offset] inside the window, 0 outside (writes every element)
kernel void head_slice_bwd_kernel(CF dy [[buffer(0)]], DF dx [[buffer(1)]], KI rows [[buffer(2)]], KI nheads [[buffer(3)]],
                                  KI stride [[buffer(4)]], KI offset [[buffer(5)]], KI len [[buffer(6)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)rows * nheads * stride) {
        ulong r = i / ((ulong)nheads * stride);
        int rem = (int)(i % ((ulong)nheads * stride));
        int h = rem / stride, c = rem % stride;
        dx[i] = (c >= offset && c < offset + len) ? dy[r * nheads * len + (ulong)h * len + (c - offset)] : 0.0f;
    }
}

// y[r, c] += b[c]   (broadcast bias add, in place)
kernel void bias_add_rows_kernel(DF y [[buffer(0)]], CF b [[buffer(1)]], KI rows [[buffer(2)]], KI cols [[buffer(3)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)rows * cols) y[i] += b[i % cols];
}

// g[c] += sum_r dy[r, c]   (bias gradient, ACCUMULATES)
kernel void colsum_acc_kernel(CF dy [[buffer(0)]], DF g [[buffer(1)]], KI rows [[buffer(2)]], KI cols [[buffer(3)]], MGT_IDS) {
    threadgroup float part[256];
    const MgtColSplit cs = mgt_colsplit(rows, cols, blockIdx.x, threadIdx.x, blockDim.x);
    float s = 0.0f;
    if (cs.active) _Pragma("clang loop unroll_count(8)") for (int r = cs.lo; r < cs.hi; r++) s += dy[(ulong)r * cols + cs.j];
    mgt_colsplit_add(cs, s, part, threadIdx.x, cols, blockIdx.x, blockDim.x, g);
}

// dst[r, dstOff + c] = src[r, c]   (place a column block into a wider matrix)
kernel void copy_cols_kernel(CF src [[buffer(0)]], DF dst [[buffer(1)]], KI rows [[buffer(2)]], KI n [[buffer(3)]],
                             KI dstCols [[buffer(4)]], KI dstOff [[buffer(5)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)rows * n) {
        ulong r = i / n;
        int c = (int)(i % n);
        dst[r * dstCols + dstOff + c] = src[i];
    }
}

// dst[i, :] = src[idx[i], :]   (idx holds row numbers as floats; exact below 2^24)
kernel void gather_rows_kernel(CF src [[buffer(0)]], CF idx [[buffer(1)]], DF dst [[buffer(2)]], KI n [[buffer(3)]],
                               KI cols [[buffer(4)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)n * cols) {
        ulong r = i / cols;
        dst[i] = src[(ulong)idx[r] * cols + (i % cols)];
    }
}

// dst[idx[i], :] = src[i, :]   (idx must not repeat)
kernel void scatter_rows_kernel(CF src [[buffer(0)]], CF idx [[buffer(1)]], DF dst [[buffer(2)]], KI n [[buffer(3)]],
                                KI cols [[buffer(4)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)n * cols) {
        ulong r = i / cols;
        dst[(ulong)idx[r] * cols + (i % cols)] = src[i];
    }
}

// dst[idx[i], :] += w[i] * src[i, :]   (idx must not repeat within one launch: one expert's tokens)
kernel void scatter_add_rows_scaled_kernel(CF src [[buffer(0)]], CF idx [[buffer(1)]], CF w [[buffer(2)]], DF dst [[buffer(3)]], KI n [[buffer(4)]],
                                           KI cols [[buffer(5)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)n * cols) {
        ulong r = i / cols;
        dst[(ulong)idx[r] * cols + (i % cols)] += w[r] * src[i];
    }
}

// out[r] = sum_c a[r, c] * b[r, c]
kernel void rowdot_kernel(CF a [[buffer(0)]], CF b [[buffer(1)]], DF out [[buffer(2)]], KI n [[buffer(3)]], KI cols [[buffer(4)]], MGT_IDS) {
    MGT_GRID_STRIDE(r, (ulong)n) {
        float s = 0.0f;
        for (int c = 0; c < cols; c++) s += a[r * cols + c] * b[r * cols + c];
        out[r] = s;
    }
}
