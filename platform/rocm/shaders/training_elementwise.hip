#ifndef TRAINING_ELEMENTWISE_HIP
#define TRAINING_ELEMENTWISE_HIP

#include "common.hip"

// Activation kinds for the act_* and glu_* kernels (parameter kind): 0 silu, 1 gelu (erf), 2 gelu_tanh, 3 relu, 4 sigmoid (any other value).
#define MGT_ACT_SILU 0
#define MGT_ACT_GELU 1
#define MGT_ACT_GELU_TANH 2
#define MGT_ACT_RELU 3
#define MGT_ACT_SIGMOID 4

// Activation function act(x) selected by kind.
// x: input value; kind: MGT_ACT_* code.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_act_fwd(float x, int kind) {
    switch (kind) {
    case MGT_ACT_SILU: return x / (1.0f + expf(-x));
    case MGT_ACT_GELU: return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
    case MGT_ACT_GELU_TANH: {
        float u = 0.79788456080286536f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + tanhf(u));
    }
    case MGT_ACT_RELU: return x > 0.0f ? x : 0.0f;
    default: return 1.0f / (1.0f + expf(-x));
    }
}

// Derivative d act(x) / dx selected by kind.
// x: pre-activation input value; kind: MGT_ACT_* code.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_act_grad(float x, int kind) {
    switch (kind) {
    case MGT_ACT_SILU: {
        float s = 1.0f / (1.0f + expf(-x));
        return s * (1.0f + x * (1.0f - s));
    }
    case MGT_ACT_GELU: {
        float cdf = 0.5f * (1.0f + erff(x * 0.70710678118654752f));
        float pdf = expf(-0.5f * x * x) * 0.39894228040143268f;
        return cdf + x * pdf;
    }
    case MGT_ACT_GELU_TANH: {
        const float c = 0.79788456080286536f;
        float u = c * (x + 0.044715f * x * x * x);
        float th = tanhf(u);
        float du = c * (1.0f + 3.0f * 0.044715f * x * x);
        return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du;
    }
    case MGT_ACT_RELU: return x > 0.0f ? 1.0f : 0.0f;
    default: {
        float s = 1.0f / (1.0f + expf(-x));
        return s * (1.0f - s);
    }
    }
}

// Grid-stride loop over [0, n) with a size_t index i; any grid size is correct.
#define MGT_GRID_STRIDE(i, n) \
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)(n); i += (size_t)gridDim.x * blockDim.x)

// True when p is 16-byte aligned. The vector paths (MGT_VSTRIDE) use float4 accesses when n is a multiple of 4 and every pointer is aligned (device buffers are, sub-views may not be and then the scalar loop runs); elementwise kernels are memory bound and scalar 4-byte accesses reached only ~55% of the stream rate.
// p: device pointer.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ bool mgt_al(const void* p) { return (((size_t)p) & 15) == 0; }
#define MGT_VSTRIDE(i, n4) \
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)(n4); i += (size_t)gridDim.x * blockDim.x)

// Activation forward: y = act(x).
// x: [n] f32 read; y: [n] f32 write; n: element count; kind: MGT_ACT_* code.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void activation_fwd_kernel(const float* x, float* y, int n, int kind) {
    if ((n & 3) == 0 && mgt_al(x) && mgt_al(y)) {
        MGT_VSTRIDE(i, n >> 2) {
            const float4 u = ((const float4*)x)[i];
            ((float4*)y)[i] = make_float4(mgt_act_fwd(u.x, kind), mgt_act_fwd(u.y, kind), mgt_act_fwd(u.z, kind), mgt_act_fwd(u.w, kind));
        }
    } else {
        MGT_GRID_STRIDE(i, n) y[i] = mgt_act_fwd(x[i], kind);
    }
}

// Activation backward: dx = dy * act'(x).
// x: [n] f32 read (forward input); dy: [n] f32 read; dx: [n] f32 write; n: element count; kind: MGT_ACT_* code.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void activation_bwd_kernel(const float* x, const float* dy, float* dx, int n, int kind) {
    if ((n & 3) == 0 && mgt_al(x) && mgt_al(dy) && mgt_al(dx)) {
        MGT_VSTRIDE(i, n >> 2) {
            const float4 u = ((const float4*)x)[i], d = ((const float4*)dy)[i];
            ((float4*)dx)[i] = make_float4(d.x * mgt_act_grad(u.x, kind), d.y * mgt_act_grad(u.y, kind), d.z * mgt_act_grad(u.z, kind), d.w * mgt_act_grad(u.w, kind));
        }
    } else {
        MGT_GRID_STRIDE(i, n) dx[i] = dy[i] * mgt_act_grad(x[i], kind);
    }
}

// Gated linear unit forward: y = act(gate) * up.
// gate: [n] f32 read; up: [n] f32 read; y: [n] f32 write; n: element count; kind: MGT_ACT_* code.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void glu_fwd_kernel(const float* gate, const float* up, float* y, int n, int kind) {
    if ((n & 3) == 0 && mgt_al(gate) && mgt_al(up) && mgt_al(y)) {
        MGT_VSTRIDE(i, n >> 2) {
            const float4 g = ((const float4*)gate)[i], u = ((const float4*)up)[i];
            ((float4*)y)[i] = make_float4(mgt_act_fwd(g.x, kind) * u.x, mgt_act_fwd(g.y, kind) * u.y, mgt_act_fwd(g.z, kind) * u.z, mgt_act_fwd(g.w, kind) * u.w);
        }
    } else {
        MGT_GRID_STRIDE(i, n) y[i] = mgt_act_fwd(gate[i], kind) * up[i];
    }
}

// Gated linear unit backward: dgate = dy * up * act'(gate), dup = dy * act(gate).
// gate: [n] f32 read; up: [n] f32 read; dy: [n] f32 read; dgate: [n] f32 write; dup: [n] f32 write; n: element count; kind: MGT_ACT_* code.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void glu_bwd_kernel(const float* gate, const float* up, const float* dy,
                                          float* dgate, float* dup, int n, int kind) {
    if ((n & 3) == 0 && mgt_al(gate) && mgt_al(up) && mgt_al(dy) && mgt_al(dgate) && mgt_al(dup)) {
        MGT_VSTRIDE(i, n >> 2) {
            const float4 g = ((const float4*)gate)[i], u = ((const float4*)up)[i], d = ((const float4*)dy)[i];
            ((float4*)dgate)[i] = make_float4(d.x * u.x * mgt_act_grad(g.x, kind), d.y * u.y * mgt_act_grad(g.y, kind), d.z * u.z * mgt_act_grad(g.z, kind),
                                              d.w * u.w * mgt_act_grad(g.w, kind));
            ((float4*)dup)[i] = make_float4(d.x * mgt_act_fwd(g.x, kind), d.y * mgt_act_fwd(g.y, kind), d.z * mgt_act_fwd(g.z, kind), d.w * mgt_act_fwd(g.w, kind));
        }
    } else {
        MGT_GRID_STRIDE(i, n) {
            float g = gate[i];
            dgate[i] = dy[i] * up[i] * mgt_act_grad(g, kind);
            dup[i] = dy[i] * mgt_act_fwd(g, kind);
        }
    }
}

// Soft-cap forward: y = cap * tanh(x / cap).
// x: [n] f32 read; y: [n] f32 write; n: element count; cap: cap > 0.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void softcap_fwd_kernel(const float* x, float* y, int n, float cap) {
    MGT_GRID_STRIDE(i, n) y[i] = cap * tanhf(x[i] / cap);
}

// Soft-cap backward from the OUTPUT y: dx = dy * (1 - (y / cap)^2).
// y: [n] f32 read (forward output); dy: [n] f32 read; dx: [n] f32 write; n: element count; cap: cap > 0.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void softcap_bwd_kernel(const float* y, const float* dy, float* dx, int n, float cap) {
    MGT_GRID_STRIDE(i, n) {
        float r = y[i] / cap;
        dx[i] = dy[i] * (1.0f - r * r);
    }
}

// Elementwise product: y = a * b.
// a: [n] f32 read; b: [n] f32 read; y: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void mul_fwd_kernel(const float* a, const float* b, float* y, int n) {
    if ((n & 3) == 0 && mgt_al(a) && mgt_al(b) && mgt_al(y)) {
        MGT_VSTRIDE(i, n >> 2) {
            const float4 u = ((const float4*)a)[i], v = ((const float4*)b)[i];
            ((float4*)y)[i] = make_float4(u.x * v.x, u.y * v.y, u.z * v.z, u.w * v.w);
        }
    } else {
        MGT_GRID_STRIDE(i, n) y[i] = a[i] * b[i];
    }
}

// Elementwise product backward: da = dy * b, db = dy * a.
// a: [n] f32 read; b: [n] f32 read; dy: [n] f32 read; da: [n] f32 write; db: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void mul_bwd_kernel(const float* a, const float* b, const float* dy,
                                          float* da, float* db, int n) {
    if ((n & 3) == 0 && mgt_al(a) && mgt_al(b) && mgt_al(dy) && mgt_al(da) && mgt_al(db)) {
        MGT_VSTRIDE(i, n >> 2) {
            const float4 u = ((const float4*)a)[i], v = ((const float4*)b)[i], d = ((const float4*)dy)[i];
            ((float4*)da)[i] = make_float4(d.x * v.x, d.y * v.y, d.z * v.z, d.w * v.w);
            ((float4*)db)[i] = make_float4(d.x * u.x, d.y * u.y, d.z * u.z, d.w * u.w);
        }
    } else {
        MGT_GRID_STRIDE(i, n) {
            da[i] = dy[i] * b[i];
            db[i] = dy[i] * a[i];
        }
    }
}

// Fills a buffer with a constant: x[i] = value.
// x: [n] f32 write; n: element count; value: fill value.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void fill_kernel(float* x, int n, float value) {
    if ((n & 3) == 0 && mgt_al(x)) {
        MGT_VSTRIDE(i, n >> 2) ((float4*)x)[i] = make_float4(value, value, value, value);
    } else {
        MGT_GRID_STRIDE(i, n) x[i] = value;
    }
}

// Column slice forward: y[r, c] = x[r, start + c].
// x: [rows, xcols] f32 read; y: [rows, len] f32 write; rows: row count; xcols: source row width; start: first column; len: slice width.
// Launch: 1D over rows * len, any grid size, 256 threads per block.
extern "C" __global__ void slice_cols_fwd_kernel(const float* x, float* y, int rows, int xcols, int start, int len) {
    MGT_GRID_STRIDE(i, (size_t)rows * len) {
        size_t r = i / len, c = i % len;
        y[i] = x[r * xcols + start + c];
    }
}

// Column slice backward: dx[r, c] = dy[r, c - start] inside [start, start + len), else 0 (writes every element).
// dy: [rows, len] f32 read; dx: [rows, xcols] f32 write; rows: row count; xcols: destination row width; start: first column; len: slice width.
// Launch: 1D over rows * xcols, any grid size, 256 threads per block.
extern "C" __global__ void slice_cols_bwd_kernel(const float* dy, float* dx, int rows, int xcols, int start, int len) {
    MGT_GRID_STRIDE(i, (size_t)rows * xcols) {
        size_t r = i / xcols;
        int c = (int)(i % xcols);
        dx[i] = (c >= start && c < start + len) ? dy[r * len + (c - start)] : 0.0f;
    }
}

// Per-head slice forward: y[r, h*len + j] = x[r, h*stride + offset + j].
// x: [rows, nheads * stride] f32 read; y: [rows, nheads * len] f32 write; rows: row count; nheads: head count; stride: source head width; offset: first element in a head; len: slice width.
// Launch: 1D over rows * nheads * len, any grid size, 256 threads per block.
extern "C" __global__ void head_slice_fwd_kernel(const float* x, float* y, int rows, int nheads, int stride, int offset, int len) {
    MGT_GRID_STRIDE(i, (size_t)rows * nheads * len) {
        size_t r = i / ((size_t)nheads * len);
        int rem = (int)(i % ((size_t)nheads * len));
        int h = rem / len, j = rem % len;
        y[i] = x[r * nheads * stride + (size_t)h * stride + offset + j];
    }
}

// Per-head slice backward: dx[r, h*stride + c] = dy[r, h*len + c - offset] inside the window, else 0 (writes every element).
// dy: [rows, nheads * len] f32 read; dx: [rows, nheads * stride] f32 write; rows: row count; nheads: head count; stride: destination head width; offset: first element in a head; len: slice width.
// Launch: 1D over rows * nheads * stride, any grid size, 256 threads per block.
extern "C" __global__ void head_slice_bwd_kernel(const float* dy, float* dx, int rows, int nheads, int stride, int offset, int len) {
    MGT_GRID_STRIDE(i, (size_t)rows * nheads * stride) {
        size_t r = i / ((size_t)nheads * stride);
        int rem = (int)(i % ((size_t)nheads * stride));
        int h = rem / stride, c = rem % stride;
        dx[i] = (c >= offset && c < offset + len) ? dy[r * nheads * len + (size_t)h * len + (c - offset)] : 0.0f;
    }
}

// Broadcast bias add in place: y[r, c] += b[c].
// y: [rows, cols] f32 read-modify-write; b: [cols] f32 read; rows: row count; cols: row width.
// Launch: 1D over rows * cols, any grid size, 256 threads per block.
extern "C" __global__ void bias_add_rows_kernel(float* y, const float* b, int rows, int cols) {
    MGT_GRID_STRIDE(i, (size_t)rows * cols) y[i] += b[i % cols];
}

// Column sums (weight and bias gradients, out[j] += sum over rows): the launch gives one thread per column, ceil(cols / 256) blocks
// of 256. When a block has fewer columns than threads (a head-sized norm weight: one block, half of it idle) the spare threads take
// a contiguous slice of a column's rows, and the partial sums are added in slice order (fixed, reproducible).
// j: column; lo, hi: the rows [lo, hi) of this thread; slice, split: its slice and the slice count; active: thread has a column.
struct MgtColSplit {
    int j, lo, hi, slice, split;
    bool active;
};

// Column split of thread tid of block bx (blockDim bdim) over a [rows, cols] matrix.
// Per-thread helper of the block's column sum, no launch geometry of its own.
__device__ __forceinline__ MgtColSplit mgt_colsplit(int rows, int cols, unsigned bx, unsigned tid, unsigned bdim) {
    const int c0 = (int)(bx * bdim), ncols = max(1, min((int)bdim, cols - c0));
    MgtColSplit cs;
    cs.split = (int)bdim / ncols;
    cs.j = c0 + (int)tid % ncols;
    cs.slice = (int)tid / ncols;
    cs.active = cs.slice < cs.split && cs.j < cols;
    const int per = (rows + cs.split - 1) / cs.split;
    cs.lo = min(rows, cs.slice * per);
    cs.hi = min(rows, cs.lo + per);
    return cs;
}

// Adds the partial sums s of the threads sharing a column into out[j], slice 0 first. part: blockDim floats of shared memory.
// Block helper (all threads of the block must call it), no launch geometry of its own.
__device__ __forceinline__ void mgt_colsplit_add(MgtColSplit cs, float s, float* part, unsigned tid, int cols, unsigned bx, unsigned bdim, float* out) {
    part[tid] = s;
    __syncthreads();
    if (!cs.active || cs.slice != 0) return;
    const int ncols = max(1, min((int)bdim, cols - (int)(bx * bdim)));
    float t = part[tid];
    for (int k = 1; k < cs.split; k++) t += part[k * ncols + (int)tid];
    out[cs.j] += t;
}

// Bias gradient: g[c] += sum_r dy[r, c] (accumulates into g).
// dy: [rows, cols] f32 read; g: [cols] f32 read-modify-write; rows: row count; cols: row width.
// Launch: ceil(cols / 256) blocks, 256 threads per block; one thread per column, spare threads split a column's rows (mgt_colsplit).
extern "C" __global__ void colsum_acc_kernel(const float* dy, float* g, int rows, int cols) {
    __shared__ float part[256];
    const MgtColSplit cs = mgt_colsplit(rows, cols, blockIdx.x, threadIdx.x, blockDim.x);
    float s = 0.0f;
    if (cs.active) {
#pragma unroll 8
        for (int r = cs.lo; r < cs.hi; r++) s += dy[(size_t)r * cols + cs.j];
    }
    mgt_colsplit_add(cs, s, part, threadIdx.x, cols, blockIdx.x, blockDim.x, g);
}

// Places a column block into a wider matrix: dst[r, dstOff + c] = src[r, c].
// src: [rows, n] f32 read; dst: [rows, dstCols] f32 write (only columns dstOff..dstOff+n-1); rows: row count; n: block width; dstCols: destination row width; dstOff: first destination column.
// Launch: 1D over rows * n, any grid size, 256 threads per block.
extern "C" __global__ void copy_cols_kernel(const float* src, float* dst, int rows, int n, int dstCols, int dstOff) {
    MGT_GRID_STRIDE(i, (size_t)rows * n) {
        size_t r = i / n;
        int c = (int)(i % n);
        dst[r * dstCols + dstOff + c] = src[i];
    }
}

// Row gather: dst[i, :] = src[idx[i], :].
// src: [*, cols] f32 read; idx: [n] f32 row numbers (exact below 2^24); dst: [n, cols] f32 write; n: gathered row count; cols: row width.
// Launch: 1D over n * cols, any grid size, 256 threads per block.
extern "C" __global__ void gather_rows_kernel(const float* src, const float* idx, float* dst, int n, int cols) {
    MGT_GRID_STRIDE(i, (size_t)n * cols) {
        size_t r = i / cols;
        dst[i] = src[(size_t)idx[r] * cols + (i % cols)];
    }
}

// Row scatter: dst[idx[i], :] = src[i, :].
// src: [n, cols] f32 read; idx: [n] f32 row numbers, must not repeat; dst: [*, cols] f32 write; n: row count; cols: row width.
// Launch: 1D over n * cols, any grid size, 256 threads per block.
extern "C" __global__ void scatter_rows_kernel(const float* src, const float* idx, float* dst, int n, int cols) {
    MGT_GRID_STRIDE(i, (size_t)n * cols) {
        size_t r = i / cols;
        dst[(size_t)idx[r] * cols + (i % cols)] = src[i];
    }
}

// Weighted row scatter-add: dst[idx[i], :] += w[i] * src[i, :].
// src: [n, cols] f32 read; idx: [n] f32 row numbers, must not repeat within one launch (one expert's tokens); w: [n] f32 row weight; dst: [*, cols] f32 read-modify-write; n: row count; cols: row width.
// Launch: 1D over n * cols, any grid size, 256 threads per block.
extern "C" __global__ void scatter_add_rows_scaled_kernel(const float* src, const float* idx, const float* w, float* dst, int n, int cols) {
    MGT_GRID_STRIDE(i, (size_t)n * cols) {
        size_t r = i / cols;
        dst[(size_t)idx[r] * cols + (i % cols)] += w[r] * src[i];
    }
}

// Row dot products: out[r] = sum_c a[r, c] * b[r, c].
// a: [n, cols] f32 read; b: [n, cols] f32 read; out: [n] f32 write; n: row count; cols: row width.
// Launch: 1D over n rows, any grid size, 256 threads per block; one thread per row.
extern "C" __global__ void rowdot_kernel(const float* a, const float* b, float* out, int n, int cols) {
    MGT_GRID_STRIDE(r, (size_t)n) {
        float s = 0.0f;
        for (int c = 0; c < cols; c++) s += a[r * cols + c] * b[r * cols + c];
        out[r] = s;
    }
}

#endif // TRAINING_ELEMENTWISE_HIP
