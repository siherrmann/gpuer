#ifndef SAMPLER_HIP
#define SAMPLER_HIP

// Sampler limits: MAXK candidates per row, MAXT draft slots, META ints per meta row; LIM marks the smallest usable logit, NEG the unused-entry value.
#define MG_SAMPLER_MAXK 256
#define MG_SAMPLER_MAXT 64
#define MG_SAMPLER_META 16
#define MG_SAMPLER_LIM (-3.0e38f)
#define MG_SAMPLER_NEG (-3.4028234e38f)

typedef unsigned long long mg_sampler_u64;

// SplitMix64 finalizer: scrambles z into a well-mixed 64-bit value.
// z: input state.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ mg_sampler_u64 mg_sampler_mix(mg_sampler_u64 z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Counter-based uniform random number in [0,1) with 24 random bits.
// seed: 64-bit seed; key: row rng key; pos: token position; draw: draw index within the position.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_sampler_uniform(mg_sampler_u64 seed, int key, int pos, int draw) {
    mg_sampler_u64 z = mg_sampler_mix(seed ^ (((mg_sampler_u64)(unsigned)key << 32) | (mg_sampler_u64)(unsigned)pos));
    z = mg_sampler_mix(z + (mg_sampler_u64)(unsigned)draw * 0xD1B54A32D192ED03ULL);
    return (float)(unsigned)(z >> 40) * 5.9604644775390625e-8f;
}

// Writes the candidate's logit after repetition/frequency/presence penalties (and temperature when doTemp) to s_l[tid]; MG_SAMPLER_NEG marks unused entries.
// topV: [rows, K] f32 read; topI: [rows, K] i32 read; row: row index; K: candidates per row; tid: candidate index; hist: [histLen] i32 history; histLen: history length; path: [pathLen] i32 accepted tokens; pathLen: path length; rep, freq, pres: penalties; temp: temperature; doTemp: apply temperature; s_l: [256] f32 shared write.
// Launch: called by all 256 threads of the block with tid = thread index.
__device__ __forceinline__ void mg_sampler_prepare(
    const float* topV, const int* topI, int row, int K, int tid,
    const int* hist, int histLen, const int* path, int pathLen,
    float rep, float freq, float pres, float temp, bool doTemp, float* s_l
) {
    float v = MG_SAMPLER_NEG;
    if (tid < K) {
        const int id = topI[(size_t)row * K + tid];
        const float x = topV[(size_t)row * K + tid];
        if (id >= 0 && x == x && x > MG_SAMPLER_LIM) {
            v = x;
            if (rep > 1.0f || freq != 0.0f || pres != 0.0f) {
                int cnt = 0;
                for (int j = 0; j < histLen; j++) cnt += (hist[j] == id);
                for (int j = 0; j < pathLen; j++) cnt += (path[j] == id);
                if (cnt > 0) {
                    if (rep > 1.0f) v = v > 0.0f ? __fdiv_rn(v, rep) : __fmul_rn(v, rep);
                    if (freq != 0.0f || pres != 0.0f) v = __fsub_rn(v, __fadd_rn(__fmul_rn((float)cnt, freq), pres));
                }
            }
            if (doTemp && temp != 1.0f) v = __fmul_rn(v, __fdiv_rn(1.0f, temp));
        }
    }
    s_l[tid] = v;
}

// Candidate position of the largest s_l (first on ties), or -1 when every entry is unused; tree reduction over 256 candidates.
// s_l: [256] f32 shared read; s_rv: [256] f32 shared scratch; s_ri: [256] i32 shared scratch; tid: candidate index.
// Launch: called by all 256 threads of the block; contains block barriers.
__device__ __forceinline__ int mg_sampler_argmax(const float* s_l, float* s_rv, int* s_ri, int tid) {
    __syncthreads();
    s_rv[tid] = s_l[tid];
    s_ri[tid] = tid;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            const float b = s_rv[tid + st], a = s_rv[tid];
            const int ib = s_ri[tid + st], ia = s_ri[tid];
            if (b > a || (b == a && ib < ia)) { s_rv[tid] = b; s_ri[tid] = ib; }
        }
        __syncthreads();
    }
    return s_rv[0] > MG_SAMPLER_LIM ? s_ri[0] : -1;
}

// Device sampler: turns per-row top-K candidates into the tokens of one decode round (penalties, greedy or sampling with top-k/min-p/top-p, draft-tree acceptance, grammar rows).
// topV, topI: [rows, K] f32/i32 candidates, descending, id < 0 or -inf = unused; meta: [n, 16] i32 (0 flags: bit0 skip, bit1 grammar; 1 topK; 2 history length; 3 draft nodes; 4 position; 5 rng key; 8..13 float bits: temperature, topP, minP, repetition, frequency, presence); tree: [n, 2T] i32 node tokens then parent slots; hist: [n, histCap] i32; gScores, gIdx: [n, gWidth] grammar scores / legal ids; out: [n, 2+3T] i32 (accepted count, emitted count, T emitted tokens, T accepted nodes, T per-slot choices); T: slots per sequence; K, histCap, gWidth: strides; seedLo, seedHi: rng seed halves.
// Launch: one block of 256 threads per sequence (grid = n), eager only; rows of sequence s are s*T .. s*T+T-1 (slot 0 = current token, slot i+1 = draft node i).
// Greedy (temperature <= 0): penalised argmax per slot, then the longest confirmed draft path plus the bonus token. Sampling: exact speculative sampling with sequential multi-candidate acceptance (rejected tokens leave the residual). RNG is counter based, u = f(seed, key, pos, draw), independent of launch order.
extern "C" __global__ void sampler_round_kernel(
    const float* topV, const int* topI, const int* meta, const int* tree, const int* hist,
    const float* gScores, const int* gIdx, int* out,
    int T, int K, int histCap, int gWidth, unsigned seedLo, unsigned seedHi
) {
    const int s = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int* mt = meta + s * MG_SAMPLER_META;
    const int flags = mt[0], topK = mt[1], histLen = min(mt[2], histCap), nNodes = min(mt[3], min(T - 1, MG_SAMPLER_MAXT - 1));
    const int pos = mt[4], key = mt[5];
    const float temp = __int_as_float(mt[8]), topP = __int_as_float(mt[9]), minP = __int_as_float(mt[10]);
    const float rep = __int_as_float(mt[11]), freq = __int_as_float(mt[12]), pres = __int_as_float(mt[13]);
    const mg_sampler_u64 seed = ((mg_sampler_u64)seedHi << 32) | (mg_sampler_u64)seedLo;
    const int* trTok = tree + (size_t)s * 2 * T;
    const int* trPar = trTok + T;
    const int* hs = hist + (size_t)s * histCap;
    int* o = out + (size_t)s * (2 + 3 * T);

    __shared__ float s_l[MG_SAMPLER_MAXK], s_sl[MG_SAMPLER_MAXK], s_e[MG_SAMPLER_MAXK], s_p[MG_SAMPLER_MAXK], s_rv[MG_SAMPLER_MAXK];
    __shared__ int s_ri[MG_SAMPLER_MAXK], s_sid[MG_SAMPLER_MAXK];
    __shared__ int s_path[MG_SAMPLER_MAXT], s_acc[MG_SAMPLER_MAXT], s_choice[MG_SAMPLER_MAXT + 1];
    __shared__ int s_ctl[8];
    __shared__ float s_f[4];

    if (flags & 1) {
        if (tid == 0) { o[0] = 0; o[1] = 0; }
        return;
    }
    if (flags & 2) {
        if (tid == 0) {
            int best = 0;
            float bv = 0.0f;
            bool have = false;
            for (int i = 0; i < gWidth; i++) {
                if (gIdx[(size_t)s * gWidth + i] < 0) continue;
                const float v = gScores[(size_t)s * gWidth + i];
                if (!have || v > bv) { best = gIdx[(size_t)s * gWidth + i]; bv = v; have = true; }
            }
            o[0] = 0; o[1] = 1; o[2] = best;
            for (int k = 0; k < T; k++) { o[2 + T + k] = 0; o[2 + 2 * T + k] = best; }
        }
        return;
    }

    if (temp <= 0.0f) {
        // greedy: arg max of every slot with the penalties of the base history
        for (int slot = 0; slot <= nNodes; slot++) {
            mg_sampler_prepare(topV, topI, s * T + slot, K, tid, hs, histLen, s_path, 0, rep, freq, pres, 1.0f, false, s_l);
            const int c = mg_sampler_argmax(s_l, s_rv, s_ri, tid);
            if (tid == 0) s_choice[slot] = c >= 0 ? topI[(size_t)(s * T + slot) * K + c] : 0;
        }
        __syncthreads();
        if (tid == 0) {
            int slot = 0, nAcc = 0, bonus = 0;
            for (;;) {
                const int want = s_choice[slot];
                int next = -1;
                for (int i = 0; i < nNodes; i++) {
                    if (trPar[i] == slot && trTok[i] == want) { next = i; break; }
                }
                if (next < 0 || nAcc >= MG_SAMPLER_MAXT - 1) { bonus = want; break; }
                o[2 + nAcc] = trTok[next];
                o[2 + T + nAcc] = next;
                nAcc++;
                slot = next + 1;
            }
            o[0] = nAcc;
            o[1] = nAcc + 1;
            o[2 + nAcc] = bonus;
            for (int k = 0; k < T; k++) o[2 + 2 * T + k] = s_choice[min(k, nNodes)];
        }
        return;
    }

    // sampling. s_ctl: 0 slot, 1 accepted so far, 2 unused, 3 candidate count, 4 draw index, 5 picked node, 6 bonus
    if (tid == 0) { s_ctl[0] = 0; s_ctl[1] = 0; s_ctl[4] = 0; }
    __syncthreads();
    for (;;) {
        const int slot = s_ctl[0], nAcc = s_ctl[1];
        mg_sampler_prepare(topV, topI, s * T + slot, K, tid, hs, histLen, s_path, nAcc, rep, freq, pres, temp, true, s_l);
        __syncthreads();
        // rank by logit (ties: earlier candidate first)
        {
            const float v = s_l[tid];
            if (v > MG_SAMPLER_LIM) {
                int r = 0;
                for (int j = 0; j < MG_SAMPLER_MAXK; j++) {
                    const float w = s_l[j];
                    if (w > MG_SAMPLER_LIM && (w > v || (w == v && j < tid))) r++;
                }
                s_sl[r] = v;
                s_sid[r] = topI[(size_t)(s * T + slot) * K + tid];
            }
        }
        __syncthreads();
        if (tid == 0) {
            int cnt = 0;
            for (int j = 0; j < MG_SAMPLER_MAXK; j++) cnt += (s_l[j] > MG_SAMPLER_LIM);
            if (topK > 0 && topK < cnt) cnt = topK;
            s_ctl[3] = cnt;
        }
        __syncthreads();
        int m = s_ctl[3];
        if (m > 0) {
            if (tid < m) s_e[tid] = expf(s_sl[tid] - s_sl[0]);
            __syncthreads();
            if (tid == 0) {
                float sum = 0.0f;
                for (int i = 0; i < m; i++) sum += s_e[i];
                s_f[0] = sum > 0.0f ? 1.0f / sum : 1.0f / (float)m;
            }
            __syncthreads();
            if (tid < m) s_p[tid] = s_e[tid] * s_f[0];
            __syncthreads();
            if (tid == 0) {
                int cut = m;
                if (minP > 0.0f) {
                    const float thr = minP * s_p[0];
                    for (int i = 1; i < m; i++) if (s_p[i] < thr) { cut = i; break; }
                }
                const bool useP = topP > 0.0f && topP < 1.0f;
                if (useP) {
                    float cum = 0.0f;
                    const int lim = cut;
                    for (int i = 0; i < lim; i++) {
                        cum += s_p[i];
                        if (cum >= topP) { cut = i + 1; break; }
                    }
                }
                if (cut < m || useP) {
                    float sp = 0.0f;
                    for (int i = 0; i < cut; i++) sp += s_p[i];
                    s_f[1] = sp > 0.0f ? 1.0f / sp : 1.0f;
                } else {
                    s_f[1] = 1.0f;
                }
                s_ctl[3] = cut;
            }
            __syncthreads();
            m = s_ctl[3];
            if (tid < m && s_f[1] != 1.0f) s_p[tid] = s_p[tid] * s_f[1];
            __syncthreads();
        }
        if (tid == 0) {
            int draw = s_ctl[4];
            float tot = 0.0f;
            for (int i = 0; i < m; i++) tot += s_p[i];
            int picked = -1, bonus = 0;
            for (int i = 0; i < nNodes && picked < 0; i++) {
                if (trPar[i] != slot) continue;
                const int x = trTok[i];
                float px = 0.0f;
                for (int j = 0; j < m; j++) if (s_sid[j] == x) px = s_p[j];
                const float u = mg_sampler_uniform(seed, key, pos, draw++);
                if (tot > 0.0f && u < px / tot) { picked = i; break; }
                for (int j = 0; j < m; j++) if (s_sid[j] == x) { tot -= s_p[j]; s_p[j] = 0.0f; }
            }
            if (picked < 0) {
                if (m == 0) {
                    bonus = 0;
                } else if (tot <= 0.0f) {
                    bonus = s_sid[0];
                } else {
                    const float target = mg_sampler_uniform(seed, key, pos, draw++) * tot;
                    float cum = 0.0f;
                    int last = s_sid[0];
                    bool found = false;
                    for (int j = 0; j < m; j++) {
                        if (s_p[j] <= 0.0f) continue;
                        last = s_sid[j];
                        cum += s_p[j];
                        if (target <= cum) { bonus = s_sid[j]; found = true; break; }
                    }
                    if (!found) bonus = last;
                }
            }
            s_ctl[4] = draw;
            s_ctl[5] = picked;
            s_ctl[6] = bonus;
            if (picked >= 0) {
                s_acc[nAcc] = picked;
                s_path[nAcc] = trTok[picked];
                s_ctl[0] = picked + 1;
                s_ctl[1] = nAcc + 1;
            }
        }
        __syncthreads();
        if (s_ctl[5] < 0 || s_ctl[1] >= MG_SAMPLER_MAXT - 1) break;
        __syncthreads();
    }
    if (tid == 0) {
        const int nAcc = s_ctl[1];
        o[0] = nAcc;
        o[1] = nAcc + 1;
        for (int k = 0; k < nAcc; k++) { o[2 + k] = s_path[k]; o[2 + T + k] = s_acc[k]; }
        o[2 + nAcc] = s_ctl[6];
        for (int k = nAcc + 1; k < T; k++) o[2 + k] = 0;
        for (int k = nAcc; k < T; k++) o[2 + T + k] = 0;
        for (int k = 0; k < T; k++) o[2 + 2 * T + k] = o[2 + min(k, nAcc)];
    }
}

#endif // SAMPLER_HIP
