# CPU platform

`modelrunner ... --platform cpu` runs whole models on the CPU: LLMs (verified on
Qwen3.8-27B, a hybrid Gated-DeltaNet + attention model), and the vision /
diffusion programs through the same compile path. GPU platforms never touch this
package; the worker pool below is created lazily on the first parallel CPU op.

## How it works

The CPU "device" is host memory: `DevicePtr` wraps a `[]byte` (`cpu.WrapBytes`
wraps an existing slice, e.g. an mmap'd GGUF, without copying).

Programs execute the same way they do on the GPU platforms. `core/engine/compile`
lowers a `program.KernelProgram` into *named kernel commands* with resolved
buffers and scalar constants; the CPU driver keeps a **kernel registry**
(`cpu.RegisterKernel`), `MathEngine.Module()` is a real module of those kernels,
and `ExecutePlanned*` replays the command buffer by calling them in order
(synchronously, so barriers are implicit). Every op therefore has one
definition -- the compile layer's lowering -- across platforms.

- A kernel with no CPU implementation fails compilation with
  `backend.ErrBatchUnsupported`, so the diffusion/vision eager fallbacks still
  apply. It is never a silent no-op (`DispatchKernel` on an unknown name errors).
- Kernels implement the *whole dispatch* (not one GPU thread); grid/threadgroup
  shape is passed through only where semantics depend on it.
- Compile-layer buffer views are advisory (a batched `[rows x dim]` dispatch can
  bind a `[dim]` view), so kernels read extents from their scalar arguments.

### Files (`math/`)

| Piece | File |
|---|---|
| Worker pool: persistent goroutines, chunked work claimed with one atomic add, caller participates, idle workers spin ~100 us then park; ops never nest | `pool.go` |
| AVX2/FMA/F16C assembly + pure-Go fallbacks (`-tags purego`, non-amd64) | `simd_amd64.s`, `simd.go` |
| Fused quantized matmul | `quantMatMul.go` |
| Float GEMM | `gemmF32.go` |
| Eager ops (norm, softmax, activations, RoPE, top-k, embedding, attention) | `elementwise.go` |
| Kernel registry glue (`kargs`, `regKernel`) | `kernelArgs.go`, `../kernels.go` |
| Kernels: GEMV/GEMM | `kernels_gemv.go` |
| Kernels: attention, RoPE, KV store/convert, QK-norm (incl. tree verification) | `kernels_attention.go`, `kernels_kv.go`, `kernels_tree.go` (KVTreeCompact) |
| Kernels: DeltaNet (conv1d, l2norm, gated delta rule, deinterleave) | `kernels_deltanet.go` |
| Kernels: LM-head sampling, embedding, PLE, top-k | `kernels_sampling.go`, `kernels_embed.go` |
| Kernels: EmbeddingGemma 2 batched path (`eg_*`: packed varlen lookup/RMSNorm/QKV-prep/RoPE/attention (`eg_attn_kernel`)/GEGLU/pool/projection/L2 and the GEMM `eg_gemm_kernel`; fp32 "half" tensors; same names and arguments as the ROCm/CUDA/Metal kernels of `modalities/embed`) | `kernels_embedgemma.go` |
| Kernels: norms, elementwise, tensor ops | `kernels_norm.go`, `kernels_elementwise.go`, `kernels_tensor.go` |
| Kernels: conv/pool/group-norm/CFG (diffusion, vision) | `kernels_diffusion.go` |
| Kernels: the remaining eager-path set (LSTM, STFT, samplers/schedulers, matmul variants, cross/windowed/disentangled attention, vision RoPE, dequantize, speculative-decode helpers) | `kernels_eager.go`, `kernels_eager2.go` |

Every kernel name in `backend/kernelNames.go` and the Metal shaders (119) has a CPU
implementation.

### Quantized matmul

**Single path:** activations stay float32 -- the numerics of the GPU kernels,
which the conformance tests hold to ~1e-5. Each weight row is decoded once by an
AVX2 dequantizer (bit-identical to the pure-Go decoder; Q4_0, Q8_0, Q4_K, Q5_K,
Q6_K) and reduced with a float FMA dot product, four activation rows at a time
(2 weight rows x 4 activation rows per pass for batches). Weight bytes are read
once at quantized size and never materialized beyond one scratch row. Decode is
DRAM-bound, so this is close to the bandwidth limit.

| Weight format | Path |
|---|---|
| Q4_0, Q8_0 | `dequantQ4_0/Q8_0AVX2` + `dotF32x4`/`x2x4` |
| Q4_K, Q5_K, Q6_K | `dequantQ4_K/Q5_K/Q6_KAVX2` + dots |
| FP32 | dot in place, no copy |
| BF16, FP16, unaligned K | Go dequantize one row + dot |

Layouts are real GGUF (`block_q4_0`: element `j` is the low nibble of byte `j`,
element `j+16` the high nibble). The loader requantizes Q4_1 to Q8_0 before any
kernel sees it. Matrix-vector products (M <= 2) use one thread per physical core;
batches use every hardware thread.

## Measured (Ryzen 9 9950X, 32 threads, DDR5, Windows)

**End to end, Qwen3.8-27B Q4_0 (16 GB), CPU platform only, `--temperature 0`:**
fluent output ("...What is the capital of France? The answer is Paris.").

| | |
|---|---|
| Decode | 3.3-3.4 tok/s (278-287 ms/token layers + 18 ms LM head) |
| Prefill, ~450-token prompt | 27.5 tok/s |
| Prefill, ~15-token prompt | 6.8 tok/s (padded into a 64-row tile) |

Other families, same platform, fluent and correct:
Gemma-4-E4B Q4_K_M 15-17 tok/s decode / 43-48 prefill; SmolVLM-256M Q8_0 (LLaMA
family) 186-216 tok/s decode.

**Weight sweep on the real file** (401 matrices, 14.8 GB, `scripts/cpuQwenBench.ps1`):
decode matmuls 249 ms (59 GB/s; measured streaming ceiling on this box 63 GB/s),
prefill matmuls at M=64 27.9 tok/s. The pre-optimization code took ~25 s/token
on the same data.

Other kernels vs the original scalar code: Q6_K LM head 83 -> 16.6 ms, top-k
(K=40, 248k vocab) 4.1 -> 0.10 ms, decode attention at 4096 ctx 27 -> 3.0 ms,
Q4_K GEMV 15.8 -> 51 GB/s, Q5_K GEMV 4 -> 60 GB/s.

## Conformance

```
go test ./platform/cpu/...                          # kernels vs float64/naive references
go test -tags purego ./platform/cpu/math/           # portable fallback path
go test -run xxx -bench . ./platform/cpu/math/      # kernel / DRAM benchmarks (perf_test.go)
scripts/cpuQwenBench.ps1                            # real-weights sweep (needs the Qwen GGUF)
```

`math/legacyRef_test.go` keeps the original scalar implementations of the
rewritten eager ops as the oracle for `elementwise_test.go`.

## Bugs found on the way (pre-existing, fixed)

- `halfToFloat32` decoded subnormal half-floats at half their value. Qwen3.8's
  `ssm_out` (Q5_K) has subnormal block scales, so every DeltaNet layer's output
  projection was wrong until this was fixed (found by diffing per-op checksums
  against ROCm).
- `Dequantize` ignored BF16/FP16; `EmbeddingLookup` ignored quantized tables.
- `GeGLU` used the erf GELU; Metal/torch use the tanh form.
- `QuantizedMatMul` used an interleaved Q4_0 layout that no real GGUF file has.

## Not implemented

- AVX2 only: no AVX-512/VNNI tier (would help prefill), no NEON (ARM runs the
  pure-Go fallbacks).
- Q5_0 / Q2_K / Q3_K / IQ* weights use the slow row-dequant path.
- Weights are copied into Go memory at load (an mmap zero-copy import would
  save a 16 GB copy).
- Multi-sequence batching and streaming/offload were not exercised on this platform.
- Speculative decode runs here: brain-draft (`--speculative brain`) drafting with tree verification. The platform
  implements what the model runner asks the MathEngine for instead of the runner computing on the host: tree-aware KV
  store and decode attention (state[14], `kernels_kv.go`, `kernels_attention.go`) and `KVTreeCompact`
  (`kernels_tree.go`), reported through `Driver.TreeAttention()`. Output is byte-identical to plain decoding on
  Gemma-4-E4B. The gemv_batched_* small-batch GEMV names run the blocked batched matmul
  (`quantSmallMTile` in `math/quantMatMul.go`): each weight row is decoded once and dotted with all M (2..16) rows
  in 2x4 AVX2 register blocks, bit-identical per column for every M. Measured on a Ryzen 9 9950X, Q4_K 20480x2560
  streamed from DRAM: M=1 0.55 ms, M=4 0.56, M=8 0.67, M=16 1.06 ms vs 5.3 ms for 16 single-row products (5x);
  `go test ./math -bench QuantSmallM`.
- Sampling (2026-10-23): the batched decode loop's sampler runs on the MathEngine, not on the host
  (`backend.RoundSampler`): `sampler_round_kernel` / `SampleRound` in `math/kernels_sampler.go` (penalties,
  temperature, top-k / min-p / top-p, exact chain and tree speculative acceptance, grammar arg max; counter-based RNG
  keyed by (seed, sequence, position, draw)). It is the Go twin of `platform/rocm/shaders/sampler.hip` and produces
  bit-identical tokens for the same seed.
- Removed in memory V2 W1/W8 (archived in `_quarantine/archived-V2/W8`): the context-index kernels `ctx_cell_assign`, `kmeans_*`, `trie_*` and `graph_spread`, and the retrieval-memory attention kernels (`mem_*`).
