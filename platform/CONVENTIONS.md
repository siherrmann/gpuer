# Kernel conventions

Binding for the device code under `platform/` — `*.metal`, `*.hip`, `*.cu` — and for the Go that
dispatches it. The Go and test rules of [AGENTS.md](../AGENTS.md) hold here unchanged; this file
only adds what device code needs on top of them.

Reference files: `KERNEL_EXAMPLE.metal`, `KERNEL_EXAMPLE.hip`, `KERNEL_EXAMPLE.cu` (the op
`softcap`) and `KERNEL_TEST_EXAMPLE_test.go.txt`.

## Files

- A shader file starts with its include guard and includes, not with a header comment: the package
  documentation lives in the Go `doc.go` of the platform.
- One op is one stem, shared across the backends: `rmsnorm.metal`, `rmsnorm.hip`, `rmsnorm.cu`. A
  file that exists for one backend and not the others is reported, never silently ignored.
- Shader sources live next to their platform (`platform/metal/math/shaders/`,
  `platform/cuda/shaders/`, `platform/rocm/shaders/`).

## Naming

| kind | pattern | example |
|---|---|---|
| scalar device helper | `mg_<op>` | `mg_softcap` |
| loop/body device helper | `mg_<op>_op` | `mg_softcap_op` |
| kernel | `<op>[_<variant>...][_<format>]_kernel` | `softcap_kernel`, `gemv_batched_q4_K_kernel`, `flash_prefill_wmma_h128_sink_q8_0_kernel` |
| command-buffer twin (HIP/CUDA only) | `<kernel>` with `_icb` before `_kernel` | `softcap_icb_kernel` |
| entry helper shared by both (HIP/CUDA) | `mg_<op>_entry` | `mg_rope_pairwise_entry` |
| training helper / kernel | `mgt_<name>` | `mgt_v8f` |
| family prefixes | `mg_packed_*` (packed sequences), `mg_memhead_*` (memory head), `mg_attn_*` (attention helpers), `mg_attn_blk_*` (KV block structs) | `mg_attn_dequant4` |
| macro / constant | `MG_<OP>_<NAME>` | `MG_SOFTCAP_EPS` |
| include guard (HIP/CUDA) | `<STEM>_HIP` / `<STEM>_CU`, closed with `#endif // <GUARD>` | `SOFTCAP_HIP` |
| parameters | camelCase, in the order: input pointers, output pointers, scalars, element count, thread ids | `in, out, capVal, n, id, totalThreads` |
| thread ids | `id` is the global thread index, `totalThreads` the grid width; Metal takes them as `thread_position_in_grid` / `threads_per_grid` | |
| terminology | "threadgroup" in Metal comments, "block" in HIP and CUDA comments | |
| address spaces | Metal `device const T*` / `device T*`; HIP and CUDA `const T*` / `T*`, kernels `extern "C" __global__` | |
| scalar passing | Metal: `constant T&` in both forms. HIP and CUDA: by value in the eager kernel, `const T* p<Name>` dereferenced once in the command-buffer twin | |

A kernel name puts the op first, its variants after it and the format last:

- variants: `batched`, `grouped`, `wmma` (matrix units), `wave`, `sink`, `rsink`, `relb`, `h<N>` (head-width
  class), `d<N>` (head dim), `dev` (positions from the state block),
  `wide` (router for 257 to 512 experts), `situ` (SiTU activation), `plain` (an expert unit without a header, where the
  format has a tiered one), and for the trainer the passes `fwd`, `bwd`,
  `dw`, `dx`;
- formats: `f32`, `f16`, `bf16`, `q4_0`, `q4_1`, `q8_0`, `q4_K`, `q5_K`, `q6_K`, `pq2_0`, `t3_2`, `p5_1`, `fp8b`, `mxfp4` (the weight, KV or
  activation format).

No other kind of suffix or prefix: no `gpu_`, no version numbers, no letter glued to the op (`gemvb`), no format in
front of the op. Two kernels that compute the same thing under the same contract are one kernel.

The command-buffer twin is an entry point of HIP and CUDA only, for a kernel whose scalars
`core/engine/compile` binds as device pointers; Metal binds both forms alike and has no twin. A twin is never a
name in `backend`: the compiler asks the driver for it.

A kernel name is a `backend.KernelName` constant, `KERNEL_` plus the name in upper case without `_kernel`, listed
in `backend.KernelNames`; a rename is applied to every caller — the Go dispatch, `core/engine/compile`, the
command-buffer twin and the other shaders — in the same change.

## Comment on every kernel and device helper

```
// <One-line purpose, ends with a period>.
// <arg>: <shape/type, direction, constraint>; <arg>: ...
// Launch: <dims>, <block/threadgroup size>[; <index meaning>].
```

Three lines; a fourth and further only for an algorithm that is genuinely not obvious, after the
Launch line. The argument line lists every parameter in declaration order. A command-buffer twin
starts with "ICB twin of <eager>." and the note on how it takes its scalars. No `TODO` placeholder,
no banner lines. At most about ten lines per kernel: what the code already says is not repeated.

These comment blocks are the source `backend/kernelNames.go` takes its notes from, so a
wrong first line becomes a wrong note on the constant.

## Layout of a shader file

1. Include guard and `#include "common.<ext>"` (HIP/CUDA), or `#include <metal_stdlib>` and
   `using namespace metal;` (Metal).
2. Macros, then device helpers, then the eager kernel, then the command-buffer twin.
3. A kernel body computes `id` and `total` (HIP/CUDA) or takes them as attributes (Metal) and then
   calls the `mg_<op>_op` helper; the twin calls the same helper. Grid-stride loops guard their
   bounds; a 1D elementwise op needs no separate early-out.

## Wave width

The SIMD width is written as the literal 32 only where it is fixed:

- **CUDA**: fixed at 32 on every NVIDIA GPU, so `warpSize` outside `common.cu` is the literal 32.
- **ROCm/HIP**: the generate line of `platform/rocm/math/math.go` targets both the RDNA lineup
  (wave32) and the CDNA lineup (wave64) in one code object, so lane and wave arithmetic outside
  `common.hip` that must be right on both keeps `warpSize`. That is the literal-32 rule's own
  exception, not a violation of it.
- `common.*` reduction helpers keep `warpSize` for the same reason.

Lane-broadcast reductions (`mg_warp_reduce_sum_all`, `mg_warp_reduce_max_all`, via `__shfl_xor`:
every lane gets the result) are a different primitive from the lane-zero reductions
(`mg_warp_reduce_sum`, `mg_warp_reduce_max`, via `__shfl_down`) and must not be merged into them:
swapping one for the other silently breaks every caller that reads the result off another lane.

## Tests

The tests of the kernels live in `tests/shaders`, grouped by kernel family, and follow
[AGENTS.md](../AGENTS.md): one `Test<Kernel>` per launchable kernel, every case a `t.Run` subtest,
testify only, checked against a Go reference or against PyTorch through `tests/torchref`. Their
layout is `KERNEL_TEST_EXAMPLE_test.go.txt`. A kernel that only exists as a device helper (for
example in `common.*`) is covered through the kernels that call it.

No Python on the host: the PyTorch references run only in the container of `tests/torchref`.
