# Kernel optimisation log

A kernel-by-kernel pass over the Metal shaders (`platform/metal/math/shaders/*.metal`) on an Apple M2, one shader family
at a time. Each section records what was measured, what changed and by how much, and the ideas that were not done
or did not pay off. The "For CUDA / ROCm" lines are starting points for the same pass on the other GPU platforms:
the same kernel has the same name and the same buffer contract there (`platform/cuda/shaders/*.cu`,
`platform/rocm/shaders/*.hip`), so a win that comes from the algorithm (fewer passes, fused stages, better
reuse) usually carries over; one that comes from Apple specifics (simdgroup matrices, threadgroup memory size,
32-wide simdgroups) has to be re-derived for 32-wide warps (CUDA) and 64-wide wavefronts (ROCm/CDNA, 32 on RDNA).

How a change was judged: a short benchmark (`-benchtime 10x`, a few seconds), run before and after in alternating
order (A B A B) because this machine throttles under sustained load; a change that did not show in it was not
kept. Correctness: the family's suite in `tests/shaders` after every kept change; the full `make test-shaders`
at the end.

## Families

<!-- each family appends its section below, in the order they were done -->

### GEMV and GEMM (`quantization.metal`, `matmul.metal`)

Benchmarks: `tests/bench/gemvGemmPerf_bench_test.go` (added for this pass). `BenchmarkGEMVFamily_Chain` is one op = 32
GEMVs over distinct weight regions of a 1 GiB pool (memory bandwidth, not cache) plus one commit and sync, with five
warm-up ops so the GPU clock has left idle; `BenchmarkGEMMFamily_MMA` dispatches `gemm_mma_kernel` the same way.
Shapes are a 2560-wide model's gate/up (N10240_K2560) and down (N2560_K10240). The figures are median ns/op of one
chain from A B A B runs; the existing `BenchmarkMathEngine_QuantizedMatMul` (10 single dispatches) varied by 2x run to
run on this machine and was not usable at `-benchtime 10x`. The machine is an M2 Pro (~200 GB/s peak; Q8_0 GEMV
reaches 160 GB/s, which is the practical ceiling of this access pattern).

| Kernel | Benchmark / shape | Before | After | Change |
|---|---|---|---|---|
| `gemv_batched_bf16_kernel`, `gemv_batched_f16_kernel` | Chain N10240_K2560 M4 / M16 | 54.4 / 212 ms | 16.1 / 34 ms | The column loop ran over a runtime M with `float acc[16]` indexed dynamically: the array lived in memory. Now a template on a compile-time column count (as the quantised batched GEMVs), so a 4-row batch is faster than four single-row GEMVs instead of 1.9x slower. Same per-column summation order, bit-identical to `gemv_bf16_kernel` / `gemv_f16_kernel`. |
| `gemv_batched_f32_kernel` | (correctness) | | | Same template; for `inDim % 4 == 0` it now reads float4 like `gemv_f32_kernel` does, which it did not: an fp32 row was NOT bit-identical alone and in a batch before (checked with a throwaway test, both before and after). |
| all `gemv_batched_*_kernel` | Chain N10240_K2560 M9 | Q4_K 44.7, Q6_K 80.9, Q8_0 41.0, BF16 26.3 ms | 31.7, 60.5, 19.6, 19.9 ms | The column count was rounded up to a power of two, so 9 columns did the ALU work of 16. Now rounded to the next of 1, 2, 3, 4, 6, 8, 12, 16 (M3, M5, M6, M9..M12 gain; M4/M16 unchanged, Q4_K M16 44.7 -> 41.3). |
| `gemv_q6_K_kernel` and the Q6_K batched / fused GEMVs (`mg_gemv_q6_K::apply`) | Chain M1 N10240_K2560 / N2560_K10240 | 6.50 / 5.80 ms (105 / 120 GB/s) | 5.49 / 5.29 ms (125 / 130 GB/s) | The 6-bit value is assembled as an integer (`nibble | hi2 << 4`) and converted once, one dot per group instead of a nibble dot plus a high-bit dot. M4 21.3 -> 16.9, M9 62.0 -> 49.5 ms. Changes the rounding (still exact integer weights times fp32 sums); single-row and batched use the same `apply`, so batch invariance holds (`TestGEMVBatched` bitwise). |
| `gemm_mma_kernel` | MMA N10240_K2560 M512 / M64, Q4_K | 40.4 / 24.5 ms (2.64 TFLOPS) | 36.0 / 21.8 ms (2.99 TFLOPS) | Threadgroup tiles stored as contiguous 8x8 blocks: the K-major weight tile had a 128-byte row stride, so all eight rows of a fragment hit the same banks (8-way conflict on every `simdgroup_load`), and a thread's eight weights / activations are now two 8-byte vector stores instead of eight scattered ones. Weight fragments load transposed. Q6_K 42.0 -> 37.3, BF16 41.2 -> 37.3 ms at M512. New helpers `mg_gemm_store_wtile_blk` / `mg_gemm_*_atile_blk`; `mg_gemm_store_wtile` keeps its K-major layout because `quantization_moe_grouped.metal` uses it. |

Not done / did not pay off:
- `gemm_mma_kernel` is now bound by the MMA phase itself: with staging removed it runs at 3.9 TFLOPS (27.5 of 36 ms),
  with the MMAs removed staging takes 14 ms (Q4_K) and overlaps; barriers alone are 2.8 ms.
  - 32x32 per simdgroup (16 accumulators, 8 loads per 16 MMAs) with the k8 steps split over the 8 simdgroups: no
    faster even without the final reduction, and with it 4x slower (the compiler spilled the accumulators).
  - Double-buffered tiles with one barrier per group: no change.
  - float4 activation loads: no change.
  - fp16 accumulators would raise MMA throughput but lower accuracy; not tried.
- Q4_K GEMV (115 GB/s at N10240_K2560, 132 at N2560_K10240): replacing the dequant math by a trivial expression gives
  155 GB/s, so ALU is ~25% of the time. Converting the masked nibbles to float once in `frag` (exact, bit-identical)
  so the batched GEMV does not convert per column: 1.4-1.7x slower at M >= 4 (register pressure, NR = 2 rows x 32
  floats), unchanged at M = 1. The deferred-shift core is llama.cpp's; nothing cheaper was found without changing the
  dispatch geometry (NR rows per simdgroup is fixed by `MG_GEMV_ROWS_PER_TG` in the shared compiler). At K = 2560 the
  4 block slots per simdgroup see 10 blocks, so a sixth of the lanes idle in the last iteration.
- Q6_K: two ushort loads instead of four byte loads per slice: 3-8% slower.
- Batched GEMV: a uniform runtime `if (m < batchM)` inside the column loop instead of more instantiations: right for
  K-quants but Q8_0 at 16 columns got 17% slower (it broke the interleaving of the column loads).
- The batched quantised GEMVs are ALU bound past M = 4 (Q4_K M16 is 10x M1 for 16x the rows): each column re-runs the
  full dequant FMA chain against the same frag. A Q8-quantised activation (int dot products) would be the way out; it
  changes the numerics and needs a new kernel.
- `gemv_bf16_kernel` / `gemv_f16_kernel` (146 GB/s) read 2-byte scalars per lane; vector loads need 4- or 8-byte
  aligned rows, which the tests deliberately do not give (`FP16GEMV_AlignmentsMatchOracle`, pad 2).
- `matmul.metal` (`gemm_f32_kernel`, `gemm_axpby_kernel`, `gemv_f32_kernel`): fallback / training paths, not on the
  decode or prefill path; left as they are.
- Older inline helpers that no kernel reaches any more (`mg_q4k_gemm_prefill`, `mg_q4k_gemv_batched_ls`,
  `mg_q4k_gemv_nd2*`, `mg_q4k_gemv`, `mg_q6k_gemv`, ...) were not touched; they are dead code worth a separate cleanup.

For CUDA / ROCm:
- Dense batched GEMV: make the column count a compile-time template parameter so the accumulators are registers; check
  for a runtime-indexed accumulator array in every batched kernel (local memory on CUDA, scratch on ROCm).
- Batched GEMV dispatch: round M up to 1, 2, 3, 4, 6, 8, 12, 16 rather than to a power of two.
- Q6_K dot: assemble `(ql nibble) | (qh 2 bits) << 4` as an integer and convert once; one dot per group with the -32
  folded into the activation sum.
- MMA GEMM tiles: store shared-memory tiles so that a fragment load is conflict-free (8x8 blocks of 64 contiguous
  elements here; with `ldmatrix`/WMMA on CUDA the equivalent is a padded or swizzled layout), and write a thread's
  eight consecutive k as one vector store.
- A larger weight tile per threadgroup (128 rows) would halve the activation re-reads (every N-tile re-reads the whole
  fp32 activation tile, ~7x the weight bytes at M512), but the grid is chosen in shared code
  (`ceil(N/64) x ceil(M/64)`), so it was not tried here.

Untested kernels: none in this family without a test; `gemm_mma_kernel`'s TestGemmMMA takes longer than the 600 s
timeout as a whole (its `GEMMQuantFormatsProbe` alone runs ~590 s on CPU oracles), so it was run in four parts.

### Attention and KV cache (`attention.metal`, `attention_sink.metal`, `kv_quant.metal`, `kv_relb.metal`, `qsa.metal`, `kv_cache.metal`; looked at: `attn_mass.metal`, `kv_quant_attn_mass.metal`, `kv_tree.metal`)

Benchmarks: `tests/bench/attentionPerf_bench_test.go` (added for this pass). One op is a chain of dispatches of one
kernel, each over a different KV region (as consecutive layers), closed by one commit and sync, after five warm-up ops;
the grid is the compiler's (`flashDecodeGrid`, `relBiasGrid`, the KV store's). Shapes: a decode step at a 4k context
and a 512-row prefill tile at positions 1024..1535 for Gemma 4 E4B (8 over 2 heads, head dim 256 and 512), Qwen3 (32
over 8, head dim 128), a gqa-8 model (32 over 4, head dim 128: takes the matrix-unit walk) and Inkling 2 Mini (24 over
8, head dim 128, relative bias). Figures are median us per dispatch from A B A B runs. The existing
`BenchmarkFlashDecodeBatched` uses one threadgroup per core instead of the compiler's grid and a KV small enough for
the cache, so it was not used.

| Kernel | Benchmark / shape | Before | After | Change |
|---|---|---|---|---|
| `flash_decode_partial_kernel` (scalar walk, gqa not a multiple of 8 or head dim > 128) | FlashDecodePartial f32 decode h8kv2_hd256 / hd512 / h32kv8_hd128 | 502 / 876 / 660 us | 157 / 315 / 268 us | The walk did one key at a time: a 5-shuffle `simd_sum`, two exps and a rescale per key, and every K/V load sat behind a runtime `if (d4 < hd4)` guard, so no two loads were in flight: a split streamed ~1 GB/s and the step was latency bound (32 GB/s; the time did not change between 8 and 2 query heads, nor when the loads of 8 keys were merely written out in a block). New `mg_fd_walk`: keys in blocks, the lane's float4 slots unrolled to a compile-time count with clamped (branch-free) addresses, the block's partial dots reduced with a reduce-scatter (KB - 1 + log2(32/KB) shuffles for KB keys) that leaves one key per lane group, one exp per lane, one rescale per block. Blocks start at the split's own s0, so a row's result does not depend on the batch (bit-identical alone and in a batch, `RaggedPositionsBitIdenticalToSolo`). |
| same | prefill h8kv2_hd256 / h32kv8_hd128, T512 | 27.9 / 85.4 ms | 11.7 / 32.8 ms | Same change; prefill runs the same walk per (row, head, split). |
| `flash_decode_partial_kernel` (matrix-unit walk `mg_fd_partial_mma`, gqa 8, head dim 128) | decode / prefill h32kv4_hd128 | 357 us / 15.2 ms | 333 us / 13.8 ms | Instantiated for head dim 128 so the 16-fragment loops have no `i < hd8` guard around their loads. |
| `flash_decode_partial_q8_0_kernel` | decode h8kv2_hd256 / hd512 / h32kv8_hd128 / h32kv4_hd128; prefill h8kv2_hd256 | 476 / 808 / 475 / 470 us; 20.9 ms | 146 / 252 / 297 / 296 us; 14.5 ms | Same walk over a quantised-row accessor (`MgFdKVQ`, dequantised per float4). |
| `flash_decode_partial_q4_1_kernel` | same | 480 / 808 / 723 / 726 us; 22.9 ms | 153 / 262 / 322 / 319 us; 16.4 ms | Same. |
| `flash_decode_partial_relb_kernel` (and `_q8_0`, `_q4_1`) | FlashDecodePartialRelB decode h24kv8_hd128 / prefill T512 | 1027 us / 38.6 ms | 680 us / 31.4 ms | Same walk with a key policy that adds the relative bias per lane before the reduction; blocks of 4 keys at head dim 128 (8 keys: prefill 39.6 ms, slower than before, because relBiasGrid runs a simdgroup through all 16 splits of a (row, head) and the prefill is issue bound). |
| `flash_decode_partial_qsa_kernel` (and `_q8_0`, `_q4_1`) | (correctness only) | | | Same walk with a key policy for the QSA group selection; a block with no selected key is skipped whole (`simd_any`) before its loads. Not benchmarked. |
| `flash_decode_merge_kernel`, `_merge_sink_kernel`, `_merge_rsink_kernel` | FlashDecodeMerge decode h8kv2_hd256 / hd512 / h32kv8 (64 dispatches per op) | 39 / 43 / 32 us | 24 / 33 / 21 us | Shared `mg_fd_merge`: lane sp reads split sp's (m, l), so max and weights are two simdgroup reductions; the value pass reads float2 with clamped addresses and drops an empty split by a select instead of a branch around its loads. Prefill T512 hd128 937 -> 840 us; hd256 unchanged (412 us). The decode figures are within ~20% run-to-run noise (each dispatch is a few us next to ~19 us of ICB command cost), the direction was the same in all three pairs. |
| `kv_store_kernel` (multi-row modes) | KVStore f32 prefill h8kv2_hd256 T512 | 463 us | 364 us | `mg_kv_store_rows`: each thread keeps its float4 elements for all rows (later row still wins on a shared slot) and loads two rows before storing them. |

Not done / did not pay off:
- GPU hangs: with 16 float4 loads per lane per block (8 keys at head dim 256, or 8 keys at 512 in the quantised
  kernels) the pipelines dropped to 384 threads per threadgroup and dispatches faulted the GPU
  (`kIOGPUCommandBufferCallbackErrorHang`, "faulted") now and then, on the scalar and the matrix-unit path and in the
  quantised kernels, which have no matrix-unit path. The walk therefore keeps NI * KB = 8 (KB = 8, 4, 2 at head dim 128,
  256, 512; the fp32 kernel stays at its old 512 threads). The quantised partials went from 1024 / 896 to 448 threads;
  no hang was seen there in any run, and production launches 256. `mg_fd_partial_mma`'s comment records the same fault
  for keeping Q resident; a check of `maxTotalThreadsPerThreadgroup` before and after is worth doing for every change in
  this family.
- Blocks of 4 keys at head dim 128 for the plain partial: prefill 32.3 -> 30.2 ms, decode 267 -> 300 us; kept 8.
- Larger blocks for the quantised partials only (8 keys at 256, 4 at 512): slower (and hung, see above).
- Keeping a register budget below 512 hurt the matrix-unit path of the same kernel: an earlier version at 384 threads
  made the gqa-8 prefill 15.2 -> 18.9 ms although its code was unchanged.
- One simdgroup handling all gqa query heads of a KV head (to read K/V once instead of gqa times): measured that
  2 query heads over 2 KV heads take as long as 8 over 2 (500 us both, before), i.e. the old walk was latency bound, not
  bound by the re-reads, and grouping heads would cut the active simdgroups by gqa at decode; not tried.
- Merge with float4 loads: the records are `headDim + 2` floats, so a record's values are only 8-byte aligned.
- `kv_store_q8_0/q4_1_kernel` (83 us for the 512-row tile, a 32-thread threadgroup per (block, row group) walking its
  rows one by one): left; issuing several rows' loads ahead is the same idea as the fp32 store.
- `attn_block_mass*` (`attn_mass.metal`, `kv_quant_attn_mass.metal`), `kv_tree_compact*`, `kv_shift_k_kernel`,
  `cached_self_attention*`, `windowed_attention_kernel`, `cross_attention_kernel`, `write_rows_dev_kernel`: not on the
  LLM decode/prefill path (block-mass statistics, tree compaction, context shift, encoder attention); not changed.

For CUDA / ROCm:
- Split-KV decode partial: process keys in blocks with the per-lane dims unrolled to a compile-time count and no load
  behind a dims guard (clamp the address, zero the query), reduce the block's dot products with a reduce-scatter instead
  of one full warp reduction per key, one exp per lane, rescale once per block. Start blocks at the split's own first
  key to keep batch invariance. Re-derive the block size for 32 (CUDA) and 64 (CDNA) lanes and check register use.
- Matrix-unit decode walk: compile-time fragment count for the common head dim (128).
- Merge: one lane per split for (m, l), warp max / sum, unconditional vectorised value loads with a select for empty
  splits.
- fp32 KV store of a prefill tile: per-thread element ownership across rows (keeps last-writer-wins), several rows'
  loads in flight.
- Shared-code ideas (not done here, the grids are chosen in `core/engine/compile`): the fp32 `kv_store_kernel` runs as
  one threadgroup (`grid 1x1x1`), so a 512-row tile is bound by one core (~8 GB/s here); a grid over row groups (as the
  quantised store has) would spread it. `relBiasGrid` sizes the relative-bias partial by (row, head), not by (row, head,
  split) like `flashDecodeGrid`, so each simdgroup walks 16 splits in a row; the split grid would give 16x the
  simdgroups. At decode the split-KV partial has only B * nHeads * 16 simdgroups (128 for Gemma 4 E4B), one
  threadgroup of 8 per core on 16 of 19 cores: more splits per (row, head) for long contexts would raise occupancy.

Untested kernels: none of the changed kernels lacks a test. `flash_decode_partial_qsa_*` has correctness tests
(`TestFlashDecodePartialQSAParity`) but no benchmark. Tests run: `TestFlashDecode*`, `TestKVStore*`, `TestKVQuant*`,
`TestKVCache`, `TestKVShift*`, `TestKVTree*`, `TestQSA*`, `TestAttnBlockMass*`, `TestFlashPrefillWMMA`, `TestInkling*`,
`TestDecoderLayer`, `TestCachedSelfAttention*`, `TestCrossAttention` (118 s together), plus `go test ./platform/...
./core/...`.

### MoE (`quantization_moe.metal`, `quantization_moe_grouped.metal`)

Benchmarks: `tests/bench/moePerf_bench_test.go` (added for this pass), at the routed-expert shape of
`moeTierPerf_bench_test.go` (hidden 2048, expert intermediate 512, 256 experts, top-8). One op is a chain closed by one
commit and sync after five warm-up ops (`runFamilyChain`): `BenchmarkMoEFamily_Experts/<fmt>/decode` is 32 decode steps
(one token, eight experts, every dispatch its own eight experts so the weights come from memory), `pairs<p>` gives every
expert p pairs (a prefill tile) and dispatches 4 times, in the decode form below the grouped threshold and the grouped
form above it; `BenchmarkMoEFamily_Router` runs the router logits, the top-k route and the combine with the compiler's
launches, 32 dispatches for a decode step and 16 for a 512-row tile. Figures are the mean of the chain over the two A
and two B runs (ms per op; per dispatch where it says so). The existing `BenchmarkMoETierExperts` dispatches once per
op without warm-up. A decode chain carries ~50 us of eager-dispatch cost per dispatch (measured with the kernels
returning at once: 1.6 ms of the 3.8 ms q4_1 gate/up chain), so the decode rows understate the kernel change.

| Kernel | Benchmark / shape | Before | After | Change |
|---|---|---|---|---|
| `moe_gate_up_grouped_q4_1_kernel` (and `_situ_`, same body) | Experts/Q4_1/pairs8, pairs32 gate_up (per dispatch) | 8.4 / 17.8 ms | 6.5 / 15.9 ms | (1) A simdgroup whose pair fragments are all padding past the expert's count skips its MMAs (they were computed and never stored); a pair tile with one pair fragment takes a one-fragment instantiation of the MMA step. (2) 8 x 1 simdgroup blocking (each simdgroup one 8-row weight fragment of both matrices and both pair fragments) instead of 4 x 2, so an expert with <= 8 pairs keeps all 8 simdgroups busy. (3) Tiles stored as 8x8 blocks (`mg_gemm_store_wtile_blk`, weight fragments loaded transposed) like `gemm_mma_kernel`, the next k-step's weights and activations loaded into registers during the MMAs, the pair-list lookup hoisted out of the k loop, the store scratch aliased onto the weight tile: 16 -> 9 KB of threadgroup memory. Same fp16 products, fp32 sums. |
| `moe_down_grouped_q4_1_kernel` | Experts/Q4_1/pairs8, pairs32 down (per dispatch) | 6.9 / 8.0 ms | 4.1 / 6.6 ms | Same changes (keeping the 4 x 2 blocking), 12 -> 6 KB of threadgroup memory. |
| `moe_gate_up_t3_2_kernel`, `moe_down_t3_2_kernel` (decode form) | Experts/T3_2/decode gate_up, down (32 dispatches); pairs4 (per dispatch) | 8.3 / 6.9 ms; 21.5 / 16.2 ms | 3.8 / 4.9 ms; 7.5 / 8.8 ms | `mg_trit_digit` indexed a local `pw[5]` array with a runtime digit (the qh trits), which put the array in thread memory: 3^n now comes from a packed word. Then the lane's 32 trits are packed once per block from a 256-entry byte table (`mg_t3_2_trits`, 5 trits per code byte) and reused by every pair of a chunk; `stage` puts the activations in the same order with float4 loads and keeps their sum, so the dot is `d * (sum(t * y) - sum(y))` with 3 ops per weight. Against the array fix alone the table is 9-20% faster on gate/up and pairs, but ~5% slower on the decode down chain (512-wide down is one block per row, latency bound); kept for the net gain. |
| `moe_gate_up_grouped_t3_2_kernel`, `moe_down_grouped_t3_2_kernel` | Experts/T3_2/pairs8, pairs32 gate_up; down (per dispatch) | 24.4 / 49.3; 14.7 / 15.9 ms | 8.1 / 19.3; 4.8 / 7.3 ms | The weight-tile loader decoded every weight through a branch on its position and the local-array digit; now it packs the chunk's four columns of eight trits from `mg_t3_2_trits` and every thread reads its eight weights with the same branch-free code. Plus the grouped body changes above. Bit-identical weights. |
| `moe_gate_up_grouped_p5_1_kernel`, `moe_down_grouped_p5_1_kernel` | Experts/P5_1/pairs8, pairs32 gate_up; down (per dispatch) | 29.3 / 59.5; 16.8 / 18.1 ms | 8.2 / 19.2; 5.0 / 7.5 ms | Same for the base-5 loader: a 256-entry table of the first three digits of a code byte (`mg_p5_1_digits`) replaces the per-weight digit loop and branches. |
| `moe_router_logits_kernel` | Router/logits T1 (32 dispatches) / T512 (16) | 2.81 / 13.9 ms | 1.20 / 9.2 ms | Full 16-token tiles: each simdgroup takes all experts of the threadgroup for 16 / nSg tokens (4 x 4 at the compiler's 128 threads) instead of one expert for 16 tokens, so a weight float4 serves 4 tokens and an activation float4 4 experts (8 loads instead of 17 per 16 dot products). A single-token tile (decode) takes a one-accumulator loop with four k-steps of loads in flight: ~64 -> ~14 us per dispatch. Same per-lane expression and k order on every path: a token's logits are bit-identical alone and in a batch (checked with a throwaway test, 33 tokens, before and after). |
| `moe_route_kernel`, `moe_route_bias_kernel` | Router/route T512 (16 dispatches) | 5.47 ms | 3.04 ms | Lane k writes slot k (pair-list atomic, pair, id, weight, usage) instead of lane 0 writing all topK slots one after another. Pair lists stay unordered within an expert as before (the atomic order across simdgroups was never fixed). Decode (T1) unchanged. |

Not done / did not pay off:
- q4_1 decode form (`moe_gate_up_q4_1_kernel`, `moe_down_q4_1_kernel`): a decode step already moves its weights at
  ~150 (gate/up) and ~130 GB/s (down) once the dispatch cost is taken out; the 2- and 4-pair chunks are ALU bound in
  the shared `mg_gemv_q4_1` trait (the GEMV section's batched-column finding). Not changed.
- P5_1 decode form with the digit table (`mg_gemv_p5_1` packing the digits once per block like T3_2): 9-15% faster at
  2-4 pairs, but the decode down chain 8% slower in three A B pairs (two dependent loads, byte then table, on a
  latency-bound kernel); reverted, the table is used by the grouped loader only. Packing by ALU instead of the table:
  1.8x slower at 4 pairs (registers).
- T3_2 decode form with all 32 lanes on one block (half a chunk per lane): down 8% faster at 4 pairs, gate/up 12-40%
  slower (the two halves take different code, so a simdgroup runs both); reverted.
- Grouped: skipping padded pair fragments one by one inside the MMA loop (`if (mm >= nf)`): the accumulators left
  registers, down at 32 pairs 3x slower; only whole simdgroups and the one-fragment case are skipped.
- Grouped: two k-steps (64 k) per barrier pair: gate/up unchanged, down 9-22% slower (threadgroup memory doubles).
- Grouped down with 8 x 1 blocking: 1-3% faster, under the bar; kept 4 x 2.
- What bounds the grouped q4_1 kernel now (gate/up at 8 pairs, 25.4 ms per op): barriers and stores alone 5 ms, plus
  weight staging 12 ms, plus MMAs 9 ms, and the three add up rather than overlap. Reading the weights from L1 only (all
  rows of the tile the same row) saves 13%, so the strided 20-byte reads (a 64-row tile touches 64 lines per k-step)
  are not the main cost; the dequantise-and-store per k-step is. A larger k per weight row per stage would need a
  different weight-tile layout than the shared q4_1 loader's.
- `moe_route_kernel` at a 512-row tile (~150 us) is one threadgroup walking the tokens with a 5-level butterfly per
  selected expert; two tokens per simdgroup interleaved would hide the shuffle latency. Not tried.
- `moe_combine_kernel`: bandwidth bound (one read of y per output); not changed.

For CUDA / ROCm:
- Grouped expert GEMM: skip the MMAs of fragments that are all padding past the expert's pair count (whole warps, or a
  separate instantiation for the one-fragment tile; a runtime test inside the unrolled fragment loop spilled here), and
  block the warps so that an expert with few pairs still keeps every warp busy (one row fragment per warp over all pair
  fragments for gate/up). Shared-memory tiles in a conflict-free layout and the next k-step prefetched into registers.
- Ternary / base-5 tier formats: decode digits through a 256-entry byte table (5 trits, or 3 base-5 digits, per code
  byte) and pack a lane's weights once per block so every pair of a chunk reuses them; never index a small local array
  by a runtime digit (local memory on CUDA, scratch on ROCm). Fold the -1 (-2) offset into the activation sum.
- Router logits (exact fp32): block a full token tile as experts x tokens per warp so loads are shared both ways; a
  single-token tile wants several k-steps of loads in flight.
- Top-k route: write the topK slots from topK lanes in parallel rather than serially from one lane.
- Shared-code ideas (not done here: thresholds and grids live in `backend/` and `core/engine/compile/`):
  `MOE_GROUPED_MIN_PAIRS_GATE_UP` / `_DOWN` (4) and `MoETierGroupedMinPairs` were measured against the old grouped
  kernels and should be re-measured: at this shape the q4_1 grouped down at 8 pairs (4.1 ms) now beats the decode form
  at 4 pairs (5.0 ms), while the q4_1 grouped gate/up (6.5 ms, flat up to 16 pairs) still loses to the 4-pair decode
  form (5.7 ms), and the P5_1 grouped forms (8.2 / 5.0 ms) beat the 2-4-pair decode forms (9.7 / 9.8 ms). The router
  logits grid gives a decode step only 64 threadgroups of 4 simdgroups (one expert each): splitting K across simdgroups
  for a single token would give more loads in flight.

Untested kernels: `moe_route_bias_kernel` and `moe_gate_up_situ_q4_1_kernel` (the decode form with SiTU) have no test
in `tests/shaders`; both share their body with tested kernels (`moe_route_kernel`, `moe_gate_up_q4_1_kernel`,
`TestMoEGroupedGateUpSiTUQ41`). Tests run: `TestMoE*` (all of `moe_test.go`, `moe_grouped_test.go`, `moe_tier_test.go`,
65 s), `TestInkling*`, plus `go test ./platform/metal/... ./platform/ ./core/engine/compile/`; the tier tests were
checked to fail on a deliberately wrong T3_2 and P5_1 dot. `maxTotalThreadsPerThreadgroup` after the changes: grouped
832-1024 (launch 256), decode form 384-448 (launch 64), router logits 576 (launch 128, tests 256), route 1024 (256).

### Norm, RoPE, Hadamard (`rmsnorm.metal`, `rope.metal`, `hadamard.metal`)

Benchmarks: `tests/bench/normRopePerf_bench_test.go` (added for this pass; the existing `Benchmark_RMSNorm_hidden2560`
runs through the VM runner and covers one kernel). One op is a chain of dispatches of one kernel, each over its own
activation region, closed by one commit and sync after five warm-up ops; grids and threadgroups are the compiler's
(`compileNorm.go`, `compileRoPE`, `compileHadamard.go`). Shapes: a decode step and a 512-row prefill tile of a
2560-wide model, Qwen3's attention (32 over 8 heads, head dim 128) and Gemma 4's (8 over 2, head dim 256). Figures are
us per dispatch, the A and B runs of the A B A B order (this machine swung up to 1.5x between identical runs here, so
both runs are given). A one-row dispatch costs 13-20 us whatever the kernel does (ICB command cost), so the decode
shapes did not move and are not listed.

| Kernel | Benchmark / shape | Before | After | Change |
|---|---|---|---|---|
| `rope_pairwise_kernel` (multi-row: prefill tile and batched decode) | RoPE prefill neox h32kv8_hd128_T512 / neox h8kv2_hd256_T512 / pairwise h32kv8_hd128_T512 | 629, 625 / 607, 607 / 609, 645 us | 266, 298 / 314, 341 / 250, 314 us | The grid is one thread per (head, pair) (2048 threads for Qwen3, 1024 for Gemma 4) and each thread walked the 512 rows one by one through `mg_rope_*_op`: per row a pow, a sin/cos and four dependent loads and stores, nothing in flight. New `mg_rope_rows_op`: the frequency divisor `pow(theta, 2i / rotDim)` once per item, then 4 rows per step with all their loads issued before the sin/cos and the stores. Same expressions per row, so a row is bit-identical alone and in a batch (checked with a throwaway test, prefill of 11 rows against 11 single rows, both modes, before and after). Batched decode, 16 rows: 65, 41 -> 38, 43 us (noise level). |
| `hadamard_transform_kernel` | Hadamard prefill w4096_b32_T512 (the 4-bit KV rotation) / w2560_b128_T512 / w4096_b1024_T512 | 807, 809 / 217, 351, 370, 343 / 205, 252, 259, 245 us | 453, 462 / 155, 348, 255, 241 / 154, 232, 304, 225 us | The block went through threadgroup memory with one barrier per butterfly stage (log2(block) barriers; at block 32 a 256-thread threadgroup ran 5 barriers for 16 butterflies). New `mg_hadamard_block<N>`: a thread holds block/256 (at least 1) consecutive elements, the stages over those bits run in registers, the next five by `simd_shuffle_xor`, and only blocks wider than 32 x that go through threadgroup memory once (one barrier) for the remaining <= 3 stages in registers. Every stage is the same x + y / x - y of the same pairs in the same order: bit-identical to the old kernel for every block 1..1024, all sign modes, with and without the value-head permutation (throwaway test, 1.6 M outputs). Block 1024 ~8% by median but not consistent. |

Not done / did not pay off:
- `rmsnorm_kernel`, `rmsnorm_add_kernel`, `add_rmsnorm_kernel` at the 512-row tile (150-200 us): a plain float4 copy
  with the same grid (one 256-thread threadgroup per row, 512 threadgroups) takes 108-146 us, so they are at the floor
  of their geometry. Keeping a thread's float4s in registers between the sum of squares and the output pass (one read
  instead of two, all loads in flight, clamped addresses), and additionally loading gamma / the residual before the
  reduction: no change, then 10-30% slower; reverted.
- `qknorm_kernel` at the prefill tile (Gemma 4, 4096 heads of 256, 1024 groups of 32): two heads per step with their
  loads in registers: 144, 129 -> 128, 132 us, no change; reverted. Same copy floor.
- RoPE with 8 rows per step: no clear difference to 4; 16 rows: 1.5-2x slower (registers). Decode RoPE (one row) and
  `rope_neox_kvstore_kernel` are dispatch-cost bound (13-18 us); unchanged.
- Hadamard block 1024: float4 loads in phase 1 need 16-byte aligned rows, which compiled activation offsets do not
  guarantee; a strided phase-1 layout (thread t holds t + 256 j) would coalesce better but runs the stages in a
  different order (not bit-identical); neither tried.
- `layernorm_kernel`, `variancenorm_kernel` (one 32-lane simdgroup per row, three scalar passes), `rmsnorm_grouped_kernel`,
  `rope2d3d_kernel`, the vision / mrope / interleaved RoPE kernels: encoder, vision and TTS paths, not on the LLM
  decode/prefill path; not changed.

For CUDA / ROCm:
- Multi-row RoPE: hoist the frequency divisor out of the row loop and rotate several rows per step with all loads
  issued first; keep the per-row expression (`pos / pow(theta, 2i / rotDim)`, sin, cos) to stay batch invariant.
- Hadamard: butterflies in registers and warp shuffles (`__shfl_xor_sync`; 64-wide on CDNA gives one more shuffle
  stage), shared memory only once for the bits above warp size x elements per thread. Keep stage order ascending for
  bit-identical results.
- Shared-code ideas (not done here, the grids are chosen in `core/engine/compile`): `compileRoPE` launches one thread
  per (head, pair) and every thread walks all rows of a prefill tile; a grid over (item, row group) — CUDA/ROCm already
  get a grid.y via `WideBatchGrid`, Metal does not implement it — would spread the 512 rows over many more threads
  (the kernel would need to read the y position, which `rope_pairwise_kernel` does not do today). `compileHadamard`
  launches a 256-thread threadgroup per (block, row): at block 32 (the 4-bit KV rotation) 7 of 8 simdgroups exit at
  once, 65536 threadgroups for a 512-row tile of 32 heads; a threadgroup of 32 threads per 32-block, or several blocks
  per threadgroup, would cut the launch cost that now dominates (453 us for 16 MB moved). The wide norms are at the
  copy floor of one threadgroup per row; several rows per threadgroup would be the next lever.

Untested kernels: none of the changed kernels lacks a test (`TestRoPEPairwise`, `TestHadamardTransform`), but the GPU
tests of `hadamard_transform_kernel` cover only blocks 256 and 1024; blocks 1-128 (block 32 is the KV rotation) were
checked bit-identical with the throwaway test only. `TestHadamardTransform/HadamardMetalAlgorithm_Transform`'s Go port
`mslHadamard` mirrors the old threadgroup-memory algorithm (it still matches the reference, the kernel's results are
unchanged). Tests run: `TestVarianceNorm|TestResidualRMSNorm|TestQKNorm|TestRMSNorm|TestLayerNorm|TestRoPE|TestRope|
TestHadamard|TestGemma4VisionRoPE|TestMRoPE|TestRmsnorm|TestL2norm|TestGatedRmsnorm` (101 s), `TestAttention`,
`TestHadamardTrainKernel`, `TestHadamardWaveKernel`, plus `go test ./platform/metal/... ./platform/
./core/engine/compile/`. `maxTotalThreadsPerThreadgroup` after the changes: `rope_pairwise_kernel` 1024 (launch 128),
`hadamard_transform_kernel` 1024 (launch 256).

### Elementwise, activation, sampler (`activation.metal`, `elementwise.metal`, `sampler.metal`, the top-K kernels of `nn.metal`; looked at: `act.metal`, `tables.metal`)

Benchmarks: `tests/bench/elementwisePerf_bench_test.go` (added for this pass). One op is a chain of dispatches of one
kernel (for the top-K: stage 1 then stage 2) over distinct memory regions, one commit and sync, five warm-up ops;
grids are the compiler's (`compileElementwise.go`, `compileNorm.go`, `compileTensorOps.go`) and the Metal math engine's
(`GPUTopKBatch`, `SampleRound`). Shapes: Gemma 4 E4B's MLP (10240 wide) at a decode step and a 512-row prefill tile, the
2560-wide residual, Qwen3's 32 x 128 attention width, and the decode step's top-K over a 262144 (Gemma) or 151936 (Qwen)
token vocabulary. Figures are us per rep (one dispatch, or one stage-1 + stage-2 pair), the A and B runs of A B A B.
The top-K kernels live in `nn.metal` but are the sampling path of every decode step (the device sampler reads their
output), so they were done here; only their bodies changed.

| Kernel | Benchmark / shape | Before | After | Change |
|---|---|---|---|---|
| `topk_stage1_kernel` + `topk_stage2_kernel` (and `topk_batch_kernel`, same body) | TopK V262144_K256_B1 / V262144_K256_B4 / V151936_K256_B1 / V151936_K256_B4 | 3459, 3423 / 3997, 4004 / 2632, 2641 / 2774, 2728 us | 133, 158 / 249, 228 / 102, 99 / 132, 111 us | Every rank was one full pass over the chunk plus an 8-barrier tree reduction (K = 256 sequential passes, 3.4 ms of a decode step with sampling on). New `mg_topk_range`: per block of 256 ranks an 8-bit radix select over an order-preserving uint key (4 histogram passes, per-simdgroup threadgroup histograms) finds the K-th largest key, the entries above it and the lowest-position ties at it are gathered (an ordered tile pass only when there are more ties than ranks left), and a rank sort over packed (key, ~position) places them; a one-rank block is a plain simd arg max. K > 256 repeats the block on the masked input. Outputs, -inf masking of winners and the (-inf, -1) empty slots are as before. Plus the Metal stage-1 group count (`topKGroups` in `platform/metal/math/mathSampling.go`) went from cores rounded up to a power of two in [16, 64] to 8 x cores in [16, 128]: stage 1 is bound by the latency of its passes over a chunk, not by bandwidth, and at the new kernel's cost 128 groups beat 16 by 1.3-1.7x for one row (0-25% at 4 rows) while stage 2's larger candidate set (32768) costs less than that. K = 1 (greedy) stays at the launch floor (40-80 us for the pair, noisy either way). Ties: the old reduction tree broke ties between equal logits by thread slot (neither lowest index nor stable across group counts); now it is always lowest index, which is what the CPU twin (`ksTopK`) and the tests' reference already assume (checked with a throwaway test of heavy ties, NaN, -inf, +-0, fewer valid entries than K, K = 1..600: the old kernel failed it, the new one matches a stable host sort). |
| `swiglu_kernel`, `geglu_kernel` | prefill 512 x 10240 | 516, 472 / 416, 425 us | 392, 392 / 392, 382 us | The compiler launches one thread per element (1024-thread groups), but the body stepped in float4, so three quarters of the threads did nothing and a quarter carried all loads. Now a scalar grid-stride loop: one coalesced element per thread. Same expression per element, bit-identical. Decode (10240 elements) at the launch floor, unchanged. |
| `mul_kernel` | prefill 512 x 4096 | 189, 192 us | 166, 166 us | Same float4-on-a-scalar-grid issue; scalar grid-stride now (and no alignment asked of the buffers any more). |
| `softmax_kernel` | 512 rows x 1024 | 129, 112 us | 113, 99 us | The second pass stored exp() to out and the third pass re-read and rescaled it; now the second pass only sums and the third writes exp() * invSum (the same expression evaluated again, so the same values): two reads and one write of the row instead of three reads and two writes. |

Not done / did not pay off:
- Top-K: a lower bound for the K-th key (the smallest of the 256 per-thread maxima) to keep most logits out of the
  histograms and skip the digits common to all candidates: no clear difference (one extra read pass); reverted.
  Aggregating the histogram atomics of a simdgroup by bin (leader loop): slower in stage 1; four loads in flight per
  thread: no change. What bounds stage 1 now is the latency of its 5 passes over a chunk with few threadgroups, not the
  atomics or bandwidth (one pure read pass over 1 MB with 16 threadgroups took ~75 us here).
- `sampler_round_kernel` (24 us greedy, 72-76 us sampling with penalties at K = 256, one dispatch per decode step):
  ~25 us of it is the penalty count (every candidate thread walks the whole history). Staging the history through
  threadgroup memory 256 tokens at a time: no change; reverted. An O(history) form would put the candidate ids in a
  threadgroup hash table and let each thread look up its share of the history. The serial lane-0 loops (softmax sum,
  min-p / top-p cut, the residual draw) must keep their sequential summation order to keep the selected tokens identical,
  so they were left alone.
- `silu_kernel` with four loads per thread in flight: noise; `add_kernel`, `add_scaled_kernel`, `scale_kernel`,
  `silu_kernel` run at 135-160 GB/s of an M2 Pro's ~200, at the copy floor of their grids; unchanged.
  `scale_kernel` stays scalar on purpose (unaligned activation offsets).
- `softmax_causal_kernel` has the same three-pass shape as `softmax_kernel`; not benchmarked, so not changed (the same
  edit applies). Neither softmax is on the LLM decode / prefill path (diffusion, audio, vision).
- `act.metal` (the f16 encoder kernels of the embedding / rerank models) and `tables.metal` (audio front-end tables,
  built once): not on the decode / prefill path; looked at only.

For CUDA / ROCm:
- Top-K: replace the K rounds of block arg max by a radix select (order-preserving uint key; 8-bit digits; shared-memory
  histograms per warp; on CUDA `__match_any_sync` can aggregate same-bin lanes), gather above the threshold plus the
  lowest-position ties, rank-sort the <= 256 survivors per block of ranks. Tie order must be lowest index to stay equal
  to the CPU twin and Metal. Re-measure the stage-1 group count: latency of a few passes per chunk, not bandwidth, sets
  it, so several blocks per SM.
- Elementwise kernels launched with one thread per element must not step in float4 inside (CUDA `swiglu`/`geglu`/`mul`
  share the shape of the grid from `compileElementwise.go`); either scalar per thread or a grid of n / 4.
- Softmax rows: recompute exp in the write pass instead of storing and re-reading it.
- Shared-code ideas (not done here: the grids live in `core/engine/compile`): `compileGLU`, `compileElementwiseMul` and
  `compileScale` launch one thread per element in 1024-thread groups; a grid of n / 4 threads with float4 bodies would
  move fewer instructions but needs 16-byte aligned activation offsets, which `actF` does not guarantee. The CPU and
  GPU top-K group counts (`gpubase` `topKGroups`, 16..64) should follow the Metal re-measurement.

Untested kernels: none of the changed kernels lacks a test (`TestGPUTopKBatchKernel`, `TestGPUTopKStage1Kernel`,
`TestGPUTopKStage2Kernel` with their PyTorch references, `TestSwiGLU`, `TestGeGLU`, `TestElementwiseMul`, `TestSoftmax`),
but the GPU tests use distinct logits, so the tie order, NaN / -inf / +-0 handling and K > 256 with ties were checked
with the throwaway test only. Tests run: the activation, elementwise, act, sampler and sampling suites plus the top-K
tests (`TestGeGLU|TestSwiGLU|TestQuickGELU|TestGELUTanh|TestGELU|TestSiLU|TestReLU|TestSigmoid|TestSoftCap|TestELU|
TestSoftmax|TestRowScale|TestElementwise|TestScale|TestResidualAdd|TestBiasAdd|TestSqrt|TestExp|TestLogEpsilon|TestClamp|
TestSubkernelCombinations|TestAct|TestRopeInvfreq|TestEmbedLookupScaled|TestSegment|TestL2NormRows|TestVarlen|
TestSamplerRound|TestGatherLogits|TestGPUTopK`, 72 s), `TestNewRec`, plus `go test ./platform/metal/... ./platform/`
(`TestTopKGroups` updated to the new group count). `maxTotalThreadsPerThreadgroup` after the changes: top-K kernels
1024 (launch 256), `swiglu`/`geglu`/`mul`/`softmax` 1024 (launch 1024 / 1024 / 1024 / 32).

### DeltaNet, PLE, Inkling, hyperconn, memhead, LSTM (`deltanet.metal`, `ple_gemv.metal`; looked at: `inkling.metal`, `hyperconn.metal`, `memhead.metal`, `lstm.metal`)

Benchmarks: `tests/bench/recurrentPerf_bench_test.go` (added for this pass). One op is a chain of dispatches of one kernel
(for the conv: the compute and history-update pair one `OP_CAUSAL_CONV1D_SILU` compiles to) over distinct memory
regions, one commit and sync, five warm-up ops; grids are the compiler's (`compileRecurrent.go`, `compileL2NormQK`,
`compilePLEUpdate`). Shapes: Qwen3.5's Gated DeltaNet layer (32 value heads over 16 key heads, head dim 128, conv
kernel 4, conv width 8192) at a decode step (B1), a four-sequence decode step (B4) and a 512-row prefill tile (T512),
and Gemma 4 E4B's fp32 per-layer-embedding projection (42 x 256 rows over hidden 2560, 110 MB per dispatch) for 1 and
4 rows. Figures are us per rep, the A and B runs of A B A B. Run the subtests one at a time
(`-bench 'RecurrentFamily_QKPrep/prefill/l2norm'`): run after the heavy delta-rule cases, the light kernels came out
up to 2x slower.

| Kernel | Benchmark / shape | Before | After | Change |
|---|---|---|---|---|
| `gated_delta_rule_kernel` (head dim 128) | GatedDeltaRule prefill_T512 / decode_B1 / decode_B4 | 23135, 22966 / 89.9, 89.5 / 153.0, 152.4 us | 3056, 3059 / 37.6, 37.6 / 122.5, 120.0 us | 7.5x at the prefill tile. A threadgroup walked its rows one at a time, each row two streaming reads and one write of the 64 KB head state plus six barriers. New `mg_gated_delta_rule_chunk<128, C>`: the chunked form of the recurrence (as in FLA's chunked kernels): with G_t the decay product of chunk rows 0..t, kvMem_t = G_t S0^T k_t + sum_{j<t} (G_t/G_j)(k_j.k_t) delta_j, out_t likewise with q_t, S = G_C S0 + sum_j (G_C/G_j) k_j delta_j^T, so the state is read twice and written once per 8 rows. Thread c still owns state column c; the decay-weighted C x C Gram matrices come from the simdgroups once per chunk (float4 per lane plus `simd_sum`), G_t/G_j = exp(sum of log decays) <= 1, 3 barriers per chunk. Padding rows (negative or repeated position) get beta 0 and log decay 0, so they do not touch the state; their outputs follow the old rule. A decode step uses the C = 1 instance (no masked rows). Other head dims keep the per-row path. Not bit-identical to the old kernel (different summation order: decay applied to the sums, k.q no longer a tree): max abs difference 3.4e-5 on outputs of magnitude 12 and 1.6e-7 on the state over 300 rows x 2 sequences with padding; deterministic run to run. |
| `causal_conv1d_silu_kernel` (+ `causal_conv1d_update_history_kernel`) | CausalConv1D prefill_T512 | 443.3, 443.9 us | 354.4, 355.1 us | Kernel size 4 with every tap inside the tile (all but a tile's first three rows): four direct loads and the four products in the same order, no history branch per tap. Bit-identical (throwaway check, 512-row tile and two ragged sequences). Decode (B1, B4) unchanged at the launch floor. |
| `l2norm_qk_kernel` (head dim 128) | QKPrep prefill_T512 (8192 heads) / decode_B4 | 146.8, 158.0 / 16.1, 14.1 us | 96.9, 85.5 / 11.7, 11.3 us | Each 32-lane group walked its 8 rows one at a time (load, reduce, store). Now four rows per step with all sixteen loads per lane issued first; per row the same sums in the same order, bit-identical (throwaway check at 8192 rows). |
| `ple_proj_gemv_kernel` | PLEProj M1 / M4 (42 x 256 x 2560 fp32) | 1175, 1200 us (94, 92 GB/s) / 1456, 1342 us | 648, 652 us (170, 169 GB/s) / 729, 728 us | One float4 of weight per lane in flight per step: now four weight float4s (and the matching activation float4s) loaded before their FMAs. The per-row additions are the same expressions in the same order. Once per Gemma 4 decode step: ~0.5 ms per token. |

Not done / did not pay off:
- `gated_delta_rule_kernel`, state column in registers for the whole tile (`float s[128]` per thread, one read and one
  write per dispatch): prefill 7.4 ms, decode B1 52 us, but the array spilled (dropping the update loop halved the
  time) and `maxTotalThreadsPerThreadgroup` fell to 384, below the 512 threads the contract allows for head dim 512.
  Splitting it into registers plus threadgroup memory: 17.8 ms (96 rows in registers); half of a head's state is
  already the whole 32 KB of threadgroup memory. Loading the next row's inputs one row ahead: no change.
- Chunk size: C = 4 3.06 ms, C = 8 2.95, C = 12 3.36 (max threads 512), C = 16 3.74 (max threads 448, below the
  contract's 512). Unrolling the state passes by 8 instead of 4: slower, max threads 448. At C = 8 the tile splits into
  the Gram matrices ~0.3 ms, the read pass ~1.0, the update pass ~0.6, and staging, the triangular solve and the
  barriers ~0.9 ms. Decode B1 is at 38 us against the ~15 us launch floor: 32 threadgroups each move their 64 KB state
  through memory three times.
- The next lever for the chunked form: the two state passes are a 128 x 128 x 2C and a 128 x C x 128 matrix product per
  chunk, a fit for `simdgroup_float8x8` (fp32, so the accuracy holds); it needs the state ownership changed from a
  column per thread to 8 x 8 tiles per simdgroup. Not tried.
- `deinterleave_qkv_kernel`: 219 us for the 512-row tile is 153 GB/s, the copy floor; `deinterleave_halves_kernel`,
  `causal_conv1d_update_history_kernel` and `ple_finish_kernel` (once per decode step) are at the launch floor; unchanged.
  The conv at the prefill tile is 355 us against that 219 us floor: every input is read by four threads (its four
  taps) through the cache. Skipping the `r / rowsPerSeq` division for a single sequence: no change.
- `inkling.metal`, `hyperconn.metal`, `memhead.metal`, `lstm.metal`: model-specific (Inkling 2, hyper-connections,
  the memory head, the TTS / tagger LSTM), looked at only. Candidates if one of them shows in a profile:
  `inkling_depth_mix_kernel` runs one threadgroup reduction (two barriers) per (query, state) pair, up to 4 x 8, and
  keeps `w[]`/`inv[]` indexed by the runtime state count (stack memory); one pass computing all states' dots per query
  would cut that to one reduction per query. `memhead_mix_kernel` walks the vocabulary three times with a `tanh` per
  element each time; an online max / sum would drop a pass (different rounding). `inkling_short_conv_kernel` has the
  same per-tap branches the causal conv had.

For CUDA / ROCm:
- Gated delta rule: use the chunked form (C = 8 here; re-measure, 32-wide warps vs 64-wide wavefronts change the Gram
  step) for multi-row tiles: per chunk one pass for S0^T k_t and S0^T q_t, a per-column triangular solve with the
  decay-weighted Gram matrices from shared memory, one update pass. Padding rows as beta = 0, log decay = 0. On CUDA /
  ROCm the two state passes map to tensor-core / MFMA fp32 (tf32 would cost accuracy) GEMMs. Check that the register
  footprint keeps the launch size (head dim threads) allowed.
- `l2norm_qk`: several rows per warp step with the loads first; `ple_proj_gemv`: several weight vectors per lane in
  flight; causal conv: a branch-free path for taps inside the tile.
- Shared-code ideas (not done: the grids live in `core/engine/compile`): `compileGatedDeltaRule` launches
  batchB x numVHeads threadgroups, 32 at a Qwen3.5 decode step or prefill tile, far fewer than the GPU has cores x
  occupancy. The value columns of a head are independent once the chunk's Gram matrices are known, so a grid of
  (head, column block), e.g. 4 threadgroups of 32 columns per head, would give 4x the parallelism (each recomputes the
  small Gram matrices, or a separate pass stores them). `compileL2NormQK` caps the grid at 1024 groups of 32 threads;
  one group per row up to a larger cap would need no loop at all.

Untested kernels: none of the changed kernels lacks a test (`TestGatedDeltaRule`, `TestCausalConv1DSiLU`,
`TestCausalConv1DUpdateHistory`, `TestL2NormQK`, `TestPLEUpdate`, `TestPLEUpdateBatched`), but `TestL2NormQK` never takes the
new four-row loop (its head dim 128 cases have at most 112 rows for 1024 groups; the grid-stride cases are head dim 16
and 32), so that path was checked bit-identical with the throwaway test only, as was the conv fast path on a ragged
two-sequence tile; the chunked delta rule's padding and chunk boundaries are covered by the suite's 64-row and
9 + 55-row padded cases. Tests run: `TestCausalConv1D|TestGatedDeltaRule|TestDeinterleave|TestL2NormQK|TestRMSNormGated|
TestL2norm|TestPLE|TestMemHead|TestHyperConn|TestInkling|TestCausalConv1dTrain|TestDelta|TestLSTMStep|TestBiLSTMPacked`
(77 s, no skips except `TestDeltaFwdW128Kernel` / `TestDeltaBwdW128Kernel`, which are ROCm-only by design), plus
`go test ./platform/metal/...`. `maxTotalThreadsPerThreadgroup` after the changes: `gated_delta_rule_kernel` 576
(was 1024; launch head dim, 128 for Qwen3.5, at most 512 by contract), `ple_proj_gemv_kernel` 768 (launch 256),
`causal_conv1d_silu_kernel`, `l2norm_qk_kernel` 1024 (launch 256 / 32).

### nn and packed (`nn.metal` without the top-K kernels, `packed.metal`)

Benchmarks: `tests/bench/nnPackedPerf_bench_test.go` (added for this pass). The packed kernels are the GLiNER / DeBERTa
encoder path of the extraction and ranking models and are launched eagerly by the Metal math engine (`mathPacked.go`),
so one op there is a chain of eager calls (`GemmBiasAct`, `DisentangledAttentionPacked`, ...) over distinct memory
regions, encoded into the stream's command buffer and closed by one commit and sync, after five warm-up ops (`runEager`);
the conv1d benches do the same through `Conv1D` / `ConvTranspose1D`, and `transpose_permute_kernel` runs as an ICB chain
with `compileTransposePermute`'s launch. Shapes: a DeBERTa-v3-base encoder (hidden 768, 12 heads of 64, FFN 3072, 256
position buckets over 512 relative positions) over four packed sequences of 128 tokens, a T5 relative-bias encoder of the
same width, GLiNER's word BiLSTM (hidden 384 per direction, four sequences of 128 words), Mimi / SEANet audio-codec
convolutions and two diffusion-UNet permutes. Figures are us (ms where it says so) per rep, the A and B runs of A B A B.
Inventory: nothing in this family is on the LLM decode / prefill path on Metal. `ple_update_batched_kernel` is the
fallback of `compilePLEUpdate` when the driver has neither `PLEProjGEMV` nor `PLEProjWMMA` (Metal has both), `slice` /
`transpose_permute` / `conv2d` / `groupnorm` / `pool2d` / `conv_transpose2d` / `nearest_upsample2d` / `cfg_*` /
`euler_*` / `concat_dual_emb` are the diffusion and tensor-op opcodes, `conv1d` / `conv_transpose1d` / `stft` the audio
models, `depthwise_conv2d` / `idefics3_merge` vision, `gather_logits` an eager sampling helper.

| Kernel | Benchmark / shape | Before | After | Change |
|---|---|---|---|---|
| `packed_bilstm_kernel` | BiLSTM bilstm_S4x128_H384 | 87.3, 87.4 ms | 11.20, 11.21 ms | 7.8x. Every step a thread walked its gate rows over k with one weight load in flight and, per weight, up to eight threadgroup loads behind a runtime `s < S` guard. New `mg_bilstm_rows<NS>`: the sequence count is a template parameter (a `switch` on S picks it, 1..8), eight weight loads are issued before their FMAs, and for H % 4 == 0 the hidden states are read as float4 from threadgroup memory. Per sequence the same products are added in the same k order (same sums). Weight streaming alone (FMAs removed) takes 9.5 ms of it: what is left is the per-step read of W_hh^T (2.4 MB) by one core per (sequence group, direction). |
| `packed_deb_attn_wave_kernel` | Attention deberta_T512_h12_hd64 (both positional terms) | 11258, 11270 | 2539, 2512 | A lane per key ran its three dot products (q.k, q.pos_key, k.pos_query) over its own row one scalar load at a time. Now float4 rows with four partial sums (`mg_packed_dot`, `mg_packed_dot_dev`) when hd and hidden are multiples of 4 and K / PK / PQ are 16-byte aligned (checked in the kernel, uniform per dispatch); the scalar loops stay for everything else. Different summation order inside a dot (float rounding). |
| `packed_relbias_attn_wave_kernel` | Attention relbias_T512_h12_hd64 | 1748, 1746 | 1067, 1066 | Same float4 q.k. |
| `packed_gemm_f16_kernel` | Gemm up_M512_K768_N3072 (GELU) / down_M512_K3072_N768 / proj_M512_K768_N768 / proj_M64_K768_N768 | 1651, 1660 / 1905, 1927 / 479, 475 / 211, 206 | 816, 811 / 859, 876 / 249, 268 / 148, 115 | The 64 x 64 tile ran as 4 x 4 scalar outputs per thread with two threadgroup loads per FMA pair (1.5 TFLOPS). Now on the fp32 simdgroup matrices: eight simdgroups of 32 x 16 (4 x 2 fragments), the k step of 16 staged as contiguous 8 x 8 blocks (conflict-free fragment loads, W fragments loaded transposed), a thread staging a float4 of A and a half4 of W when K % 4 == 0 and the rows are aligned (element-wise with bound checks otherwise), the output tile through threadgroup memory (aliased onto the staging tiles, 16 KB) for bias, activation and coalesced stores. fp32 products and sums (A is not staged as fp16, so the direct-kernel tests' 2e-3 bound holds). 3.0 TFLOPS at the FFN shapes. |
| `conv1d_kernel`, `conv_transpose1d_kernel` | Conv1D conv_C512_K3_T1000 / conv_C64_K7_T24000 / convT_C512to256_K8_S4_T250 | 5987, 5988 / 3971, 3935 / 6582, 6520 | 5022, 5032 / 3766, 3781 / 5261, 5247 | The channel walk had one input / weight pair in flight; now eight pairs loaded before their FMAs, added in the same channel order (same sums). |
| `transpose_permute_kernel` | TransposePermute nchw_to_nhwc_2x320x64x64 / heads_1x4096x8x40 | 289.0, 287.7 / 152.3, 152.7 | 214.0, 214.3 / 94.5, 92.3 | The coordinates went through a runtime-indexed `int coords[4]` (thread memory). Now one loop of compile-time length 4 with the `d < ndims` guard inside, the offset accumulated directly; same integer arithmetic. |

Not done / did not pay off:
- `packed_bilstm_kernel` with 1024 threads per threadgroup: the pipeline's `maxTotalThreadsPerThreadgroup` is 768 after the
  change (1024 before), so the launch stays at 512 (768: 5% faster, not worth sitting at the limit).
- `packed_deb_attn_wave_kernel`, the probability-weighted V sum with four keys per step and clamped columns instead of the
  per-lane `lane + 32u < hd` guard: 2.59 -> 2.97 ms, slower; reverted. The V sum keeps its loop.
- `packed_gemm_f16_kernel`: prefetching the next k step into registers during the MMAs: 5-10% slower; a k step of 32 per
  barrier pair (32 KB staging): 4-10% slower at 512 rows; both reverted. The M = 64 shape runs 12 threadgroups (one per
  64 columns), so it is bound by the grid, not the tile.
- `packed_span_hidden_kernel` with float4 rows: no clear difference (~180 us for 19 MB written, near the copy floor);
  reverted.
- `packed_span_nms_kernel`, `packed_threshold_compact_kernel`: one dispatch per document, not benchmarked. The compaction
  scans with a Hillis-Steele loop of 20 barriers per 1024 elements; `simd_prefix_exclusive_sum` plus one per-simdgroup pass
  would need 2-3. Not changed.
- `conv2d_kernel` (then output-channel tiled; since rewritten, see "conv2d_kernel: implicit GEMM" below), `depthwise_conv2d_kernel`, `conv_transpose2d_kernel`,
  `pool2d_kernel`, `groupnorm_kernel`, `batchnorm1d_kernel`, `stft_kernel` (three transcendentals per sample and bin;
  a recurrence would change the rounding), `idefics3_merge_kernel`, `concat` / `slice` / `nearest_upsample2d` / `cfg_*` /
  `euler_*` / `concat_dual_emb` / `gather_logits` (copy or elementwise shapes) and `ple_update_batched_kernel` (not reached
  on Metal): looked at, not changed.
- conv1d is still load bound (two loads per FMA, ~0.3 TFLOPS at 512 channels): each thread owns one output, so a weight
  is loaded by all 32 lanes of a simdgroup and an input by the 8 simdgroups of a threadgroup. Register blocking over
  several output channels per thread (as `conv2d_kernel` does) needs a different grid than `Conv1D` launches.

For CUDA / ROCm:
- BiLSTM recurrence: make the sequences-per-block count a compile-time parameter (template + switch) so the accumulators
  are registers, issue several W_hh^T loads ahead of their FMAs, vector reads of the hidden state from shared memory.
  The step is then bound by one SM streaming W_hh^T; a grid over (sequence group, direction) cannot use more SMs per step.
- Packed attention with a lane per key: vector loads of the key / positional rows (check alignment at run time, keep a
  scalar fallback); on CUDA, `ldg.128` per lane.
- Packed GEMM: use the tensor cores with fp32 accumulation (tf32 would lose the direct kernel's accuracy bound; fp16 A
  would too), stage shared tiles conflict-free, vector loads of A (float4) and W (half4).
- conv1d / conv_transpose1d: several channel pairs in flight per thread; `transpose_permute`: no runtime-indexed local
  coordinate array.
- Shared-code ideas (not done here: the Metal launches are in `mathVision.go` / `mathPacked.go` and the grids were kept):
  `Conv1D` launches one thread per output (32 time steps x 8 channels per threadgroup); a launch with several output
  channels per thread would cut the loads per FMA. `GemmBiasAct` at a few rows (M = 64) runs one threadgroup per 64
  columns; a split over K or a 32-row tile would fill more cores.

Untested kernels: the changed kernels have tests (`TestPackedBilstm`, `TestBiLSTMPacked`, `TestPackedDebAttnWave`,
`TestPackedDebAttnTiled`, `TestPackedRelBiasAttnWave`, `TestPackedGemmF16`, `TestConv1D`, `TestConvTranspose1D`,
`TestTransposePermute`, `TestTensorOps`), but some paths are not reached by them:
- `packed_bilstm_kernel` with several real sequences in one threadgroup: every test case has one sequence (nSeq = 1), so
  the per-sequence length checks of `mg_bilstm_rows` with S > 1 valid sequences are not exercised. Shape that reaches
  it: `BiLSTMPacked` with nSeq = 4, word lengths {5, 9, 3, 7}, H = 64 (S = 8, template 8) and H = 384 (S = 3, template 3).
- the scalar fallbacks of the packed attention kernels: all test head dims are multiples of 4 on aligned buffers, so
  `mg_packed_dot` / `mg_packed_dot_dev` take the float4 path. `DisentangledAttentionPacked` with head dim 6 (or 30)
  reaches the scalar path; for `RelBiasAttentionPacked` (head dim a multiple of 32) only a K pointer offset by 4 bytes
  would.
Tests run: `TestPacked|TestBiLSTMPacked|TestLSTM|TestCFG|TestConv|TestDepthwise|TestDiffusionOps|TestTensorOps|TestSlice|
TestPool2D|TestTransposePermute|TestConcat|TestNearest|TestEuler|TestComputeEuler|TestSTFT|TestGPUTopK|TestPLEUpdate|
TestGatherLogits|TestGroupNorm|TestBatchNorm` (108 s; skips only `TorchConv2DWMMA` and `TestSTFTCustomWindowKernel`,
capability skips that were there before), plus `go test ./platform/metal/... ./platform/`. `maxTotalThreadsPerThreadgroup`
after the changes: `packed_bilstm_kernel` 768 (was 1024; launch 512), `packed_gemm_f16_kernel`,
`packed_deb_attn_wave_kernel`, `packed_relbias_attn_wave_kernel`, `conv1d_kernel`, `conv_transpose1d_kernel`,
`transpose_permute_kernel` 1024 (launch 256 / 128 / 128 / 256 / 256 / 256).

### Training (`platform/metal/math/training/*.metal`: `training_flash`, `training_deltanet`, `training_gemm2`, `training_loss`, `training_norm`, `training_elementwise`, `common`; looked at: `training_lora`, `training_rope`, `training_optim`, `training_moe`, `training_attention_gemm`)

Benchmarks: `tests/bench/trainingPerf_bench_test.go` (added for this pass), one `BenchmarkTrainingFamily_<group>` per
group (Gemm2, Flash, Norm, Loss, Optim, Pointwise, LoRA, DeltaNet, Operands) with the shapes of a LoRA fine-tuning step
of a 2560-wide model at T = 2048 (hidden 2560, intermediate 10240, vocab 262144; flash h128 nH32/nKV8 and h256 nH8/nKV2;
DeltaNet d128, 32 value heads, checkpoint every 16). Each op is a chain of `reps` dispatches over distinct buffers, the
grids are the trainer's (modelrunner `core/training`). Figures are per call (us/rep or ms), median of A B A B runs at
`-benchtime 10x`, M2 Pro.

| Kernel | Benchmark / shape | Before | After | Change |
|---|---|---|---|---|
| `flash_attention_fwd_h*_kernel` | Flash fwd h128 / h256 | 26.2 / 15.6 ms | 23.1 / 12.9 ms | Transposed formulation S^T = K Q^T, O^T = V^T P^T: K and V^T fragments are contiguous half2 loads instead of two scalar loads from different rows (gathers were the main cost); per-lane query column statistics (`mgt_fl_colmax` / `mgt_fl_colsum`). Key block 8 fragments. |
| `flash_attention_bwd_dq_h*_kernel` | Flash dq h128 / h256 | 53.5 / 31.8 ms | 40.5 / 23.7 ms | Fully transposed: S^T and dP^T from K / V rows, dQ^T accumulated from the transposed, zero padded `Kt` the trainer already passes (half2 loads). Key block 4 fragments. |
| `flash_attention_bwd_dkv_h64/h128_kernel`, `_dv/_dk_h256/h512_kernel` | Flash dkv h128 / h256 (dv + dk) | 73 / 112 ms | 49.6 / 49.1 ms | The Q^T and dO^T fragments of S^T and dP^T read the transposed copies `Qt` / `dOt` (previously unused on Metal) as half2 instead of gathering from Q / dO. |
| `causal_conv1d_fwd_kernel`, `causal_conv1d_bwd_dx_kernel` | DeltaNet conv T2048 C8192 K4 | 8.1 / 12.8 ms | 2.4 / 7.2 ms | The grid-stride loop divided the 64-bit flat index by C per element (an emulated 64-bit division); now one 32-bit division per thread and the (t, c) pair stepped incrementally (`MGT_CONV_GRID_STRIDE`). |
| `dequantize_to_bf16_kernel` | Operands Q4_K N10240_K2560 | 2236 us | 1303 us | Each thread decodes 8 consecutive weights: the K-quant and Q8_0 formats decode the block scale / min once per 8 (`mgt_dq8`, same per-element arithmetic, bit-identical), two 8-byte stores instead of eight 2-byte ones, 32-bit division for the row. |
| `ce_rows_kernel` | Loss R64 V262144 cap 0 / cap 30 | 1980 / 2368 us | 1631 / 1834 us | Max, argmax and sum of exp fused into one read of the logits (online softmax per thread, rescaled on a new max); lowest-index tie rule kept. 3 passes over the row become 2. |
| `rmsnorm_dw_kernel` | Norm R2048 D2560 | 822 us | 389 us | Row loop unrolled by 8 (independent loads in flight; one thread per column is under-occupied at 10 threadgroups). |
| `gated_rmsnorm_dw_kernel` | Norm G65536 D128 | 37.3 ms | 18.5 ms | A head-sized weight (128 columns) ran on half of one threadgroup: the spare threads now take a contiguous slice of a column's rows and the partial sums are added in fixed slice order (`mgt_colsplit` / `mgt_colsplit_add` in `common.metal`, same launch). |
| `colsum_acc_kernel` | Norm R2048 C2560 | 738 us | 227 us | Same column split plus the row loop unrolled by 8. |

Not done / did not pay off:
- `gemm2_*` (nt / nn / tn) already run at ~3.6 TFLOPS (29.6 ms per 2048 x 10240 x 2560 call); left alone.
- Flash: fully unrolled fragment loops (h128 -2%, h256 +23% from register pressure), specialising on `hd == HD`, 16
  queries per pass (2.5x slower, spills), j-outer / t-inner loop order (2x slower), keeping the Q^T fragment in registers,
  two accumulation chains for S: all slower or no gain. Staging K / V tiles in threadgroup memory was not tried.
  `dv_h256` and `dk_h256` each recompute S and dP; merging them needs one kernel per head class with a different
  dispatch, and `dkv h256` has only 64 threadgroups (nKV = 2) which leaves cores idle: both are grid changes in the
  trainer, recorded, not done.
- DeltaNet recurrence (`delta_rule_fwd/bwd_d128_kernel`, 32 / 249 ms per layer): latency bound on the per-thread state
  `S[128]` in private memory (the two S loops are 90% of the fwd). Unrolling S into registers (2.6x slower), float4
  restructuring, prefetching the next k / v (~3%, inconsistent), a butterfly transpose-reduce in bwd (+6%): reverted. A
  chunked (WY / UT) formulation with MMA would be the real fix; it changes the grid.
- `causal_conv1d_bwd_dw_kernel` (8.9 ms): unrolling the time loop gave nothing.
- 32-bit index division in `cast_f32_bf16_2d_kernel`, `cast_f32_bf16_p3_kernel`, `gemm_splitk_reduce_kernel` and the
  rope kernels: inside the noise (rope, cast_2d) and reverted; a packed 8-byte store in `cast_f32_bf16_2d`: no change.
- `lora_t_*` / `lora_dt_*` skinny products (17 GB/s): the X and W fragment loads are half the time each, but software
  pipelining the next k step and `unroll_count(4)` were both inside the noise. A layout with W transposed (r-major
  fragments) would make the W loads contiguous; that is a contract change.
- `adamw_kernel` (145 GB/s), `glu_*` and `cast_f32_bf16_kernel` (155 GB/s) are at the bandwidth ceiling; `sumsq`,
  `rope`, MoE and `attention_gemm` were looked at, no cheap gain found.

For CUDA / ROCm:
- Flash forward and backward: use the transposed formulation (S^T = K Q^T) and the transposed `Kt` / `Qt` / `dOt` copies
  so every MMA operand is a contiguous pair, instead of two scalar loads from different rows per lane.
- Avoid a 64-bit division per element in grid-stride loops (conv, casts, index kernels): divide once per thread and step.
- `gated_rmsnorm_dw` / `colsum_acc` / `rmsnorm_dw`: split a column's rows over the idle threads of a threadgroup when
  there are fewer columns than threads; unroll the row loop.
- `ce_rows`: fuse max, argmax and sum of exp into one pass.
- `dequantize_to_bf16`: decode the shared block scale once per 8 elements, vector stores.

Untested kernels: the changed kernels have tests (`TestAttnFlash*`, `TestCausalConv1dTrain*`, `TestDequantBf16Kernel`,
`TestCeRowsKernel`, `TestRmsnormDwKernel`, `TestGatedRmsnormDwKernel`, `TestColsumAccKernel`), but some paths are not
reached by them:
- `dequantize_to_bf16_kernel` with Q4_K, Q5_K and Q6_K: `trQuantFormats` lists only Q4_0, Q8_0 and Q4_1, so the
  specialised K-quant decodes of `mgt_dq8` are not exercised. Checked with a throwaway test (24 random blocks, bitwise
  equal to the per-element `mgt_dq1` path taken at cols = 4; grid 2 for many iterations per thread). Shape that reaches
  it: rows 3, cols 512 for Q4_K (12), Q5_K (13), Q6_K (14). Also no test has cols % 8 != 0, so the per-element
  fallback of a group that straddles a row end is reached only at cols < 8.
- `causal_conv1d_fwd_kernel` / `_bwd_dx_kernel` with more than one grid-stride iteration per thread: the tests launch
  a full grid. Checked with a throwaway test at grid 3 x 256 on T300 C7 and T129 C13 (the c carry is exercised). Shape
  that reaches it: T 300, C 7, K 4 with grid {3, 1, 1}.
Tests run: all 101 test functions of `tests/shaders/training_*_test.go` (non-flash 6 s, `Flash` 72 s; the only skips are
the ROCm-specific `TestDeltaFwdW128Kernel`, `TestDeltaBwdW128Kernel`, `TestWmmaPeakKernel`, `TestMoeTr{Gateup,Down}*`,
`TestHadamardWaveKernel` and inference attention capability skips, all pre-existing), plus `go test ./platform/metal/...`.
`maxTotalThreadsPerThreadgroup` after the changes: flash fwd / dq 640, dkv h64 / h128 576, dv h256 896, dk h256 640,
dv h512 832, dk h512 640 (launch 128); conv fwd / dx, `dequantize_to_bf16_kernel`, `ce_rows_kernel`, `rmsnorm_dw_kernel`,
`gated_rmsnorm_dw_kernel`, `colsum_acc_kernel` 1024 (launch 256).

### Follow-up: thresholds re-measured against the optimised kernels

`BenchmarkMoEFamily_Experts` now times both expert forms at 1, 2, 3, 4, 5, 8, 16 and 32 pairs per expert (the
single-dispatch `BenchmarkMoETierExperts` it replaces swung too much at `-benchtime 10x`). The crossovers moved:
`MOE_GROUPED_MIN_PAIRS_GATE_UP` 4 -> 5, `MOE_GROUPED_MIN_PAIRS_DOWN` 4 -> 3, `MoETierGroupedMinPairs` P5_1 gate/up and
down 5 -> 2; T3_2 stays at 5 (gate/up) and 2 (down). The tables are in `backend/kernelNamesMoEGrouped.go`.

For CUDA / ROCm: these constants live in `backend` and every platform reads them, but they were measured on Metal
only. Run the same benchmark there after the ROCm pass and check that the crossovers hold.

### conv2d_kernel: implicit GEMM on the simdgroup matrices

Benchmark: `BenchmarkNNFamily_Conv2D` (`tests/bench/nnPackedPerf_bench_test.go`), the math engine's eager launch at the
SDXL UNet / VAE shapes, `-benchtime 3x`, GFLOPS (2 x multiply-adds).

| Kernel | Shape | Before | After | Change |
|---|---|---|---|---|
| `conv2d_kernel` | unet 3x3 2560->1280 32x32 / 3x3 320 64x64 / 3x3 320 128x128 / 3x3 s2 320 128->64 / 1x1 2560->1280 32x32 / vae 3x3 128 256x256 | 396 / 425 / 434 / 407 / 426 / 435 | 1417 / 1360 / 1404 / 1342 / 1301 / 1390 | A thread owned 8 output channels of one pixel (scalar FMAs, every weight loaded by each pixel's thread). Now `mg_conv2d_mma`: the same grid and threadgroup (8 x 8 pixels by 4 slots of 8 channels), computed as out[oc, pixel] = W[oc, k] x im2col[k, pixel] on the fp32 simdgroup matrices, k = (ic, kh, kw) in the weight's own order, 8 k per step: weights staged as contiguous row pieces, the input gathered on the fly with the (ic, kh, kw) of each k row walked by increments (no division per step), the next step loaded into registers during the MMAs, accumulators started from the bias, fragments stored straight to device memory (edge fragments through an 8x8 scratch). A slot group that spans two batch items stages each item's input in its own pass. fp32 products and sums; float64-oracle tests unchanged at 1e-4. |

Not done / did not pay off:
- Reduction steps of 16 or 32 k (more MMAs per barrier): 16 equal, 32 8-15% slower (registers / threadgroup memory
  cut occupancy). Double-buffered tiles (one barrier per step): 5% slower. 2 x 2 fragment blocking per simdgroup
  (fewer threadgroup loads): 12% slower.
- The tap-major reduction order (one tap, 16 input channels per step) read each weight cache line for ~2 values per
  tap: 20% slower than the weight's own k order.
- Ceiling of this structure, measured with the device loads replaced by constants: ~2.1 TFLOPS. What is left is the
  input gather; staging a whole input patch per channel block and reusing it across the taps would cut it 9x for a 3x3
  conv, but its threadgroup memory grows with kernel size and stride (up to 15 each in `Conv2DPack`), so not done.

The compiler bounds each command: `compileConv2D` splits a convolution over `CONV_2_D_COMMAND_FLOPS` (2^35, ~25 ms
here) into commands over output-channel ranges and batch items (`conv2DParts`), bit-identical to one dispatch
(`TestConv2D/ICBConv2D_SplitMatchesUnsplit`).

### groupnorm_kernel: a strided write and a 1024-thread threadgroup

Benchmark: `BenchmarkNNFamily_GroupNorm` (`tests/bench/nnPackedPerf_bench_test.go`), the math engine's eager launch at
the SDXL VAE decoder's 32-group norms and the UNet's largest, `-benchtime 3x`, time of one dispatch (GB/s counts one
read and one write of the tensor).

| Kernel | Shape | Before | After | Change |
|---|---|---|---|---|
| `groupnorm_kernel` | vae 128 1024x1024 / vae 256 512x512 / vae 512 256x256 / unet 320 128x128 | 529 / 265 / 133 / 20.6 ms | 11.4 / 6.1 / 3.0 / 0.53 ms | The statistics passes were strided over the threadgroup, but the normalize loop was not: every one of the 256 threads wrote the whole group, 256 identical writes per element (2 GB/s). Now the threads stride it too (19.7 / 10.1 / 5.0 / 0.96 ms at 256 threads), and the threadgroup is `backend.GroupNormThreads` = 1024 wide on every platform and in the compiled command: one threadgroup per (group, batch) is only 32 threadgroups for an image norm, and 1024 threads each is what keeps the memory system busy with so few (~93 GB/s counted, ~186 GB/s of real traffic for three reads and one write: the M2 Pro's bandwidth). Results unchanged against PyTorch at 3e-5; the dead single-thread `mg_group_norm` overload is gone. |

In the SDXL run at 1024 x 1024 (one command per command buffer, GPU windows read from the timestamps) the longest
groupnorm command is now 11.1 ms, down from 526 ms. The longest command of the run is a `conv2d_kernel` at 37.6 ms: the
VAE's 128 -> 3 output conv at 1024 x 1024, 7 GFLOP, under `CONV_2_D_COMMAND_FLOPS` so not split, whose 3 output
channels fill 3 of the 32 channel slots of a `conv2d_kernel` threadgroup, so it runs at ~190 GFLOPS.

Not done: a dispatch still grows with the image, 45 ms at a 2048 x 2048 VAE norm. A range of groups per command does not
bound it: one group alone in a dispatch runs 4.3 ms per 4M floats (one threadgroup, ~16 GB/s), so the floor of such a
split is still linear in the pixels and the commands lose the concurrency of the groups. A bound for any size needs the
spatially tiled two-kernel form (per-tile partial statistics into a scratch, then a wide normalize), a new kernel
contract on every platform; at SDXL's 1024 x 1024 the single dispatch is well inside the ~25 ms budget of
`CONV_2_D_COMMAND_FLOPS`.

## ROCm and CUDA: the Metal pass carried over

The optimisations above, ported to `platform/rocm/shaders/*.hip` and `platform/cuda/shaders/*.cu` so the three
platforms compute every kernel the same way. Measured on an AMD RX 9070 XT (RDNA4, gfx1201, wave32, Windows, HIP 7.2).
The CUDA sources are the line-for-line twin of the HIP ones (`__shfl_xor_sync` for `__shfl_xor`, component-wise float4
arithmetic) and were compiled for syntax only: no NVIDIA device was at hand, so their numbers are still to be taken.

How a change was judged, as on Metal: the bench binary built against the original kernels and against the new ones,
run base, new, base, new (`-benchtime 10x`, `30x` for the noisy ones) and averaged; a change that did not show was
not kept. Kernels this pass did not touch moved by up to +-10 % between runs (`scale_kernel`, `cast_2d`), which is the
noise floor of the table below. Correctness: the family's suite in `tests/shaders` after every change, the full suite at
the end (the torch references run through the `tests/torchref` image).

| Family | Kernel | What changed | Speed-up (base / new) |
|---|---|---|---|
| Attention | `flash_decode_partial*` | the walk `mg_fd_walk`: a reduce-scatter of the score dot over the 32 lanes instead of a full butterfly per key, as `mg_fd_walk` on Metal; relb and QSA use the same walk | decode f32 3.2-5.7x, q8_0 2.5-2.9x, q4_1 2.1-2.6x; prefill 1.35-1.8x; relb 2.2x / 1.5x |
| Attention | `flash_decode_merge*` | `mg_fd_merge`: lane sp reads split sp's (m, l), two group reductions instead of a serial pass, float2 value slots; empty splits skipped with their reads | decode 2.3-8.9x; prefill hd256 1.3-1.5x, hd128 1.07x |
| KV cache | `kv_store_kernel` (multi-row) | `mg_kv_store_rows`: two rows' loads ahead of their stores, one offset computation per row | f32 1.26x, q8_0 1.16x |
| Elementwise | `swiglu`, `geglu`, `gelu` | one element per thread with a scalar stride (no per-element 64-bit index split) | 1.16-1.28x |
| Elementwise | `softmax_kernel` | exp recomputed in the write pass instead of a second read of a stored row | 1.02x |
| Norm | `rope_*` | `mg_rope_rows_op`: the frequency divisor once per (head, pair), four rows per step with all their loads issued first | prefill 2.6-3.2x, batched 2.1x, decode equal |
| Norm | `hadamard_*` | `mg_hadamard_block<N>`: the butterfly in registers and lane shuffles, no shared-memory round trip per stage | decode 1.1-1.2x, prefill 1.4-1.75x |
| GEMV | `gemv_*q6_K*`, batched | Q6_K assembled in integers; batched M rounded to 1, 2, 3, 4, 6, 8, 12, 16 so a tile never pays for 16 columns | Q6_K M4 1.35x, M9 1.15x; Q8_0 / Q4_0 M9 1.15-1.2x; M1 equal |
| MoE | `moe_route_kernel` | lane k writes slot k (no serial gather by lane 0) | T512 1.15x |
| MoE | `moe_router_logits_kernel` | 16-token tiles over 4 or 8 groups (`mg_moe_router_logits_tile`), float4 dot, unrolled single-token decode | T1 2.2x, T512 2.2x |
| MoE | `moe_*_t3_2_kernel` | the five trits of a code byte packed once per block (constant multipliers, no table), activations staged in code-byte order with their sum, so the dot is `d * (sum(t * y) - sum(y))` | decode 1.05-1.23x, pairs1 1.1x, pairs32 1.1-1.3x, pairs2-4 0.85-0.9x (see below) |
| DeltaNet | `gated_delta_rule_kernel` | the chunked form of Metal (`mg_gated_delta_rule_chunk<128, 8>`): eight rows per pass of the state; the old r128 path spilled 376 VGPRs to 900 B of scratch per lane, the new one holds 176 with none | decode B1 3.2x, B4 1.7x, prefill T512 3.6x |
| DeltaNet | `causal_conv1d_silu_kernel`, `l2norm_qk_kernel` | K = 4 fast path in the tile; headDim 128 four rows per step with the loads first | conv prefill 1.25x; l2norm prefill 2x, decode 1.4x |
| Sampling | top-K (`nn`) | radix select instead of K passes of a block argmax | K256: 10.5-15x; K1 0.94-0.97x (one extra histogram pass) |
| nn | `conv1d_kernel`, `conv_transpose1d_kernel` | eight (channel, tap) pairs in flight, same channel order | 2.0-2.3x, transposed 1.6x |
| nn | `transpose_permute_kernel` | the permutation as int4 with a compile-time loop (no runtime-indexed array in scratch) | heads 1.47x, nchw 1.03x |
| packed | `packed_bilstm*` | `mg_bilstm_rows<NS>`: the S sequences of a step share every weight load, float4 rows when H % 4 == 0 | 7.1x |
| packed | `packed_deb_attn_wave_kernel` | any head dim up to 128 (masked lanes), not only multiples of 32 | heads 6 and 30 now run the wave kernel (they were refused) |
| PLE | `ple_gemv*` | four float4 in flight per lane | M4 1.13x, M1 equal |
| Training | `rmsnorm_dw`, `gated_rmsnorm_dw`, `colsum_acc` | `mgt_colsplit`: the rows split over the block's 256 threads per column group, one shared-memory reduction | rmsnorm_dw 3.65x, gated 1.7x, colsum 6.8x |
| Training | `dequantize_to_bf16_kernel` | `mgt_dq8`: the block scale of eight weights decoded once (Q4_K, Q5_K, Q6_K, Q8_0) | Q4_K 2.8x |
| Training | `ce_rows_kernel` (CUDA) | the online-softmax form HIP already had: max, argmax and sum in one pass, no gradient pass on a forward-only call | not measured (CUDA) |

Not done / did not pay off on RDNA4:
- `__launch_bounds__(64)` on the MoE expert GEMVs (they launch 64 threads but are compiled for 1024, so the
  compiler caps them at 192 VGPRs and T3_2 / P5_1 spill): with 256 VGPRs the compiler unrolls further and the q4_1
  and P5_1 kernels spill more than before (q4_1 gate/up 4 -> 70, P5_1 down 12 -> 230). Not kept.
- T3_2 trits from a 256-entry `__constant__` table as on Metal: a divergent load per byte, pairs2-4 0.58-0.7x. The
  constant-multiplier form above is what is kept; its pairs2-4 loss (0.85-0.9x) comes from the MROWS = 2 / 4
  instantiations of `mg_moe_chunk_op`, whose stages the compiler hoists (gate/up spills ~200 VGPRs, the original ~130).
  Staging the activations with scalar loads instead of float4 changed nothing.
- A grid stride with row and column stepped by addition in the training causal conv (no 64-bit division per element):
  fwd 1.04x, bwd_dx 0.93x. Not kept.

Contract and test changes that came with the port:
- `packed_deb_attn_wave_kernel` serves head dims 1 to 128 on every platform (`gpubase` refused those not a multiple
  of 32, so `TestPackedDebAttnWave/Head6` and `Head30` failed on ROCm before).
- `tests/bench`: `BenchmarkSamplingFamily_TopK` and `_SamplerRound` ran `topk_stage1/2` and `sampler_round` from an
  ICB with device-pointer scalars. None of the three has an `_icb` twin, so on ROCm the eager kernel read the pointers
  as its vocabulary size, faulted out of bounds and reset the driver. They now go through the math engine
  (`GPUTopKBatch`, `SampleRound`).
- `kv_store_kernel` reads only the rows it stores. `TestKVCache/ICBCompiler_KVChunksAvoidBigOffset` left `state[3]`
  (activeBatch) uninitialised, so a row count from leftover memory drove reads past `k` (HIP fault 719). The test
  zeroes its state now.
- The grouped q4_1 MoE kernels are Metal-only (`platform/doc_test.go`); their tests in `tests/shaders` now skip with
  the missing `MoEGroupedQ41` / `MoEGroupedTier` capability named instead of failing with "kernel not found".
- `tests/torchref/Dockerfile` was ignored by the `.gitignore` whitelist and so never committed; it is back and
  whitelisted.
