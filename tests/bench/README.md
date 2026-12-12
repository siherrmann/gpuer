# tests/bench

Benchmarks, performance probes and profilers for the GPU kernels. Nothing here
asserts numerical correctness; kernel-correctness tests (PyTorch reference
tests and oracle tests) live in `../shaders`.

Both packages share their GPU environment through two non-test packages:

- `../internal/harness`: backend selection, device buffer helpers, the PyTorch
  reference runner and the raw ICB harness (`harness.Raw`).
- `../internal/fixtures`: deterministic weight/activation fixtures and block
  builders (Gemma-4-E4B shaped attention/MLP/decode-layer pools, quantised
  weight fillers) used by both the correctness tests and the benchmarks.

## Running

All benchmarks (every `Benchmark*` function; they skip when no GPU backend is
available):

    go test -run xxx -bench . -timeout 600s ./tests/bench/...

One benchmark family, for example the GEMV chains:

    go test -run xxx -bench GEMV -benchtime 1x -timeout 600s ./tests/bench/

Compile and run the one test here, the leak test across driver cycles:

    go test -count=1 -timeout 300s ./tests/bench/

`make bench` and `make test-bench` in the `gpuer` module directory run the
first and the last form.

The backend is the one `gpuer.DetectPlatform` finds; the chained benchmarks
launch one group per device core. `-benchtime` sets how long a sustained run
lasts.

Metal-only benchmarks (`metalOnlyBench_test.go`, build tag `metal || darwin`)
skip themselves on other backends ("PipelineInfo is Metal-only",
"Q4KGEMVLlamaShapeExperiment is Metal-only").

## Files

| File | Contents |
|---|---|
| `metalBench_test.go` | GEMV/GEMM/flash-decode chain benchmarks (`Benchmark_GEMV_*`, `Benchmark_GEMM_*`, `BenchmarkDedicated_GEMV_*`) |
| `metalOnlyBench_test.go` | Metal-only pipeline-info and Llama-shape GEMV benchmarks |
| `dispatchOverhead_bench_test.go` | cost of one small dispatch (`BenchmarkDispatchOverhead_*`) |
| `gemvQ5KDeferred_bench_test.go` | Q5_K GEMV benchmarks |
| `rmsnormIsolated_bench_test.go` | isolated RMSNorm benchmark |
| `flashDecodeBatched_test.go` | `BenchmarkFlashDecodeBatched` |
| `icbAttnblockBench_test.go`, `icbMlpblockBench_test.go` | attention and MLP block: ICB replay vs. VMRunner |
| `icbFullDecodeStep_test.go`, `icbGeneralCompiler_test.go` | full decode step and full layer (`BenchmarkFullDecodeStep*`, `BenchmarkFullLayer*`) |
| `*Perf_bench_test.go`, `hostMapped_bench_test.go`, `icbLaunchCost_bench_test.go` | GEMV, GEMM, host-to-device, embedding lookup and launch cost benchmarks |
| `gpuprofile_bench_test.go`, `clockramp_bench_test.go` | per-stage GPU time (`BenchmarkGPUProfilePerStage`) and GPU clock ramp (`BenchmarkClockRamp`) |
| `driverCycleLeak_test.go` | `TestDriverCycleLeak`, the leak test across driver cycles |

Debug and probe code is tagged `// DEBUG` (see `AGENTS.md`).
