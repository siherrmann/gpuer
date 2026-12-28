# gpuer

[![Go Reference](https://pkg.go.dev/badge/github.com/siherrmann/gpuer.svg)](https://pkg.go.dev/github.com/siherrmann/gpuer)
[![Go Coverage](https://github.com/siherrmann/gpuer/wiki/coverage.svg)](https://raw.githack.com/wiki/siherrmann/gpuer/coverage.html)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/siherrmann/gpuer/blob/main/LICENSE)
[![Lint](https://img.shields.io/github/actions/workflow/status/siherrmann/gpuer/lint.yml?branch=main&label=Lint)](https://github.com/siherrmann/gpuer/actions/workflows/lint.yml)
[![CodeQL](https://img.shields.io/github/actions/workflow/status/siherrmann/gpuer/codeql.yml?branch=main&label=CodeQL)](https://github.com/siherrmann/gpuer/actions/workflows/codeql.yml)
[![Gosec](https://img.shields.io/github/actions/workflow/status/siherrmann/gpuer/gosec.yml?branch=main&label=Gosec)](https://github.com/siherrmann/gpuer/actions/workflows/gosec.yml)
[![Security Policy](https://img.shields.io/badge/Security-Policy-blue.svg)](SECURITY.md)
[![Dependabot](https://img.shields.io/badge/Dependabot-enabled-blue.svg?logo=dependabot)](.github/dependabot.yml)


<p align="center"><img src=".github/assets/gpuer.svg" alt="gpuer" width="320"></p>

A GPU math and inference platform in pure Go, with no cgo, over Metal, CUDA,
ROCm and a portable CPU backend.

---

## 💡 Goal of this package

gpuer runs transformer and diffusion models on the hardware that is there,
including hardware whose memory is smaller than the model. It gives two layers:

- **The kernels, behind one API.** `Gpuer.Driver` allocates device memory,
  moves tensors and launches kernels; `Gpuer.Engine` is the named tensor
  operations — norms, RoPE, attention, quantised GEMV and GEMM, activations,
  elementwise, vision, audio, diffusion, sampling. The same Go calls run on
  Metal, CUDA, ROCm and the CPU, and the CPU backend is the reference the others
  are checked against.
- **A compiled micro-op program.** A program of micro-ops
  (`program.NewProgramBuilder`) is lowered into one command buffer
  (`compile.CompileProgram`) and replayed from a cache (`graph.Graph`), so a
  whole transformer layer or a whole decode loop runs without a host round trip
  per op. [modelrunner](https://github.com/siherrmann/modelrunner) builds its
  model runners on this layer.

Both layers stream weight layers from host memory into device memory on demand,
so a model larger than the device still runs.

- **Pure Go, no cgo.** The vendor libraries are loaded at run time through
  [purego](https://github.com/ebitengine/purego) and raw syscalls, so
  `CGO_ENABLED=0 go build ./...` is the normal build.
- **One clean path.** No setting changes what gpuer computes and no
  environment variable is read; what can be derived is derived.
- **One kernel name per op on every platform**, checked mechanically, so a
  program compiled for one backend runs on the others.

---

## 🏗️ Architecture

```
                         your program / modelrunner
                                     |
                      gpuer  (Gpuer: detect, wire, close)
                                     |
       +-----------------------------+------------------------------+
       |                                                            |
   backend                                                 core/engine
   the contract:                                      the micro-op program:
   GPUDriver, MathEngine,                  program  -> the op vocabulary and
   MemoryManager, Stream,                              the builder
   PlannedCommandBuffer,                   compile  -> ops to kernel commands
   kernel name registry                    graph    -> compile once, replay
       |                                   kvcache  -> the device arena, the
       |                                               cold, pinned and chunked
       |                                               stores
       |                                                            |
       +-----------------------------+------------------------------+
                                     |
                     platform/<vendor>, one per path
         cpu (Go)      metal (darwin)      cuda        rocm
                                        \   gpubase   /
                                      what cuda and rocm share
```

`backend` is the only package the platforms and `core/engine` both depend on; the
dependency runs one way. A kernel is a name in `backend`, an implementation in
every `platform/<vendor>/math`, and a dispatch in `core/engine/compile`. Nothing in
`platform` knows about `core/engine`, and nothing in `core/engine` knows which
vendor it is running on.

The internal concerns live under `core/`, one per package: `core/engine` (the
micro-op VM above) and the model-free primitives the engine and its users need:
`core/agg` (mergeable summaries), `core/field` (neural radiance field training), `core/graph` (CSR graphs, communities),
`core/learn` (adapters, gates), `core/memhead` (memory head), `core/quant`
(quantised blocks), `core/spec` (speculative draft index and tree),
`core/stats`, `core/vec` and `core/fp16`. `storage` (`lsm`, `page`, `seglog`)
stays at the top, next to the contract.

---

## 🛠️ Installation

```shell
go get github.com/siherrmann/gpuer
```

For hardware acceleration the machine needs its vendor library — Metal and MPS
on Apple Silicon, the CUDA driver library on NVIDIA, the HIP runtime on AMD.
`gpuer.New(gpuer.PLATFORM_AUTO)` picks the backend of the machine; on a machine
without any of them it is the CPU backend, which always works.

Make targets:

```shell
make check          # gofmt, vet (also GOOS=linux and GOOS=windows), golangci-lint, go test ./...
make lint           # golangci-lint with .golangci.yml
make vuln           # known vulnerabilities the code reaches
make test           # the suite that needs no GPU, exactly what CI measures
make test-shaders   # kernel correctness on the real GPU of this machine
make bench          # the benchmarks of tests/bench
make fuzz           # every fuzz target for FUZZTIME
make cover          # coverage profile with the per-package breakdown
make example        # runs the getting-started program
```

The rules every change is held to are in [AGENTS.md](AGENTS.md); the device-code
conventions in [platform/CONVENTIONS.md](platform/CONVENTIONS.md). `prek install`
turns on the checks of `.pre-commit-config.yaml` before every commit. A
vulnerability is reported as [SECURITY.md](SECURITY.md) says.

---

## 🚀 Getting started

[example/rmsnorm/main.go](example/rmsnorm/main.go) is the whole program. CI
builds it on every push, so it cannot drift from the API:

```go
g, err := gpuer.New(gpuer.PLATFORM_AUTO)
if err != nil {
	log.Fatalf("gpuer.New: %v", err)
}
defer g.Close()

stream, _ := g.Driver.CreateStream()
defer func() { _ = g.Driver.DestroyStream(stream) }()
ctx := backend.DriverContext{Driver: g.Driver, Stream: stream}

dIn, _ := backend.AllocSlice(g.Driver, []float32{1, 2, 3, 4, 5, 6, 7, 8})
dGamma, _ := backend.AllocSlice(g.Driver, []float32{1, 1, 1, 1, 1, 1, 1, 1})
dOut, _ := g.Driver.Alloc(8 * 4)

// out = in * (1/RMS(in)) * gamma
_ = g.Engine.RMSNorm(ctx, dIn, dGamma, dOut, 1, 8, 1e-5)
_ = g.Driver.SynchronizeDevice()

out := make([]float32, 8)
_ = backend.ReadSlice(g.Driver, dOut, out)
```

```shell
go run ./example/rmsnorm
```

## `New`, `WithQoS`, `Close`

```go
func New(platform Platform, opts ...Option) (*Gpuer, error)
func WithQoS(qos backend.GPUQoS) Option
func (g *Gpuer) Close() error
```

`New` initialises the driver, the math engine and the memory manager of a
platform and returns them in one `*Gpuer`. `PLATFORM_AUTO` is Metal on darwin
and otherwise CUDA, then ROCm, then the CPU backend. A platform whose vendor
library is missing is an error, never a silent fallback — ask for
`PLATFORM_AUTO` if you want the machine's own answer. `Close` releases all
three and can be called twice.

## `program.NewProgramBuilder`

```go
func NewProgramBuilder() *ProgramBuilder
func (b *ProgramBuilder) Build() (*KernelProgram, error)
```

The fluent builder of a micro-op program: `RMSNorm`, `RoPE`, `KVStore`,
`FlashAttention`, `QuantizedGEMV`, `SwiGLU`, `PLEUpdate` and the rest of the
vocabulary in `core/engine/program`. Every method appends one micro-op and returns
the builder.

## `compile.CompileProgram`

```go
func CompileProgram(driver backend.GPUDriver, module backend.Module,
	prog *program.KernelProgram, bufs PlannedBuffers) (*CompiledProgram, error)
```

Lowers a program into one pre-recorded command buffer against the device
buffers it addresses. Replay it with `driver.ExecutePlannedBulk`, and rewrite
the token position between replays with `CompiledProgram.SetTokenPos`, so one
recorded program serves every decode step.

## `graph.NewGraph`

```go
func NewGraph(exec Executor, stream backend.Stream) *Graph
```

Assembles regions of micro-ops, compiles each once and replays it from a cache
keyed by the op sequence, so the same shape never compiles twice. It also plans
where the intermediates live (`Graph.Plan`) and packs the weights into one pool
(`Graph.Weights`).

## `engine.NewVMRunner`

```go
func NewVMRunner(driver backend.GPUDriver, mathEngine backend.MathEngine,
	mem ...*kvcache.MemoryManager) *VMRunner
func (r *VMRunner) ExecutePlanned(ctx backend.DriverContext, prog *program.KernelProgram,
	state program.VMRuntimeState, actPoolFloats int, bufs VMBuffers, totalGroups ...uint32) error
```

The runner around the compile and replay cycle: it owns the device arena, the
layer residency and streaming, and the decode loop. This is what modelrunner
drives.

---

## 🔒 Security model

gpuer is a library in the process of its caller, so its trust boundary is the
device and the files it is pointed at, not the network.

- **Weights and state files are untrusted.** A length, an offset and a count
  read out of a checkpoint or a state file is checked before it is used; the
  block codecs (`core/quant`, `core/agg`, `storage/page`) have fuzz targets that assert
  no input panics and no decode reads outside the buffer it was given.
- **Kernel arguments are checked at compile time.** `core/engine/compile` audits
  every buffer binding against the size of the pool it addresses, so a wrong
  offset fails while the program is being built instead of reading another
  tensor on the device. A pool larger than the size at which a device wraps a
  kernel argument offset is split into chunks (`kvcache.PlanWeightChunks`).
- **Device memory is given back.** The arena is freed on `Close`; the
  file-backed KV pool and the cold store unmap their regions and remove their
  files. A pool the caller reuses across conversations is cleared explicitly
  (`KVFileBacking.Zero`), not implicitly.
- **No shell, no child processes, no network.** The only external process gpuer
  starts is the PyTorch reference container, and only from the tests.
- **`unsafe` and the vendor ABIs.** The vendor symbols are resolved by name when
  the library is loaded and a missing one is an error there, not a crash later.
  The `unsafe` uses are the tensor views over device memory and the structs that
  cross a vendor ABI; each is read and justified where it stands.

---

## Limitations

- **Metal is darwin only**, and a Metal-only capability (the matrix-unit
  attention kernels, the grouped MoE GEMM) is gated by a driver `Caps` method;
  `platform/doc_test.go` names every such gate and the base kernel that covers
  the same work elsewhere.
- **The CPU backend is a reference, not a fast path.** It implements every
  kernel so a program runs anywhere, and it is the oracle the GPU kernels are
  measured against, but it is not tuned for production inference.
- **The quantised formats are llama.cpp's**, plus Prism's pq2_0, in their real
  block layout and dequantised on the device. A format not in
  `backend.QuantType` has to be converted before it is loaded.
- **No activation sparsity.** Every weight row is multiplied for every token;
  layer streaming and pinned rows (`kvcache.PlanResidence`,
  `kvcache.PinnedRows`) decide only where a weight lives. Skipping inactive FFN
  neurons needs predictor weights no supported checkpoint ships. Routed experts
  are a different mechanism and do run: only the chosen experts are dispatched.
- **No scheduler, no server.** gpuer runs what it is given on one device; batching
  policy, request queues and model lifecycle belong to the caller.
- **The hardware suites need the hardware.** `make test` covers everything that
  runs without a GPU; `make test-shaders` and `make bench` need a real device
  and are not run in CI.
