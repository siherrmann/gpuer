# Rules for agents working on gpuer

These rules apply to every change. Check new and changed code against them before finishing.
They are the project's form of the general Go project rules; where this file is silent, those apply.

## Code

- As simple as possible, simplify before adding. One clean path: no fallbacks, no migration paths,
  no backwards compatibility (not in production yet), no feature flags, no env switches that change
  behaviour, no debug leftovers.
- Structure and README follow [queuer](https://github.com/siherrmann/queuer). Go best practices,
  utmost security. Mirror existing patterns.
- Several paths of one functionality (the GPU backends, the kernel registries, the storage layers)
  get an interface with one implementation per path.
- Errors wrapped with `%w`, checked with `errors.Is` / `errors.As`; `context.Context` first and
  passed on; every goroutine has an owner and an end; no locks held across a device call.
- Doc comment on every exported and every non obvious unexported identifier, starting with the name.
  Package doc on every package. Comments say why, not what, and are true.

## Layout

gpuer is a library whose packages are its public API: the sibling module
[modelrunner](https://github.com/siherrmann/modelrunner) imports nearly all of them, so an import
path is part of the contract: renaming or moving a package is a change of the public API and
changes its users too. The layout follows [miner](https://github.com/siherrmann/miner)'s: a root
facade, the contract, the storage layers, and every internal concern as one package under `core/`.

- root package `gpuer`: the `Gpuer` facade, `gpuer<Concern>.go` per concern
  (`gpuerPlatform.go`, `gpuerMetal_darwin.go` with its `_other.go` stub). Platform detection and
  the wiring of driver, math engine and memory manager, nothing else.
- `backend/`: the contract every platform implements — driver, math engine, memory manager, stream,
  program and kernel name registries (`kernelNames*.go`). The model package of this project: types,
  kernel names, layout constants, no platform code.
- `platform/<vendor>/`: one implementation per path — `cpu`, `metal`, `cuda`, `rocm`, each with its
  `math/` subpackage (the kernel dispatch and its shaders) and `gpubase/` for what the accelerator
  backends share. `platform` itself holds only the parity tests across them.
- `storage/`: the storage layers, one per package (`lsm`, `page`, `seglog`).
- `core/`: the internal concerns, one per package:
  - `engine`: the micro-op VM — `compile/` (micro-ops to an ICB program), `program/` (the program
    builder and its blocks), `graph/` (planned graph execution), `kvcache/` (hot, cold and chunked
    KV storage).
  - the model-free primitives: `agg` (mergeable aggregates), `field` (neural radiance field training), `graph` (CSR graphs, communities), `learn`
    (adapters, gates), `memhead` (memory head state), `quant` (quantised blocks), `spec`
    (speculative draft index and tree), `stats` (quality gate statistics), `vec`, `fp16`.
- `depguard/`: the one test that keeps the dependency direction (gpuer never imports a sibling module).
- `example/`: compiled by CI, the shortest working program.
- a `cmd/` under a package (`storage/page/cmd/*`): measurement programs a developer runs by hand against a
  real drive or a multi-gigabyte file, not library code. Compiled by CI, no tests; what measures the library itself is a `Benchmark` in the package instead.
- `tests/`: the hardware suites, see below.
- No `helper`, `util`, `common` package: a function lives next to its callers.
- Platform specific code lives in `*_darwin.go`, `*_linux.go`, `*_windows.go` with an `*_other.go`
  stub, so every package compiles everywhere. Stubs have no tests.

## Kernels

- A kernel name is a `backend.KernelName` constant in `backend/kernelNames.go` with a doc comment,
  listed in `backend.KernelNames`, named `<op>[_<variant>...][_<format>]_kernel` as
  [platform/CONVENTIONS.md](platform/CONVENTIONS.md) defines, and defined by every platform. A
  platform that deliberately does not define one is listed in `platform/doc_test.go` with the
  driver `Caps` method that gates it and the base kernel that covers the same work.
- Go names a kernel through its `backend.KERNEL_*` constant; a name that depends on a head class, weight or KV
  format comes from its family helper in `backend/kernelNames.go` (`FlashPrefillWMMAKernel`,
  `KVStoreQuantKernel`, `FlashDecodePartialQuantKernel`, ...), never from strings joined at the call site. A test
  may spell the name of a kernel it dispatches directly. The `_icb` twin is the one name spelled outside
  `backend`, and only where it is resolved: `resolveICBKernel` in `core/engine/compile`, the gpubase loader, the
  CUDA driver's `Caps` probes and the test harness that mirrors the compiler.
- A variant (`wmma`, `wave`, `grouped`, a head class) is chosen in one place: the platform's math engine method,
  by the driver `Caps` method that gates it or by whether the kernel is loaded, and otherwise the method takes the
  base kernel every platform defines. Code outside `platform/` calls that method, or takes the name from the
  backend helper under the same `Caps` method; it never checks a vendor, tries a second name or keeps an alias.
- A scalar that selects behaviour (`backend.QuantType`, `backend.ActKind`) reaches the kernel as its backend value
  on every platform; no platform recodes it.
- Shader sources live next to their platform (`platform/metal/math/shaders/*.metal`,
  `platform/cuda/shaders/*.cu`, `platform/rocm/shaders/*.hip`). The same kernel has the same name
  and the same buffer and scalar contract on every platform.
- A new kernel is correct only with a test that checks it against a reference: a Go reference in the
  package, or the PyTorch reference of `tests/torchref`.
- A variant is tested through the method that selects it, on shapes that take the variant where the device has
  it, against a reference that every path meets; a test never skips because a kernel is not loaded.

## Tests

- One `<source>_test.go` per source file; fakes and helpers live in the test file of the code they
  serve, shared ones in `testsupport_test.go` of that package.
- One test function per function and method, unexported ones too: `TestFunc`, `TestType_method`
  (receiver with an upper case first letter, method as written).
- Every case is a subtest (`t.Run`); no `assert` outside subtests (`require` for setup is fine).
  testify only. Case names say the behaviour. Comments only where something is unexpected.
- No `t.Skip`, no env switch that changes what runs: a test runs where it can run, or it does not
  exist. What needs real GPU hardware lives in `tests/` (below), what is a measurement is a
  `Benchmark`, which only runs with `-bench`. The one exception is a capability the machine
  genuinely does not have and no setup can provide — an instruction set the CPU lacks, a Metal or
  matrix-unit feature of a newer device: there the test skips with the capability it is missing
  named. Docker, a vendor library or a build step is not such a capability; those are arranged, not
  skipped.
- Everything untrusted input reaches (checkpoint and state files, kernel arguments from a caller,
  the chunk store's records) has a `Fuzz` function checking that nothing panics and sizes stay
  bounded. `make fuzz` fuzzes all of them; a crasher stays in `testdata/fuzz` as a seed.
- Performance work has a `Benchmark` with `b.ReportAllocs()`. A change that does not show in it is
  not made.

### The hardware suites in `tests/`

`tests/` is the one place that does not follow "one test file per source file": its tests drive a
real GPU through the public API, so they are grouped by the kernel family they exercise, not by the
source file that dispatches it. Everything else above holds for them too — testify, subtests, no
skips, no env switches.

- `tests/shaders`: kernel correctness on real hardware, one `<family>_test.go` per kernel family,
  checked against a Go reference or against PyTorch through `tests/torchref`.
- `tests/torchref`: the PyTorch reference runner — a container image (`Dockerfile`) with the
  extractor scripts, reached from Go through `torchref.go`. Reference values come from PyTorch, never
  from a previous run of gpuer.
- `tests/bench`: `Benchmark` functions only — bandwidth, dispatch cost, per-stage GPU timing — plus
  the one leak test across driver cycles. A measurement is never a `Test`, and never reads an env
  variable to decide what to do: `b.SetBytes` reports the bandwidth and `-benchtime` sets how long
  a sustained run lasts.
- `tests/harness`: the shared GPU test environment (backend selection, device buffers, the reference
  runner). `tests/internal/fixtures`: the weight and program fixtures the suites share.
- `tests/rmsnorm`: the black box test of the example program.

### Generated mocks

`backend/mocks` and `platform/gpubase/mocks` are generated by [mockery](https://vektra.github.io/mockery)
from `.mockery.yml` with its testify template, for the big driver and math engine interfaces only.
They are generated code, not hand written fakes, and modelrunner's tests import them, so they stay.
Everything smaller than those interfaces gets a hand written fake
in the test file of the code it serves. Regenerate with `mockery` in the module directory after an
interface change; never edit a file under `mocks/` by hand.

## Before finishing

```bash
make check         # gofmt, vet (also GOOS=linux and GOOS=windows), golangci-lint, go test ./...
make vuln          # after a change of go.mod: no known vulnerability is reached
make test-shaders  # kernel correctness on the real GPU of this machine
```
