package platform_test

import (
	"bytes"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math" // registers the CPU kernels
	"github.com/siherrmann/gpuer/platform/cuda"
	"github.com/siherrmann/gpuer/platform/gpubase"
	"github.com/siherrmann/gpuer/platform/rocm"
)

type exception struct {
	skip   []string
	reason string
}

// acceleratorOnly: kernel -> platforms that deliberately do not define it, with the reason (the Caps capability that gates it).
var acceleratorOnly = map[string]exception{}

// streamKernels is why a platform may lack the kernels of core/engine/program/streams.go: they have no base kernel,
// CompileProgram refuses a program with those ops on a driver without the capability.
const streamKernels = "StreamKernels capability of the cpu, rocm and cuda drivers; CompileProgram refuses the ops on a driver without it"

// cpuMethodOnly: kernels the cpu platform has as a MathEngine method but not as a named registry kernel (known gap).
var cpuMethodOnly = map[string]bool{}

func init() {
	add := func(n, reason string, platforms ...string) { acceleratorOnly[n] = exception{platforms, reason} }
	for _, n := range []string{
		"conv2d_wmma_kernel",           // Conv2DWMMA; conv2d_kernel is the base
		"packed_gemm_f16_wmma_kernel",  // packed_gemm_f16_kernel is the base
		"packed_deb_attn_tiled_kernel", // packed_deb_attn_wave_kernel is the base
	} {
		add(n, "matrix-unit accelerator gated by a driver Caps method; the base kernel exists on every platform", "cpu", "metal")
	}
	// cpu runs these as Go methods or packed ops without a registry kernel; the list may only shrink.
	for _, n := range []string{
		"cached_self_attention_batched_kernel", "cached_self_attention_kernel", "cached_self_attention_batched_dev_kernel", "cached_self_attention_dev_kernel",
		"rope_interleaved_batched_dev_kernel", "rope_interleaved_dev_kernel", "write_rows_dev_kernel", "kv_tree_compact_kernel", "kv_tree_compact_quant_kernel", "lstm_step_kernel",
		"conv1d_kernel", "conv_transpose1d_kernel", "depthwise_conv2d_kernel",
		"elu_kernel", "gemma4_vision_rope_kernel", "rope_interleaved_batched_kernel", "rope_interleaved_kernel", "row_scale_kernel", "variancenorm_kernel",
		"ple_finish_kernel", "ple_proj_gemv_kernel", "ple_proj_wmma_kernel",
		"packed_bilstm_kernel", "packed_deb_attn_wave_kernel", "packed_gemm_f16_kernel", "packed_relbias_attn_wave_kernel",
		"packed_span_hidden_kernel", "packed_span_nms_kernel", "packed_threshold_compact_kernel",
	} {
		cpuMethodOnly[n] = true
	}
	for _, n := range backend.MoEExpertKernels(true) {
		add(n, "MoEWMMA capability of the rocm and cuda drivers; the decode-form kernel of the same format (backend.MoEExpertKernel) covers prefill rows too", "cpu", "metal")
	}
	for _, n := range backend.MoEExpertKernels(false) {
		if n != backend.KERNEL_MOE_GATE_UP_Q4_1 && n != backend.KERNEL_MOE_GATE_UP_SITU_Q4_1 && n != backend.KERNEL_MOE_DOWN_Q4_1 {
			add(n, "backend.MoECaps: metal reads q4_1 and tiered expert units with a gate (backend.MoEBaseCaps)", "metal")
		}
	}
	for _, n := range []string{backend.KERNEL_MOE_ROUTE_WIDE, backend.KERNEL_MOE_ROUTE_BIAS_WIDE} {
		add(n, "backend.MoECaps: metal routes up to 256 experts a layer (backend.MoEBaseCaps)", "metal")
	}
	for _, n := range backend.MoEGroupedKernels() {
		add(n, "MoEGroupedQ41 capability of the metal driver; rocm and cuda tile the same projections with their own moe_*_wmma_* family and cpu runs the decode-form moe_gate_up/down_q4_1_kernel", "cpu", "cuda", "rocm")
	}
	for _, n := range backend.MoEGroupedTierKernels() {
		add(n, "MoEGroupedTier capability of the metal driver; the decode-form moe_gate_up/down_{t3_2,p5_1}_kernel is the base", "cpu", "cuda", "rocm")
	}
	add(backend.KERNEL_GEMM_WMMA_F16, "matrix-unit GemmAct (Metal simdgroup, ROCm gfx12); CUDA runs cuBLAS GemmEx and gemm_f16_kernel is the base", "cpu", "cuda")
	add(backend.KERNEL_VARLEN_ATTENTION_WMMA_F16, "ROCm gfx12 WMMA attention for head dims 256 and 512; varlen_attention_f16_kernel is the base", "cpu", "cuda", "metal")
	for _, n := range backend.KernelNames() {
		if strings.HasPrefix(n, "flash_prefill_wmma_") || strings.HasPrefix(n, "windowed_attention_wmma_") {
			add(n, "FlashPrefillWMMA / DenseAttentionWMMA capability; flash_decode_partial_* and windowed_attention_kernel are the base", "cpu", "metal")
		}
	}
	add(backend.KERNEL_STFT_CUSTOM_WINDOW, "the optional backend.CustomWindowSTFT, which cpu does not implement (callers take its reference DFT)", "cpu")
	for _, n := range []string{backend.KERNEL_CLAMPED_SQUARE_RELU, backend.KERNEL_STREAM_READ, backend.KERNEL_STREAM_WRITE, backend.KERNEL_DELTA_PRODUCT} {
		add(n, streamKernels, "metal")
	}
	for _, f := range append([]string{""}, backend.KVQuantFormats...) {
		add(backend.TokenSelectKernel(f), streamKernels, "metal")
		add(backend.FlashAttentionMaskedKernel(f), streamKernels, "metal")
	}
	rocmOnly := backend.RocmOnlyTrainingKernels()
	for _, n := range backend.TrainingKernelNames() {
		if rocmOnly[n] {
			add(n, "ROCm gfx12 wave-level trainer kernel, gated by the rocm driver's DenseAttentionWMMA; hadamard_train_kernel and delta_rule_{fwd,bwd}_d128_kernel are the base (wmma_peak_kernel is a matrix-unit throughput probe)", "cpu", "cuda", "metal")
			continue
		}
		add(n, "trainer kernel: the trainer runs on the GPU platforms only", "cpu")
	}
}

func readGlob(t *testing.T, pattern string, exclude string) string {
	t.Helper()
	files, err := filepath.Glob(pattern)
	require.NoError(t, err)
	require.NotEmpty(t, files, pattern)
	var sb strings.Builder
	for _, f := range files {
		if exclude != "" && strings.HasPrefix(filepath.Base(f), exclude) {
			continue
		}
		b, err := os.ReadFile(f)
		require.NoError(t, err)
		sb.Write(bytes.ReplaceAll(b, []byte("\r\n"), []byte("\n")))
		sb.WriteByte('\n')
	}
	return sb.String()
}

var (
	reLineCont  = regexp.MustCompile(`\\\r?\n`)
	reDefine    = regexp.MustCompile(`(?m)^#define\s+(\w+)\(([^)]*)\)[ \t]+(.*)$`)
	reComment   = regexp.MustCompile(`(?s)/\*.*?\*/|//[^\n]*`)
	rePaste     = regexp.MustCompile(`\s*##\s*`)
	reMacroInst = regexp.MustCompile(`(?m)^(\w+)\(([^\n]*)\)[ \t;]*$`)
)

// expand strips comments and appends the expansion of every top-level function-like #define instantiation, so macro kernels are searchable.
func expand(src string) string {
	src = reLineCont.ReplaceAllString(src, " ")
	src = reComment.ReplaceAllString(src, " ")
	type macro struct {
		params []string
		body   string
	}
	macros := map[string]macro{}
	for _, m := range reDefine.FindAllStringSubmatch(src, -1) {
		var params []string
		for _, p := range strings.Split(m[2], ",") {
			if p = strings.TrimSpace(p); p != "" {
				params = append(params, p)
			}
		}
		macros[m[1]] = macro{params, m[3]}
	}
	var out strings.Builder
	out.WriteString(src)
	out.WriteString("\n")
	for _, in := range reMacroInst.FindAllStringSubmatch(src, -1) {
		mc, ok := macros[in[1]]
		if !ok {
			continue
		}
		args := splitArgs(in[2])
		if len(args) != len(mc.params) {
			continue
		}
		body := mc.body
		for i, p := range mc.params {
			body = regexp.MustCompile(`\b`+regexp.QuoteMeta(p)+`\b`).ReplaceAllLiteralString(body, args[i])
		}
		out.WriteString(rePaste.ReplaceAllString(body, ""))
		out.WriteString("\n")
	}
	return out.String()
}

// splitArgs splits a macro argument list at top-level commas.
func splitArgs(s string) []string {
	var out []string
	depth, start := 0, 0
	for i, c := range s {
		switch c {
		case '(':
			depth++
		case ')':
			depth--
		case ',':
			if depth == 0 {
				out = append(out, strings.TrimSpace(s[start:i]))
				start = i + 1
			}
		}
	}
	return append(out, strings.TrimSpace(s[start:]))
}

// TestEveryPlatformImplementsEveryOp checks textually that every kernel of backend.KernelNames is defined on cpu, rocm, cuda and metal, except the acceleratorOnly ones.
func TestEveryPlatformImplementsEveryOp(t *testing.T) {
	names := backend.KernelNames()
	sources := map[string]string{
		"rocm":  expand(readGlob(t, "rocm/shaders/*.hip", "")),
		"cuda":  expand(readGlob(t, "cuda/shaders/*.cu", "")),
		"metal": expand(readGlob(t, "metal/math/shaders/*.metal", "") + readGlob(t, "metal/math/training/*.metal", "")),
	}
	missing := map[string][]string{}
	for _, n := range names {
		skipped := map[string]bool{}
		for _, p := range acceleratorOnly[n].skip {
			skipped[p] = true
		}
		if !skipped["cpu"] && !cpuMethodOnly[n] {
			if _, ok := cpu.LookupKernel(n); !ok {
				missing["cpu"] = append(missing["cpu"], n)
			}
		}
		for p, src := range sources {
			if skipped[p] {
				continue
			}
			// CUDA and ROCm may define a kernel only as its pointer-argument _icb twin
			twin := strings.TrimSuffix(n, "_kernel") + "_icb_kernel"
			if !regexp.MustCompile(`\b(` + regexp.QuoteMeta(n) + `|` + regexp.QuoteMeta(twin) + `)\b`).MatchString(src) {
				missing[p] = append(missing[p], n)
			}
		}
	}
	for _, p := range []string{"cpu", "rocm", "cuda", "metal"} {
		t.Run(p+" defines every backend kernel", func(t *testing.T) {
			sort.Strings(missing[p])
			assert.Empty(t, missing[p], "%s does not define these backend kernels (add them, or list them in acceleratorOnly with the gating Caps method)", p)
		})
	}
	t.Run("cpuMethodOnly lists no registered kernel", func(t *testing.T) {
		for n := range cpuMethodOnly {
			_, ok := cpu.LookupKernel(n)
			assert.False(t, ok, "cpu now registers %s: remove it from cpuMethodOnly", n)
		}
	})
	t.Run("acceleratorOnly lists only backend kernels", func(t *testing.T) {
		for n := range acceleratorOnly {
			assert.Contains(t, names, n, "acceleratorOnly lists %s, which is not a backend kernel name", n)
		}
	})
}

// Optional driver capabilities per platform; no MemoryInfoer / PinnedAllocator means unified memory (cpu, metal), not a slow path.
var (
	_ backend.AsyncCopier         = (*cpu.Driver)(nil)
	_ backend.StreamGraphCapturer = (*cpu.Driver)(nil)

	_ backend.AsyncCopier             = (*rocm.Driver)(nil)
	_ backend.MemoryInfoer            = (*rocm.Driver)(nil)
	_ backend.AllocatedMemoryReporter = (*rocm.Driver)(nil)
	_ backend.PinnedAllocator         = (*rocm.Driver)(nil)
	_ backend.StreamGraphCapturer     = (*rocm.Driver)(nil)

	_ backend.AsyncCopier             = (*cuda.Driver)(nil)
	_ backend.MemoryInfoer            = (*cuda.Driver)(nil)
	_ backend.AllocatedMemoryReporter = (*cuda.Driver)(nil)
	_ backend.PinnedAllocator         = (*cuda.Driver)(nil)
	_ backend.StreamGraphCapturer     = (*cuda.Driver)(nil)
)

// Every platform's math engine answers backend.KernelSupport and backend.RoundSampler; the memory-head ops exist on all four.
var (
	_ backend.KernelSupport = (*cpumath.MathEngine)(nil)
	_ backend.RoundSampler  = (*cpumath.MathEngine)(nil)
	_ backend.MemHeadOps    = (*cpumath.MathEngine)(nil)
	_ backend.KShiftOps     = (*cpumath.MathEngine)(nil)
	_ backend.KernelSupport = (*gpubase.MathEngineBase)(nil)
	_ backend.RoundSampler  = (*gpubase.MathEngineBase)(nil)
	_ backend.MemHeadOps    = (*gpubase.MathEngineBase)(nil)
	_ backend.KShiftOps     = (*gpubase.MathEngineBase)(nil)
)

// TestMetalOptionalCapabilities checks the darwin-only Metal driver in source; keep the doc of platform/cpu/async.go in sync.
func TestMetalOptionalCapabilities(t *testing.T) {
	t.Run("math engine asserts the optional engine interfaces", func(t *testing.T) {
		src := readGlob(t, "metal/math/*.go", "")
		for _, want := range []string{"backend.KernelSupport = (*MathEngine)(nil)", "backend.RoundSampler = (*MathEngine)(nil)", "backend.MemHeadOps = (*MathEngine)(nil)", "backend.KShiftOps = (*MathEngine)(nil)", "backend.CustomWindowSTFT = (*MathEngine)(nil)"} {
			assert.Contains(t, src, want)
		}
	})
	t.Run("driver reports the memory this process holds", func(t *testing.T) {
		assert.Contains(t, readGlob(t, "metal/*.go", ""), "backend.AllocatedMemoryReporter = (*Driver)(nil)")
	})
	t.Run("driver has no async, memory-info, pinned or graph-capture capability", func(t *testing.T) {
		drv := readGlob(t, "metal/*.go", "")
		for _, absent := range []string{"backend.AsyncCopier", "backend.MemoryInfoer", "backend.PinnedAllocator", "backend.StreamGraphCapturer"} {
			assert.NotContains(t, drv, absent, "metal now implements %s: update the parity table and platform/cpu/async.go", absent)
		}
	})
}
