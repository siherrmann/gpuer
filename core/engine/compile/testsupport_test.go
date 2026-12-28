package compile

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// newCompileTestBufs is a CPU driver with the buffer set the compiler expects,
// large enough for the single-op programs the tests compile.
func newCompileTestBufs(t testing.TB) (backend.GPUDriver, PlannedBuffers) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	t.Cleanup(func() { _ = d.Close() })

	const poolBytes = 4 << 20
	alloc := func(n int64) backend.DevicePtr {
		p, err := d.Alloc(n)
		require.NoError(t, err)
		return p
	}
	return d, PlannedBuffers{
		ActPool:             alloc(poolBytes),
		Weights:             alloc(poolBytes),
		KV:                  alloc(poolBytes),
		State:               alloc(256),
		DeltaNetState:       alloc(poolBytes),
		DeltaNetConvHistory: alloc(poolBytes),
		PinnedRows:          alloc(poolBytes),
		PLETokenEmbd:        alloc(poolBytes),
		PLEModelProj:        alloc(poolBytes),
		PLEProjNorm:         alloc(poolBytes),
		OutputRing:          alloc(poolBytes),
		ReadyCount:          alloc(256),
		SeqPos:              alloc(poolBytes),
		MRoPEPositions:      alloc(poolBytes),
		MRoPEBlockPositions: alloc(poolBytes),
		MoETable:            alloc(poolBytes),
		MoEUsage:            alloc(poolBytes),
		LoRA:                alloc(poolBytes),
	}
}

// buildOp builds a one-op program and returns that micro-op.
func buildOp(t testing.TB, build func(*program.ProgramBuilder) *program.ProgramBuilder) program.VMMicroOp {
	t.Helper()
	prog, err := build(program.NewProgramBuilder()).Build()
	require.NoError(t, err)
	ops := prog.Ops()
	require.Len(t, ops, 1)
	return ops[0]
}

// namedFunction is a real, minimal backend.Function -- the interface's only
// real method is Handle() -- carrying the kernel name GetFunction was asked
// to resolve. Function has no getter (Metal never reads back what it just
// resolved), so this stands in for what a real driver would return, the same
// way compile_test.go's auditPtr stands in for a real backend.DevicePtr: a
// genuine implementer, not a mock.
type namedFunction struct{ name string }

func (f namedFunction) Handle() uintptr { return 0 }

// newIntrospectableDriver is a driver whose planned command buffers are mocks,
// together with an accessor for the commands of the last buffer it handed out.
func newIntrospectableDriver(t *testing.T) (driver *mocks.MockGPUDriver, lastCommands func() []*mocks.MockPlannedComputeCommand) {
	t.Helper()
	cpuDriver := cpu.NewDriver()
	require.NoError(t, cpuDriver.Init())
	t.Cleanup(func() { _ = cpuDriver.Close() })

	d := mocks.NewMockGPUDriver(t)
	d.EXPECT().Alloc(mock.Anything).RunAndReturn(cpuDriver.Alloc)
	d.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).RunAndReturn(cpuDriver.MemcpyH2D).Maybe()
	d.EXPECT().CoreCount().RunAndReturn(cpuDriver.CoreCount).Maybe()
	d.EXPECT().GetFunction(mock.Anything, mock.Anything).
		RunAndReturn(func(mod backend.Module, name string) (backend.Function, error) {
			return namedFunction{name: name}, nil
		})

	var cmds []*mocks.MockPlannedComputeCommand
	d.EXPECT().NewPlannedCommandBuffer(mock.Anything).
		RunAndReturn(func(n int) (backend.PlannedCommandBuffer, error) {
			cmds = make([]*mocks.MockPlannedComputeCommand, n)
			for i := range cmds {
				c := mocks.NewMockPlannedComputeCommand(t)
				c.EXPECT().SetComputePipelineState(mock.Anything).Maybe()
				c.EXPECT().SetKernelBuffer(mock.Anything, mock.Anything, mock.Anything).Maybe()
				c.EXPECT().ConcurrentDispatchThreadgroups(mock.Anything, mock.Anything).Maybe()
				c.EXPECT().SetBarrier().Maybe()
				cmds[i] = c
			}
			icb := mocks.NewMockPlannedCommandBuffer(t)
			icb.EXPECT().CommandAtIndex(mock.Anything).
				RunAndReturn(func(idx int) backend.PlannedComputeCommand { return cmds[idx] }).Maybe()
			return icb, nil
		})

	return d, func() []*mocks.MockPlannedComputeCommand { return cmds }
}

// pipelineName is the kernel a recorded command was set to.
func pipelineName(t *testing.T, cmd *mocks.MockPlannedComputeCommand) string {
	t.Helper()
	for _, call := range cmd.Calls {
		if call.Method == "SetComputePipelineState" {
			fn, ok := call.Arguments[0].(namedFunction)
			require.True(t, ok, "SetComputePipelineState arg should be a namedFunction")
			return fn.name
		}
	}
	require.Fail(t, "SetComputePipelineState was never called")
	return ""
}

// boundBufferCount is the number of buffers a recorded command bound.
func boundBufferCount(cmd *mocks.MockPlannedComputeCommand) int {
	n := 0
	for _, call := range cmd.Calls {
		if call.Method == "SetKernelBuffer" {
			n++
		}
	}
	return n
}

func icbReadFile(t *testing.T, rel string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.FromSlash(rel))
	require.NoError(t, err, "read %s", rel)
	return string(b)
}

func icbGlob(t *testing.T, pattern string) string {
	t.Helper()
	files, err := filepath.Glob(filepath.FromSlash(pattern))
	require.NoError(t, err)
	require.NotEmpty(t, files, "no files for %s", pattern)
	var sb strings.Builder
	for _, f := range files {
		b, _ := os.ReadFile(f)
		sb.WriteString(icbStripComments(string(b)))
		sb.WriteByte('\n')
	}
	return sb.String()
}

func icbParams(src, re, name string) (params []string, ok bool) {
	loc := regexp.MustCompile(re + regexp.QuoteMeta(name) + `\s*\(`).FindStringIndex(src)
	if loc == nil {
		return nil, false
	}
	depth, start := 1, loc[1]
	for i := start; i < len(src); i++ {
		switch src[i] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				var cur strings.Builder
				d := 0
				for _, c := range src[start:i] {
					switch c {
					case '(', '[', '<':
						d++
					case ')', ']', '>':
						d--
					}
					if c == ',' && d == 0 {
						params = append(params, strings.TrimSpace(cur.String()))
						cur.Reset()
						continue
					}
					cur.WriteRune(c)
				}
				if s := strings.TrimSpace(cur.String()); s != "" {
					params = append(params, s)
				}
				return params, true
			}
		}
	}
	return nil, false
}

func icbMetalBufferCount(src, name string) (int, bool) {
	params, ok := icbParams(src, `kernel\s+void\s+`, name)
	if !ok {
		return 0, false
	}
	n := 0
	idx := regexp.MustCompile(`\[\[buffer\((\d+)\)\]\]`)
	for _, p := range params {
		if m := idx.FindStringSubmatch(p); m != nil {
			if v, _ := strconv.Atoi(m[1]); v+1 > n {
				n = v + 1
			}
		}
	}
	return n, true
}

var icbCommentRe = regexp.MustCompile(`(?s)/\*.*?\*/|//[^\n]*`)

func icbStripComments(s string) string { return icbCommentRe.ReplaceAllString(s, "") }

// icbExtraTrailingParams lists kernels whose ROCm/CUDA pointer-arg twin takes extra trailing
// buffers beyond Metal's (see compile.gatedDeltaTrailing).
// icbExtraTrailingParams records kernels whose ICB form takes more arguments on the pointer-argument backends than
// the Metal kernel declares buffers. gated_delta_rule_kernel and causal_conv1d_update_history_kernel used to be
// listed here for the per-row positions, which only those backends bound; the Metal kernels declare and honour the
// positions now, so the counts match and nothing is exempt.
var icbExtraTrailingParams = map[string]int{}

// wmmaDriver is a driver that offers the matrix-unit (fp16 operand) convolution.
type wmmaDriver struct{ backend.GPUDriver }

func (wmmaDriver) Conv2DWMMA() bool { return true }
