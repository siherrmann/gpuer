// Package fixtures holds the deterministic weight/activation fixtures and
// block builders shared by the kernel-correctness tests (tests/shaders) and
// the benchmarks (tests/bench): quantised-weight fillers, the Gemma-4-E4B
// shaped attention and MLP weight pools, and the MLP block runners that
// execute the same block through the ICB path and the VMRunner path. It
// contains no tests itself.
package fixtures

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
)

// Gemma-4-E4B sliding-window attention layer shape and decode position used by
// the attention block fixtures.
const (
	ATTN_HIDDEN_DIM  = 2560
	ATTN_N_HEADS     = 8
	ATTN_NKV_HEADS   = 2
	ATTN_HEAD_DIM    = 256
	ATTN_WINDOW_SIZE = 512
	ATTN_MAX_SEQ_LEN = 512
	ATTN_TOKEN_POS   = 15
	ATTN_THETA       = 10000.0
)

// AttnWeightPool is one combined device buffer holding the attention block's
// Q4_K projections and norm gammas at 256-byte-aligned offsets.
type AttnWeightPool struct {
	Buf                                                  backend.DevicePtr
	OffNorm, OffQ, OffK, OffV, OffQNorm, OffKNorm, OffWo int64
}

// NewAttnWeightPool allocates and fills an AttnWeightPool on bh.
func NewAttnWeightPool(b testing.TB, bh *harness.Raw) *AttnWeightPool {
	qDim := ATTN_N_HEADS * ATTN_HEAD_DIM
	kvDim := ATTN_NKV_HEADS * ATTN_HEAD_DIM
	qBytes := Q4KBytes(qDim, ATTN_HIDDEN_DIM)
	kvBytes := Q4KBytes(kvDim, ATTN_HIDDEN_DIM)
	woBytes := Q4KBytes(ATTN_HIDDEN_DIM, qDim)
	normBytes := int64(ATTN_HIDDEN_DIM * 4)
	qnBytes := int64(ATTN_HEAD_DIM * 4)

	offNorm := int64(0)
	offQ := AlignUp256(offNorm + normBytes)
	offK := AlignUp256(offQ + qBytes)
	offV := AlignUp256(offK + kvBytes)
	offQNorm := AlignUp256(offV + kvBytes)
	offKNorm := AlignUp256(offQNorm + qnBytes)
	offWo := AlignUp256(offKNorm + qnBytes)
	total := offWo + woBytes

	pool := make([]byte, total)
	FillPseudoRandom(pool)
	onesish := func(n int) []float32 {
		f := make([]float32, n)
		for i := range f {
			f[i] = 1.0 + 0.01*float32(i%7-3)
		}
		return f
	}
	putF := func(off int64, f []float32) {
		copy(pool[off:off+int64(len(f)*4)], unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4))
	}
	putF(offNorm, onesish(ATTN_HIDDEN_DIM))
	putF(offQNorm, onesish(ATTN_HEAD_DIM))
	putF(offKNorm, onesish(ATTN_HEAD_DIM))

	buf, err := bh.D.Alloc(total)
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(buf, pool))

	return &AttnWeightPool{Buf: buf, OffNorm: offNorm, OffQ: offQ, OffK: offK, OffV: offV, OffQNorm: offQNorm, OffKNorm: offKNorm, OffWo: offWo}
}

// Gemma-4-E4B MLP block shape used by the MLP block fixtures.
const (
	MLP_HIDDEN_DIM = 2560
	MLP_INTER_DIM  = 10240
)

// AlignUp256 rounds n up to the next multiple of 256.
func AlignUp256(n int64) int64 { return (n + 255) &^ 255 }

// MLPWeightPool allocates one combined device buffer holding gate/up/down
// Q4_K weights plus the RMSNorm gamma (plain F32), 256-byte-aligned offsets,
// pseudo-random bytes - used identically by both call paths
// paths below so they read the exact same (fake but bandwidth-representative)
// data.
type MLPWeightPool struct {
	Buf                               backend.DevicePtr
	OffGate, OffUp, OffDown, OffGamma int64
}

// NewMLPWeightPool allocates and fills an MLPWeightPool on bh.
func NewMLPWeightPool(b testing.TB, bh *harness.Raw) *MLPWeightPool {
	gateBytes := Q4KBytes(MLP_INTER_DIM, MLP_HIDDEN_DIM)
	downBytes := Q4KBytes(MLP_HIDDEN_DIM, MLP_INTER_DIM)
	gammaBytes := int64(MLP_HIDDEN_DIM * 4)

	offGate := int64(0)
	offUp := AlignUp256(offGate + gateBytes)
	offDown := AlignUp256(offUp + gateBytes)
	offGamma := AlignUp256(offDown + downBytes)
	total := offGamma + gammaBytes

	pool := make([]byte, total)
	FillPseudoRandom(pool)
	gammaF := make([]float32, MLP_HIDDEN_DIM)
	for i := range gammaF {
		gammaF[i] = 1.0 + 0.01*float32(i%7-3)
	}
	copy(pool[offGamma:offGamma+gammaBytes], unsafe.Slice((*byte)(unsafe.Pointer(&gammaF[0])), gammaBytes))

	buf, err := bh.D.Alloc(total)
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(buf, pool))

	return &MLPWeightPool{Buf: buf, OffGate: offGate, OffUp: offUp, OffDown: offDown, OffGamma: offGamma}
}

// --- Path 1: ICB, compiled once, replayed per token ---

// MLPBlockICB holds everything SetupMLPBlockICB built, for either a timed
// replay loop (benchmark) or a single run + readback (correctness test).
type MLPBlockICB struct {
	Bh          *harness.Raw
	Wp          *MLPWeightPool
	ActBuf      backend.DevicePtr
	ICB         backend.PlannedCommandBuffer
	NumCommands int
	Resources   []backend.DevicePtr
	OffHiddenIn int64
}

// Run replays the compiled ICB once and waits for completion.
func (m *MLPBlockICB) Run(b testing.TB) {
	require.NoError(b, m.Bh.D.ExecutePlanned(m.ICB, m.NumCommands, m.Bh.Ctx.Stream, m.Resources))
	require.NoError(b, m.Bh.D.CommitDeferred(m.Bh.Ctx.Stream))
	require.NoError(b, m.Bh.D.SynchronizeDevice())
}

// SetupMLPBlockICB compiles the MLP block into an ICB on a fresh Raw harness.
func SetupMLPBlockICB(b testing.TB) *MLPBlockICB {
	bh := harness.NewRaw(b)

	wp := NewMLPWeightPool(b, bh)

	offHiddenIn := int64(0)
	offFFNIn := offHiddenIn + MLP_HIDDEN_DIM
	offFFNGate := offFFNIn + MLP_HIDDEN_DIM
	offFFNUp := offFFNGate + MLP_INTER_DIM
	offFFNActOut := offFFNUp + MLP_INTER_DIM
	offFFNDownOut := offFFNActOut + MLP_INTER_DIM
	totalActFloats := offFFNDownOut + MLP_HIDDEN_DIM

	actBuf, err := bh.D.Alloc(totalActFloats * 4)
	require.NoError(b, err)
	seed := make([]float32, totalActFloats)
	for i := range seed {
		seed[i] = 0.01 * float32(i%13-6)
	}
	require.NoError(b, bh.D.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), int(totalActFloats)*4)))

	var constPool []byte
	addConst := func(vals ...any) int64 {
		off := AlignUp256(int64(len(constPool)))
		if off > int64(len(constPool)) {
			constPool = append(constPool, make([]byte, off-int64(len(constPool)))...)
		}
		for _, v := range vals {
			switch x := v.(type) {
			case uint32:
				constPool = append(constPool, unsafe.Slice((*byte)(unsafe.Pointer(&x)), 4)...)
			case float32:
				constPool = append(constPool, unsafe.Slice((*byte)(unsafe.Pointer(&x)), 4)...)
			}
		}
		return off
	}

	offRMSDimM := addConst(uint32(MLP_HIDDEN_DIM))
	offRMSNormType := addConst(uint32(0))
	offRMSEps := addConst(float32(1e-6))
	offGateInDim := addConst(uint32(MLP_HIDDEN_DIM))
	offGateOutDim := addConst(uint32(MLP_INTER_DIM))
	offDownInDim := addConst(uint32(MLP_INTER_DIM))
	offDownOutDim := addConst(uint32(MLP_HIDDEN_DIM))
	offSwiGLUDim := addConst(uint32(MLP_INTER_DIM))
	offResidDim := addConst(uint32(MLP_HIDDEN_DIM))
	offResidScale := addConst(float32(1.0))

	constBuf, err := bh.D.Alloc(int64(len(constPool)))
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(constBuf, constPool))

	fnRMSNorm, err := bh.ICBKernel(backend.KERNEL_RMSNORM)
	require.NoError(b, err)
	fnGEMV, err := bh.ICBKernel(backend.KERNEL_GEMV_Q4_K)
	require.NoError(b, err)
	fnSwiGLU, err := bh.ICBKernel(backend.KERNEL_SWIGLU)
	require.NoError(b, err)
	fnResidual, err := bh.ICBKernel(backend.KERNEL_ADD_SCALED)
	require.NoError(b, err)

	const numCommands = 6
	icb, err := bh.D.NewPlannedCommandBuffer(numCommands)
	require.NoError(b, err)

	f32 := func(off int64, n int64) backend.DevicePtr { return actBuf.Offset(off*4, n*4) }
	w := func(off int64, n int64) backend.DevicePtr { return wp.Buf.Offset(off, n) }
	c := func(off int64) backend.DevicePtr { return constBuf.Offset(off, 4) }

	cmd := icb.CommandAtIndex(0)
	cmd.SetComputePipelineState(fnRMSNorm)
	cmd.SetKernelBuffer(f32(offHiddenIn, MLP_HIDDEN_DIM), 0, 0)
	cmd.SetKernelBuffer(w(wp.OffGamma, MLP_HIDDEN_DIM*4), 0, 1)
	cmd.SetKernelBuffer(f32(offFFNIn, MLP_HIDDEN_DIM), 0, 2)
	cmd.SetKernelBuffer(c(offRMSDimM), 0, 3)
	cmd.SetKernelBuffer(c(offRMSNormType), 0, 4)
	cmd.SetKernelBuffer(c(offRMSEps), 0, 5)
	cmd.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1})

	gateGrid := [3]uint32{uint32((MLP_INTER_DIM + 3) / 4), 1, 1}
	cmd = icb.CommandAtIndex(1)
	cmd.SetComputePipelineState(fnGEMV)
	cmd.SetKernelBuffer(f32(offFFNIn, MLP_HIDDEN_DIM), 0, 0)
	cmd.SetKernelBuffer(w(wp.OffGate, Q4KBytes(MLP_INTER_DIM, MLP_HIDDEN_DIM)), 0, 1)
	cmd.SetKernelBuffer(f32(offFFNGate, MLP_INTER_DIM), 0, 2)
	cmd.SetKernelBuffer(c(offGateInDim), 0, 3)
	cmd.SetKernelBuffer(c(offGateOutDim), 0, 4)
	cmd.ConcurrentDispatchThreadgroups(gateGrid, [3]uint32{64, 1, 1})

	cmd = icb.CommandAtIndex(2)
	cmd.SetComputePipelineState(fnGEMV)
	cmd.SetKernelBuffer(f32(offFFNIn, MLP_HIDDEN_DIM), 0, 0)
	cmd.SetKernelBuffer(w(wp.OffUp, Q4KBytes(MLP_INTER_DIM, MLP_HIDDEN_DIM)), 0, 1)
	cmd.SetKernelBuffer(f32(offFFNUp, MLP_INTER_DIM), 0, 2)
	cmd.SetKernelBuffer(c(offGateInDim), 0, 3)
	cmd.SetKernelBuffer(c(offGateOutDim), 0, 4)
	cmd.ConcurrentDispatchThreadgroups(gateGrid, [3]uint32{64, 1, 1})
	cmd.SetBarrier()

	swigluGrid := [3]uint32{uint32((MLP_INTER_DIM + 1023) / 1024), 1, 1}
	cmd = icb.CommandAtIndex(3)
	cmd.SetComputePipelineState(fnSwiGLU)
	cmd.SetKernelBuffer(f32(offFFNGate, MLP_INTER_DIM), 0, 0)
	cmd.SetKernelBuffer(f32(offFFNUp, MLP_INTER_DIM), 0, 1)
	cmd.SetKernelBuffer(f32(offFFNActOut, MLP_INTER_DIM), 0, 2)
	cmd.SetKernelBuffer(c(offSwiGLUDim), 0, 3)
	cmd.ConcurrentDispatchThreadgroups(swigluGrid, [3]uint32{1024, 1, 1})
	cmd.SetBarrier()

	downGrid := [3]uint32{uint32((MLP_HIDDEN_DIM + 3) / 4), 1, 1}
	cmd = icb.CommandAtIndex(4)
	cmd.SetComputePipelineState(fnGEMV)
	cmd.SetKernelBuffer(f32(offFFNActOut, MLP_INTER_DIM), 0, 0)
	cmd.SetKernelBuffer(w(wp.OffDown, Q4KBytes(MLP_HIDDEN_DIM, MLP_INTER_DIM)), 0, 1)
	cmd.SetKernelBuffer(f32(offFFNDownOut, MLP_HIDDEN_DIM), 0, 2)
	cmd.SetKernelBuffer(c(offDownInDim), 0, 3)
	cmd.SetKernelBuffer(c(offDownOutDim), 0, 4)
	cmd.ConcurrentDispatchThreadgroups(downGrid, [3]uint32{64, 1, 1})
	cmd.SetBarrier()

	residGrid := [3]uint32{uint32((MLP_HIDDEN_DIM + 1023) / 1024), 1, 1}
	cmd = icb.CommandAtIndex(5)
	cmd.SetComputePipelineState(fnResidual)
	cmd.SetKernelBuffer(f32(offHiddenIn, MLP_HIDDEN_DIM), 0, 0)
	cmd.SetKernelBuffer(f32(offFFNDownOut, MLP_HIDDEN_DIM), 0, 1)
	cmd.SetKernelBuffer(f32(offHiddenIn, MLP_HIDDEN_DIM), 0, 2)
	cmd.SetKernelBuffer(c(offResidDim), 0, 3)
	cmd.SetKernelBuffer(c(offResidScale), 0, 4)
	cmd.ConcurrentDispatchThreadgroups(residGrid, [3]uint32{1024, 1, 1})

	return &MLPBlockICB{
		Bh: bh, Wp: wp, ActBuf: actBuf, ICB: icb, NumCommands: numCommands,
		Resources:   []backend.DevicePtr{actBuf, wp.Buf, constBuf},
		OffHiddenIn: offHiddenIn,
	}
}

// --- Path 2: the same MLP block through the current gpuer's VM path ---

// MLPBlockRunner runs the same MLP block through VMRunner.ExecutePlanned.
type MLPBlockRunner struct {
	Bh          *harness.Raw
	Wp          *MLPWeightPool
	Prog        *gprogram.KernelProgram
	St          gprogram.VMRuntimeState
	Twb         int
	Groups      uint32
	OffHiddenIn uint64
}

// Run executes the block once and waits for completion.
func (m *MLPBlockRunner) Run(b testing.TB) {
	require.NoError(b, m.Bh.RT.ExecutePlanned(m.Bh.Ctx, m.Prog, m.St, m.Twb, gengine.VMBuffers{Weights: m.Wp.Buf}, m.Groups))
	require.NoError(b, m.Bh.D.SynchronizeDevice())
}

// SetupMLPBlock builds the VM-path MLP block on a fresh Raw harness.
func SetupMLPBlock(b testing.TB) *MLPBlockRunner {
	bh := harness.NewRaw(b)
	groups := harness.Groups(bh.D)

	wp := NewMLPWeightPool(b, bh)

	offHiddenIn := uint64(0)
	offFFNIn := offHiddenIn + MLP_HIDDEN_DIM
	offFFNGate := offFFNIn + MLP_HIDDEN_DIM
	offFFNUp := offFFNGate + MLP_INTER_DIM
	offFFNActOut := offFFNUp + MLP_INTER_DIM
	offFFNDownOut := offFFNActOut + MLP_INTER_DIM
	totalAct := int(offFFNDownOut) + MLP_HIDDEN_DIM
	twb := totalAct + 64

	kb := gprogram.NewProgramBuilder()
	kb.RMSNormBatched(offHiddenIn, uint64(wp.OffGamma), offFFNIn, MLP_HIDDEN_DIM, 1e-6, 0, 1).
		QuantizedGEMV(offFFNIn, uint64(wp.OffGate), offFFNGate, MLP_HIDDEN_DIM, MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
		QuantizedGEMV(offFFNIn, uint64(wp.OffUp), offFFNUp, MLP_HIDDEN_DIM, MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
		SwiGLU(offFFNGate, offFFNUp, offFFNActOut, MLP_INTER_DIM).
		QuantizedGEMV(offFFNActOut, uint64(wp.OffDown), offFFNDownOut, MLP_INTER_DIM, MLP_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
		ResidualAdd(offHiddenIn, offFFNDownOut, offHiddenIn, MLP_HIDDEN_DIM, 1.0)
	prog, err := kb.Build()
	require.NoError(b, err)
	require.NoError(b, bh.RT.EnsureBuffers(twb))

	seed := make([]float32, totalAct)
	for i := range seed {
		seed[i] = 0.01 * float32(i%13-6)
	}
	require.NoError(b, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(totalAct)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), totalAct*4)))

	st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
	st.Pad[0] = uint32(totalAct)

	return &MLPBlockRunner{
		Bh: bh, Wp: wp, Prog: prog, St: st, Twb: twb, Groups: groups, OffHiddenIn: offHiddenIn,
	}
}
