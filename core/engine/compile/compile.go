// Package engine's CompileProgram lowers a program.KernelProgram (the op stream
// program.ProgramBuilder emits) into a compiled ICB (indirect command buffer) plus
// the constants buffer it reads from. This file holds the shared
// infrastructure -- the buffer/program types, the small per-command
// helpers every opcode uses, and CompileProgram itself -- while the actual
// per-opcode compile logic lives one file per opcode family, split out the
// same way platform/metal/math.go was split into mathNorm.go/mathGemm.go/
// mathAttention.go/mathSampling.go (that file's own comment: "Split out of
// math.go in round 3, which had grown to 2322 lines and 107 top-level
// declarations"). compile.go itself had grown to 2846 lines and a 47-case
// switch before this split (Round 122).
//
// File map:
//
//	compile.go            this file: types, shared helpers, CompileProgram
//	compileNorm.go         program.OP_LAYER_NORM, program.OP_RMS_NORM, program.OP_QK_NORM, program.OpL2NormQK,
//	                        program.OP_ADD_RESIDUAL (incl. its add-then-norm fusion)
//	compileGEMV.go          program.OP_Q_4_KGEMV, program.OpQ6KGEMV/program.OpDenseGEMV,
//	                        program.OP_Q_4_KGEMM/program.OpQ6KGEMM/program.OP_DENSE_GEMM
//	compileAttention.go     program.OP_M_RO_PE_ROTATE, program.OP_RO_PE_ROTATE, program.OP_KV_STORE,
//	                        program.OP_FLASH_ATTENTION
//	compileSampling.go      program.OpPLEUpdate
//	compileElementwise.go   program.OP_SWI_GLU/program.OP_GE_GLU, program.OP_GELU, program.OP_SI_LU, program.OpSigmoid,
//	                        program.OP_ELEMENTWISE_MUL, program.OP_ADD_BIAS, program.OP_SCALE,
//	                        program.OP_ELEMENTWISE_ADD, program.OP_CLAMP, program.OP_QUICK_GELU
//	compileTensorOps.go     program.OP_SLICE, program.OP_TRANSPOSE_PERMUTE, program.OP_SOFTMAX_ROWS
//	compileRecurrent.go     program.OpCausalConv1DSiLU, program.OpGatedDeltaRule,
//	                        program.OpDeinterleaveHalves, program.OpDeinterleaveQKV
//	compileInkling.go       program.OP_INKLING_DEPTH_MIX, program.OP_INKLING_ROW_CLIP, program.OP_INKLING_SHORT_CONV,
//	                        program.OP_INKLING_LOOP_PREP, program.OP_INKLING_LOOP_MIX
//	compileHyperConn.go     program.OP_RMS_NORM_GROUPED, program.OP_HC_MIX, program.OP_SIGMOID_GATED_ADD,
//	                        program.OP_PLE_NGRAM_GATE
//	compileQSA.go           program.OP_QSA_GROUP_KEY, program.OP_QSA_SCORE, program.OP_QSA_SELECT
//	compileStreams.go       program.OP_CLAMPED_SQUARE_RELU, program.OP_STREAM_READ, program.OP_STREAM_WRITE,
//	                        program.OP_DELTA_PRODUCT, program.OP_TOKEN_SELECT, program.OP_FLASH_ATTENTION_MASKED
//	compileDiffusion.go     program.OP_GROUP_NORM, program.OP_UPSAMPLE_2_D, program.OP_CONV_2_D,
//	                        program.OpSpatialCrossAttn, program.OpComputeEulerSchedule,
//	                        program.OpConvTranspose2D, program.OpPool2D, program.OP_CFG_GUIDANCE,
//	                        program.OP_CFG_RESCALE, program.OP_CONCAT_DUAL_EMB, program.OP_BIAS_ADD_NCHW
//
// Every compileXxx function across those files follows ONE contract:
//
//	func compileXxx(ops []program.VMMicroOp, i int, bufs PlannedBuffers,
//	    pool *constPool, driver backend.GPUDriver) (cmds []plannedCmd, consumed int, err error)
//
// given the op stream and the index of the op to compile, return the
// planned command(s) it produces and how many source ops it consumed
// (almost always 1; program.OP_Q_4_KGEMV's same-input-offset grouping and
// program.OP_ADD_RESIDUAL's add-then-norm fusion lookahead are the only two
// exceptions, both still just returning a count). CompileProgram's switch
// below calls every case through the same tiny `call` closure, so no case
// manages `planned` or `i` itself -- see that closure for the full
// contract enforcement in one place.
package compile

import (
	"fmt"
	"strings"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

// maxKernelBuffers mirrors the maxKernelBufferBindCount the ICB descriptor
// is created with in Driver.NewPlannedCommandBuffer.

// PlannedBuffers is the set of shared device buffers a compiled decode-layer ICB
// binds against. Every offset in the source program.KernelProgram is relative to one
// of these pools — the same pool layout program.ProgramBuilder's callers assume when
// they compute an offset, since CompileProgram is the only thing that
// ever resolves one.
type PlannedBuffers struct {
	// FullPrecisionConv compiles every OP_CONV2D to the fp32 convolution kernel even on
	// drivers that offer a matrix-unit (fp16 operand) convolution. A decoder whose
	// activations exceed the fp16 range needs it: the SDXL VAE reaches magnitudes of
	// ~1e5 and the fp16 tiles turn them into infinities.
	FullPrecisionConv bool

	// RowsPerSeq is the number of query rows each sequence contributes to a batched-prefill
	// program (its tile length T; 0 when unknown or decode). Backends with a tiled prefill
	// attention use it to take that path for whole 16-row tiles.
	RowsPerSeq int

	ActPool backend.DevicePtr // activation pool, float-addressed
	Weights backend.DevicePtr // per-layer weights pool, byte-addressed
	KV      backend.DevicePtr // KV cache pool, float-addressed

	// KVQuant: when non-nil, the KV pool is quantized. program.OP_KV_STORE emits
	// kv_store_<KVQuantFmt>_kernel writing here; the batched
	// program.OP_FLASH_ATTENTION emits flash_decode_partial_<KVQuantFmt>_kernel
	// (or the tiled flash_prefill_wmma_*_<fmt> kernel) reading here, instead of
	// the fp32 kv_store_kernel / flash_decode_partial_kernel against KV.
	// Op kCache/vCache offsets stay float-indexed; the quantized block byte offset
	// is (floatOffset/32)*KVQuantBlkBytes.
	//
	// A sliding-window layer is a ring of ringSlots positions per head (see
	// program's ring note); the quantized pool mirrors the fp32 pool's layout
	// exactly, ring layers included, so the same ring length addresses both.
	//   "q8_0": block_q8_0 (fp32 scale + 32 int8), 36 B/32 floats, ~3.56x
	//   "q4_1": block_q4_1 (fp32 d + fp32 m + 16 packed nibbles), 24 B, ~5.33x
	KVQuant         backend.DevicePtr
	KVQuantFmt      string // "q8_0" | "q4_1"
	KVQuantBlkBytes int    // 36 | 24

	// State must be a program.VMRuntimeState-shaped buffer (16 uint32 words / 64
	// bytes, matching that struct's field layout exactly) for programs whose
	// kernels read more of it (the per-layer-embedding kernels read
	// ActiveBatchSize). Programs that only use RoPE/KVStore/flash-decode (which
	// only ever read words 0-1) remain correct with just those two words
	// populated. CompiledProgram.SetTokenPos only ever patches words 0-1; the
	// caller is responsible for populating (and keeping current) every other
	// field this buffer needs for the opcodes actually present in the program.
	State backend.DevicePtr

	// Global (model-wide, not per-layer) weight/streaming buffers — nil
	// whenever the source program doesn't use the opcode that needs them.
	// PinnedRows: the kvcache.PinnedRows buffer a pinned-split GEMV
	// (program.GEMV_PINNED_SPLIT_BIT) reads its leading rows from (mirrors
	// engine.VMBuffers.PinnedRows).
	// OutputRing/ReadyCount: the streaming token-output ring buffer pair
	// (mirrors engine.VMBuffers.OutputRing/ReadyCount).
	PinnedRows backend.DevicePtr
	OutputRing backend.DevicePtr
	ReadyCount backend.DevicePtr

	// SeqPos: optional [ActiveBatchSize]int32 of per-sequence absolute
	// positions, bound as the trailing buffer of the batched-decode kernels
	// (kv_store_kernel / rope_pairwise_kernel / flash_decode_*). Nil =>
	// those kernels use state[0] for every sequence. See VMBuffers.SeqPos.
	SeqPos backend.DevicePtr

	// MRoPEPositions: required whenever the program contains program.OP_M_RO_PE_ROTATE --
	// three concatenated int32 arrays, each numRows long (the M-RoPE op's own
	// numRows argument): [T(0..numRows), H(0..numRows), W(0..numRows)]. One
	// per image-bearing PREFILL request; nil for every other program (plain
	// text prefill, and every decode program -- see program.OP_M_RO_PE_ROTATE's own doc
	// comment for why decode never needs this). See
	// modelrunner/modalities/vlm/mrope.go for how the three arrays are
	// computed.
	MRoPEPositions backend.DevicePtr

	// MRoPEBlockPositions: required by an OP_QSA_GROUP_KEY that rotates by three-axis positions, laid out like
	// MRoPEPositions. Entry r is the (T, H, W) position of the first token of the compression group row r lies in,
	// which may belong to an earlier tile; only the rows that complete a group read it.
	MRoPEBlockPositions backend.DevicePtr

	// HadamardSigns: float32 sign vectors program.OpHadamard multiplies with (Prism Hadamard-folded
	// checkpoints); nil for every other model.
	HadamardSigns backend.DevicePtr

	// AttnMass: the accumulator buffer of program.OP_ATTN_BLOCK_MASS (layout backend.AttnMassConfig); nil for every program without the tap.
	AttnMass backend.DevicePtr

	// MoETable: uint64 device addresses, one per (layer, expert) unit (gate|up|down matrices back to back), indexed
	// layer*experts+expert; the target may be VRAM or pinned host memory mapped into the GPU address space.
	// MoEUsage: uint32 per (layer, expert), incremented by program.OP_MOE_ROUTE for every routed (token, expert)
	// pair -- the routing statistics a residency policy reads. Both nil for every model without routed experts.
	MoETable backend.DevicePtr
	MoEUsage backend.DevicePtr

	// LoRA: the persistent low-rank adapter pool program.GEMM_B_IN_LORA_POOL_BIT operands
	// resolve against (fp32, float offsets). Nil unless the model was loaded with LoRA
	// support; its contents are swapped at runtime without recompiling.
	LoRA backend.DevicePtr

	// PLE (per-layer-embedding) tensors program.OpPLEUpdate needs — mirrors
	// VMRunner.SetPLEBuffers's dTokenEmbd/dModelProj/dProjNorm.
	// Nil when the architecture has no PLE (matches
	// ple_update_batched_kernel's own "no PLE tensors bound -> no-op"
	// bypass).
	PLETokenEmbd backend.DevicePtr
	PLEModelProj backend.DevicePtr
	PLEProjNorm  backend.DevicePtr

	// Gated DeltaNet (Qwen3.5 "qwen35" hybrid architecture) persistent
	// buffers -- nil whenever the architecture has no linear-attention
	// layers, exactly like the PLE fields above. DeltaNetState is the
	// recurrent state pool (fixed size per layer, NOT sequence-length
	// dependent, unlike KV). DeltaNetConvHistory holds the last
	// (conv_kernel-1) pre-conv inputs per channel per layer, read and
	// written in place by program.OpCausalConv1DSiLU -- safe under that op's
	// intended calling pattern; see its program.ProgramBuilder doc comment.
	DeltaNetState       backend.DevicePtr
	DeltaNetConvHistory backend.DevicePtr

	// kvcache.WeightChunks, when non-empty, splits the weights pool across several
	// buffers to work around a real Metal/hardware buffer-offset limit (see
	// kvcache.WeightChunks' own doc comment) -- wByte/kvcache.PlanWeightChunks. Zero value
	// (empty) means "no chunking": every wByte call resolves against Weights
	// directly, unchanged from before chunking existed. Set by the loader
	// only for models whose resident weights exceed kvcache.WEIGHT_CHUNK_SAFETY_BYTES.
	WeightChunks kvcache.WeightChunks

	// KVChunks is WeightChunks' exact counterpart for the KV pool -- the same
	// real Metal/hardware buffer-offset limit (kvcache.WeightChunks' doc
	// comment), confirmed for KV too by
	// gpuer/tests/shaders/fourGiBBoundaryProbe_test.go and
	// kvcache.PlanKVChunks' own doc comment. Zero value (empty) means "no
	// chunking": every kvF call resolves against KV directly, byte-for-byte
	// the same as before KV chunking existed -- every model whose KV pool
	// stays under kvcache.KV_CHUNK_SAFETY_BYTES (every architecture except
	// Gemma-4 E4B at large context, to date) is completely unaffected.
	KVChunks kvcache.WeightChunks
}

// weightChunksEqual reports whether two chunk tables address the same weight
// buffers at the same offsets, so a compiled region can be replayed on both.
func weightChunksEqual(a, b kvcache.WeightChunks) bool {
	if len(a.Buffers) != len(b.Buffers) {
		return false
	}
	for i := range a.Buffers {
		if a.Buffers[i] != b.Buffers[i] || a.Bases[i] != b.Bases[i] {
			return false
		}
	}
	return true
}

// SameBuffers reports whether o addresses the same device buffers, so a region
// compiled against b can be replayed against o without recompiling.
func (b PlannedBuffers) SameBuffers(o PlannedBuffers) bool {
	return b.ActPool == o.ActPool && b.Weights == o.Weights && b.KV == o.KV &&
		weightChunksEqual(b.WeightChunks, o.WeightChunks) &&
		weightChunksEqual(b.KVChunks, o.KVChunks) &&
		b.KVQuant == o.KVQuant && b.KVQuantFmt == o.KVQuantFmt && b.KVQuantBlkBytes == o.KVQuantBlkBytes &&
		b.State == o.State && b.PinnedRows == o.PinnedRows &&
		b.OutputRing == o.OutputRing && b.ReadyCount == o.ReadyCount && b.SeqPos == o.SeqPos &&
		b.PLETokenEmbd == o.PLETokenEmbd && b.PLEModelProj == o.PLEModelProj && b.PLEProjNorm == o.PLEProjNorm &&
		b.DeltaNetState == o.DeltaNetState && b.DeltaNetConvHistory == o.DeltaNetConvHistory &&
		b.MRoPEPositions == o.MRoPEPositions && b.MRoPEBlockPositions == o.MRoPEBlockPositions && b.AttnMass == o.AttnMass && b.HadamardSigns == o.HadamardSigns && b.MoETable == o.MoETable && b.MoEUsage == o.MoEUsage && b.LoRA == o.LoRA && b.RowsPerSeq == o.RowsPerSeq
}

// CompiledProgram is a pre-recorded ICB plus the constants buffer it reads from
// (must stay alive, unchanged, for the ICB's whole lifetime — every scalar
// argument every command needs was baked in at Compile time) and the full
// resource list ExecutePlanned needs for GPU residency tracking.
type CompiledProgram struct {
	ICB         backend.PlannedCommandBuffer
	NumCommands int
	ConstBuf    backend.DevicePtr
	// Resources is EVERY buffer the commands touch. It stays the complete set:
	// callers pass it straight to Driver.ExecutePlannedBulk, and a buffer missing
	// from it is simply never made resident.
	//
	// ResourcesRO and ResourcesRW partition it by how the commands use it --
	// ResourcesRO is the read-only part (the weight buffers and the constants
	// pool). Both halves must be resident either way; the split exists so
	// Driver.ExecutePlannedBulkUsage can declare the read-only ones read-only
	// rather than writable.
	Resources   []backend.DevicePtr
	ResourcesRO []backend.DevicePtr
	ResourcesRW []backend.DevicePtr

	driver backend.GPUDriver
	state  backend.DevicePtr
}

// Release frees the command buffer and the constant pool of the program.
func (c *CompiledProgram) Release() {
	if c == nil {
		return
	}
	if r, ok := c.ICB.(interface{ Release() }); ok {
		r.Release()
	}
	if c.ConstBuf != nil && c.driver != nil {
		_ = c.driver.Free(c.ConstBuf)
	}
	c.ICB, c.ConstBuf, c.state = nil, nil, nil
	c.Resources, c.ResourcesRO, c.ResourcesRW = nil, nil, nil
	c.NumCommands = 0
}

// SetTokenPos writes the token position and sequence length (state words 0-1,
// nothing else) into the state buffer the program reads, for a caller that
// dispatches a compiled program itself. Every position word a kernel reads lives in that buffer, none is baked
// into the constants, so this one write moves the whole program; VMRunner's
// replay owns the same words when it runs the program.
func (c *CompiledProgram) SetTokenPos(tokenPos, maxSeqLen uint32) error {
	if c.state == nil {
		return nil
	}
	words := [2]uint32{tokenPos, maxSeqLen}
	if err := c.driver.MemcpyH2D(c.state, membytes.Of(words[:])); err != nil {
		return fmt.Errorf("SetTokenPos: patching state buffer: %w", err)
	}
	return nil
}

func alignUp256i(n int64) int64 { return (n + 255) &^ 255 }

// plannedCmd is CompileProgram's intermediate form: everything about
// one ICB command except the constants buffer view (constOffsets are
// resolved against it after the whole pool is known and uploaded).
type plannedCmd struct {
	kernel       string
	grid, tg     [3]uint32
	bufArgs      []backend.DevicePtr
	constOffsets []int64
	// trailingBufArgs bind AFTER constOffsets (for kernels whose last buffer
	// slots sit past the scalar constants — e.g. the batched-decode kernels'
	// optional seqPos buffer).
	trailingBufArgs []backend.DevicePtr
	barrierAfter    bool
	// Hazard sets for the concurrent-encoder barrier pass (assignBarriers).
}

// constPool accumulates one shared, 256-byte-per-scalar-aligned
// constants blob (mirrors the deleted ComputeGraph.CompileToICB's own
// convention) — PlannedComputeCommand only exposes SetKernelBuffer, no
// SetBytes equivalent, so every scalar kernel argument needs its own tiny
// backing buffer slice.
type constPool struct{ bytes []byte }

func (p *constPool) add(vals ...any) int64 {
	off := alignUp256i(int64(len(p.bytes)))
	if off > int64(len(p.bytes)) {
		p.bytes = append(p.bytes, make([]byte, off-int64(len(p.bytes)))...)
	}
	for _, v := range vals {
		switch x := v.(type) {
		case uint32:
			p.bytes = append(p.bytes, membytes.OfValue(&x)...)
		case float32:
			p.bytes = append(p.bytes, membytes.OfValue(&x)...)
		default:
			panic(fmt.Sprintf("constPool.add: unsupported scalar type %T", v))
		}
	}
	return off
}

func actF(bufs PlannedBuffers, floatOffset uint64, count int32) backend.DevicePtr {
	return bufs.ActPool.Offset(intconv.To[int64](floatOffset)*4, int64(count)*4)
}

// loraF resolves a float offset into the LoRA adapter pool.
func loraF(bufs PlannedBuffers, floatOffset uint64, count int32) backend.DevicePtr {
	return bufs.LoRA.Offset(intconv.To[int64](floatOffset)*4, int64(count)*4)
}

func wByte(bufs PlannedBuffers, byteOffset uint64, size uint32) backend.DevicePtr {
	if len(bufs.WeightChunks.Buffers) > 0 {
		chunk, local := bufs.WeightChunks.Resolve(byteOffset)
		return chunk.Offset(intconv.To[int64](local), int64(size))
	}
	return bufs.Weights.Offset(intconv.To[int64](byteOffset), int64(size))
}

// pinnedByte views the pinned-row buffer at a byte offset.
func pinnedByte(bufs PlannedBuffers, byteOffset uint64, size uint32) backend.DevicePtr {
	return bufs.PinnedRows.Offset(intconv.To[int64](byteOffset), int64(size))
}

func kvF(bufs PlannedBuffers, floatOffset uint64, count int64) backend.DevicePtr {
	if len(bufs.KVChunks.Buffers) > 0 {
		chunk, local := bufs.KVChunks.Resolve(floatOffset * 4)
		return chunk.Offset(intconv.To[int64](local), count*4)
	}
	if bufs.KV == nil {
		return nil
	}
	return bufs.KV.Offset(intconv.To[int64](floatOffset)*4, count*4)
}

func minU32(a, b uint32) uint32 {
	if a < b {
		return a
	}
	return b
}

func boolU32(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

// rangeAudit records one buffer binding that reaches outside the pool it was
// carved from -- a kernel would read or write past the end of real memory.
type rangeAudit struct {
	kernel   string
	argIndex int
	pool     string
	offset   int64
	size     int64
	poolSize int64
}

func (a rangeAudit) String() string {
	return fmt.Sprintf("%s arg %d: %s[%d:%d] exceeds pool size %d",
		a.kernel, a.argIndex, a.pool, a.offset, a.offset+a.size, a.poolSize)
}

// auditBinding reports the range a kernel argument addresses when it reaches
// past the end of its pool, so a wrong offset fails at compile time instead of
// reading another tensor on the device.
func auditBinding(kernel string, argIndex int, poolName string, pool, v backend.DevicePtr) (rangeAudit, bool) {
	if pool == nil || v == nil {
		return rangeAudit{}, false
	}
	off := intconv.Wrap[int64](v.RawPointer()) - intconv.Wrap[int64](pool.RawPointer())
	if off < 0 || off+v.Size() > pool.Size() {
		return rangeAudit{
			kernel: kernel, argIndex: argIndex, pool: poolName,
			offset: off, size: v.Size(), poolSize: pool.Size(),
		}, true
	}
	return rangeAudit{}, false
}

// compileFn is the one contract every per-opcode compileXxx function
// (across compileNorm.go/compileGEMV.go/compileAttention.go/
// compileSampling.go/compileElementwise.go/compileTensorOps.go/
// compileRecurrent.go/compileDiffusion.go) follows -- see this file's
// top-of-file comment.
type compileFn func(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error)

func CompileProgram(driver backend.GPUDriver, module backend.Module, prog *program.KernelProgram, bufs PlannedBuffers) (*CompiledProgram, error) {
	const maxKernelBuffers = 31
	if module == nil {
		return nil, fmt.Errorf("%w: CompileProgram needs a loaded module", backend.ErrBatchUnsupported)
	}
	ops := prog.Ops()
	var planned []plannedCmd
	var pool constPool

	i := 0
	call := func(fn compileFn) error {
		cmds, consumed, err := fn(ops, i, bufs, &pool, driver)
		if err != nil {
			return err
		}
		planned = append(planned, cmds...)
		i += consumed
		return nil
	}
	for i < len(ops) {
		op := ops[i]
		switch program.VMOpCode(op.OpCode) {
		case program.OP_HALT, program.OP_GRID_SYNC:
			i++

		case program.OP_LAYER_NORM:
			if err := call(compileLayerNorm); err != nil {
				return nil, err
			}
		case program.OP_RMS_NORM:
			if err := call(compileRMSNorm); err != nil {
				return nil, err
			}
		case program.OP_ADD_RESIDUAL:
			if err := call(compileAddResidual); err != nil {
				return nil, err
			}
		case program.OP_QK_NORM:
			if err := call(compileQKNorm); err != nil {
				return nil, err
			}
		case program.OP_L_2_NORM_QK:
			if err := call(compileL2NormQK); err != nil {
				return nil, err
			}

		case program.OP_Q_4_KGEMV:
			if err := call(compileQ4KGEMV); err != nil {
				return nil, err
			}
		case program.OP_Q_6_KGEMV, program.OP_DENSE_GEMV:
			if err := call(compileQ6KDenseGEMV); err != nil {
				return nil, err
			}
		case program.OP_Q_4_KGEMM, program.OP_Q_6_KGEMM, program.OP_DENSE_GEMM:
			if err := call(compileGEMM); err != nil {
				return nil, err
			}

		case program.OP_M_RO_PE_ROTATE:
			if err := call(compileMRoPE); err != nil {
				return nil, err
			}
		case program.OP_RO_PE_ROTATE:
			if err := call(compileRoPE); err != nil {
				return nil, err
			}
		case program.OP_KV_STORE:
			if err := call(compileKVStore); err != nil {
				return nil, err
			}
		case program.OP_ATTN_BLOCK_MASS:
			if err := call(compileAttnMass); err != nil {
				return nil, err
			}
		case program.OP_FLASH_ATTENTION:
			if err := call(compileFlashAttention); err != nil {
				return nil, err
			}

		case program.OP_PLE_UPDATE:
			if err := call(compilePLEUpdate); err != nil {
				return nil, err
			}

		case program.OP_SWI_GLU, program.OP_GE_GLU:
			if err := call(compileGLU); err != nil {
				return nil, err
			}
		case program.OP_GELU:
			if err := call(compileGELU); err != nil {
				return nil, err
			}
		case program.OP_SI_LU:
			if err := call(compileSiLU); err != nil {
				return nil, err
			}
		case program.OP_SIGMOID:
			if err := call(compileSigmoid); err != nil {
				return nil, err
			}
		case program.OP_ELEMENTWISE_MUL:
			if err := call(compileElementwiseMul); err != nil {
				return nil, err
			}
		case program.OP_ADD_BIAS:
			if err := call(compileAddBias); err != nil {
				return nil, err
			}
		case program.OP_SCALE:
			if err := call(compileScale); err != nil {
				return nil, err
			}
		case program.OP_ELEMENTWISE_ADD:
			if err := call(compileElementwiseAdd); err != nil {
				return nil, err
			}
		case program.OP_CLAMP:
			if err := call(compileClamp); err != nil {
				return nil, err
			}
		case program.OP_QUICK_GELU:
			if err := call(compileQuickGELU); err != nil {
				return nil, err
			}

		case program.OP_SLICE:
			if err := call(compileSlice); err != nil {
				return nil, err
			}
		case program.OP_TRANSPOSE_PERMUTE:
			if err := call(compileTransposePermute); err != nil {
				return nil, err
			}
		case program.OP_SOFTMAX_ROWS:
			if err := call(compileSoftmaxRows); err != nil {
				return nil, err
			}
		case program.OP_HADAMARD:
			if err := call(compileHadamard); err != nil {
				return nil, err
			}
		case program.OP_MOE_ROUTE:
			if err := call(compileMoERoute); err != nil {
				return nil, err
			}
		case program.OP_MOE_GATE_UP, program.OP_MOE_UP, program.OP_MOE_DOWN:
			if err := call(compileMoEExpert); err != nil {
				return nil, err
			}
		case program.OP_MOE_COMBINE:
			if err := call(compileMoECombine); err != nil {
				return nil, err
			}

		case program.OP_RMS_NORM_GROUPED:
			if err := call(compileRMSNormGrouped); err != nil {
				return nil, err
			}
		case program.OP_HC_MIX:
			if err := call(compileHCMix); err != nil {
				return nil, err
			}
		case program.OP_SIGMOID_GATED_ADD:
			if err := call(compileSigmoidGatedAdd); err != nil {
				return nil, err
			}
		case program.OP_PLE_NGRAM_GATE:
			if err := call(compilePLENgramGate); err != nil {
				return nil, err
			}
		case program.OP_QSA_GROUP_KEY:
			if err := call(compileQSAGroupKey); err != nil {
				return nil, err
			}
		case program.OP_QSA_SCORE:
			if err := call(compileQSAScore); err != nil {
				return nil, err
			}
		case program.OP_QSA_SELECT:
			if err := call(compileQSASelect); err != nil {
				return nil, err
			}
		case program.OP_INKLING_DEPTH_MIX:
			if err := call(compileInklingDepthMix); err != nil {
				return nil, err
			}
		case program.OP_INKLING_ROW_CLIP:
			if err := call(compileInklingRowClip); err != nil {
				return nil, err
			}
		case program.OP_INKLING_SHORT_CONV:
			if err := call(compileInklingShortConv); err != nil {
				return nil, err
			}
		case program.OP_INKLING_LOOP_PREP:
			if err := call(compileInklingLoopPrep); err != nil {
				return nil, err
			}
		case program.OP_INKLING_LOOP_MIX:
			if err := call(compileInklingLoopMix); err != nil {
				return nil, err
			}

		case program.OP_CLAMPED_SQUARE_RELU:
			if err := call(compileClampedSquareReLU); err != nil {
				return nil, err
			}
		case program.OP_STREAM_READ:
			if err := call(compileStreamRead); err != nil {
				return nil, err
			}
		case program.OP_STREAM_WRITE:
			if err := call(compileStreamWrite); err != nil {
				return nil, err
			}
		case program.OP_DELTA_PRODUCT:
			if err := call(compileDeltaProduct); err != nil {
				return nil, err
			}
		case program.OP_TOKEN_SELECT:
			if err := call(compileTokenSelect); err != nil {
				return nil, err
			}
		case program.OP_FLASH_ATTENTION_MASKED:
			if err := call(compileFlashAttentionMasked); err != nil {
				return nil, err
			}

		case program.OP_CAUSAL_CONV_1_D_SI_LU:
			if err := call(compileCausalConv1DSiLU); err != nil {
				return nil, err
			}
		case program.OP_GATED_DELTA_RULE:
			if err := call(compileGatedDeltaRule); err != nil {
				return nil, err
			}
		case program.OP_DEINTERLEAVE_HALVES:
			if err := call(compileDeinterleaveHalves); err != nil {
				return nil, err
			}
		case program.OP_DEINTERLEAVE_QKV:
			if err := call(compileDeinterleaveQKV); err != nil {
				return nil, err
			}

		case program.OP_GROUP_NORM:
			if err := call(compileGroupNorm); err != nil {
				return nil, err
			}
		case program.OP_UPSAMPLE_2_D:
			if err := call(compileUpsample2D); err != nil {
				return nil, err
			}
		case program.OP_CONV_2_D:
			if err := call(compileConv2D); err != nil {
				return nil, err
			}
		case program.OP_COMPUTE_EULER_SCHEDULE:
			if err := call(compileComputeEulerSchedule); err != nil {
				return nil, err
			}
		case program.OP_CONV_TRANSPOSE_2_D:
			if err := call(compileConvTranspose2D); err != nil {
				return nil, err
			}
		case program.OP_POOL_2_D:
			if err := call(compilePool2D); err != nil {
				return nil, err
			}
		case program.OP_CFG_GUIDANCE:
			if err := call(compileCFGGuidance); err != nil {
				return nil, err
			}
		case program.OP_CFG_RESCALE:
			if err := call(compileCFGRescale); err != nil {
				return nil, err
			}
		case program.OP_CONCAT_DUAL_EMB:
			if err := call(compileConcatDualEmb); err != nil {
				return nil, err
			}
		case program.OP_BIAS_ADD_NCHW:
			if err := call(compileBiasAddNCHW); err != nil {
				return nil, err
			}

		default:
			return nil, fmt.Errorf("CompileProgram: unsupported opcode %d at index %d", op.OpCode, i)
		}

	}

	constBufSize := int64(len(pool.bytes))
	if constBufSize == 0 {
		constBufSize = 4
	}
	constBuf, err := driver.Alloc(constBufSize)
	if err != nil {
		return nil, fmt.Errorf("CompileProgram: allocating constants buffer: %w", err)
	}
	if len(pool.bytes) > 0 {
		if err := driver.MemcpyH2D(constBuf, pool.bytes); err != nil {
			return nil, fmt.Errorf("CompileProgram: uploading constants: %w", err)
		}
	}

	pcbCap := len(planned)
	if pcbCap == 0 {
		pcbCap = 1
	}
	pcb, err := driver.NewPlannedCommandBuffer(pcbCap)
	if err != nil {
		return nil, fmt.Errorf("CompileProgram: allocating ICB: %w", err)
	}

	resSet := map[uintptr]backend.DevicePtr{}
	roSet := map[uintptr]bool{}
	markRO := func(p backend.DevicePtr) {
		if p != nil && p.Uintptr() != 0 {
			roSet[p.Uintptr()] = true
		}
	}
	track := func(p backend.DevicePtr) {
		if p != nil && p.Uintptr() != 0 {
			resSet[p.Uintptr()] = p
		}
	}
	track(bufs.ActPool)
	track(bufs.Weights)
	markRO(bufs.Weights)
	for _, cb := range bufs.WeightChunks.Buffers {
		track(cb)
		markRO(cb)
	}
	track(bufs.KV)
	for _, cb := range bufs.KVChunks.Buffers {
		track(cb)
	}
	track(bufs.KVQuant)
	track(bufs.State)
	track(constBuf)
	markRO(constBuf)

	for idx, pc := range planned {
		fn, err := resolveICBKernel(driver, module, pc.kernel)
		if err != nil {
			return nil, fmt.Errorf("CompileProgram: command %d (%s): %w", idx, pc.kernel, err)
		}
		for d := 0; d < 3; d++ {
			if pc.grid[d] == 0 || pc.tg[d] == 0 {
				return nil, fmt.Errorf("CompileProgram: command %d (%s) has a zero dispatch dimension: grid=%v tg=%v",
					idx, pc.kernel, pc.grid, pc.tg)
			}
		}
		if mt, ok := fn.(interface{ MaxThreads() int }); ok {
			if limit := mt.MaxThreads(); limit > 0 {
				if got := int(pc.tg[0]) * int(pc.tg[1]) * int(pc.tg[2]); got > limit {
					return nil, fmt.Errorf("CompileProgram: command %d (%s) dispatches %d threads per threadgroup, over the pipeline's limit of %d",
						idx, pc.kernel, got, limit)
				}
			}
		}
		if n := len(pc.bufArgs) + len(pc.constOffsets) + len(pc.trailingBufArgs); n > maxKernelBuffers {
			return nil, fmt.Errorf("CompileProgram: command %d (%s) binds %d buffers, over the %d the ICB allows",
				idx, pc.kernel, n, maxKernelBuffers)
		}
		cmd := pcb.CommandAtIndex(idx)
		cmd.SetComputePipelineState(fn)
		argIdx := 0
		for _, b := range pc.bufArgs {
			cmd.SetKernelBuffer(b, 0, argIdx)
			track(b)
			argIdx++
		}
		for _, off := range pc.constOffsets {
			cmd.SetKernelBuffer(constBuf.Offset(off, 4), 0, argIdx)
			argIdx++
		}
		for _, b := range pc.trailingBufArgs {
			cmd.SetKernelBuffer(b, 0, argIdx)
			track(b)
			argIdx++
		}
		cmd.ConcurrentDispatchThreadgroups(pc.grid, pc.tg)
		if idx > 0 && planned[idx-1].barrierAfter {
			cmd.SetBarrier()
		}
	}

	pools := map[uintptr]struct {
		name string
		ptr  backend.DevicePtr
	}{}
	addPool := func(name string, p backend.DevicePtr) {
		if p != nil && p.Uintptr() != 0 && p.Size() > 0 {
			pools[p.Uintptr()] = struct {
				name string
				ptr  backend.DevicePtr
			}{name, p}
		}
	}
	addPool("ActPool", bufs.ActPool)
	addPool("KV", bufs.KV)
	for ci, cb := range bufs.KVChunks.Buffers {
		addPool(fmt.Sprintf("KVChunk%d", ci), cb)
	}
	addPool("KVQuant", bufs.KVQuant)
	addPool("DeltaNetState", bufs.DeltaNetState)
	addPool("DeltaNetConvHistory", bufs.DeltaNetConvHistory)
	addPool("SeqPos", bufs.SeqPos)
	addPool("MRoPEPositions", bufs.MRoPEPositions)
	addPool("MRoPEBlockPositions", bufs.MRoPEBlockPositions)
	addPool("HadamardSigns", bufs.HadamardSigns)
	addPool("MoETable", bufs.MoETable)
	addPool("MoEUsage", bufs.MoEUsage)
	addPool("LoRA", bufs.LoRA)
	addPool("Weights", bufs.Weights)
	for ci, cb := range bufs.WeightChunks.Buffers {
		addPool(fmt.Sprintf("WeightChunk%d", ci), cb)
	}
	var audits []rangeAudit
	for _, pc := range planned {
		checkArgs := func(args []backend.DevicePtr, base int) {
			for ai, v := range args {
				if v == nil {
					continue
				}
				pool, ok := pools[v.Uintptr()]
				if !ok {
					continue
				}
				if a, bad := auditBinding(pc.kernel, base+ai, pool.name, pool.ptr, v); bad {
					audits = append(audits, a)
				}
			}
		}
		checkArgs(pc.bufArgs, 0)
		checkArgs(pc.trailingBufArgs, len(pc.bufArgs)+len(pc.constOffsets))
	}
	if len(audits) > 0 {
		var b strings.Builder
		for i, a := range audits {
			if i == 8 {
				fmt.Fprintf(&b, "\n  ... and %d more", len(audits)-8)
				break
			}
			fmt.Fprintf(&b, "\n  %s", a)
		}
		return nil, fmt.Errorf("CompileProgram: %d out-of-range buffer binding(s):%s", len(audits), b.String())
	}

	if opt, ok := driver.(interface {
		OptimizePlannedCommandBuffer(backend.PlannedCommandBuffer, int) error
	}); ok && len(planned) > 0 {
		if err := opt.OptimizePlannedCommandBuffer(pcb, len(planned)); err != nil {
			return nil, fmt.Errorf("CompileProgram: optimizing ICB: %w", err)
		}
	}

	resources := make([]backend.DevicePtr, 0, len(resSet))
	resourcesRO := make([]backend.DevicePtr, 0, len(roSet))
	resourcesRW := make([]backend.DevicePtr, 0, len(resSet))
	for h, p := range resSet {
		resources = append(resources, p)
		if roSet[h] {
			resourcesRO = append(resourcesRO, p)
		} else {
			resourcesRW = append(resourcesRW, p)
		}
	}

	return &CompiledProgram{
		ICB: pcb, NumCommands: len(planned), ConstBuf: constBuf,
		Resources: resources, ResourcesRO: resourcesRO, ResourcesRW: resourcesRW,
		driver: driver, state: bufs.State,
	}, nil
}

// resolveICBKernel is the function of a kernel on this driver. A backend whose
// command buffers take every argument as a device pointer (CUDA, ROCm) defines
// a pointer-argument _icb twin for each kernel with by-value scalars; a kernel
// without one already takes only pointers and is its own entry point.
func resolveICBKernel(driver backend.GPUDriver, module backend.Module, kernel backend.KernelName) (backend.Function, error) {
	if t, ok := driver.(interface{ NeedsPointerArgICBKernels() bool }); ok && t.NeedsPointerArgICBKernels() {
		if fn, err := driver.GetFunction(module, strings.TrimSuffix(kernel, "_kernel")+"_icb_kernel"); err == nil {
			return fn, nil
		}
	}
	return driver.GetFunction(module, kernel)
}
