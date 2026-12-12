package bench

// GPU-time dominated benchmarks of the attention and KV cache family: one op is a chain of flash-decode partial (or
// merge, or KV store) dispatches, each over a different KV region the way consecutive layers are, closed by one
// commit and sync, with a few warm-up ops before the timer. The grid is the compiler's (flashDecodeGrid: one
// simdgroup per (row, head, split) item, threadgroups of 256). These are what the kernel optimisation pass of
// platform/KERNEL_OPTIMIZATION.md measures with -benchtime 10x.

import (
	"fmt"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// attnPerfShape is one attention geometry: rows query rows of one sequence at positions pos0 .. pos0 + rows - 1.
type attnPerfShape struct {
	name                     string
	nHeads, nKVHeads, hd     uint32
	rows, pos0, maxSeq, reps int
}

// attnPerfShapes are the decode step at a 4k context and a 512-row prefill tile of Gemma 4 E4B (8 over 2 heads, head
// dim 256 and 512), Qwen3 (32 over 8, head dim 128) and Qwen3-30B-A3B (32 over 4: gqa 8 takes the matrix-unit walk).
var attnPerfShapes = []attnPerfShape{
	{"decode/h8kv2_hd256_ctx4096", 8, 2, 256, 1, 4095, 4096, 16},
	{"decode/h8kv2_hd512_ctx4096", 8, 2, 512, 1, 4095, 4096, 8},
	{"decode/h32kv8_hd128_ctx4096", 32, 8, 128, 1, 4095, 4096, 16},
	{"decode/h32kv4_hd128_ctx4096", 32, 4, 128, 1, 4095, 4096, 16},
	{"prefill/h8kv2_hd256_T512_pos1024", 8, 2, 256, 512, 1024, 2048, 2},
	{"prefill/h32kv8_hd128_T512_pos1024", 32, 8, 128, 512, 1024, 2048, 2},
	{"prefill/h32kv4_hd128_T512_pos1024", 32, 4, 128, 512, 1024, 2048, 2},
}

// attnKVFormat is a KV cache format: the partial and store kernels of it, the bytes of one head-dim row and a filler of
// valid cache contents.
type attnKVFormat struct {
	name    string
	partial backend.KernelName
	store   backend.KernelName
	rowB    func(hd int) int
	fill    func(rng *rand.Rand, b []byte)
}

func attnKVFormats() []attnKVFormat {
	f32 := func(rng *rand.Rand, b []byte) {
		f := unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
		for i := range f {
			f[i] = rng.Float32()*0.4 - 0.2
		}
	}
	// q8_0 block: f32 scale, 32 int8; q4_1 block: f32 d, f32 m, 16 bytes of nibbles.
	q80 := func(rng *rand.Rand, b []byte) {
		for o := 0; o+36 <= len(b); o += 36 {
			*(*float32)(unsafe.Pointer(&b[o])) = 0.002
			for i := 0; i < 32; i++ {
				b[o+4+i] = byte(rng.Intn(256))
			}
		}
	}
	q41 := func(rng *rand.Rand, b []byte) {
		for o := 0; o+24 <= len(b); o += 24 {
			*(*float32)(unsafe.Pointer(&b[o])) = 0.02
			*(*float32)(unsafe.Pointer(&b[o+4])) = -0.15
			for i := 0; i < 16; i++ {
				b[o+8+i] = byte(rng.Intn(256))
			}
		}
	}
	return []attnKVFormat{
		{"f32", backend.KERNEL_FLASH_DECODE_PARTIAL, backend.KERNEL_KV_STORE, func(hd int) int { return hd * 4 }, f32},
		{"q8_0", backend.FlashDecodePartialQuantKernel("q8_0"), backend.KVStoreQuantKernel("q8_0"), func(hd int) int { return hd / 32 * 36 }, q80},
		{"q4_1", backend.FlashDecodePartialQuantKernel("q4_1"), backend.KVStoreQuantKernel("q4_1"), func(hd int) int { return hd / 32 * 24 }, q41},
	}
}

// attnPerfEnv holds the device buffers of one shape and format: reps K and V regions, queries, partials, output,
// the state block, the per-row positions and the scalar arguments.
type attnPerfEnv struct {
	bh                 *harness.Raw
	s                  attnPerfShape
	kvBytes            int64
	dK, dV, dQ, dP, dO backend.DevicePtr
	dState, dSeqPos    backend.DevicePtr
	consts             []backend.DevicePtr
	qFloats, pFloats   int64
}

func newAttnPerfEnv(b *testing.B, bh *harness.Raw, s attnPerfShape, f attnKVFormat) *attnPerfEnv {
	e := &attnPerfEnv{bh: bh, s: s}
	rng := rand.New(rand.NewSource(11))
	e.kvBytes = int64(s.nKVHeads) * int64(s.maxSeq) * int64(f.rowB(int(s.hd)))
	e.kvBytes = (e.kvBytes + 255) &^ 255
	region := make([]byte, e.kvBytes)
	alloc := func(n int64) backend.DevicePtr {
		p, err := bh.D.Alloc(n)
		require.NoError(b, err)
		return p
	}
	e.dK, e.dV = alloc(e.kvBytes*int64(s.reps)), alloc(e.kvBytes*int64(s.reps))
	for r := 0; r < s.reps; r++ {
		for _, p := range []backend.DevicePtr{e.dK, e.dV} {
			f.fill(rng, region)
			require.NoError(b, bh.D.MemcpyH2D(p.Offset(int64(r)*e.kvBytes, e.kvBytes), region))
		}
	}
	e.qFloats = int64(s.rows) * int64(s.nHeads) * int64(s.hd)
	e.dQ = bh.AllocFloats(b, harness.GenerateRandomFloats(3, int(e.qFloats), -0.5, 0.5))
	e.pFloats = int64(s.rows) * int64(s.nHeads) * 16 * int64(s.hd+2)
	e.dP = bh.AllocFloats(b, harness.GenerateRandomFloats(5, int(e.pFloats), -0.5, 0.5))
	e.dO = alloc(e.qFloats * 4)

	sw := make([]uint32, 16)
	sw[0], sw[1], sw[3], sw[13] = uint32(s.pos0+s.rows-1), uint32(s.maxSeq), uint32(s.rows), uint32(s.rows)
	e.dState = alloc(int64(len(sw)) * 4)
	require.NoError(b, bh.D.MemcpyH2D(e.dState, unsafe.Slice((*byte)(unsafe.Pointer(&sw[0])), len(sw)*4)))
	pos := make([]int32, 5*s.rows)
	for i := 0; i < s.rows; i++ {
		pos[i] = int32(s.pos0 + i)
	}
	e.dSeqPos = alloc(int64(len(pos)) * 4)
	require.NoError(b, bh.D.MemcpyH2D(e.dSeqPos, harness.IntsBytes(pos)))
	e.consts = []backend.DevicePtr{
		fixtures.MkC(b, bh, uint32(s.rows)), fixtures.MkC(b, bh, s.nHeads), fixtures.MkC(b, bh, s.nKVHeads), fixtures.MkC(b, bh, s.hd),
		fixtures.MkC(b, bh, 0), fixtures.MkCF(b, bh, 0.0625), fixtures.MkCF(b, bh, 0), fixtures.MkC(b, bh, 0),
		fixtures.MkC(b, bh, 2), // kv store flags: batched decode
	}
	return e
}

func (e *attnPerfEnv) free() {
	for _, p := range append([]backend.DevicePtr{e.dK, e.dV, e.dQ, e.dP, e.dO, e.dState, e.dSeqPos}, e.consts...) {
		e.bh.D.Free(p)
	}
}

func (e *attnPerfEnv) resources() []backend.DevicePtr {
	return append([]backend.DevicePtr{e.dK, e.dV, e.dQ, e.dP, e.dO, e.dState, e.dSeqPos}, e.consts...)
}

// seqPos is the per-row position buffer for a prefill tile, null for a decode step (tokenPos from state).
func (e *attnPerfEnv) seqPos() backend.DevicePtr {
	if e.s.rows > 1 {
		return e.dSeqPos
	}
	return nil
}

// runAttnChain encodes one command per rep with enc, all separated by barriers, and times the whole chain.
func runAttnChain(b *testing.B, e *attnPerfEnv, kernel backend.KernelName, enc func(cmd backend.PlannedComputeCommand, r int)) {
	b.ReportAllocs()
	fn, err := e.bh.ICBKernel(kernel)
	require.NoError(b, err)
	reps := e.s.reps
	icb, err := e.bh.D.NewPlannedCommandBuffer(reps)
	require.NoError(b, err)
	for r := 0; r < reps; r++ {
		cmd := icb.CommandAtIndex(r)
		cmd.SetComputePipelineState(fn)
		enc(cmd, r)
		cmd.SetBarrier()
	}
	res := e.resources()
	chain := func() {
		require.NoError(b, e.bh.D.ExecutePlannedBulk(icb, reps, e.bh.Ctx.Stream, res))
		require.NoError(b, e.bh.D.CommitDeferred(e.bh.Ctx.Stream))
		require.NoError(b, e.bh.D.SynchronizeDevice())
	}
	for range 5 {
		chain()
	}
	b.ResetTimer()
	for range b.N {
		chain()
	}
	b.StopTimer()
	b.ReportMetric(b.Elapsed().Seconds()/float64(b.N)/float64(reps)*1e6, "us/dispatch")
}

// flashPerfGrid is the compiler's flashDecodeGrid: one simdgroup per (row, head, split) item in threadgroups of 256.
func flashPerfGrid(s attnPerfShape) (grid, tg [3]uint32) {
	items := uint32(s.rows) * s.nHeads * 16
	return [3]uint32{(items + 7) / 8, 1, 1}, [3]uint32{256, 1, 1}
}

// BenchmarkAttentionFamily_FlashDecodePartial measures flash_decode_partial_kernel and its quantised-KV twins.
func BenchmarkAttentionFamily_FlashDecodePartial(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, f := range attnKVFormats() {
		for _, s := range attnPerfShapes {
			if f.name != "f32" && s.rows > 1 && s.nKVHeads != 2 {
				continue
			}
			b.Run(fmt.Sprintf("%s/%s", f.name, s.name), func(b *testing.B) {
				e := newAttnPerfEnv(b, bh, s, f)
				defer e.free()
				grid, tg := flashPerfGrid(s)
				runAttnChain(b, e, f.partial, func(cmd backend.PlannedComputeCommand, r int) {
					cmd.SetKernelBuffer(e.dQ, 0, 0)
					cmd.SetKernelBuffer(e.dK.Offset(int64(r)*e.kvBytes, e.kvBytes), 0, 1)
					cmd.SetKernelBuffer(e.dV.Offset(int64(r)*e.kvBytes, e.kvBytes), 0, 2)
					cmd.SetKernelBuffer(e.dP, 0, 3)
					cmd.SetKernelBuffer(e.dState, 0, 4)
					for i := 0; i < 8; i++ {
						cmd.SetKernelBuffer(e.consts[i], 0, 5+i)
					}
					cmd.SetKernelBuffer(e.seqPos(), 0, 13)
					cmd.ConcurrentDispatchThreadgroups(grid, tg)
				})
			})
		}
	}
}

// BenchmarkAttentionFamily_FlashDecodePartialRelB measures flash_decode_partial_relb_kernel at Inkling 2 Mini's
// attention shape (24 query heads over 8 KV heads, head dim 128, a 16-wide relative vector, extent 1024) with the
// compiler's relBiasGrid (one simdgroup per (row, head), at least one threadgroup per core).
func BenchmarkAttentionFamily_FlashDecodePartialRelB(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const nRel, extent = 16, 1024
	for _, s := range []attnPerfShape{
		{"decode/h24kv8_hd128_ctx4096", 24, 8, 128, 1, 4095, 4096, 16},
		{"prefill/h24kv8_hd128_T512_pos1024", 24, 8, 128, 512, 1024, 2048, 2},
	} {
		b.Run(s.name, func(b *testing.B) {
			e := newAttnPerfEnv(b, bh, s, attnKVFormats()[0])
			defer e.free()
			dRel := bh.AllocFloats(b, harness.GenerateRandomFloats(9, s.rows*int(s.nHeads)*nRel, -0.5, 0.5))
			defer bh.D.Free(dRel)
			dTable := bh.AllocFloats(b, harness.GenerateRandomFloats(10, extent*nRel, -0.5, 0.5))
			defer bh.D.Free(dTable)
			cRel, cExt := fixtures.MkC(b, bh, nRel), fixtures.MkC(b, bh, extent)
			defer bh.D.Free(cRel)
			defer bh.D.Free(cExt)
			grid, tg := [3]uint32{harness.Groups(bh.D), 1, 1}, [3]uint32{256, 1, 1}
			grid[0] = max(grid[0], (uint32(s.rows)*s.nHeads+7)/8)
			runAttnChain(b, e, backend.FlashDecodePartialRelBKernel(""), func(cmd backend.PlannedComputeCommand, r int) {
				cmd.SetKernelBuffer(e.dQ, 0, 0)
				cmd.SetKernelBuffer(e.dK.Offset(int64(r)*e.kvBytes, e.kvBytes), 0, 1)
				cmd.SetKernelBuffer(e.dV.Offset(int64(r)*e.kvBytes, e.kvBytes), 0, 2)
				cmd.SetKernelBuffer(e.dP, 0, 3)
				cmd.SetKernelBuffer(e.dState, 0, 4)
				cmd.SetKernelBuffer(dRel, 0, 5)
				cmd.SetKernelBuffer(dTable, 0, 6)
				for i := 0; i < 8; i++ {
					cmd.SetKernelBuffer(e.consts[i], 0, 7+i)
				}
				cmd.SetKernelBuffer(cRel, 0, 15)
				cmd.SetKernelBuffer(cExt, 0, 16)
				cmd.SetKernelBuffer(e.dSeqPos, 0, 17)
				cmd.ConcurrentDispatchThreadgroups(grid, tg)
			})
		})
	}
}

// BenchmarkAttentionFamily_FlashDecodeMerge measures flash_decode_merge_kernel over full split records.
func BenchmarkAttentionFamily_FlashDecodeMerge(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, s := range attnPerfShapes {
		b.Run(s.name, func(b *testing.B) {
			s.reps = 64
			e := newAttnPerfEnv(b, bh, s, attnKVFormats()[0])
			defer e.free()
			grid, tg := flashPerfGrid(s)
			runAttnChain(b, e, backend.KERNEL_FLASH_DECODE_MERGE, func(cmd backend.PlannedComputeCommand, r int) {
				cmd.SetKernelBuffer(e.dP, 0, 0)
				cmd.SetKernelBuffer(e.dO, 0, 1)
				cmd.SetKernelBuffer(e.dState, 0, 2)
				cmd.SetKernelBuffer(e.consts[0], 0, 3)
				cmd.SetKernelBuffer(e.consts[1], 0, 4)
				cmd.SetKernelBuffer(e.consts[3], 0, 5)
				cmd.SetKernelBuffer(e.consts[4], 0, 6)
				cmd.ConcurrentDispatchThreadgroups(grid, tg)
			})
		})
	}
}

// BenchmarkAttentionFamily_KVStore measures the KV store of a 512-row prefill tile with the compiler's grids
// (kv_store_kernel: one threadgroup of min(nKVHeads * headDim, 1024); the quantised stores: (blocks, 16) x 32).
func BenchmarkAttentionFamily_KVStore(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, f := range attnKVFormats() {
		for _, s := range attnPerfShapes {
			if s.rows == 1 || s.nKVHeads != 2 {
				continue
			}
			b.Run(fmt.Sprintf("%s/%s", f.name, s.name), func(b *testing.B) {
				s.reps = 16
				e := newAttnPerfEnv(b, bh, s, f)
				defer e.free()
				grid, tg := [3]uint32{1, 1, 1}, [3]uint32{min(s.nKVHeads*s.hd, 1024), 1, 1}
				if f.name != "f32" {
					grid, tg = [3]uint32{s.nKVHeads * s.hd / 32, 16, 1}, [3]uint32{32, 1, 1}
				}
				runAttnChain(b, e, f.store, func(cmd backend.PlannedComputeCommand, r int) {
					cmd.SetKernelBuffer(e.dQ, 0, 0)
					cmd.SetKernelBuffer(e.dQ, 0, 1)
					cmd.SetKernelBuffer(e.dK.Offset(int64(r)*e.kvBytes, e.kvBytes), 0, 2)
					cmd.SetKernelBuffer(e.dV.Offset(int64(r)*e.kvBytes, e.kvBytes), 0, 3)
					cmd.SetKernelBuffer(e.dState, 0, 4)
					cmd.SetKernelBuffer(e.consts[2], 0, 5)
					cmd.SetKernelBuffer(e.consts[3], 0, 6)
					cmd.SetKernelBuffer(e.consts[4], 0, 7)
					cmd.SetKernelBuffer(e.consts[8], 0, 8)
					cmd.SetKernelBuffer(e.dSeqPos, 0, 9)
					cmd.ConcurrentDispatchThreadgroups(grid, tg)
				})
			})
		}
	}
}
