package bench

// The attention of a block-diffusion pass: one 32-row block of Qwen3-0.6B (16 query heads over 8 KV heads, head dim
// 128) attending bidirectionally inside the block and causally to the cache before it, 28 layers deep, compiled to
// one command buffer the way the pass runs. This is the matrix-unit path of flash_decode_partial_kernel.

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

// BenchmarkCompileProgram_BlockAttention reports the attention time of one pass at a few cache lengths before the
// block; the time grows with them, so a change to the kernel shows at the longest.
func BenchmarkCompileProgram_BlockAttention(b *testing.B) {
	const rows, nH, nKV, hd, layers, maxSeq = 32, 16, 8, 128, 28, 4096
	for _, start := range []int{32, 288, 1024} {
		b.Run(fmt.Sprintf("cache%d", start), func(b *testing.B) {
			bh := harness.NewRaw(b)
			defer bh.Close()
			d := bh.D

			kPlane := nKV * maxSeq * hd
			oQ := uint64(0)
			oAttn := oQ + rows*nH*hd
			oPart := oAttn + rows*nH*hd
			total := int(oPart) + rows*nH*16*(hd+2) + 64

			dKV := bh.AllocFloats(b, harness.GenerateRandomFloats(3, 2*kPlane, -1, 1))
			defer d.Free(dKV)
			// Tree rows: position, KV slot, visibility mask of the block's 32 slots, empty upper mask, block base.
			seq := make([]int32, 5*rows)
			for r := 0; r < rows; r++ {
				seq[r], seq[rows+r], seq[2*rows+r], seq[3*rows+r], seq[4*rows+r] = int32(start+r), int32(start+r), -1, 0, int32(start)
			}
			dSeq := bh.AllocFloats(b, unsafe.Slice((*float32)(unsafe.Pointer(&seq[0])), len(seq)))
			defer d.Free(dSeq)
			require.NoError(b, bh.RT.EnsureBuffers(total))
			q := harness.GenerateRandomFloats(5, rows*nH*hd, -1, 1)
			require.NoError(b, d.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(len(q))*4), unsafe.Slice((*byte)(unsafe.Pointer(&q[0])), len(q)*4)))

			kb := gprogram.NewProgramBuilder()
			for l := 0; l < layers; l++ {
				kb.FlashAttentionBatchedDecodeSplitRing(oQ, 0, uint64(kPlane), oAttn, oPart, rows, nH, nKV, hd, float32(1/math.Sqrt(hd)), 0, 0, 0)
			}
			prog, err := kb.Build()
			require.NoError(b, err)
			st := gprogram.VMRuntimeState{TokenPos: int32(start + rows - 1), MaxSeqLen: maxSeq, ActiveBatchSize: rows, MaxTokensToGen: 1}
			st.Pad[0] = uint32(total)
			st.Pad[1] = uint32(2 * kPlane)
			st.Pad[2] = rows
			st.Pad[3] = 1
			bufs := gengine.VMBuffers{KV: dKV, SeqPos: dSeq}
			run := func() {
				require.NoError(b, bh.RT.ExecutePlanned(bh.Ctx, prog, st, total, bufs))
				require.NoError(b, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(b, d.SynchronizeDevice())
			}
			for i := 0; i < 5; i++ {
				run()
			}
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				run()
			}
			b.ReportMetric(float64(b.Elapsed().Microseconds())/1000/float64(b.N), "ms/pass")
		})
	}
}
