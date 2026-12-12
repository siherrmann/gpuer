package bench

import (
	"fmt"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

func benchFlashDecode(b *testing.B, s fixtures.BatchedShape, B int) {
	const reps = 20
	bh := harness.NewRaw(b)
	defer bh.Close()

	qData, kvData := fixtures.MkBatchedInputs(s, B)
	qDim := s.QElems(B)
	scratch := s.Scratch(B)
	kFloats := int64(B) * s.KvSeq()

	actBuf, err := bh.D.Alloc((qDim + qDim + scratch) * 4)
	require.NoError(b, err)
	defer bh.D.Free(actBuf)
	require.NoError(b, bh.D.MemcpyH2D(actBuf.Offset(0, qDim*4), qData))

	dKV, err := bh.D.Alloc(2 * kFloats * 4)
	require.NoError(b, err)
	defer bh.D.Free(dKV)
	require.NoError(b, bh.D.MemcpyH2D(dKV, kvData))

	sw := make([]uint32, 16)
	sw[0] = s.TokenPos
	sw[1] = s.MaxSeqLen
	sw[3] = 1
	dState, err := bh.D.Alloc(int64(len(sw)) * 4)
	require.NoError(b, err)
	defer bh.D.Free(dState)
	require.NoError(b, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&sw[0])), len(sw)*4)))

	consts := []backend.DevicePtr{
		fixtures.MkC(b, bh, uint32(B)), fixtures.MkC(b, bh, s.NHeads), fixtures.MkC(b, bh, s.NKVHeads), fixtures.MkC(b, bh, s.HeadDim),
		fixtures.MkC(b, bh, s.WindowSize), fixtures.MkCF(b, bh, 1.0/16.0), fixtures.MkCF(b, bh, 0.0), fixtures.MkC(b, bh, 0),
	}
	defer func() {
		for _, p := range consts {
			bh.D.Free(p)
		}
	}()
	grid, tg := fixtures.FlashGridTG(bh)
	off := qDim + qDim

	fnP, err := bh.ICBKernel("flash_decode_partial_kernel")
	require.NoError(b, err)
	fnM, err := bh.ICBKernel("flash_decode_merge_kernel")
	require.NoError(b, err)

	icb, err := bh.D.NewPlannedCommandBuffer(2 * reps)
	require.NoError(b, err)
	for r := 0; r < reps; r++ {
		cmd := icb.CommandAtIndex(2 * r)
		cmd.SetComputePipelineState(fnP)
		cmd.SetKernelBuffer(actBuf.Offset(0, qDim*4), 0, 0)
		cmd.SetKernelBuffer(dKV.Offset(0, kFloats*4), 0, 1)
		cmd.SetKernelBuffer(dKV.Offset(kFloats*4, kFloats*4), 0, 2)
		cmd.SetKernelBuffer(actBuf.Offset(off*4, scratch*4), 0, 3)
		cmd.SetKernelBuffer(dState, 0, 4)
		for i, cb := range consts {
			cmd.SetKernelBuffer(cb, 0, 5+i)
		}
		cmd.ConcurrentDispatchThreadgroups(grid, tg)

		cmd = icb.CommandAtIndex(2*r + 1)
		cmd.SetComputePipelineState(fnM)
		cmd.SetKernelBuffer(actBuf.Offset(off*4, scratch*4), 0, 0)
		cmd.SetKernelBuffer(actBuf.Offset(qDim*4, qDim*4), 0, 1)
		cmd.SetKernelBuffer(dState, 0, 2)
		cmd.SetKernelBuffer(consts[0], 0, 3)
		cmd.SetKernelBuffer(consts[1], 0, 4)
		cmd.SetKernelBuffer(consts[3], 0, 5)
		cmd.SetKernelBuffer(consts[4], 0, 6)
		cmd.ConcurrentDispatchThreadgroups(grid, tg)
		cmd.SetBarrier()
	}
	for r := 0; r+1 < reps; r++ {
		icb.CommandAtIndex(2 * (r + 1)).SetBarrier()
	}

	res := append([]backend.DevicePtr{actBuf, dKV, dState}, consts...)
	run := func() {
		require.NoError(b, bh.D.ExecutePlannedBulk(icb, 2*reps, bh.Ctx.Stream, res))
		require.NoError(b, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	for i := 0; i < 15; i++ {
		run()
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	per := b.Elapsed().Seconds() / float64(b.N) / float64(reps)
	b.ReportMetric(per*1e6, "us/decode")
	b.ReportMetric(per*1e6/float64(B), "us/seq")
}

func BenchmarkFlashDecodeBatched(b *testing.B) {
	for _, s := range []fixtures.BatchedShape{fixtures.BatchedSWA, fixtures.BatchedGlobal} {
		for _, B := range []int{1, 2, 4, 8, 16} {
			b.Run(fmt.Sprintf("%s/B%02d/batched", s.Name, B), func(b *testing.B) { benchFlashDecode(b, s, B) })
		}
	}
}
