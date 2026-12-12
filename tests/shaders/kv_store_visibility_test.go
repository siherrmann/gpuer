package shaders

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
)

// TestKVStoreVisibleToAttention pins the ordering every decode step depends on: the KV store's write must be
// visible to the attention that follows it in the SAME compiled program. It compares [store(pos p), attend] over a
// cache filled for 0..p-1 against [attend] alone over a cache the host filled through p, at Inkling 2 Mini's own
// attention shape. A backend whose per-command barrier sat on the wrong side of the dependency would read the slot
// before the store landed and the two would differ.
func TestKVStoreVisibleToAttention(t *testing.T) {
	const nH, nKV, hd, nRel = 24, 8, 128, 16
	const maxSeq, extent, p = 64, 1024, 20
	const qE, kvE = nH * hd, nKV * hd
	const offQ, offK, offV, offRel, offSink, offOut, offPart = 0, 4096, 8192, 12288, 16384, 20480, 32768
	const actFloats = offPart + nH*16*(hd+2) + 64
	const kBase, vBase = 0, nKV * maxSeq * hd

	q := harness.GenerateRandomFloats(41, qE, -1, 1)
	kIn := harness.GenerateRandomFloats(42, kvE, -1, 1)
	vIn := harness.GenerateRandomFloats(43, kvE, -1, 1)
	rel := harness.GenerateRandomFloats(44, nH*nRel, -1, 1)
	sinks := harness.GenerateRandomFloats(45, nH, -1, 1)
	table := harness.GenerateRandomFloats(46, extent*nRel, -1, 1)
	kvInit := harness.GenerateRandomFloats(47, 2*nKV*maxSeq*hd, -1, 1)
	// keep slots >= p empty so only the stored row can supply position p
	for h := 0; h < nKV; h++ {
		for s := p; s < maxSeq; s++ {
			for d := 0; d < hd; d++ {
				kvInit[(h*maxSeq+s)*hd+d] = 0
				kvInit[vBase+(h*maxSeq+s)*hd+d] = 0
			}
		}
	}

	run := func(plat gpuer.Platform, withStore bool) []float32 {
		gp, err := gpuer.New(plat)
		require.NoError(t, err, "%v backend failed to start", plat)
		defer gp.Close()
		d := gp.Driver
		stream, err := d.CreateStream()
		require.NoError(t, err)
		defer d.DestroyStream(stream)
		up := func(v []float32) backend.DevicePtr {
			ptr, e := d.Alloc(int64(len(v) * 4))
			require.NoError(t, e)
			require.NoError(t, d.MemcpyH2D(ptr, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)))
			return ptr
		}
		act := make([]float32, actFloats)
		copy(act[offQ:], q)
		copy(act[offK:], kIn)
		copy(act[offV:], vIn)
		copy(act[offRel:], rel)
		copy(act[offSink:], sinks)
		kv := append([]float32(nil), kvInit...)
		if !withStore { // the host writes position p itself
			for h := 0; h < nKV; h++ {
				copy(kv[(h*maxSeq+p)*hd:], kIn[h*hd:(h+1)*hd])
				copy(kv[vBase+(h*maxSeq+p)*hd:], vIn[h*hd:(h+1)*hd])
			}
		}
		dAct, dKV, dW := up(act), up(kv), up(table)
		defer func() { _ = d.Free(dAct); _ = d.Free(dKV); _ = d.Free(dW) }()
		st := make([]uint32, 16)
		st[0], st[1], st[3], st[13] = p, maxSeq, 1, 1
		dState, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(dState)
		require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
		pos := []int32{p}
		dPos, err := d.Alloc(4)
		require.NoError(t, err)
		defer d.Free(dPos)
		require.NoError(t, d.MemcpyH2D(dPos, unsafe.Slice((*byte)(unsafe.Pointer(&pos[0])), 4)))

		kb := gprogram.NewProgramBuilder()
		if withStore {
			kb.KVStoreBatchedDecode(offK, offV, kBase, vBase, nKV, hd, 0, false)
		}
		kb.FlashAttentionRelBias(offQ, kBase, vBase, offOut, offPart, 1, nH, nKV, hd,
			float32(1/math.Sqrt(hd)), 0, 0, offRel, offSink, 0, nRel, extent)
		prog, err := kb.Build()
		require.NoError(t, err)
		compiled, err := gcompile.CompileProgram(d, gp.Engine.Module(), prog, gcompile.PlannedBuffers{
			ActPool: dAct, Weights: dW, KV: dKV, State: dState, SeqPos: dPos, RowsPerSeq: 1,
		})
		require.NoError(t, err)
		require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, stream, compiled.Resources))
		require.NoError(t, d.CommitDeferred(stream))
		require.NoError(t, d.SynchronizeDevice())
		out := make([]float32, qE)
		require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), qE*4), dAct.Offset(offOut*4, qE*4)))
		return out
	}
	for _, plat := range []gpuer.Platform{gpuer.PLATFORM_CPU, gpuer.DetectPlatform()} {
		t.Run(fmt.Sprint(plat), func(t *testing.T) {
			withStore := run(plat, true)
			preFilled := run(plat, false)
			worst, at := 0.0, -1
			for i := range withStore {
				r := math.Abs(float64(withStore[i]-preFilled[i])) / (1 + math.Abs(float64(preFilled[i])))
				if r > worst {
					worst, at = r, i
				}
			}
			if at < 0 {
				t.Logf("%v: store-then-attend vs host-prefilled: bit-identical", plat)
			} else {
				t.Logf("%v: worst rel %.4g at %d (store %v vs prefilled %v)", plat, worst, at, withStore[at], preFilled[at])
			}
			require.Less(t, worst, 1e-4, "the KV store's write must be visible to the attention after it")
		})
	}
}
