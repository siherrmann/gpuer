package shaders

import (
	"math"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

// TestStateBlockDevOps records the decode step ONCE with the Dev ops and
// replays it for several positions: between replays the host only refills the
// query and key rows the step consumes and rewrites the state block, so each
// replay must give bit for bit what the scalar ops give at that position.
func TestStateBlockDevOps(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	const nH, nKV, hd, capacity, window = 2, 2, 64, 16, 5
	q0 := harness.GenerateRandomFloats(11, nH*hd, -1, 1)
	k0 := harness.GenerateRandomFloats(12, nKV*hd, -1, 1)
	kc0 := harness.GenerateRandomFloats(13, capacity*nH*hd, -1, 1)
	vc0 := harness.GenerateRandomFloats(14, capacity*nH*hd, -1, 1)

	q := h.AllocAndUploadFloats(t, q0)
	k := h.AllocAndUploadFloats(t, k0)
	kc := h.AllocAndUploadFloats(t, kc0)
	vc := h.AllocAndUploadFloats(t, vc0)
	outDev := h.AllocAndUploadFloats(t, make([]float32, nH*hd))
	outRef := h.AllocAndUploadFloats(t, make([]float32, nH*hd))
	qRef := h.AllocAndUploadFloats(t, q0)
	kRef := h.AllocAndUploadFloats(t, k0)
	sb, err := backend.NewStateBlock(h.Driver)
	require.NoError(t, err)
	defer sb.Free()

	rec := backend.NewRec(h.MathEng, h.Ctx)
	qs, ks := rec.Ext(q), rec.Ext(k)
	kcs, vcs, os, ss := rec.Ext(kc), rec.Ext(vc), rec.Ext(outDev), rec.Ext(sb.Ptr())
	rec.Call("RoPEInterleavedDev", qs, ks, ss, nH, nKV, hd, 10000.0)
	rec.Call("CachedSelfAttentionDev", qs, kcs, vcs, os, ss, nH, hd, capacity, window, 0.125)
	require.NoError(t, rec.Err())
	prog, err := rec.Build(nil)
	require.NoError(t, err)
	defer prog.Release()

	for _, pos := range []int{0, 1, 4, 7, 15} {
		t.Run("position "+strconv.Itoa(pos), func(t *testing.T) {
			// RoPE rotates q and k in place, so the step starts from the
			// unrotated rows again -- the host refilling a program's inputs
			// between replays is what Rec.Ext buffers are for.
			require.NoError(t, h.Driver.MemcpyH2D(q, harness.FloatBytes(q0)))
			require.NoError(t, h.Driver.MemcpyH2D(k, harness.FloatBytes(k0)))
			sb.Set(backend.StateTokenPos, int32(pos))
			require.NoError(t, sb.Upload(h.Ctx.Stream))
			require.NoError(t, prog.Launch())
			h.Synchronize(t)
			got := h.DownloadFloats(t, outDev, nH*hd)

			require.NoError(t, h.Driver.MemcpyH2D(qRef, harness.FloatBytes(q0)))
			require.NoError(t, h.Driver.MemcpyH2D(kRef, harness.FloatBytes(k0)))
			require.NoError(t, h.MathEng.RoPEInterleaved(h.Ctx, qRef, kRef, nH, nKV, hd, pos, 10000))
			validLen := pos + 1
			winStart := 0
			if validLen > window {
				winStart = validLen - window
			}
			require.NoError(t, h.MathEng.CachedSelfAttention(h.Ctx, qRef, kc, vc, outRef, nH, hd, capacity, validLen, winStart, 0.125))
			h.Synchronize(t)
			want := h.DownloadFloats(t, outRef, nH*hd)

			for i := range want {
				assert.Equalf(t, math.Float32bits(want[i]), math.Float32bits(got[i]),
					"element %d: the Dev op differs from the scalar op", i)
			}
		})
	}

	t.Run("a head wider than the bound is refused", func(t *testing.T) {
		rec := backend.NewRec(h.MathEng, h.Ctx)
		rec.Call("CachedSelfAttentionDev", rec.Ext(q), rec.Ext(kc), rec.Ext(vc), rec.Ext(outDev), rec.Ext(sb.Ptr()),
			nH, backend.StateAttnMaxHeadDim+1, capacity, window, float32(0.125))
		require.NoError(t, rec.Err())
		_, err := rec.Build(nil)
		assert.ErrorContains(t, err, "headDim")
	})
}
