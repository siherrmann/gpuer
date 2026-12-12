package shaders

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/cmplx"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gkvcache "github.com/siherrmann/gpuer/core/engine/kvcache"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	qcodec "github.com/siherrmann/gpuer/core/quant"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestKVCache(t *testing.T) {
	t.Run("AttentionKVWriteFusion_MatchesUnfused", func(t *testing.T) {
		o := fusedLayerActOffsets()

		kFused, vFused, qFused := runAttnKVOnly(t, o, true)
		kUnfused, vUnfused, qUnfused := runAttnKVOnly(t, o, false)

		maxDiff := func(a, b []float32) float64 {
			var m float64
			for i := range a {
				d := math.Abs(float64(a[i]) - float64(b[i]))
				if d > m {
					m = d
				}
			}
			return m
		}
		const tol = 1e-5
		dK, dV, dQ := maxDiff(kFused, kUnfused), maxDiff(vFused, vUnfused), maxDiff(qFused, qUnfused)
		t.Logf("K max|diff|=%.3e  V max|diff|=%.3e  Q max|diff|=%.3e", dK, dV, dQ)
		if dK > tol {
			assert.Failf(t, "failed", "K-cache plane diverges: max|diff|=%.3e (fused vs unfused KV-write)", dK)
		}
		if dV > tol {
			assert.Failf(t, "failed", "V-cache plane diverges: max|diff|=%.3e (fused vs unfused KV-write)", dV)
		}
		if dQ > tol {
			assert.Failf(t, "failed", "rotated Q diverges: max|diff|=%.3e (fused vs unfused KV-write)", dQ)
		}
	})

	t.Run("ICBCompiler_KVChunksAvoidBigOffset", func(t *testing.T) {
		const nKVHeads, headDim = 1, 4
		kv := []float32{111.25, 222.5, 333.75, 444.0}
		kvBytes := unsafe.Slice((*byte)(unsafe.Pointer(&kv[0])), len(kv)*4)

		cases := []struct {
			name            string
			logicalByteBase uint64
		}{
			{"exactly at the 2^32 wraparound point", uint64(1) << 32},
			{"past the 2^32 wraparound point", (uint64(1) << 32) + 4096},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()

				chunk0 := h.AllocDevice(t, 4096)
				defer h.Driver.Free(chunk0)
				require.NoError(t, h.Driver.MemcpyH2D(chunk0, make([]byte, 4096)))

				chunk1 := h.AllocDevice(t, int64(len(kvBytes)))
				defer h.Driver.Free(chunk1)
				require.NoError(t, h.Driver.MemcpyH2D(chunk1, make([]byte, len(kvBytes))))

				actBuf := h.AllocAndUploadFloats(t, kv)
				defer h.Driver.Free(actBuf)

				dState := h.AllocDevice(t, 16)
				defer h.Driver.Free(dState)
				require.NoError(t, h.Driver.MemcpyH2D(dState, make([]byte, 16)))

				vCacheFloatOffset := c.logicalByteBase / 4
				kb := gprogram.NewProgramBuilder()
				kb.KVStore(0, 0, 0, vCacheFloatOffset, nKVHeads, headDim, 0, false)
				prog, err := kb.Build()
				require.NoError(t, err)

				bufs := gcompile.PlannedBuffers{
					ActPool: actBuf,
					KVChunks: gkvcache.KVChunks{
						Bases:   []uint64{0, c.logicalByteBase},
						Buffers: []backend.DevicePtr{chunk0, chunk1},
					},
					State: dState,
				}
				compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, bufs)
				require.NoError(t, err)
				require.NoError(t, compiled.SetTokenPos(0, 1))
				require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
				require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
				h.Synchronize(t)

				got := h.DownloadFloats(t, chunk1, len(kv))
				assert.Equal(t, kv, got, "KVChunks must route the real logical offset %d to chunk 1's own small local offset, not a raw >=2^32 bound offset", c.logicalByteBase)
			})
		}
	})

	t.Run("KVRing_ShorterThanContextMatchesLinear", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()

		type tc struct {
			name         string
			window, ring int
			tile         int // tokens stored per dispatch (prefill-style multi-row store)
		}
		const (
			nHeads, nKV, hd = 4, 2, 64
			N               = 100 // tokens written; > every ring length
			maxSeq          = 128 // linear cache slots per head
		)
		for _, c := range []tc{
			{"tile1_ring_eq_window", 16, 16, 1},
			{"tile4_ring_window_plus_tile_minus_1", 16, 19, 4},
			{"tile4_ring_larger", 24, 40, 4},
		} {
			t.Run(c.name, func(t *testing.T) {
				rowFloats := nKV * hd
				kAll := harness.GenerateRandomFloats(31, N*rowFloats, -1, 1)
				vAll := harness.GenerateRandomFloats(32, N*rowFloats, -1, 1)
				qData := harness.GenerateRandomFloats(33, nHeads*hd, -1, 1)
				qBytes := unsafe.Slice((*byte)(unsafe.Pointer(&qData[0])), len(qData)*4)

				// run returns, for every dispatch step, the attention output at the newest token.
				run := func(ring bool) [][]float32 {
					slots := maxSeq
					if ring {
						slots = c.ring
					}
					plane := int64(nKV * slots * hd)
					dKV, err := bh.D.Alloc(2 * plane * 4)
					require.NoError(t, err)
					defer bh.D.Free(dKV)
					require.NoError(t, bh.D.MemcpyH2D(dKV, make([]byte, 2*plane*4)))

					qDim := int64(nHeads * hd)
					scratch := int64(nHeads) * 16 * int64(hd+2)
					actBuf, err := bh.D.Alloc((2*qDim + scratch) * 4)
					require.NoError(t, err)
					defer bh.D.Free(actBuf)
					require.NoError(t, bh.D.MemcpyH2D(actBuf.Offset(0, qDim*4), qBytes))

					kvIn, err := bh.D.Alloc(int64(2*c.tile*rowFloats) * 4)
					require.NoError(t, err)
					defer bh.D.Free(kvIn)

					storeState, err := bh.D.Alloc(64)
					require.NoError(t, err)
					defer bh.D.Free(storeState)
					attnState, err := bh.D.Alloc(64)
					require.NoError(t, err)
					defer bh.D.Free(attnState)

					flags := uint32(0)
					storeWin := float32(maxSeq)
					ringArg := uint32(0)
					if ring {
						flags, storeWin, ringArg = 1, float32(c.ring), uint32(c.ring)
					}
					cN, cHD, cW, cF := fixtures.MkC(t, bh, uint32(nKV)), fixtures.MkC(t, bh, uint32(hd)), fixtures.MkCF(t, bh, storeWin), fixtures.MkC(t, bh, flags)
					consts := []backend.DevicePtr{
						fixtures.MkC(t, bh, 1), fixtures.MkC(t, bh, nHeads), fixtures.MkC(t, bh, nKV), fixtures.MkC(t, bh, hd),
						fixtures.MkC(t, bh, uint32(c.window)), fixtures.MkCF(t, bh, 0.125), fixtures.MkCF(t, bh, 0), fixtures.MkC(t, bh, ringArg),
					}
					defer func() {
						for _, p := range append([]backend.DevicePtr{cN, cHD, cW, cF}, consts...) {
							bh.D.Free(p)
						}
					}()

					storeFn, err := bh.ICBKernel("kv_store_kernel")
					require.NoError(t, err)
					grid, tg := fixtures.FlashGridTG(bh)
					tgN := uint32(c.tile * rowFloats)
					if tgN > 1024 {
						tgN = 1024
					}

					var outs [][]float32
					for p := 0; p+c.tile <= N; p += c.tile {
						in := make([]float32, 0, 2*c.tile*rowFloats)
						in = append(in, kAll[p*rowFloats:(p+c.tile)*rowFloats]...)
						in = append(in, vAll[p*rowFloats:(p+c.tile)*rowFloats]...)
						require.NoError(t, bh.D.MemcpyH2D(kvIn, unsafe.Slice((*byte)(unsafe.Pointer(&in[0])), len(in)*4)))
						ss := make([]uint32, 16)
						ss[0], ss[1], ss[3] = uint32(p), uint32(maxSeq), uint32(c.tile)
						require.NoError(t, bh.D.MemcpyH2D(storeState, unsafe.Slice((*byte)(unsafe.Pointer(&ss[0])), 64)))
						as := make([]uint32, 16)
						as[0], as[1], as[3], as[13] = uint32(p+c.tile-1), uint32(maxSeq), 1, 1
						require.NoError(t, bh.D.MemcpyH2D(attnState, unsafe.Slice((*byte)(unsafe.Pointer(&as[0])), 64)))

						rb := int64(c.tile * rowFloats)
						storeICB, err := bh.D.NewPlannedCommandBuffer(1)
						require.NoError(t, err)
						c0 := storeICB.CommandAtIndex(0)
						c0.SetComputePipelineState(storeFn)
						c0.SetKernelBuffer(kvIn.Offset(0, rb*4), 0, 0)
						c0.SetKernelBuffer(kvIn.Offset(rb*4, rb*4), 0, 1)
						c0.SetKernelBuffer(dKV.Offset(0, plane*4), 0, 2)
						c0.SetKernelBuffer(dKV.Offset(plane*4, plane*4), 0, 3)
						c0.SetKernelBuffer(storeState, 0, 4)
						c0.SetKernelBuffer(cN, 0, 5)
						c0.SetKernelBuffer(cHD, 0, 6)
						c0.SetKernelBuffer(cW, 0, 7)
						c0.SetKernelBuffer(cF, 0, 8)
						c0.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{tgN, 1, 1})
						storeRes := []backend.DevicePtr{kvIn, dKV, storeState, cN, cHD, cW, cF}
						require.NoError(t, bh.D.ExecutePlannedBulk(storeICB, 1, bh.Ctx.Stream, storeRes))
						require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
						require.NoError(t, bh.D.SynchronizeDevice())

						attnICB, err := bh.D.NewPlannedCommandBuffer(2)
						require.NoError(t, err)
						encodeBatchedPMPair(t, bh, attnICB, 0, actBuf, dKV, attnState, qDim, scratch, 0, plane, plane*4, consts, grid, tg)
						res := append([]backend.DevicePtr{actBuf, dKV, attnState}, consts...)
						require.NoError(t, bh.D.ExecutePlannedBulk(attnICB, 2, bh.Ctx.Stream, res))
						require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
						require.NoError(t, bh.D.SynchronizeDevice())
						outs = append(outs, downloadFloatsTB(t, bh.D, actBuf.Offset(qDim*4, qDim*4), int(qDim)))
					}
					return outs
				}

				want := run(false)
				got := run(true)
				require.Equal(t, len(want), len(got))
				for step := range want {
					require.True(t, allFinite(got[step]), "step %d NaN/Inf", step)
					for i := range want[step] {
						require.InDeltaf(t, want[step][i], got[step][i], 1e-5, fmt.Sprintf("step %d elem %d", step, i))
					}
				}
			})
		}
	})

	t.Run("KVStoreBatchedDecode", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()

		const nKV, hd, msl, pos = 2, 64, 128, 50
		const batchedBit = uint32(1) << 1
		rowFloats := nKV * hd
		perSeq := nKV * msl * hd

		t.Run("B1_matches_plain", func(t *testing.T) {
			got := kvStoreBatchedRun(t, bh, 1, nKV, hd, msl, pos, batchedBit)
			kSrc := make([]float32, rowFloats)
			for i := range kSrc {
				kSrc[i] = float32(i%37-18) * 0.05
			}
			for h := 0; h < nKV; h++ {
				base := (h*msl + pos) * hd
				for d := 0; d < hd; d++ {
					require.InDeltaf(t, kSrc[h*hd+d], got[base+d], 1e-6, "K h%d d%d", h, d)
				}
			}
		})

		t.Run("B3_per_sequence", func(t *testing.T) {
			const B = 3
			got := kvStoreBatchedRun(t, bh, B, nKV, hd, msl, pos, batchedBit)
			kPlane := B * perSeq
			src := make([]float32, 2*B*rowFloats)
			for i := range src {
				src[i] = float32(i%37-18) * 0.05
			}
			for b := 0; b < B; b++ {
				for h := 0; h < nKV; h++ {
					kRow := src[(b*rowFloats)+h*hd : (b*rowFloats)+h*hd+hd]
					vRow := src[(B*rowFloats)+(b*rowFloats)+h*hd : (B*rowFloats)+(b*rowFloats)+h*hd+hd]
					kBase := b*perSeq + (h*msl+pos)*hd
					vBase := kPlane + b*perSeq + (h*msl+pos)*hd
					for d := 0; d < hd; d++ {
						require.InDeltaf(t, kRow[d], got[kBase+d], 1e-6, "b%d K h%d d%d", b, h, d)
						require.InDeltaf(t, vRow[d], got[vBase+d], 1e-6, "b%d V h%d d%d", b, h, d)
					}
					zBase := b*perSeq + (h*msl+pos-1)*hd
					for d := 0; d < hd; d++ {
						require.Equalf(t, float32(0), got[zBase+d], "b%d untouched slot h%d d%d", b, h, d)
					}
				}
			}
		})
	})

	t.Run("TorchKVCacheStore", func(t *testing.T) {
		const script = `
import torch, protocol
ins, p, blobs = protocol.load()
SENT = float(p["sent"])
out = {}
for ci, c in enumerate(p["cases"]):
    nKV, hd, S, perSeq, B = int(c["nKV"]), int(c["hd"]), int(c["S"]), int(c["perSeq"]), int(c["B"])
    rows, T, tokenPos, maxSeq, ring = int(c["rows"]), int(c["T"]), int(c["tokenPos"]), int(c["maxSeq"]), int(c["ring"])
    batched, seqPos = bool(c["batched"]), c["seqPos"]
    k = torch.tensor(ins["k%d" % ci]).reshape(rows, nKV, hd)
    v = torch.tensor(ins["v%d" % ci]).reshape(rows, nKV, hd)
    kc = torch.full((B, perSeq), SENT, dtype=torch.float32)
    vc = torch.full((B, perSeq), SENT, dtype=torch.float32)
    n = nKV * S * hd
    for r in range(rows):
        if batched and rows > 1:
            b = r // T
            pos = int(seqPos[r]) if seqPos else tokenPos
            if pos < 0:
                continue  # padding row: nothing stored
        elif rows > 1:
            b, pos = 0, tokenPos + r  # consecutive positions of one sequence
        else:
            b, pos = 0, tokenPos
        slot = pos % ring if ring > 0 else pos
        if ring == 0 and slot >= maxSeq:
            continue  # beyond capacity: dropped
        kc[b, :n].view(nKV, S, hd)[:, slot, :] = k[r]
        vc[b, :n].view(nKV, S, hd)[:, slot, :] = v[r]
    out["kc%d" % ci] = kc.reshape(-1)
    out["vc%d" % ci] = vc.reshape(-1)
protocol.save(**out)
`
		cases := []kvStoreCase{
			{name: "linear_single_hd64", nKV: 2, hd: 64, rows: 1, T: 1, tokenPos: 50, maxSeq: 128},
			{name: "linear_single_pos0", nKV: 2, hd: 64, rows: 1, T: 1, tokenPos: 0, maxSeq: 128},
			{name: "linear_single_wide_row_2048", nKV: 8, hd: 256, rows: 1, T: 1, tokenPos: 9, maxSeq: 32},
			{name: "linear_prefill_tile17", nKV: 4, hd: 128, rows: 17, T: 1, tokenPos: 16, maxSeq: 64},
			{name: "linear_prefill_tile16", nKV: 2, hd: 64, rows: 16, T: 1, tokenPos: 0, maxSeq: 64},
			{name: "linear_tile_clipped_at_capacity", nKV: 2, hd: 64, rows: 16, T: 1, tokenPos: 56, maxSeq: 64},
			{name: "linear_window_arg_without_ring_flag", nKV: 2, hd: 64, rows: 1, T: 1, tokenPos: 40, maxSeq: 128, window: 32},
			{name: "ring_single_wraps", nKV: 2, hd: 64, rows: 1, T: 1, tokenPos: 37, maxSeq: 128, ring: 16},
			{name: "ring_single_below_R", nKV: 2, hd: 64, rows: 1, T: 1, tokenPos: 5, maxSeq: 128, ring: 16},
			{name: "ring_tile4_wraps_R19", nKV: 2, hd: 64, rows: 4, T: 1, tokenPos: 17, maxSeq: 128, ring: 19},
			{name: "ring_tile16_eq_R", nKV: 2, hd: 64, rows: 16, T: 1, tokenPos: 5, maxSeq: 128, ring: 16},
			{name: "ring_hd256_nkv2", nKV: 2, hd: 256, rows: 1, T: 1, tokenPos: 1000, maxSeq: 2048, ring: 512},
			{name: "batched_B3_uniform_pos", nKV: 2, hd: 64, batched: true, rows: 3, T: 1, tokenPos: 50, maxSeq: 128, pad: 64},
			{name: "batched_B4_ragged_with_padding_row", nKV: 2, hd: 64, batched: true, rows: 4, T: 1, tokenPos: 0, maxSeq: 128,
				seqPos: []int32{5, 90, -1, 17}},
			{name: "batched_B2_T2_two_rows_per_seq", nKV: 2, hd: 64, batched: true, rows: 4, T: 2, tokenPos: 0, maxSeq: 128,
				seqPos: []int32{10, 11, 40, 41}, pad: 32},
			{name: "batched_B1_T4_prefill_tile", nKV: 4, hd: 128, batched: true, rows: 4, T: 4, tokenPos: 0, maxSeq: 64,
				seqPos: []int32{7, 8, 9, 10}},
			{name: "batched_ring_ragged", nKV: 2, hd: 64, batched: true, rows: 3, T: 1, tokenPos: 0, maxSeq: 128, ring: 16,
				seqPos: []int32{3, 16, 41}},
			{name: "single_row_batched_flag_seqpos_ignored", nKV: 2, hd: 64, batched: true, rows: 1, T: 1, tokenPos: 21, maxSeq: 128,
				seqPos: []int32{90}},
			{name: "linear_cache_bound_at_nonzero_buffer_offset", nKV: 2, hd: 64, rows: 4, T: 1, tokenPos: 10, maxSeq: 64, guard: 256},
			{name: "ring_batched_cache_bound_at_nonzero_buffer_offset", nKV: 2, hd: 64, batched: true, rows: 3, T: 1, tokenPos: 0, maxSeq: 64, ring: 16,
				seqPos: []int32{3, 20, -1}, pad: 32, guard: 512},
			{name: "batched_position_beyond_capacity_dropped", nKV: 2, hd: 64, batched: true, rows: 2, T: 1, tokenPos: 0, maxSeq: 32,
				seqPos: []int32{31, 32}},
		}

		env := torchref.Shared(t)
		params := make([]map[string]any, len(cases))
		inputs := map[string]torchref.Tensor{}
		for ci, c := range cases {
			rowF := c.nKV * c.hd
			k := harness.GenerateRandomFloats(int64(500+ci), c.rows*rowF, -1, 1)
			v := harness.GenerateRandomFloats(int64(700+ci), c.rows*rowF, -1, 1)
			inputs[fmt.Sprintf("k%d", ci)] = torchref.T(k, c.rows, c.nKV, c.hd)
			inputs[fmt.Sprintf("v%d", ci)] = torchref.T(v, c.rows, c.nKV, c.hd)
			var sp any
			if c.seqPos != nil {
				sp = c.seqPos
			}
			params[ci] = map[string]any{
				"nKV": c.nKV, "hd": c.hd, "S": c.slots(), "perSeq": c.perSeq(), "B": c.seqs(), "rows": c.rows, "T": c.T,
				"tokenPos": c.tokenPos, "maxSeq": c.maxSeq, "ring": c.ring, "batched": c.batched, "seqPos": sp,
			}
		}
		ref := env.Run(t, script, map[string]any{"cases": params, "sent": float64(kvtSentinel)}, inputs)

		bh := harness.NewRaw(t)
		defer bh.Close()

		for ci, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				rowF := c.nKV * c.hd
				plane := c.seqs() * c.perSeq()

				kIn := bh.AllocFloats(t, inputs[fmt.Sprintf("k%d", ci)].Data)
				defer bh.D.Free(kIn)
				vIn := bh.AllocFloats(t, inputs[fmt.Sprintf("v%d", ci)].Data)
				defer bh.D.Free(vIn)
				kc := bh.AllocFloats(t, kvtSentinelPlane(plane))
				defer bh.D.Free(kc)
				vc := bh.AllocFloats(t, kvtSentinelPlane(plane))
				defer bh.D.Free(vc)
				// Guarded variant: chunk-resident sub-pointers (offset > 0) into a larger allocation whose head and tail must stay untouched.
				var kBig, vBig backend.DevicePtr
				if c.guard > 0 {
					big := make([]float32, c.guard*2+plane)
					for i := range big {
						big[i] = kvtGuard
						if i >= c.guard && i < c.guard+plane {
							big[i] = kvtSentinel
						}
					}
					kBig = bh.AllocFloats(t, big)
					defer bh.D.Free(kBig)
					vBig = bh.AllocFloats(t, big)
					defer bh.D.Free(vBig)
					kc = kBig.Offset(int64(c.guard)*4, int64(plane)*4)
					vc = vBig.Offset(int64(c.guard)*4, int64(plane)*4)
				}

				st := make([]uint32, 16)
				st[0], st[1], st[3] = uint32(c.tokenPos), uint32(c.maxSeq), uint32(c.rows)
				st[12], st[13] = uint32(c.perSeq()), uint32(c.T)
				dState, err := bh.D.Alloc(64)
				require.NoError(t, err)
				defer bh.D.Free(dState)
				require.NoError(t, bh.D.MemcpyH2D(dState, kvtU32Bytes(st)))

				win := c.window
				flags := uint32(0)
				if c.ring > 0 {
					win, flags = c.ring, 1
				}
				if c.batched {
					flags |= 2
				}
				cN, cHD := fixtures.MkC(t, bh, uint32(c.nKV)), fixtures.MkC(t, bh, uint32(c.hd))
				cW, cF := fixtures.MkCF(t, bh, float32(win)), fixtures.MkC(t, bh, flags)
				defer func() {
					for _, p := range []backend.DevicePtr{cN, cHD, cW, cF} {
						bh.D.Free(p)
					}
				}()
				args := []backend.DevicePtr{kIn, vIn, kc, vc, dState, cN, cHD, cW, cF}
				if c.seqPos != nil {
					dSeq, err := bh.D.Alloc(int64(len(c.seqPos)) * 4)
					require.NoError(t, err)
					defer bh.D.Free(dSeq)
					require.NoError(t, bh.D.MemcpyH2D(dSeq, unsafe.Slice((*byte)(unsafe.Pointer(&c.seqPos[0])), len(c.seqPos)*4)))
					args = append(args, dSeq)
				}
				tgN := rowF
				if tgN > 1024 {
					tgN = 1024
				}
				kvtDispatch(t, bh, "kv_store_kernel", args, [3]uint32{1, 1, 1}, [3]uint32{uint32(tgN), 1, 1})

				gotK, gotV := downloadFloatsTB(t, bh.D, kc, plane), downloadFloatsTB(t, bh.D, vc, plane)
				if c.guard > 0 {
					fullK := downloadFloatsTB(t, bh.D, kBig, c.guard*2+plane)
					fullV := downloadFloatsTB(t, bh.D, vBig, c.guard*2+plane)
					for _, full := range [][]float32{fullK, fullV} {
						kvtAssertExact(t, full[:c.guard], kvtGuardPlane(c.guard), "guard region before the cache")
						kvtAssertExact(t, full[c.guard+plane:], kvtGuardPlane(c.guard), "guard region after the cache")
					}
					gotK, gotV = fullK[c.guard:c.guard+plane], fullV[c.guard:c.guard+plane]
				}
				kvtAssertExact(t, gotK, ref[fmt.Sprintf("kc%d", ci)].Data, "K cache plane")
				kvtAssertExact(t, gotV, ref[fmt.Sprintf("vc%d", ci)].Data, "V cache plane")
			})
		}
	})

	t.Run("TorchFusedKVWrite", func(t *testing.T) {
		const script = kvtRefPrelude + `
out = {}
for ci, c in enumerate(p["cases"]):
    nH, nKV, hd, S = c["nH"], c["nKV"], c["hd"], c["S"]
    q = torch.tensor(ins["q%d" % ci]); k = torch.tensor(ins["k%d" % ci]); v = torch.tensor(ins["v%d" % ci])
    wq = torch.tensor(ins["wq%d" % ci]); wk = torch.tensor(ins["wk%d" % ci])
    gq = (1.0 + wq) if c["gemma"] else wq
    gk = (1.0 + wk) if c["gemma"] else wk
    qn = rms(q, gq, c["eps"])
    kn = rms(k, gk, c["eps"])
    pos, slot = c["tokenPos"], slot_of(c)
    kc = torch.full((nKV, S, hd), SENT, dtype=torch.float32)
    vc = torch.full((nKV, S, hd), SENT, dtype=torch.float32)
    kc[:, slot, :] = rope_any(kn.float(), c).float()
    vc[:, slot, :] = rms(v, None, c["eps"]).float()
    out["q%d" % ci] = rope_any(qn.float(), c).float().reshape(-1)
    out["k%d" % ci] = kn.float().reshape(-1)  # scratch K keeps the normed, un-rotated value
    out["kc%d" % ci] = kc.reshape(-1)
    out["vc%d" % ci] = vc.reshape(-1)
protocol.save(**out)
`
		cases := []kvtFuseCase{
			{name: "gemma4_swa_hd256_ring", nH: 8, nKV: 2, hd: 256, theta: 10000, eps: 1e-6, normType: 0, tokenPos: 700, maxSeq: 2048, window: 512, circular: true},
			{name: "gemma4_global_hd512_partial_rot128", nH: 8, nKV: 1, hd: 512, rot: 128, theta: 1000000, eps: 1e-6, normType: 0, tokenPos: 120, maxSeq: 256},
			{name: "llama_style_hd128_gqa_plain_weights", nH: 32, nKV: 8, hd: 128, theta: 10000, eps: 1e-5, normType: 1, tokenPos: 11, maxSeq: 64},
			{name: "eps_comparable_small_inputs", nH: 8, nKV: 2, hd: 128, theta: 10000, eps: 1e-2, normType: 0, tokenPos: 20, maxSeq: 64, scale: 0.05},
		}
		env := torchref.Shared(t)
		params := make([]map[string]any, len(cases))
		for i, c := range cases {
			params[i] = c.params()
		}
		inputs := kvtFuseInputs(cases, 9500)
		ref := env.Run(t, script, map[string]any{"cases": params, "sent": float64(kvtSentinel)}, inputs)

		bh := harness.NewRaw(t)
		defer bh.Close()
		for ci, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				f := newKvtFused(t, bh, c, func(n string) []float32 { return inputs[fmt.Sprintf("%s%d", n, ci)].Data })
				defer f.Close()
				f.qkNorm(c.eps, c.normType, c.window, c.circular)
				f.rope(c.thetaF(), c.rot, c.window, c.circular)

				plane := c.nKV * c.slots() * c.hd
				r := func(n string) []float32 { return ref[fmt.Sprintf("%s%d", n, ci)].Data }
				assertClose(t, f.get(f.q, c.nH*c.hd), r("q"), 1e-4, "normed+rotated Q")
				assertClose(t, f.get(f.k, c.nKV*c.hd), r("k"), 2e-5, "scratch K (normed, unrotated)")
				assertClose(t, f.get(f.kc, plane), r("kc"), 1e-4, "K cache plane")
				assertClose(t, f.get(f.vc, plane), r("vc"), 2e-5, "V cache plane")
			})
		}
	})

	t.Run("TreeAttention_KVStoreScratchSlots", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		requireTreeAttention(t, bh)
		const B, nKV, hd, msl = 2, 2, 64, 256
		ts := testTree
		T := ts.slots()
		BT := B * T
		bases := []int{100, 40}
		row := nKV * hd
		perSeq := nKV * msl * hd
		kv := randF32(2*BT*row, 3, 1)

		act, _ := bh.D.Alloc(int64(len(kv)) * 4)
		defer bh.D.Free(act)
		require.NoError(t, bh.D.MemcpyH2D(act, f32Bytes(kv)))
		pool, _ := bh.D.Alloc(int64(2*B*perSeq) * 4)
		defer bh.D.Free(pool)
		require.NoError(t, bh.D.MemcpyH2D(pool, make([]byte, 2*B*perSeq*4)))
		sp := treeSeqPos(ts, bases)
		dSeqPos, _ := bh.D.Alloc(int64(len(sp)) * 4)
		defer bh.D.Free(dSeqPos)
		require.NoError(t, bh.D.MemcpyH2D(dSeqPos, i32Bytes(sp)))
		st := make([]uint32, 16)
		st[0], st[1], st[3], st[12], st[13], st[14] = uint32(bases[0]+3), msl, uint32(BT), uint32(perSeq), uint32(T), 1
		dState, _ := bh.D.Alloc(64)
		defer bh.D.Free(dState)
		require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
		cN, cHD, cW, cF := fixtures.MkC(t, bh, nKV), fixtures.MkC(t, bh, hd), fixtures.MkCF(t, bh, msl), fixtures.MkC(t, bh, 2)

		fn, err := bh.ICBKernel("kv_store_kernel")
		require.NoError(t, err)
		icb, _ := bh.D.NewPlannedCommandBuffer(1)
		c := icb.CommandAtIndex(0)
		c.SetComputePipelineState(fn)
		c.SetKernelBuffer(act.Offset(0, int64(BT*row)*4), 0, 0)
		c.SetKernelBuffer(act.Offset(int64(BT*row)*4, int64(BT*row)*4), 0, 1)
		c.SetKernelBuffer(pool.Offset(0, int64(B*perSeq)*4), 0, 2)
		c.SetKernelBuffer(pool.Offset(int64(B*perSeq)*4, int64(B*perSeq)*4), 0, 3)
		c.SetKernelBuffer(dState, 0, 4)
		c.SetKernelBuffer(cN, 0, 5)
		c.SetKernelBuffer(cHD, 0, 6)
		c.SetKernelBuffer(cW, 0, 7)
		c.SetKernelBuffer(cF, 0, 8)
		c.SetKernelBuffer(dSeqPos, 0, 9)
		c.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{uint32(row), 1, 1})
		res := []backend.DevicePtr{act, pool, dState, cN, cHD, cW, cF, dSeqPos}
		require.NoError(t, bh.D.ExecutePlannedBulk(icb, 1, bh.Ctx.Stream, res))
		require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(t, bh.D.SynchronizeDevice())
		got := downloadFloatsTB(t, bh.D, pool, 2*B*perSeq)

		want := make([]float32, 2*B*perSeq)
		for b := 0; b < B; b++ {
			for r := 0; r < T; r++ {
				bt := b*T + r
				for h := 0; h < nKV; h++ {
					for d := 0; d < hd; d++ {
						o := b*perSeq + (h*msl+bases[b]+r)*hd + d
						want[o] = kv[bt*row+h*hd+d]
						want[B*perSeq+o] = kv[BT*row+bt*row+h*hd+d]
					}
				}
			}
		}
		for i := range want {
			require.Equalf(t, want[i], got[i], "elem %d", i)
		}
	})
}

func TestKVShiftKKernel(t *testing.T) {
	t.Run("KShift_MatchesFloat64Oracle", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		eng, ok := bh.Me.(backend.KShiftOps)
		require.True(t, ok, "every platform's math engine implements backend.KShiftOps")
		rng := newPCG(7)
		for _, quant := range []string{"", "q8_0"} {
			for _, c := range []struct {
				hd, rot int
				neox    bool
				delta   int
			}{{256, 256, true, 700}, {512, 512, true, 3000}, {256, 128, true, 41}, {128, 128, false, 513}, {256, 256, true, -37}, {64, 0, false, 5}} {
				const heads, stride, slot0, n = 2, 300, 17, 150
				vb := c.hd * 4
				if quant != "" {
					vb = c.hd / 32 * 36
				}
				plane := make([]byte, heads*stride*vb)
				vals := make([][]float32, heads*stride) // what the stored vector decodes to
				for v := range vals {
					f := make([]float32, c.hd)
					for i := range f {
						f[i] = float32(rng.norm()) * 2
					}
					if quant == "" {
						for i, x := range f {
							binary.LittleEndian.PutUint32(plane[v*vb+4*i:], math.Float32bits(x))
						}
					} else {
						qcodec.EncodeQ8_0(plane[v*vb:(v+1)*vb], f)
						qcodec.DecodeQ8_0(f, plane[v*vb:(v+1)*vb])
					}
					vals[v] = f
				}
				dev, err := bh.D.Alloc(int64(len(plane)))
				require.NoError(t, err)
				require.NoError(t, bh.D.MemcpyH2D(dev, plane))
				style := "interleaved"
				if c.neox {
					style = "neox"
				}
				require.NoError(t, eng.KShift(bh.Ctx, backend.KShiftParams{Plane: dev, Slot0: slot0, N: n, Heads: heads, HeadStrideVecs: stride,
					HeadDim: c.hd, Rot: c.rot, NeoX: c.neox, Theta: 10000, Delta: c.delta, Quant: quant}))
				require.NoError(t, bh.D.SynchronizeDevice())
				got := make([]byte, len(plane))
				require.NoError(t, bh.D.MemcpyD2H(got, dev))
				bh.D.Free(dev)

				rot := c.rot
				if rot <= 0 {
					rot = c.hd
				}
				worst, amax := 0.0, 0.0
				for v := 0; v < heads*stride; v++ {
					inside := v%stride >= slot0 && v%stride < slot0+n
					if !inside {
						require.Equal(t, plane[v*vb:(v+1)*vb], got[v*vb:(v+1)*vb], "vector %d outside the range changed", v)
						continue
					}
					want := make([]float64, c.hd)
					for i, x := range vals[v] {
						want[i] = float64(x)
					}
					for i := 0; i < rot/2; i++ {
						a, b := 2*i, 2*i+1
						if c.neox {
							a, b = i, i+c.hd/2
						}
						z := complex(want[a], want[b]) * cmplx.Rect(1, float64(c.delta)*math.Pow(10000, -2*float64(i)/float64(rot)))
						want[a], want[b] = real(z), imag(z)
					}
					have := make([]float32, c.hd)
					if quant == "" {
						for i := range have {
							have[i] = math.Float32frombits(binary.LittleEndian.Uint32(got[v*vb+4*i:]))
						}
					} else {
						qcodec.DecodeQ8_0(have, got[v*vb:(v+1)*vb])
					}
					for i := range have {
						worst = math.Max(worst, math.Abs(float64(have[i])-want[i]))
						amax = math.Max(amax, math.Abs(want[i]))
					}
				}
				tol := amax * (2e-5 + 2.5e-7*math.Abs(float64(c.delta))) // float32 angles: the model RoPE has the same error
				if quant != "" {
					tol += 1.5 * amax / 127 // requantisation: a rounding tie or the scale may differ by a step
				}
				t.Logf("quant=%q hd=%d rot=%d %s delta=%d: worst abs diff %.3g (max |value| %.3g, tolerance %.3g)", quant, c.hd, c.rot, style, c.delta, worst, amax, tol)
				require.LessOrEqual(t, worst, tol)
			}
		}
	})

	t.Run("KShift_NoOpAndErrors", func(t *testing.T) {
		bh := harness.NewRaw(t)
		defer bh.Close()
		eng := bh.Me.(backend.KShiftOps)
		dev, err := bh.D.Alloc(4096)
		require.NoError(t, err)
		defer bh.D.Free(dev)
		require.NoError(t, eng.KShift(bh.Ctx, backend.KShiftParams{Plane: dev, N: 0, Heads: 1, HeadDim: 64, Delta: 3, Theta: 10000}), "empty range")
		require.NoError(t, eng.KShift(bh.Ctx, backend.KShiftParams{Plane: dev, N: 2, Heads: 1, HeadDim: 64, Delta: 0, Theta: 10000}), "zero shift")
		require.Error(t, eng.KShift(bh.Ctx, backend.KShiftParams{Plane: dev, N: 2, Heads: 1, HeadDim: 64, Delta: 3, Theta: 10000, Quant: "q4_1"}))
		require.Error(t, eng.KShift(bh.Ctx, backend.KShiftParams{Plane: dev, N: 2, Heads: 1, HeadDim: 2048, Delta: 3, Theta: 10000}))
	})
}

func buildAttnKVOnlyProgram(o fusedLayerOffsets, wp *fixtures.FusedLayerWeightPool, fused bool) *gprogram.KernelProgram {
	qDim := fixtures.ATTN_N_HEADS * fixtures.ATTN_HEAD_DIM
	kvDim := fixtures.ATTN_NKV_HEADS * fixtures.ATTN_HEAD_DIM
	kPlane := fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM
	const kCacheOffset = uint64(0)
	vCacheOffset := uint64(kPlane)
	const circular = true

	kb := gprogram.NewProgramBuilder()
	kb.RMSNormBatched(o.hiddenIn, uint64(wp.OffAttnNorm), o.normIn, fixtures.ATTN_HIDDEN_DIM, 1e-6, 0, 1).
		QuantizedGEMV(o.normIn, uint64(wp.OffQ), o.actQ, fixtures.ATTN_HIDDEN_DIM, qDim, gprogram.QUANT_Q_4_K).
		QuantizedGEMV(o.normIn, uint64(wp.OffK), o.actK, fixtures.ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K).
		QuantizedGEMV(o.normIn, uint64(wp.OffV), o.actV, fixtures.ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K)

	if fused {

		kb.QKVNormWithVCacheFusion(o.actQ, o.actK, o.actV, uint64(wp.OffQNorm), uint64(wp.OffKNorm),
			fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, 1e-6, 0x100|1, vCacheOffset, fixtures.ATTN_WINDOW_SIZE, circular).
			RoPEAdvanced(o.actQ, o.actK, fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, gprogram.RoPEConfig{
				Mode: gprogram.RO_PE_NEO_X, RotaryDim: fixtures.ATTN_HEAD_DIM, ThetaBase: fixtures.ATTN_THETA,
				FuseKCache: true, KCacheOffset: kCacheOffset, WindowSize: fixtures.ATTN_WINDOW_SIZE, Circular: circular,
			})
	} else {

		kb.QKVNorm(o.actQ, o.actK, o.actV, uint64(wp.OffQNorm), uint64(wp.OffKNorm), fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, 1e-6, 0x100|1).
			RoPEAdvanced(o.actQ, o.actK, fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, gprogram.RoPEConfig{
				Mode: gprogram.RO_PE_NEO_X, RotaryDim: fixtures.ATTN_HEAD_DIM, ThetaBase: fixtures.ATTN_THETA, BatchedDecode: true,
			}).
			KVStoreBatchedDecode(o.actK, o.actV, kCacheOffset, vCacheOffset, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, fixtures.ATTN_WINDOW_SIZE, circular)
	}
	prog, err := kb.Build()
	if err != nil {
		panic(err)
	}
	return prog
}

func runAttnKVOnly(t *testing.T, o fusedLayerOffsets, fused bool) (kOut, vOut, qOut []float32) {
	t.Helper()
	kPlane := int64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM)
	qDim := int64(fixtures.ATTN_N_HEADS * fixtures.ATTN_HEAD_DIM)

	bh := harness.NewRaw(t)
	defer bh.Close()
	wp := fixtures.NewFusedLayerWeightPool(t, bh)
	defer bh.D.Free(wp.Buf)

	actBuf, err := bh.D.Alloc(int64(o.total) * 4)
	require.NoError(t, err)
	defer bh.D.Free(actBuf)
	seed := seedFusedLayerActivations(o)
	require.NoError(t, bh.D.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))

	dKV, err := bh.D.Alloc(2 * kPlane * 4)
	require.NoError(t, err)
	defer bh.D.Free(dKV)
	require.NoError(t, bh.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

	stateWords := []uint32{uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN), 0, 1}
	dState, err := bh.D.Alloc(16)
	require.NoError(t, err)
	defer bh.D.Free(dState)
	require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&stateWords[0])), 16)))

	prog := buildAttnKVOnlyProgram(o, wp, fused)
	compiled, err := gcompile.CompileProgram(bh.D, bh.Me.Module(), prog, gcompile.PlannedBuffers{
		ActPool: actBuf, Weights: wp.Buf, KV: dKV, State: dState,
	})
	require.NoError(t, err)
	require.NoError(t, compiled.SetTokenPos(uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN)))
	require.NoError(t, bh.D.ExecutePlanned(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
	require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, bh.D.SynchronizeDevice())

	kOut = downloadFloatsTB(t, bh.D, dKV, int(kPlane))
	vOut = downloadFloatsTB(t, bh.D, dKV.Offset(kPlane*4, kPlane*4), int(kPlane))
	qOut = downloadFloatsTB(t, bh.D, actBuf.Offset(int64(o.actQ)*4, qDim*4), int(qDim))
	return
}

func newPCG(seed uint64) *pcg { return &pcg{s: seed*6364136223846793005 + 1442695040888963407} }

func kvStoreBatchedRun(t *testing.T, bh *harness.Raw, B, nKVHeads, headDim, maxSeqLen, tokenPos int, flags uint32) []float32 {
	t.Helper()
	rowFloats := nKVHeads * headDim
	perSeqStride := nKVHeads * maxSeqLen * headDim
	kPlane := int64(B) * int64(perSeqStride)

	actFloats := int64(2 * B * rowFloats)
	actBuf, err := bh.D.Alloc(actFloats * 4)
	require.NoError(t, err)
	defer bh.D.Free(actBuf)
	kv := make([]float32, actFloats)
	for i := range kv {
		kv[i] = float32(i%37-18) * 0.05
	}
	require.NoError(t, bh.D.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&kv[0])), len(kv)*4)))

	dKV, err := bh.D.Alloc(2 * kPlane * 4)
	require.NoError(t, err)
	defer bh.D.Free(dKV)
	require.NoError(t, bh.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

	state := make([]uint32, 16)
	state[0] = uint32(tokenPos)
	state[1] = uint32(maxSeqLen)
	state[3] = uint32(B)
	state[12] = uint32(perSeqStride)
	dState, err := bh.D.Alloc(int64(len(state)) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dState)
	require.NoError(t, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&state[0])), len(state)*4)))

	mkc := func(v uint32) backend.DevicePtr {
		p, e := bh.D.Alloc(4)
		require.NoError(t, e)
		require.NoError(t, bh.D.MemcpyH2D(p, unsafe.Slice((*byte)(unsafe.Pointer(&v)), 4)))
		return p
	}
	mkcf := func(v float32) backend.DevicePtr {
		p, e := bh.D.Alloc(4)
		require.NoError(t, e)
		require.NoError(t, bh.D.MemcpyH2D(p, unsafe.Slice((*byte)(unsafe.Pointer(&v)), 4)))
		return p
	}
	cN, cHD, cW, cF := mkc(uint32(nKVHeads)), mkc(uint32(headDim)), mkcf(float32(maxSeqLen)), mkc(flags)
	defer func() {
		for _, p := range []backend.DevicePtr{cN, cHD, cW, cF} {
			bh.D.Free(p)
		}
	}()

	fn, err := bh.ICBKernel("kv_store_kernel")
	require.NoError(t, err)
	tgN := rowFloats
	if tgN > 1024 {
		tgN = 1024
	}
	icb, err := bh.D.NewPlannedCommandBuffer(1)
	require.NoError(t, err)
	cmd := icb.CommandAtIndex(0)
	cmd.SetComputePipelineState(fn)
	cmd.SetKernelBuffer(actBuf.Offset(0, int64(B*rowFloats)*4), 0, 0)
	cmd.SetKernelBuffer(actBuf.Offset(int64(B*rowFloats)*4, int64(B*rowFloats)*4), 0, 1)
	cmd.SetKernelBuffer(dKV.Offset(0, kPlane*4), 0, 2)
	cmd.SetKernelBuffer(dKV.Offset(kPlane*4, kPlane*4), 0, 3)
	cmd.SetKernelBuffer(dState, 0, 4)
	cmd.SetKernelBuffer(cN, 0, 5)
	cmd.SetKernelBuffer(cHD, 0, 6)
	cmd.SetKernelBuffer(cW, 0, 7)
	cmd.SetKernelBuffer(cF, 0, 8)
	cmd.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{uint32(tgN), 1, 1})

	res := []backend.DevicePtr{actBuf, dKV, dState, cN, cHD, cW, cF}
	require.NoError(t, bh.D.ExecutePlannedBulk(icb, 1, bh.Ctx.Stream, res))
	require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, bh.D.SynchronizeDevice())

	out := make([]float32, 2*kPlane)
	require.NoError(t, bh.D.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dKV))
	return out
}

const kvtGuard = float32(1234.5)

func kvtGuardPlane(n int) []float32 {
	p := make([]float32, n)
	for i := range p {
		p[i] = kvtGuard
	}
	return p
}

func kvtAssertExact(t *testing.T, got, want []float32, what string) {
	t.Helper()
	require.Equal(t, len(want), len(got), "%s: length", what)
	for i := range want {
		if got[i] != want[i] {
			assert.Failf(t, "mismatch", "%s: first mismatch at %d (got %v want %v)", what, i, got[i], want[i])
			return
		}
	}
}
