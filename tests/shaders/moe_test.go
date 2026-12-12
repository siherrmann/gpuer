package shaders

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMoE(t *testing.T) {
	t.Run("MoECompiledProgram_MatchesReference", func(t *testing.T) {
		for _, tc := range []moeCase{
			{"decode", 1, 64, 6, 512, 256, true, true, 1},
			{"batch", 17, 32, 4, 256, 128, true, true, 1},
			{"tile", 64, 16, 3, 256, 128, true, true, 1},
			{"wmma_tile", 64, 16, 3, 256, 128, true, true, 1},
			{"wmma_tile_v2", 64, 16, 3, 256, 256, true, true, 1},
			{"wmma_tile_v2_big", 300, 32, 4, 512, 256, true, true, 1},
			{"wmma_tile_v2_manypairs", 300, 4, 2, 256, 256, true, true, 1},
			{"wmma_tile_ragged_experts", 96, 256, 6, 512, 256, true, true, 1},
		} {
			t.Run(tc.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				B, E, K, H, I := tc.B, tc.E, tc.K, tc.H, tc.I
				matBytes := I * (H / 32) * 20
				units := make([][]byte, E)
				ptrs := make([]uint64, 2*E) // layer 0 is a decoy so the layer offset is exercised
				unitBufs := make([]backend.DevicePtr, 0, E)
				for e := 0; e < E; e++ {
					units[e] = append(append(q4_1Blocks(H, I, uint32(100+e)), q4_1Blocks(H, I, uint32(200+e))...), q4_1Blocks(I, H, uint32(300+e))...)
					buf, err := d.Alloc(int64(len(units[e])))
					require.NoError(t, err)
					defer d.Free(buf)
					require.NoError(t, d.MemcpyH2D(buf, units[e]))
					ptrs[E+e] = uint64(gpuAddrOf(buf))
					ptrs[e] = 0xdead0000
					unitBufs = append(unitBufs, buf)
				}
				declareUnits(t, d, unitBufs...)
				dTable, err := d.Alloc(int64(len(ptrs) * 8))
				require.NoError(t, err)
				defer d.Free(dTable)
				require.NoError(t, d.MemcpyH2D(dTable, u64Bytes(ptrs)))
				dUsage, err := d.Alloc(int64(2 * E * 4))
				require.NoError(t, err)
				defer d.Free(dUsage)
				require.NoError(t, d.MemcpyH2D(dUsage, make([]byte, 2*E*4)))

				logits := harness.GenerateRandomFloats(int64(B*E+7), B*E, -3, 3)
				x := harness.GenerateRandomFloats(int64(B*H+3), B*H, -1, 1)
				hidden := harness.GenerateRandomFloats(int64(B*H+11), B*H, -1, 1)
				shared := harness.GenerateRandomFloats(int64(B*H+13), B*H, -1, 1)

				sc := gprogram.MoEScratchLayout(B, K)
				// activation pool (float offsets)
				offLogits := uint64(0)
				offX := offLogits + uint64(B*E)
				offHidden := offX + uint64(B*H)
				offShared := offHidden + uint64(B*H)
				offAct := offShared + uint64(B*H)
				offY := offAct + uint64(B*K*I)
				offOut := offY + uint64(B*K*H)
				offScratch := offOut + uint64(B*H)
				total := offScratch + sc.Floats
				act := make([]float32, total)
				copy(act[offLogits:], logits)
				copy(act[offX:], x)
				copy(act[offHidden:], hidden)
				copy(act[offShared:], shared)
				dAct := bh.AllocFloats(t, act)
				defer d.Free(dAct)
				dW, err := d.Alloc(256)
				require.NoError(t, err)
				defer d.Free(dW)

				flags := gprogram.MOE_ROUTE_SIGMOID | gprogram.MOE_ROUTE_RENORM
				prog, err := gprogram.NewProgramBuilder().
					MoERoute(offLogits, offScratch, B, E, K, flags, tc.scale, 1).
					MoEGateUp(offX, offAct, offScratch, B, H, I, K, uint32(matBytes), 1, E, gprogram.QUANT_Q_4_1).
					MoEDown(offAct, offY, offScratch, B, I, H, K, uint32(matBytes), 1, E, gprogram.QUANT_Q_4_1).
					MoECombine(offY, offShared, offHidden, offOut, offScratch, B, H, K, true).Build()
				require.NoError(t, err)
				// A wmma case asks for the 16-row tiles; the compiler takes the matrix-unit expert GEMM under the MoEWMMA
				// capability and the per-pair kernels otherwise, so the fp16 tolerance applies only where it was taken.
				rowsPerSeq := 0
				if strings.HasPrefix(tc.name, "wmma") {
					rowsPerSeq = 16
				}
				wmma := rowsPerSeq > 0 && moeWMMA(d)
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{
					ActPool: dAct, Weights: dW, MoETable: dTable, MoEUsage: dUsage, RowsPerSeq: rowsPerSeq,
				})
				require.NoError(t, err)
				require.Equal(t, 4, compiled.NumCommands)
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				out := make([]float32, B*H)
				require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dAct.Offset(int64(offOut)*4, int64(B*H)*4)))

				ids, wts := moeRefRoute(logits, B, E, K, true, true, tc.scale)
				want, maxAbs := moeRefExperts(units, matBytes, ids, wts, x, hidden, shared, B, K, H, I)
				tol := maxAbs*2e-4 + 1e-4
				switch {
				case wmma:
					tol = maxAbs*1.2e-2 + 1e-3 // fp16 operands, fp32 accumulate
				case moeGroupedForm(d, B, E, K, H, I):
					// Also fp16 operands with fp32 accumulate, so fp32's bound
					// does not hold: a geometry past the grouped form's
					// pairs-per-expert threshold is compiled to the matrix-unit
					// kernels whatever the case is called. 2e-3 is four times
					// fp16's own 2^-11 per operand; that the operands and not
					// the accumulation are the reason was measured by running
					// this very reference in fp32 arithmetic, which stays
					// within 6e-5 of the fp64 one where the kernel is 5e-2 off.
					tol = maxAbs*2e-3 + 1e-3
				}
				for i := range want {
					require.InDelta(t, want[i], float64(out[i]), tol, "out %d (token %d col %d)", i, i/H, i%H)
				}
				// usage landed in the layer-1 row only
				uBytes := make([]byte, 2*E*4)
				require.NoError(t, d.MemcpyD2H(uBytes, dUsage))
				us := unsafe.Slice((*uint32)(unsafe.Pointer(&uBytes[0])), 2*E)
				cnt := make([]int, E)
				for _, e := range ids {
					cnt[e]++
				}
				for e := 0; e < E; e++ {
					require.Equal(t, uint32(0), us[e])
					require.Equal(t, uint32(cnt[e]), us[E+e])
				}
			})
		}
	})

	t.Run("MoEWMMAVsGEMV_RealShape", func(t *testing.T) {
		const B, E, K, H, I = 512, 256, 6, 2048, 512
		bh := harness.NewRaw(t)
		defer bh.Close()
		d := bh.D
		matBytes := I * (H / 32) * 20
		ptrs := make([]uint64, E)
		for e := 0; e < E; e++ {
			unit := append(append(q4_1Blocks(H, I, uint32(100+e)), q4_1Blocks(H, I, uint32(200+e))...), q4_1Blocks(I, H, uint32(300+e))...)
			buf, err := d.Alloc(int64(len(unit)))
			require.NoError(t, err)
			defer d.Free(buf)
			require.NoError(t, d.MemcpyH2D(buf, unit))
			ptrs[e] = uint64(gpuAddrOf(buf))
		}
		dTable, err := d.Alloc(int64(E * 8))
		require.NoError(t, err)
		defer d.Free(dTable)
		require.NoError(t, d.MemcpyH2D(dTable, u64Bytes(ptrs)))
		dUsage, err := d.Alloc(int64(E * 4))
		require.NoError(t, err)
		defer d.Free(dUsage)
		require.NoError(t, d.MemcpyH2D(dUsage, make([]byte, E*4)))
		logits := harness.GenerateRandomFloats(11, B*E, -3, 3)
		x := harness.GenerateRandomFloats(12, B*H, -1, 1)
		sc := gprogram.MoEScratchLayout(B, K)
		offLogits := uint64(0)
		offX := offLogits + uint64(B*E)
		offAct := offX + uint64(B*H)
		offY := offAct + uint64(B*K*I)
		offOut := offY + uint64(B*K*H)
		offScratch := offOut + uint64(B*H)
		act := make([]float32, offScratch+sc.Floats)
		copy(act[offLogits:], logits)
		copy(act[offX:], x)
		dW, err := d.Alloc(256)
		require.NoError(t, err)
		defer d.Free(dW)
		flags := gprogram.MOE_ROUTE_SIGMOID | gprogram.MOE_ROUTE_RENORM
		prog, err := gprogram.NewProgramBuilder().
			MoERoute(offLogits, offScratch, B, E, K, flags, 1, 0).
			MoEGateUp(offX, offAct, offScratch, B, H, I, K, uint32(matBytes), 0, E, gprogram.QUANT_Q_4_1).
			MoEDown(offAct, offY, offScratch, B, I, H, K, uint32(matBytes), 0, E, gprogram.QUANT_Q_4_1).
			MoECombine(offY, offX, offX, offOut, offScratch, B, H, K, false).Build()
		require.NoError(t, err)
		run := func(rowsPerSeq int) []float32 {
			dAct := bh.AllocFloats(t, act)
			defer d.Free(dAct)
			compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{
				ActPool: dAct, Weights: dW, MoETable: dTable, MoEUsage: dUsage, RowsPerSeq: rowsPerSeq,
			})
			require.NoError(t, err)
			require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
			require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
			require.NoError(t, d.SynchronizeDevice())
			out := make([]float32, B*H)
			require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dAct.Offset(int64(offOut)*4, int64(B*H)*4)))
			return out
		}
		ref := run(0)
		got := run(16)
		var ss, dd float64
		for i := range ref {
			require.False(t, math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0), "WMMA output %d is not finite", i)
			ss += float64(ref[i]) * float64(ref[i])
			dd += math.Pow(float64(got[i])-float64(ref[i]), 2)
		}
		t.Logf("WMMA vs GEMV relative RMS error: %.3g", math.Sqrt(dd/ss))
		require.Less(t, math.Sqrt(dd/ss), 2e-2, "relative RMS error of the WMMA path")
	})

	t.Run("MoEPipeline_MatchesReference", func(t *testing.T) {
		cases := []moeCase{
			{"decode_sigmoid", 1, 256, 6, 2048, 512, true, true, 1},
			{"decode_small", 1, 16, 3, 256, 128, true, true, 1},
			{"batch3", 3, 16, 3, 256, 128, true, true, 1},
			{"batch20_softmax", 20, 32, 4, 256, 128, false, true, 1},
			{"batch70_noRenorm_scale", 70, 16, 3, 256, 128, true, false, 0.7},
			{"chunkloop", 200, 8, 3, 128, 64, true, true, 1},
		}
		h := harness.New(t)
		defer h.Close()
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				B, E, K, H, I := tc.B, tc.E, tc.K, tc.H, tc.I
				matBytes := I * (H / 32) * 20 // gate/up: I rows x H cols; down: H rows x I cols has the same byte size iff H==I*... check
				downBytes := H * (I / 32) * 20
				require.Equal(t, matBytes, downBytes, "test geometry needs equal gate/up/down matrix sizes")
				// weights
				units := make([][]byte, E)
				unitPtrs := make([]uint64, E)
				devUnits := make([]backend.DevicePtr, E)
				for e := 0; e < E; e++ {
					g := q4_1Blocks(H, I, uint32(100+e))
					u := q4_1Blocks(H, I, uint32(200+e))
					d := q4_1Blocks(I, H, uint32(300+e))
					units[e] = append(append(append([]byte{}, g...), u...), d...)
					devUnits[e] = h.AllocAndUploadBytes(t, units[e])
					unitPtrs[e] = uint64(gpuAddrOf(devUnits[e]))
				}
				declareUnits(t, h.Driver, devUnits...)
				defer func() {
					for _, p := range devUnits {
						_ = h.Driver.Free(p)
					}
				}()
				dTable := h.AllocAndUploadBytes(t, u64Bytes(unitPtrs))
				logits := harness.GenerateRandomFloats(int64(B*E+7), B*E, -3, 3)
				x := harness.GenerateRandomFloats(int64(B*H+3), B*H, -1, 1)
				hidden := harness.GenerateRandomFloats(int64(B*H+11), B*H, -1, 1)
				shared := harness.GenerateRandomFloats(int64(B*H+13), B*H, -1, 1)

				dLogits := h.AllocAndUploadFloats(t, logits)
				dX := h.AllocAndUploadFloats(t, x)
				dHidden := h.AllocAndUploadFloats(t, hidden)
				dShared := h.AllocAndUploadFloats(t, shared)
				dIDs := h.AllocDevice(t, int64(B*K*4))
				dW := h.AllocDevice(t, int64(B*K*4))
				dCounts := h.AllocDevice(t, 256*4)
				dPairs := h.AllocDevice(t, int64(256*B*4))
				dActive := h.AllocDevice(t, 256*4)
				dNActive := h.AllocDevice(t, 4)
				dUsage := h.AllocAndUploadBytes(t, make([]byte, 256*4))
				dAct := h.AllocDevice(t, int64(B*K*I*4))
				dY := h.AllocDevice(t, int64(B*K*H*4))
				dOut := h.AllocDevice(t, int64(B*H*4))

				flags := uint32(0)
				if tc.sigmoid {
					flags |= 1
				}
				if tc.renorm {
					flags |= 2
				}
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_route_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dLogits, dIDs, dW, dCounts, dPairs, dActive, dNActive, dUsage},
					[]any{uint32(B), uint32(E), uint32(K), flags, tc.scale}))
				maxActive := E
				if B*K < maxActive {
					maxActive = B * K
				}
				rowsPerBlock := 4
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_gate_up_q4_1_kernel",
					[3]uint32{uint32((I + rowsPerBlock - 1) / rowsPerBlock), uint32(maxActive), 1}, [3]uint32{64, 1, 1},
					[]backend.DevicePtr{dX, dTable, dCounts, dPairs, dActive, dNActive, dAct},
					[]any{uint32(B), uint32(H), uint32(I), uint32(K), uint32(matBytes)}))
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_down_q4_1_kernel",
					[3]uint32{uint32((H + rowsPerBlock - 1) / rowsPerBlock), uint32(maxActive), 1}, [3]uint32{64, 1, 1},
					[]backend.DevicePtr{dAct, dTable, dCounts, dPairs, dActive, dNActive, dY},
					[]any{uint32(B), uint32(I), uint32(H), uint32(K), uint32(matBytes)}))
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_combine_kernel",
					[3]uint32{uint32((H + 255) / 256), uint32(B), 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dY, dW, dShared, dHidden, dOut},
					[]any{uint32(B), uint32(H), uint32(K), uint32(1)}))
				h.Synchronize(t)

				wantIDs, wantW := moeRefRoute(logits, B, E, K, tc.sigmoid, tc.renorm, tc.scale)
				gotIDsF := h.DownloadFloats(t, dIDs, B*K)
				gotIDs := unsafe.Slice((*int32)(unsafe.Pointer(&gotIDsF[0])), B*K)
				gotW := h.DownloadFloats(t, dW, B*K)
				for i := range wantIDs {
					require.Equal(t, int32(wantIDs[i]), gotIDs[i], "expert id of pair %d", i)
					require.InDelta(t, wantW[i], float64(gotW[i]), 1e-5, "weight of pair %d", i)
				}
				// counts / active list
				cF := h.DownloadFloats(t, dCounts, 256)
				counts := unsafe.Slice((*int32)(unsafe.Pointer(&cF[0])), 256)
				wantCnt := make([]int, 256)
				for _, e := range wantIDs {
					wantCnt[e]++
				}
				nActive := 0
				for e := 0; e < 256; e++ {
					require.Equal(t, int32(wantCnt[e]), counts[e], "count of expert %d", e)
					if wantCnt[e] > 0 {
						nActive++
					}
				}
				naF := h.DownloadFloats(t, dNActive, 1)
				require.Equal(t, int32(nActive), *(*int32)(unsafe.Pointer(&naF[0])))

				out := h.DownloadFloats(t, dOut, B*H)
				wantOut, maxAbs := moeRefExperts(units, matBytes, wantIDs, wantW, x, hidden, shared, B, K, H, I)
				tol := maxAbs*2e-4 + 1e-4
				for i := range wantOut {
					require.InDelta(t, wantOut[i], float64(out[i]), tol, "out %d (token %d col %d)", i, i/H, i%H)
				}
				// usage statistics: one increment per selected expert
				uF := h.DownloadFloats(t, dUsage, 256)
				us := unsafe.Slice((*uint32)(unsafe.Pointer(&uF[0])), 256)
				for e := 0; e < 256; e++ {
					require.Equal(t, uint32(wantCnt[e]), us[e], "usage of expert %d", e)
				}
				_ = fmt.Sprint
			})
		}
	})
}

func TestMoERouteFromHidden(t *testing.T) {
	t.Run("MoERouteFusedLogits_MatchesReference", func(t *testing.T) {
		for _, tc := range []struct{ B, E, K, H int }{{1, 256, 6, 2048}, {5, 64, 4, 256}, {40, 256, 6, 512}} {
			t.Run(fmt.Sprintf("B%d_E%d", tc.B, tc.E), func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				B, E, K, H := tc.B, tc.E, tc.K, tc.H
				wr := harness.GenerateRandomFloats(int64(E*H+1), E*H, -0.5, 0.5)
				x := harness.GenerateRandomFloats(int64(B*H+2), B*H, -1, 1)
				sc := gprogram.MoEScratchLayout(B, K)
				offX, offLogits := uint64(0), uint64(B*H)
				offScratch := offLogits + uint64(B*E)
				act := make([]float32, offScratch+sc.Floats)
				copy(act, x)
				dAct := bh.AllocFloats(t, act)
				defer d.Free(dAct)
				wPool := make([]float32, 64+E*H)
				copy(wPool[64:], wr) // router weight at byte offset 256
				dW := bh.AllocFloats(t, wPool)
				defer d.Free(dW)
				dUsage, err := d.Alloc(int64(E * 4))
				require.NoError(t, err)
				defer d.Free(dUsage)
				require.NoError(t, d.MemcpyH2D(dUsage, make([]byte, E*4)))
				prog, err := gprogram.NewProgramBuilder().
					MoERouteFromHidden(offX, 256, offLogits, offScratch, B, E, H, K, gprogram.MOE_ROUTE_SIGMOID|gprogram.MOE_ROUTE_RENORM, 1, 0).Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dAct, Weights: dW, MoEUsage: dUsage})
				require.NoError(t, err)
				require.Equal(t, 2, compiled.NumCommands)
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				out := make([]float32, B*E)
				require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dAct.Offset(int64(offLogits)*4, int64(B*E)*4)))
				wantLogits := make([]float32, B*E)
				for tk := 0; tk < B; tk++ {
					for e := 0; e < E; e++ {
						var acc float64
						for k := 0; k < H; k++ {
							acc += float64(wr[e*H+k]) * float64(x[tk*H+k])
						}
						wantLogits[tk*E+e] = float32(acc)
						require.InDelta(t, acc, float64(out[tk*E+e]), 2e-5*math.Max(1, math.Abs(acc)), "logit t=%d e=%d", tk, e)
					}
				}
				ids, wts := moeRefRoute(out, B, E, K, true, true, 1) // route on the device's own logits
				idBytes := make([]byte, B*K*4)
				require.NoError(t, d.MemcpyD2H(idBytes, dAct.Offset(int64(offScratch+sc.Ids)*4, int64(B*K)*4)))
				wBytes := make([]byte, B*K*4)
				require.NoError(t, d.MemcpyD2H(wBytes, dAct.Offset(int64(offScratch+sc.Wts)*4, int64(B*K)*4)))
				gotIDs := unsafe.Slice((*int32)(unsafe.Pointer(&idBytes[0])), B*K)
				gotW := unsafe.Slice((*float32)(unsafe.Pointer(&wBytes[0])), B*K)
				t.Logf("want ids %v got %v; w %v", ids[:K], gotIDs[:K], gotW[:K])
				mxv, mxi := float32(-1e9), 0
				for e := 0; e < E; e++ {
					if out[e] > mxv {
						mxv, mxi = out[e], e
					}
				}
				t.Logf("max logit %v at %d; logit[182]=%v logit[35]=%v", mxv, mxi, out[182%E], out[35%E])
				for i := range ids {
					require.Equal(t, int32(ids[i]), gotIDs[i], "pair %d", i)
					require.InDelta(t, wts[i], float64(gotW[i]), 1e-5)
				}
			})
		}
	})
}

type moeCase struct {
	name            string
	B, E, K, H, I   int
	sigmoid, renorm bool
	scale           float32
}

// moeRefKey is the value the router ranks a logit by: NaN and -inf rank as the lowest finite float32, below every
// finite logit, so a row of them still selects K distinct experts.
func moeRefKey(v float32) float32 {
	if !(v >= -math.MaxFloat32) {
		return -math.MaxFloat32
	}
	return v
}

func moeRefRoute(rawLogits []float32, B, E, K int, sigmoid, renorm bool, scale float32) (ids []int, wts []float64) {
	ids = make([]int, B*K)
	wts = make([]float64, B*K)
	logits := make([]float32, len(rawLogits))
	for i, v := range rawLogits {
		logits[i] = moeRefKey(v)
	}
	for t := 0; t < B; t++ {
		sc := make([]float64, E)
		if sigmoid {
			for e := 0; e < E; e++ {
				sc[e] = 1 / (1 + math.Exp(-float64(logits[t*E+e])))
			}
		} else {
			mx := math.Inf(-1)
			for e := 0; e < E; e++ {
				mx = math.Max(mx, float64(logits[t*E+e]))
			}
			var sum float64
			for e := 0; e < E; e++ {
				sc[e] = math.Exp(float64(logits[t*E+e]) - mx)
				sum += sc[e]
			}
			for e := range sc {
				sc[e] /= sum
			}
		}
		order := make([]int, E)
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(a, b int) bool { return sc[order[a]] > sc[order[b]] })
		var tot float64
		for k := 0; k < K; k++ {
			tot += sc[order[k]]
		}
		for k := 0; k < K; k++ {
			ids[t*K+k] = order[k]
			w := sc[order[k]]
			if renorm {
				w /= tot
			}
			wts[t*K+k] = w * float64(scale)
		}
	}
	return
}

func moeRefExperts(units [][]byte, matBytes int, ids []int, wts []float64, x, hidden, shared []float32, B, K, H, I int) (want []float64, maxAbs float64) {
	deq := func(buf []byte, k, r int, v []float64) float64 {
		rb := (k / 32) * 20
		var acc float64
		for c := 0; c < k; c++ {
			acc += q4_1Weight(buf[r*rb:(r+1)*rb], c) * v[c]
		}
		return acc
	}
	want = make([]float64, B*H)
	for tk := 0; tk < B; tk++ {
		xv := make([]float64, H)
		for c := range xv {
			xv[c] = float64(x[tk*H+c])
		}
		acc := make([]float64, H)
		for c := 0; c < H; c++ {
			acc[c] = float64(hidden[tk*H+c])
			if shared != nil {
				acc[c] += float64(shared[tk*H+c])
			}
		}
		for k := 0; k < K; k++ {
			unit := units[ids[tk*K+k]]
			act := make([]float64, I)
			for r := 0; r < I; r++ {
				g := deq(unit[:matBytes], H, r, xv)
				u := deq(unit[matBytes:2*matBytes], H, r, xv)
				act[r] = u * (g / (1 + math.Exp(-g)))
			}
			for r := 0; r < H; r++ {
				acc[r] += wts[tk*K+k] * deq(unit[2*matBytes:], I, r, act)
			}
		}
		for c := 0; c < H; c++ {
			want[tk*H+c] = acc[c]
			maxAbs = math.Max(maxAbs, math.Abs(acc[c]))
		}
	}
	return
}

// moeGroupedForm reports whether core/engine/compile compiles these expert projections to the grouped matrix-unit
// kernels instead of the fp32 decode form -- compileMoEExpert's own condition, which the suite has to repeat
// because the choice is made from the geometry and the driver's capability, not from what a case is called.
// moeWMMA reports whether d has the MoEWMMA capability, under which the compiler tiles expert projections of
// RowsPerSeq rows on the matrix units.
func moeWMMA(d backend.GPUDriver) bool {
	w, ok := d.(interface{ MoEWMMA() bool })
	return ok && w.MoEWMMA()
}

func moeGroupedForm(d backend.GPUDriver, B, E, K, H, I int) bool {
	g, ok := d.(interface{ MoEGroupedQ41() bool })
	if !ok || !g.MoEGroupedQ41() || E <= 0 {
		return false
	}
	pairs := B * K / E
	gateUp := H%32 == 0 && H >= 256 && I >= backend.MoEGroupedRowsPerBlock && pairs >= backend.MOE_GROUPED_MIN_PAIRS_GATE_UP
	down := I%32 == 0 && I >= 256 && H >= backend.MoEGroupedRowsPerBlock && pairs >= backend.MOE_GROUPED_MIN_PAIRS_DOWN
	return gateUp || down
}

func u64Bytes(s []uint64) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*8)
}

func TestMoERoute(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	nan, negInf := float32(math.NaN()), float32(math.Inf(-1))
	// poison overwrites the logits of row t with v, every other one when half is set.
	poison := func(v float32, t, E int, half bool) func([]float32) {
		return func(l []float32) {
			for e := 0; e < E; e++ {
				if !half || e%2 == 0 {
					l[t*E+e] = v
				}
			}
		}
	}
	cases := []struct {
		moeCase
		poison func([]float32)
	}{
		{moeCase{"SigmoidRenorm", 1, 64, 6, 0, 0, true, true, 1}, nil},
		{moeCase{"SoftmaxNoRenormScaled", 17, 32, 4, 0, 0, false, false, 1.5}, nil},
		{moeCase{"AllExperts256", 40, 256, 8, 0, 0, true, true, 2.5}, nil},
		{moeCase{"SoftmaxRenorm", 9, 100, 3, 0, 0, false, true, 1}, nil},
		{moeCase{"ARowOfNaNSelectsDistinctExperts", 4, 256, 8, 0, 0, true, false, 1}, poison(nan, 2, 256, false)},
		{moeCase{"NaNRanksBelowEveryFiniteLogit", 4, 256, 8, 0, 0, false, true, 1}, poison(nan, 1, 256, true)},
		{moeCase{"ARowOfNegInfSelectsDistinctExperts", 3, 256, 8, 0, 0, false, false, 1}, poison(negInf, 0, 256, false)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			B, E, K := tc.B, tc.E, tc.K
			logits := harness.GenerateRandomFloats(1801, B*E, -3, 3)
			if tc.poison != nil {
				tc.poison(logits)
			}
			flags := uint32(0)
			if tc.sigmoid {
				flags |= 1
			}
			if tc.renorm {
				flags |= 2
			}
			dLogits := h.AllocAndUploadFloats(t, logits)
			dIDs, dWts := h.AllocDevice(t, int64(B*K*4)), h.AllocDevice(t, int64(B*K*4))
			dCounts, dPairs := h.AllocDevice(t, 256*4), h.AllocDevice(t, int64(256*B*4))
			dActive, dNActive := h.AllocDevice(t, 256*4), h.AllocDevice(t, 4)
			dUsage := h.AllocAndUploadBytes(t, make([]byte, 256*4))
			defer func() {
				for _, p := range []backend.DevicePtr{dLogits, dIDs, dWts, dCounts, dPairs, dActive, dNActive, dUsage} {
					_ = h.Driver.Free(p)
				}
			}()

			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_route_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dLogits, dIDs, dWts, dCounts, dPairs, dActive, dNActive, dUsage},
				[]any{uint32(B), uint32(E), uint32(K), flags, tc.scale}))
			h.Synchronize(t)

			wantIDs, wantWts := moeRefRoute(logits, B, E, K, tc.sigmoid, tc.renorm, tc.scale)
			gotIDs, gotWts := h.DownloadInts(t, dIDs, B*K), h.DownloadFloats(t, dWts, B*K)
			wantCounts := make([]int32, 256)
			for i, e := range wantIDs {
				assert.Equal(t, int32(e), gotIDs[i], fmt.Sprintf("expert of pair %d", i))
				assert.InDelta(t, wantWts[i], gotWts[i], 1e-5, fmt.Sprintf("weight of pair %d", i))
				wantCounts[e]++
			}
			assert.Equal(t, wantCounts, h.DownloadInts(t, dCounts, 256))
			assert.Equal(t, wantCounts, h.DownloadInts(t, dUsage, 256))

			var wantActive []int32
			for e, c := range wantCounts {
				if c > 0 {
					wantActive = append(wantActive, int32(e))
				}
			}
			nActive := int(h.DownloadInts(t, dNActive, 1)[0])
			require.Equal(t, len(wantActive), nActive)
			assert.Equal(t, wantActive, h.DownloadInts(t, dActive, 256)[:nActive])

			pairs := h.DownloadInts(t, dPairs, 256*B)
			for _, e := range wantActive {
				got := append([]int32(nil), pairs[int(e)*B:int(e)*B+int(wantCounts[e])]...)
				sort.Slice(got, func(a, b int) bool { return got[a] < got[b] })
				var want []int32
				for i, we := range wantIDs {
					if int32(we) == e {
						want = append(want, int32(i))
					}
				}
				assert.Equal(t, want, got, fmt.Sprintf("pairs of expert %d", e))
			}
		})
	}
}

func TestMoERouterLogits(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name          string
		nTok, k, nExp int
	}{
		{"SingleToken", 1, 64, 8},
		{"TokensAcrossTiles", 40, 36, 20},
		{"ManyExperts", 17, 256, 100},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := harness.GenerateRandomFloats(1811, tc.nTok*tc.k, -1, 1)
			w := harness.GenerateRandomFloats(1812, tc.nExp*tc.k, -1, 1)
			dX, dW := h.AllocAndUploadFloats(t, x), h.AllocAndUploadFloats(t, w)
			dOut := h.AllocDevice(t, int64(tc.nTok*tc.nExp*4))
			defer func() {
				for _, p := range []backend.DevicePtr{dX, dW, dOut} {
					_ = h.Driver.Free(p)
				}
			}()

			const block = 256
			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_router_logits_kernel",
				[3]uint32{uint32((tc.nExp + block/32 - 1) / (block / 32)), uint32((tc.nTok + 15) / 16), 1}, [3]uint32{block, 1, 1},
				[]backend.DevicePtr{dX, dW, dOut}, []any{uint32(tc.nTok), uint32(tc.k), uint32(tc.nExp)}))
			h.Synchronize(t)

			want := make([]float64, tc.nTok*tc.nExp)
			for tk := 0; tk < tc.nTok; tk++ {
				for e := 0; e < tc.nExp; e++ {
					for k := 0; k < tc.k; k++ {
						want[tk*tc.nExp+e] += float64(x[tk*tc.k+k]) * float64(w[e*tc.k+k])
					}
				}
			}
			assertCloseF64(t, h.DownloadFloats(t, dOut, len(want)), want, 1e-4, "router logits")
		})
	}
}

func TestMoECombine(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name            string
		nTok, hid, topK int
		shared          bool
	}{
		{"WithShared", 5, 300, 4, true},
		{"WithoutShared", 3, 64, 6, false},
		{"SingleTokenSingleExpert", 1, 17, 1, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			y := harness.GenerateRandomFloats(1821, tc.nTok*tc.topK*tc.hid, -1, 1)
			wts := harness.GenerateRandomFloats(1822, tc.nTok*tc.topK, 0, 1)
			shared := harness.GenerateRandomFloats(1823, tc.nTok*tc.hid, -1, 1)
			hidden := harness.GenerateRandomFloats(1824, tc.nTok*tc.hid, -1, 1)
			dY, dW, dS, dH := h.AllocAndUploadFloats(t, y), h.AllocAndUploadFloats(t, wts), h.AllocAndUploadFloats(t, shared), h.AllocAndUploadFloats(t, hidden)
			dOut := h.AllocDevice(t, int64(tc.nTok*tc.hid*4))
			defer func() {
				for _, p := range []backend.DevicePtr{dY, dW, dS, dH, dOut} {
					_ = h.Driver.Free(p)
				}
			}()
			hasShared := uint32(0)
			if tc.shared {
				hasShared = 1
			}

			const block = 128
			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_combine_kernel",
				[3]uint32{uint32((tc.hid + block - 1) / block), uint32(tc.nTok), 1}, [3]uint32{block, 1, 1},
				[]backend.DevicePtr{dY, dW, dS, dH, dOut}, []any{uint32(tc.nTok), uint32(tc.hid), uint32(tc.topK), hasShared}))
			h.Synchronize(t)

			want := make([]float64, tc.nTok*tc.hid)
			for tk := 0; tk < tc.nTok; tk++ {
				for c := 0; c < tc.hid; c++ {
					acc := float64(hidden[tk*tc.hid+c])
					if tc.shared {
						acc += float64(shared[tk*tc.hid+c])
					}
					for k := 0; k < tc.topK; k++ {
						acc += float64(wts[tk*tc.topK+k]) * float64(y[(tk*tc.topK+k)*tc.hid+c])
					}
					want[tk*tc.hid+c] = acc
				}
			}
			assertCloseF64(t, h.DownloadFloats(t, dOut, len(want)), want, 1e-5, "combine")
		})
	}
}

func TestMoEGateUpQ41(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []moeCase{
		{"DecodeToken", 1, 16, 4, 64, 128, true, true, 1},
		{"BatchSharedExperts", 20, 6, 3, 96, 64, true, true, 1},
		{"MoreThanOneChunk", 40, 2, 2, 64, 64, true, true, 1},
		// a unit slab wider than one 16 KB page: every case above fits in one, so a read that only ever sees the
		// first page of an expert still passed
		{"MultiPageUnit", 3, 16, 3, 256, 128, true, true, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e := newMoEEager(t, h, tc)
			x := harness.GenerateRandomFloats(1831, tc.B*tc.H, -1, 1)
			dX := h.AllocAndUploadFloats(t, x)
			dOut := h.AllocDevice(t, int64(tc.B*tc.K*tc.I*4))
			defer func() {
				_ = h.Driver.Free(dX)
				_ = h.Driver.Free(dOut)
			}()

			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_gate_up_q4_1_kernel",
				[3]uint32{uint32((tc.I + 3) / 4), uint32(tc.E), 1}, [3]uint32{64, 1, 1},
				[]backend.DevicePtr{dX, e.table, e.counts, e.pairs, e.active, e.nActive, dOut},
				[]any{uint32(tc.B), uint32(tc.H), uint32(tc.I), uint32(tc.K), uint32(e.matBytes)}))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.B*tc.K*tc.I)
			for pair, ex := range e.ids {
				tk := pair / tc.K
				for r := 0; r < tc.I; r++ {
					g, u := e.dot(ex, 0, tc.H, r, x[tk*tc.H:(tk+1)*tc.H]), e.dot(ex, 1, tc.H, r, x[tk*tc.H:(tk+1)*tc.H])
					assert.InDelta(t, u*(g/(1+math.Exp(-g))), got[pair*tc.I+r], 1e-3*(1+math.Abs(u*g)), fmt.Sprintf("pair %d row %d", pair, r))
				}
			}
		})
	}
}

func TestMoEDownQ41(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []moeCase{
		{"DecodeToken", 1, 16, 4, 64, 128, true, true, 1},
		{"BatchSharedExperts", 20, 6, 3, 96, 64, true, true, 1},
		{"MoreThanOneChunk", 40, 2, 2, 64, 64, true, true, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e := newMoEEager(t, h, tc)
			act := harness.GenerateRandomFloats(1841, tc.B*tc.K*tc.I, -1, 1)
			dAct := h.AllocAndUploadFloats(t, act)
			dOut := h.AllocDevice(t, int64(tc.B*tc.K*tc.H*4))
			defer func() {
				_ = h.Driver.Free(dAct)
				_ = h.Driver.Free(dOut)
			}()

			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_down_q4_1_kernel",
				[3]uint32{uint32((tc.H + 3) / 4), uint32(tc.E), 1}, [3]uint32{64, 1, 1},
				[]backend.DevicePtr{dAct, e.table, e.counts, e.pairs, e.active, e.nActive, dOut},
				[]any{uint32(tc.B), uint32(tc.I), uint32(tc.H), uint32(tc.K), uint32(e.matBytes)}))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.B*tc.K*tc.H)
			for pair, ex := range e.ids {
				for r := 0; r < tc.H; r++ {
					want := e.dot(ex, 2, tc.I, r, act[pair*tc.I:(pair+1)*tc.I])
					assert.InDelta(t, want, got[pair*tc.H+r], 1e-3*(1+math.Abs(want)), fmt.Sprintf("pair %d row %d", pair, r))
				}
			}
		})
	}
}

// moeEager holds device expert units (gate | up | down Q4_1 matrices per expert) and host-built routing tables for the eager expert kernels.
type moeEager struct {
	units                                 [][]byte
	ids                                   []int
	matBytes                              int
	table, counts, pairs, active, nActive backend.DevicePtr
	unitBufs                              []backend.DevicePtr
}

// declareUnits tells the driver about expert slabs the kernels reach only by dereferencing a table entry, exactly as
// the model runner's expert store does. Without it a slab larger than one page reads as zeros on Metal.
func declareUnits(t *testing.T, d backend.GPUDriver, ptrs ...backend.DevicePtr) {
	r, ok := d.(backend.AddressableResidency)
	if !ok {
		return
	}
	r.AddResidentBuffers(ptrs)
	t.Cleanup(func() { r.RemoveResidentBuffers(ptrs) })
}

// gpuAddrOf is the address an expert-table entry must hold: the GPU's own view of the buffer. On Metal that is
// MTLBuffer.gpuAddress, which is not the CPU address RawPointer returns.
func gpuAddrOf(p backend.DevicePtr) uintptr {
	if g, ok := p.(interface{ GPUAddress() uintptr }); ok {
		if a := g.GPUAddress(); a != 0 {
			return a
		}
	}
	return p.RawPointer()
}

func newMoEEager(t *testing.T, h *harness.Harness, c moeCase) *moeEager {
	e := &moeEager{matBytes: c.I * (c.H / 32) * 20}
	ptrs := make([]uint64, c.E)
	e.units = make([][]byte, c.E)
	for ex := 0; ex < c.E; ex++ {
		e.units[ex] = append(append(q4_1Blocks(c.H, c.I, uint32(100+ex)), q4_1Blocks(c.H, c.I, uint32(200+ex))...), q4_1Blocks(c.I, c.H, uint32(300+ex))...)
		buf := h.AllocAndUploadBytes(t, e.units[ex])
		t.Cleanup(func() { _ = h.Driver.Free(buf) })
		e.unitBufs = append(e.unitBufs, buf)
		ptrs[ex] = uint64(gpuAddrOf(buf))
	}
	declareUnits(t, h.Driver, e.unitBufs...)
	e.table = h.AllocAndUploadBytes(t, u64Bytes(ptrs))
	e.ids, _ = moeRefRoute(harness.GenerateRandomFloats(1851, c.B*c.E, -3, 3), c.B, c.E, c.K, c.sigmoid, c.renorm, 1)
	counts, active := make([]int32, 256), []int32{}
	pairs := make([]int32, 256*c.B)
	for pair, ex := range e.ids {
		pairs[ex*c.B+int(counts[ex])] = int32(pair)
		counts[ex]++
	}
	for ex, n := range counts {
		if n > 0 {
			active = append(active, int32(ex))
		}
	}
	padded := make([]int32, 256)
	copy(padded, active)
	e.counts, e.pairs, e.active = h.AllocAndUploadBytes(t, i32Bytes(counts)), h.AllocAndUploadBytes(t, i32Bytes(pairs)), h.AllocAndUploadBytes(t, i32Bytes(padded))
	e.nActive = h.AllocAndUploadBytes(t, i32Bytes([]int32{int32(len(active))}))
	t.Cleanup(func() {
		for _, p := range []backend.DevicePtr{e.table, e.counts, e.pairs, e.active, e.nActive} {
			_ = h.Driver.Free(p)
		}
	})
	return e
}

// dot is row r of matrix mat (0 gate, 1 up, 2 down) of expert ex, dequantised, times v.
func (e *moeEager) dot(ex, mat, k, r int, v []float32) float64 {
	rb := (k / 32) * 20
	row := e.units[ex][mat*e.matBytes+r*rb : mat*e.matBytes+(r+1)*rb]
	var acc float64
	for c := 0; c < k; c++ {
		acc += q4_1Weight(row, c) * float64(v[c])
	}
	return acc
}
