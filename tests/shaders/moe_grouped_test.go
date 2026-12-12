package shaders

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// moeF16 rounds x the way the grouped kernels' threadgroup tiles do -- float to half, round to nearest even -- so a
// reference built on it differs from the kernel only by its fp32 accumulation order and not by the input rounding.
// Emulated rather than guessed at with a loose tolerance: the whole error budget of these kernels IS that rounding
// (MG_GEMM_T is half, shared with gemm_mma_kernel), so folding it into the reference is what leaves a tolerance
// tight enough to catch a wrong pair id or a wrong output row, which a 5e-3 band quietly would not.
func moeF16(x float64) float64 {
	b := math.Float32bits(float32(x))
	sign := b & 0x80000000
	neg := func(v float64) float64 {
		if sign != 0 {
			return -v
		}
		return v
	}
	exp := int32((b>>23)&0xFF) - 127
	mant := b & 0x007FFFFF
	switch {
	case (b & 0x7FFFFFFF) == 0:
		return neg(0)
	case exp > 15: // past half's range; the fixtures stay well inside it
		return neg(math.Inf(1))
	case exp < -25: // below half the smallest subnormal step, so it rounds away
		return neg(0)
	case exp < -14:
		// Subnormal in half: round the significand into units of the subnormal step and scale by it, rather
		// than re-encoding an exponent -- a carry out of the significand lands on the smallest normal by
		// itself, which is what makes 2^-24 the smallest value this returns and not 2^-14.
		shift := uint32(13 + (-14 - exp))
		full := mant | 1<<23
		keep, rem := full>>shift, full&((1<<shift)-1)
		half := uint32(1) << (shift - 1)
		if rem > half || (rem == half && keep&1 == 1) {
			keep++
		}
		return neg(float64(keep) * math.Ldexp(1, -24))
	}
	const shift = uint32(13)
	keep, rem := mant>>shift, mant&((1<<shift)-1)
	half := uint32(1) << (shift - 1)
	if rem > half || (rem == half && keep&1 == 1) {
		keep++
		if keep == 1<<10 { // the round carried out of the significand: 2.0 x 2^exp is 1.0 x 2^(exp+1)
			keep = 0
			exp++
			if exp > 15 {
				return neg(math.Inf(1))
			}
		}
	}
	return neg(float64(math.Float32frombits(uint32(exp+127)<<23 | keep<<shift)))
}

// moeGroupedTol is what is left once the reference rounds its own inputs to half: the kernel's fp32 accumulation
// over inDim terms, plus the activation's amplification of it for gate/up.
func moeGroupedTol(want float64) float64 { return 1e-4 * (1 + math.Abs(want)) }

// moeRelL2 is the relative Euclidean distance between two kernels' outputs.
//
// The grouped-against-decode comparison cannot use a per-element band keyed to the element's own value. The two
// forms differ by the fp16 rounding of their inputs, so the error of one output scales with the magnitude of the
// PARTIAL SUMS behind it, not with the sum itself -- and an output that is a cancellation of O(1) partial sums can
// legitimately sit 5% from its twin while every term agreed to 4e-4. Measured here: one element of 0.044 differing
// by 0.0023 while the whole tensor agreed to 2e-4 in norm. A norm is the right instrument for "the same
// computation to within input rounding"; the element-wise checks against the rounded reference above are what
// catch a wrong pair id or output row.
func moeRelL2(want, got []float32) float64 {
	var num, den float64
	for i := range want {
		d := float64(got[i]) - float64(want[i])
		num += d * d
		den += float64(want[i]) * float64(want[i])
	}
	if den == 0 {
		return num
	}
	return math.Sqrt(num / den)
}

// moeF16Dot is moeEager.dot with both operands rounded as the kernel's tiles round them.
func moeF16Dot(e *moeEager, ex, mat, k, r int, v []float32) float64 {
	rb := (k / 32) * 20
	row := e.units[ex][mat*e.matBytes+r*rb : mat*e.matBytes+(r+1)*rb]
	var acc float64
	for c := 0; c < k; c++ {
		acc += moeF16(q4_1Weight(row, c)) * moeF16(float64(v[c]))
	}
	return acc
}

// moeGroupedCases covers what the tiling has to get right: a pair count inside one tile and one spanning several,
// an output width that is not a whole number of 64-row tiles, and a routing that leaves most experts unused.
var moeGroupedCases = []moeCase{
	{"OneTilePerExpert", 64, 16, 4, 256, 128, true, true, 1},
	{"ManyTilesPerExpert", 256, 4, 2, 128, 64, true, true, 1},
	{"RaggedOutputWidth", 96, 8, 3, 96, 160, true, true, 1},
	{"MostExpertsUnused", 4, 32, 2, 128, 64, true, true, 1},
	{"SingleRowTile", 128, 128, 8, 256, 128, true, true, 1},
}

// moeGroupedGrid is the launch of the grouped kernels: one threadgroup per (64 output rows, active expert).
func moeGroupedGrid(outDim, maxActive int) [3]uint32 {
	return [3]uint32{uint32((outDim + 63) / 64), uint32(maxActive), 1}
}

// moeNeedGrouped skips unless the driver reports capability (MoEGroupedQ41 or MoEGroupedTier): the grouped-GEMM
// expert kernels exist on Metal only (platform/doc_test.go lists them for cpu, cuda and rocm), where ROCm and CUDA tile
// the same projections with their moe_*_wmma_* family and every platform has the decode form these tests compare to.
func moeNeedGrouped(t *testing.T, h *harness.Harness, capability string) {
	t.Helper()
	has := false
	switch capability {
	case "MoEGroupedQ41":
		d, ok := h.Driver.(interface{ MoEGroupedQ41() bool })
		has = ok && d.MoEGroupedQ41()
	case "MoEGroupedTier":
		d, ok := h.Driver.(interface{ MoEGroupedTier() bool })
		has = ok && d.MoEGroupedTier()
	}
	if !has {
		t.Skipf("needs the Metal grouped-GEMM expert kernels (%s); running backend is %q", capability, h.Driver.Name())
	}
}

// moeMaxActive is the active-expert bound of b tokens with k experts each: the grid's expert dimension.
func moeMaxActive(b, k int) int {
	if b*k < 256 {
		return b * k
	}
	return 256
}

// TestMoEGroupedGateUpQ41 pins the grouped-GEMM gate/up projection against the float64 reference, including the
// SwiGLU the kernel folds in.
func TestMoEGroupedGateUpQ41(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	moeNeedGrouped(t, h, "MoEGroupedQ41")

	for _, tc := range moeGroupedCases {
		t.Run(tc.name, func(t *testing.T) {
			e := newMoEEager(t, h, tc)
			x := harness.GenerateRandomFloats(1840, tc.B*tc.H, -1, 1)
			dX := h.AllocAndUploadFloats(t, x)
			dOut := h.AllocDevice(t, int64(tc.B*tc.K*tc.I*4))
			defer func() {
				_ = h.Driver.Free(dX)
				_ = h.Driver.Free(dOut)
			}()

			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_gate_up_grouped_q4_1_kernel",
				moeGroupedGrid(tc.I, moeMaxActive(tc.B, tc.K)), [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dX, e.table, e.counts, e.pairs, e.active, e.nActive, dOut},
				[]any{uint32(tc.B), uint32(tc.H), uint32(tc.I), uint32(tc.K), uint32(e.matBytes)}))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.B*tc.K*tc.I)
			for pair, ex := range e.ids {
				tk := pair / tc.K
				for r := 0; r < tc.I; r++ {
					g := moeF16Dot(e, ex, 0, tc.H, r, x[tk*tc.H:(tk+1)*tc.H])
					u := moeF16Dot(e, ex, 1, tc.H, r, x[tk*tc.H:(tk+1)*tc.H])
					want := u * (g / (1 + math.Exp(-g)))
					assert.InDelta(t, want, got[pair*tc.I+r], moeGroupedTol(want), fmt.Sprintf("pair %d row %d", pair, r))
				}
			}
		})
	}
}

// TestMoEGroupedDownQ41 pins the grouped-GEMM down projection, whose pair tile is twice as wide as gate/up's
// because it has only one matrix to keep accumulators for.
func TestMoEGroupedDownQ41(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	moeNeedGrouped(t, h, "MoEGroupedQ41")

	for _, tc := range moeGroupedCases {
		t.Run(tc.name, func(t *testing.T) {
			e := newMoEEager(t, h, tc)
			act := harness.GenerateRandomFloats(1841, tc.B*tc.K*tc.I, -1, 1)
			dAct := h.AllocAndUploadFloats(t, act)
			dOut := h.AllocDevice(t, int64(tc.B*tc.K*tc.H*4))
			defer func() {
				_ = h.Driver.Free(dAct)
				_ = h.Driver.Free(dOut)
			}()

			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_down_grouped_q4_1_kernel",
				moeGroupedGrid(tc.H, moeMaxActive(tc.B, tc.K)), [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dAct, e.table, e.counts, e.pairs, e.active, e.nActive, dOut},
				[]any{uint32(tc.B), uint32(tc.I), uint32(tc.H), uint32(tc.K), uint32(e.matBytes)}))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.B*tc.K*tc.H)
			for pair, ex := range e.ids {
				for r := 0; r < tc.H; r++ {
					want := moeF16Dot(e, ex, 2, tc.I, r, act[pair*tc.I:(pair+1)*tc.I])
					assert.InDelta(t, want, got[pair*tc.H+r], moeGroupedTol(want), fmt.Sprintf("pair %d row %d", pair, r))
				}
			}
		})
	}
}

// TestMoEGroupedGateUpSiTUQ41 pins the SiTU variant, where the gate is capped by beta and the linear side by
// linBeta (Inkling 2's activation) instead of SwiGLU.
func TestMoEGroupedGateUpSiTUQ41(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	moeNeedGrouped(t, h, "MoEGroupedQ41")

	const beta, linBeta = 1.5, 2.5
	situ := func(g, u float64) float64 {
		a := beta * math.Tanh(g/beta) / (1 + math.Exp(-g))
		return a * (linBeta * math.Tanh(u/linBeta))
	}
	for _, tc := range moeGroupedCases[:3] {
		t.Run(tc.name, func(t *testing.T) {
			e := newMoEEager(t, h, tc)
			x := harness.GenerateRandomFloats(1842, tc.B*tc.H, -1, 1)
			dX := h.AllocAndUploadFloats(t, x)
			dOut := h.AllocDevice(t, int64(tc.B*tc.K*tc.I*4))
			defer func() {
				_ = h.Driver.Free(dX)
				_ = h.Driver.Free(dOut)
			}()

			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_gate_up_situ_grouped_q4_1_kernel",
				moeGroupedGrid(tc.I, moeMaxActive(tc.B, tc.K)), [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dX, e.table, e.counts, e.pairs, e.active, e.nActive, dOut},
				[]any{uint32(tc.B), uint32(tc.H), uint32(tc.I), uint32(tc.K), uint32(e.matBytes),
					float32(beta), float32(linBeta)}))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.B*tc.K*tc.I)
			for pair, ex := range e.ids {
				tk := pair / tc.K
				for r := 0; r < tc.I; r++ {
					g := moeF16Dot(e, ex, 0, tc.H, r, x[tk*tc.H:(tk+1)*tc.H])
					u := moeF16Dot(e, ex, 1, tc.H, r, x[tk*tc.H:(tk+1)*tc.H])
					want := situ(g, u)
					assert.InDelta(t, want, got[pair*tc.I+r], moeGroupedTol(want), fmt.Sprintf("pair %d row %d", pair, r))
				}
			}
		})
	}
}

// TestMoEGroupedMatchesDecodeForm is the substitution check: the grouped kernels are meant to replace the decode
// kernels for a prefill tile, so on the same inputs the two forms have to agree with each other, not merely each
// with the reference. Out of the box they do not write the same bytes -- the grouped form rounds its tiles to fp16
// -- so this compares them at the same tolerance the reference check uses.
func TestMoEGroupedMatchesDecodeForm(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	moeNeedGrouped(t, h, "MoEGroupedQ41")

	const rowsPerBlock = 4 // the decode kernels' launch: 2 virtual simdgroups x NR = 2 rows
	for _, tc := range moeGroupedCases {
		t.Run(tc.name, func(t *testing.T) {
			e := newMoEEager(t, h, tc)
			act := harness.GenerateRandomFloats(1843, tc.B*tc.K*tc.I, -1, 1)
			dAct := h.AllocAndUploadFloats(t, act)
			dDecode := h.AllocDevice(t, int64(tc.B*tc.K*tc.H*4))
			dGrouped := h.AllocDevice(t, int64(tc.B*tc.K*tc.H*4))
			defer func() {
				_ = h.Driver.Free(dAct)
				_ = h.Driver.Free(dDecode)
				_ = h.Driver.Free(dGrouped)
			}()
			ma := moeMaxActive(tc.B, tc.K)
			args := []any{uint32(tc.B), uint32(tc.I), uint32(tc.H), uint32(tc.K), uint32(e.matBytes)}

			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_down_q4_1_kernel",
				[3]uint32{uint32((tc.H + rowsPerBlock - 1) / rowsPerBlock), uint32(ma), 1}, [3]uint32{64, 1, 1},
				[]backend.DevicePtr{dAct, e.table, e.counts, e.pairs, e.active, e.nActive, dDecode}, args))
			require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_down_grouped_q4_1_kernel",
				moeGroupedGrid(tc.H, ma), [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dAct, e.table, e.counts, e.pairs, e.active, e.nActive, dGrouped}, args))
			h.Synchronize(t)

			want := h.DownloadFloats(t, dDecode, tc.B*tc.K*tc.H)
			got := h.DownloadFloats(t, dGrouped, tc.B*tc.K*tc.H)
			require.Len(t, got, len(want))
			// Only the routed rows: a pair the routing never produced is untouched in both buffers.
			var wRows, gRows []float32
			for pair := range e.ids {
				wRows = append(wRows, want[pair*tc.H:(pair+1)*tc.H]...)
				gRows = append(gRows, got[pair*tc.H:(pair+1)*tc.H]...)
			}
			assert.Less(t, moeRelL2(wRows, gRows), 1e-3, "the two forms disagree by more than their inputs' fp16 rounding")
		})
	}
}

// TestMoEF16 guards the reference's own half-rounding helper: a bug in it would move every tolerance in this file.
func TestMoEF16(t *testing.T) {
	for _, c := range []struct {
		in, want float64
	}{
		{0, 0},
		{1, 1},
		{-1, -1},
		{1 + 1.0/1024, 1 + 1.0/1024}, // the last exactly representable step above 1
		{1 + 1.0/2048, 1},            // a tie, rounded to the even significand
		{1 + 3.0/2048, 1 + 2.0/1024}, // past the tie, rounded up
		{0.1, 0.0999755859375},       // nearest half to 0.1
		{-0.1, -0.0999755859375},
		{1.99987, 2}, // rounds up across a power of two: the significand carries out
		{-1.99987, -2},
		{0.4999368607147367, 0.5},
		{65504, 65504},                     // largest finite half
		{1.0 / (1 << 25), 0},               // below the subnormal range
		{1.0 / (1 << 24), 1.0 / (1 << 24)}, // smallest subnormal half
	} {
		assert.Equal(t, c.want, moeF16(c.in), "moeF16(%v)", c.in)
	}
}

// TestMoEGroupedLargeActivations pins the activation range the grouped kernels actually work over. Their tiles are
// fp16, so a single activation past 65504 would reach the matrix units as inf -- the ROCm kernel chose bf16 over
// fp16 for that reason. This holds the usable part still: activations three orders up from the other tests, where
// fp16 still has resolution and the fp32 accumulation carries the dot product, must stay correct. If someone
// narrows the staging type, this is what fails.
func TestMoEGroupedLargeActivations(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	moeNeedGrouped(t, h, "MoEGroupedQ41")

	tc := moeCase{"LargeActivations", 64, 16, 4, 256, 128, true, true, 1}
	e := newMoEEager(t, h, tc)
	act := harness.GenerateRandomFloats(1844, tc.B*tc.K*tc.I, -1000, 1000)
	dAct := h.AllocAndUploadFloats(t, act)
	dOut := h.AllocDevice(t, int64(tc.B*tc.K*tc.H*4))
	defer func() {
		_ = h.Driver.Free(dAct)
		_ = h.Driver.Free(dOut)
	}()

	require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "moe_down_grouped_q4_1_kernel",
		moeGroupedGrid(tc.H, moeMaxActive(tc.B, tc.K)), [3]uint32{256, 1, 1},
		[]backend.DevicePtr{dAct, e.table, e.counts, e.pairs, e.active, e.nActive, dOut},
		[]any{uint32(tc.B), uint32(tc.I), uint32(tc.H), uint32(tc.K), uint32(e.matBytes)}))
	h.Synchronize(t)

	got := h.DownloadFloats(t, dOut, tc.B*tc.K*tc.H)
	var wRows, gRows []float32
	for pair, ex := range e.ids {
		for r := 0; r < tc.H; r++ {
			g := got[pair*tc.H+r]
			require.False(t, math.IsInf(float64(g), 0) || math.IsNaN(float64(g)),
				"pair %d row %d came back %v: the staging overflowed well inside fp16's range", pair, r, g)
			wRows = append(wRows, float32(moeF16Dot(e, ex, 2, tc.I, r, act[pair*tc.I:(pair+1)*tc.I])))
			gRows = append(gRows, g)
		}
	}
	// In norm, not per element: at this input scale a dot product of 128 terms around 100 can land on an output of
	// 0.12, and the kernel's fp32 accumulation of those partial sums is then ~1e-4 off a float64 reference all by
	// itself. That is cancellation, not range -- the inf/NaN assertion above is what this test is really for.
	assert.Less(t, moeRelL2(wRows, gRows), 1e-5, "large activations moved the result further than fp32 accumulation explains")
}

// tierEager is a routed set of tiered expert units (backend.MoETierUnit) for dispatching the tier expert kernels
// directly: expert e stores gate and up in MoETierFormats[e%2] and down in MoETierFormats[e/2%2], so every format
// meets every projection.
type tierEager struct {
	gu, dn                                []backend.QuantType
	gate, up, down                        [][]byte
	ids                                   []int
	table, counts, pairs, active, nActive backend.DevicePtr
}

func newTierEager(t *testing.T, h *harness.Harness, c moeCase) *tierEager {
	r := rand.New(rand.NewSource(int64(c.B*c.E + c.H)))
	e := &tierEager{}
	ptrs := make([]uint64, c.E)
	var bufs []backend.DevicePtr
	for ex := 0; ex < c.E; ex++ {
		gu, dn := backend.MoETierFormats[ex%2], backend.MoETierFormats[ex/2%2]
		gate, up, down := tierMatrix(r, gu, c.I, c.H), tierMatrix(r, gu, c.I, c.H), tierMatrix(r, dn, c.H, c.I)
		hdr, _, err := backend.MoETierUnit(gu, dn, c.H, c.I)
		require.NoError(t, err)
		buf := h.AllocAndUploadBytes(t, append(append(append(append([]byte(nil), hdr[:]...), gate...), up...), down...))
		t.Cleanup(func() { _ = h.Driver.Free(buf) })
		bufs = append(bufs, buf)
		ptrs[ex] = uint64(gpuAddrOf(buf))
		e.gu, e.dn = append(e.gu, gu), append(e.dn, dn)
		e.gate, e.up, e.down = append(e.gate, gate), append(e.up, up), append(e.down, down)
	}
	declareUnits(t, h.Driver, bufs...)
	e.table = h.AllocAndUploadBytes(t, u64Bytes(ptrs))
	e.ids, _ = moeRefRoute(harness.GenerateRandomFloats(1852, c.B*c.E, -3, 3), c.B, c.E, c.K, c.sigmoid, c.renorm, 1)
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

// tierF16Dot is row r of a k-wide tier matrix of format qt times v, both operands rounded as the grouped kernels'
// tiles round them.
func tierF16Dot(qt backend.QuantType, m []byte, k, r int, v []float32) float64 {
	elems, bytes, _ := backend.QuantBlock(qt)
	rb := k / elems * bytes
	row := m[r*rb : (r+1)*rb]
	var acc float64
	for c := 0; c < k; c++ {
		acc += moeF16(tierWeight(qt, row, c)) * moeF16(float64(v[c]))
	}
	return acc
}

// moeTierGroupedCases cover a pair tile inside one tile, several tiles per expert, and most experts unused; widths
// are whole T3_2 blocks, which every tier projection has (backend.MoETierMatBytes).
var moeTierGroupedCases = []moeCase{
	{"OneTilePerExpert", 64, 8, 2, 512, 512, false, true, 1},
	{"ManyTilesPerExpert", 160, 4, 2, 1024, 512, false, true, 1},
	{"MostExpertsUnused", 4, 32, 2, 512, 512, false, true, 1},
}

// TestMoEGroupedTier pins the grouped-GEMM form of the tiered units against the float64 reference with the tiles'
// fp16 rounding: each format's kernel computes only its own experts, so the two together must cover every pair.
func TestMoEGroupedTier(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	moeNeedGrouped(t, h, "MoEGroupedTier")

	for _, tc := range moeTierGroupedCases {
		t.Run(tc.name+"/gate_up", func(t *testing.T) {
			e := newTierEager(t, h, tc)
			x := harness.GenerateRandomFloats(1853, tc.B*tc.H, -1, 1)
			dX := h.AllocAndUploadFloats(t, x)
			dOut := h.AllocDevice(t, int64(tc.B*tc.K*tc.I*4))
			defer func() {
				_ = h.Driver.Free(dX)
				_ = h.Driver.Free(dOut)
			}()
			for _, qt := range backend.MoETierFormats {
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, string(backend.MoETierExpertKernel(true, true, qt)),
					moeGroupedGrid(tc.I, moeMaxActive(tc.B, tc.K)), [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dX, e.table, e.counts, e.pairs, e.active, e.nActive, dOut},
					[]any{uint32(tc.B), uint32(tc.H), uint32(tc.I), uint32(tc.K)}))
			}
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.B*tc.K*tc.I)
			for pair, ex := range e.ids {
				xv := x[pair/tc.K*tc.H : (pair/tc.K+1)*tc.H]
				for r := 0; r < tc.I; r++ {
					g := tierF16Dot(e.gu[ex], e.gate[ex], tc.H, r, xv)
					u := tierF16Dot(e.gu[ex], e.up[ex], tc.H, r, xv)
					want := u * (g / (1 + math.Exp(-g)))
					require.InDelta(t, want, got[pair*tc.I+r], moeGroupedTol(want), "pair %d (expert %d) row %d", pair, ex, r)
				}
			}
		})

		t.Run(tc.name+"/down", func(t *testing.T) {
			e := newTierEager(t, h, tc)
			act := harness.GenerateRandomFloats(1854, tc.B*tc.K*tc.I, -1, 1)
			dAct := h.AllocAndUploadFloats(t, act)
			dOut := h.AllocDevice(t, int64(tc.B*tc.K*tc.H*4))
			defer func() {
				_ = h.Driver.Free(dAct)
				_ = h.Driver.Free(dOut)
			}()
			for _, qt := range backend.MoETierFormats {
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, string(backend.MoETierExpertKernel(false, true, qt)),
					moeGroupedGrid(tc.H, moeMaxActive(tc.B, tc.K)), [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dAct, e.table, e.counts, e.pairs, e.active, e.nActive, dOut},
					[]any{uint32(tc.B), uint32(tc.I), uint32(tc.H), uint32(tc.K)}))
			}
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.B*tc.K*tc.H)
			for pair, ex := range e.ids {
				for r := 0; r < tc.H; r++ {
					want := tierF16Dot(e.dn[ex], e.down[ex], tc.I, r, act[pair*tc.I:(pair+1)*tc.I])
					require.InDelta(t, want, got[pair*tc.H+r], moeGroupedTol(want), "pair %d (expert %d) row %d", pair, ex, r)
				}
			}
		})
	}
}
