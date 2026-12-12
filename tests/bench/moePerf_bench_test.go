package bench

// GPU-time dominated benchmarks of the MoE family (quantization_moe.metal, quantization_moe_grouped.metal) at the
// routed-expert shape of moeTierPerf_bench_test.go (hidden 2048, expert intermediate 512, 256 experts, top-8). As in
// gemvGemmPerf_bench_test.go one op is a chain of dispatches closed by one commit and sync, after five warm-up ops:
// a decode step's chain gives every dispatch eight experts of its own, so the weights come from memory, not from the
// cache. These are what the kernel optimisation pass of platform/KERNEL_OPTIMIZATION.md measures with -benchtime 10x.

import (
	"encoding/binary"
	"fmt"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
	"github.com/stretchr/testify/require"
)

// moeQ41Units uploads moeTierE q4_1 units (gate | up | down, matBytes each) with finite scales and returns the slab, the
// expert address table pointing into it and matBytes.
func moeQ41Units(b *testing.B, bh *harness.Raw) (slab, table backend.DevicePtr, matBytes int) {
	matBytes = moeTierI * (moeTierH / 32) * 20
	size := 3 * matBytes
	blob := make([]byte, size*moeTierE)
	fixtures.FillPseudoRandom(blob)
	for o := 0; o+20 <= len(blob); o += 20 {
		binary.LittleEndian.PutUint16(blob[o:], 0x2C00)   // d = 1/16
		binary.LittleEndian.PutUint16(blob[o+2:], 0xAC00) // m = -1/16
	}
	slab, err := bh.D.Alloc(int64(len(blob)))
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(slab, blob))
	if r, ok := bh.D.(backend.AddressableResidency); ok {
		r.AddResidentBuffers([]backend.DevicePtr{slab})
		b.Cleanup(func() { r.RemoveResidentBuffers([]backend.DevicePtr{slab}) })
	}
	base := slab.RawPointer()
	if g, ok := slab.(interface{ GPUAddress() uintptr }); ok && g.GPUAddress() != 0 {
		base = g.GPUAddress()
	}
	ptrs := make([]uint64, moeTierE)
	for e := range ptrs {
		ptrs[e] = uint64(base) + uint64(e)*uint64(size)
	}
	table, err = bh.D.Alloc(int64(len(ptrs) * 8))
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(table, unsafe.Slice((*byte)(unsafe.Pointer(&ptrs[0])), len(ptrs)*8)))
	return slab, table, matBytes
}

// moeRouting is the device side of one routing: counts, pair lists, active list and active count.
type moeRouting struct {
	nTok, nActive                     int
	counts, pairs, active, nActiveDev backend.DevicePtr
}

// moeDecodeRoutings uploads reps routings of one token each, routing r sending its moeTierK pairs to experts
// moeTierK*r .. moeTierK*r + moeTierK - 1, so consecutive dispatches read distinct experts.
func moeDecodeRoutings(b *testing.B, bh *harness.Raw, reps int) []moeRouting {
	out := make([]moeRouting, reps)
	for r := range out {
		c, a, pl := make([]int32, moeTierE), make([]int32, moeTierE), make([]int32, moeTierE)
		for k := 0; k < moeTierK; k++ {
			e := (moeTierK*r + k) % moeTierE
			c[e], a[k], pl[e] = 1, int32(e), int32(k)
		}
		out[r] = moeRouting{nTok: 1, nActive: moeTierK, counts: moeUpInts(b, bh, c), pairs: moeUpInts(b, bh, pl), active: moeUpInts(b, bh, a), nActiveDev: moeUpInts(b, bh, []int32{moeTierK})}
	}
	return out
}

// moeUpInts uploads v and frees it with the benchmark.
func moeUpInts(b *testing.B, bh *harness.Raw, v []int32) backend.DevicePtr {
	p, err := bh.D.Alloc(int64(len(v) * 4))
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(p, harness.IntsBytes(v)))
	b.Cleanup(func() { _ = bh.D.Free(p) })
	return p
}

// moeExpertPairs are the pairs per expert BenchmarkMoEFamily_Experts times both expert forms at: around the decode
// form's chunk steps (1, 4, 16 pairs) and the grouped form's pair tiles (16 for gate/up, 32 for down).
var moeExpertPairs = []int{1, 2, 3, 4, 5, 8, 16, 32}

// moeExpertCase is one expert projection to time: its kernel, launch and routings (one per dispatch of the chain).
type moeExpertCase struct {
	name     string
	kernel   backend.KernelName
	grouped  bool
	gateUp   bool
	routings []moeRouting
}

// BenchmarkMoEFamily_Experts times the routed-expert projections: a decode step (one token, eight experts, 32
// dispatches over distinct experts) in the decode form, and every expert holding p pairs (a prefill tile) in both the
// decode form and the grouped form, for q4_1 and the tiered formats. The crossovers set backend's
// MOE_GROUPED_MIN_PAIRS_* and MoETierGroupedMinPairs.
func BenchmarkMoEFamily_Experts(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	const maxPairs = 32
	maxTok := maxPairs * moeTierE / moeTierK
	dX := bh.AllocFloats(b, harness.GenerateRandomFloats(11, maxTok*moeTierK*moeTierH, -1, 1))
	defer d.Free(dX)
	dOut, err := d.Alloc(int64(maxTok * moeTierK * moeTierH * 4))
	require.NoError(b, err)
	defer d.Free(dOut)

	decode := moeDecodeRoutings(b, bh, moeTierE/moeTierK)
	prefill := map[int][]moeRouting{}
	for _, p := range moeExpertPairs {
		nTok, counts, pairs, active, nActive := moeTierRouting(b, bh, p)
		for _, ptr := range []backend.DevicePtr{counts, pairs, active, nActive} {
			b.Cleanup(func() { _ = d.Free(ptr) })
		}
		r := moeRouting{nTok: nTok, nActive: moeTierE, counts: counts, pairs: pairs, active: active, nActiveDev: nActive}
		prefill[p] = []moeRouting{r, r, r, r}
	}

	formats := []string{"Q4_1", "T3_2", "P5_1"}
	for _, f := range formats {
		var slab, table backend.DevicePtr
		var scalars []any
		var kernel func(gateUp, grouped bool) backend.KernelName
		switch f {
		case "Q4_1":
			var matBytes int
			slab, table, matBytes = moeQ41Units(b, bh)
			scalars = []any{uint32(matBytes)}
			kernel = func(gateUp, grouped bool) backend.KernelName {
				switch {
				case gateUp && grouped:
					return backend.KERNEL_MOE_GATE_UP_GROUPED_Q4_1
				case gateUp:
					return backend.KERNEL_MOE_GATE_UP_Q4_1
				case grouped:
					return backend.KERNEL_MOE_DOWN_GROUPED_Q4_1
				}
				return backend.KERNEL_MOE_DOWN_Q4_1
			}
		default:
			qt := backend.QUANT_T_3_2
			if f == "P5_1" {
				qt = backend.QUANT_P_5_1
			}
			slab, table = moeTierUnits(b, bh, qt)
			kernel = func(gateUp, grouped bool) backend.KernelName { return backend.MoETierExpertKernel(gateUp, grouped, qt) }
		}
		var cases []moeExpertCase
		for _, gateUp := range []bool{true, false} {
			proj := "gate_up"
			if !gateUp {
				proj = "down"
			}
			cases = append(cases, moeExpertCase{fmt.Sprintf("%s/decode/%s", f, proj), kernel(gateUp, false), false, gateUp, decode})
			for _, p := range moeExpertPairs {
				cases = append(cases,
					moeExpertCase{fmt.Sprintf("%s/pairs%d/%s/decodeform", f, p, proj), kernel(gateUp, false), false, gateUp, prefill[p]},
					moeExpertCase{fmt.Sprintf("%s/pairs%d/%s/grouped", f, p, proj), kernel(gateUp, true), true, gateUp, prefill[p]},
				)
			}
		}
		for _, c := range cases {
			inDim, outDim := moeTierH, moeTierI
			if !c.gateUp {
				inDim, outDim = moeTierI, moeTierH
			}
			b.Run(c.name, func(b *testing.B) {
				runFamilyChain(b, bh, 0, len(c.routings), func(r int) error {
					rt := c.routings[r]
					grid, tg := [3]uint32{uint32(outDim / 4), uint32(rt.nActive), 1}, [3]uint32{64, 1, 1}
					if c.grouped {
						grid, tg = [3]uint32{uint32(outDim / backend.MoEGroupedRowsPerBlock), uint32(rt.nActive), 1}, [3]uint32{backend.MoEGroupedThreads, 1, 1}
					}
					return bh.Me.DispatchKernel(bh.Ctx, c.kernel, grid, tg,
						[]backend.DevicePtr{dX, table, rt.counts, rt.pairs, rt.active, rt.nActiveDev, dOut},
						append([]any{uint32(rt.nTok), uint32(inDim), uint32(outDim), uint32(moeTierK)}, scalars...))
				})
			})
		}
		require.NoError(b, d.Free(table))
		require.NoError(b, d.Free(slab))
	}
}

// BenchmarkMoEFamily_Router times the router logits, the top-k routing and the combine of a decode step (one token,
// 32 dispatches per op) and of a 512-row prefill tile (16 per op), with the launches core/engine/compile gives them.
func BenchmarkMoEFamily_Router(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	const maxTok = 512
	dX := bh.AllocFloats(b, harness.GenerateRandomFloats(21, maxTok*moeTierH, -1, 1))
	dW := bh.AllocFloats(b, harness.GenerateRandomFloats(22, moeTierE*moeTierH, -0.05, 0.05))
	dLogits := bh.AllocFloats(b, harness.GenerateRandomFloats(23, maxTok*moeTierE, -3, 3))
	dY := bh.AllocFloats(b, harness.GenerateRandomFloats(24, maxTok*moeTierK*moeTierH, -1, 1))
	dWts := bh.AllocFloats(b, harness.GenerateRandomFloats(25, maxTok*moeTierK, 0, 1))
	dOut, err := d.Alloc(maxTok * moeTierE * 4 * moeTierK)
	require.NoError(b, err)
	ints := func(n int) backend.DevicePtr {
		p, err := d.Alloc(int64(n * 4))
		require.NoError(b, err)
		return p
	}
	ids, counts, pairs, active, nActive := ints(maxTok*moeTierK), ints(256), ints(256*maxTok), ints(256), ints(1)
	usage := ints(256)
	wts := ints(maxTok * moeTierK)
	defer func() {
		for _, p := range []backend.DevicePtr{dX, dW, dLogits, dY, dWts, dOut, ids, counts, pairs, active, nActive, usage, wts} {
			_ = d.Free(p)
		}
	}()
	for _, nTok := range []int{1, maxTok} {
		reps := 32
		if nTok > 1 {
			reps = 16
		}
		b.Run(fmt.Sprintf("logits/T%d", nTok), func(b *testing.B) {
			runFamilyChain(b, bh, 0, reps, func(int) error {
				return bh.Me.DispatchKernel(bh.Ctx, backend.KERNEL_MOE_ROUTER_LOGITS,
					[3]uint32{moeTierE / 4, uint32((nTok + 15) / 16), 1}, [3]uint32{128, 1, 1},
					[]backend.DevicePtr{dX, dW, dOut}, []any{uint32(nTok), uint32(moeTierH), uint32(moeTierE)})
			})
		})
		b.Run(fmt.Sprintf("route/T%d", nTok), func(b *testing.B) {
			runFamilyChain(b, bh, 0, reps, func(int) error {
				return bh.Me.DispatchKernel(bh.Ctx, backend.KERNEL_MOE_ROUTE, [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dLogits, ids, wts, counts, pairs, active, nActive, usage},
					[]any{uint32(nTok), uint32(moeTierE), uint32(moeTierK), uint32(3), float32(1)})
			})
		})
		b.Run(fmt.Sprintf("combine/T%d", nTok), func(b *testing.B) {
			runFamilyChain(b, bh, 0, reps, func(int) error {
				return bh.Me.DispatchKernel(bh.Ctx, backend.KERNEL_MOE_COMBINE,
					[3]uint32{moeTierH / 256, uint32(nTok), 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dY, dWts, dX, dX, dOut}, []any{uint32(nTok), uint32(moeTierH), uint32(moeTierK), uint32(1)})
			})
		})
	}
}
