package shaders

import (
	"fmt"
	"math"
	"math/bits"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/require"
)

func TestHadamardTransform(t *testing.T) {
	t.Run("HadamardMetalAlgorithm_Transform", func(t *testing.T) {
		cases := []struct {
			name               string
			rows, width, block int
			mode               uint32
			hd, nk, rep        int
		}{
			{"plain1024", 1, 1024, 1024, 0, 0, 0, 0},
			{"before", 3, 2048, 1024, 1, 0, 0, 0},
			{"after", 2, 2048, 1024, 2, 0, 0, 0},
			{"both", 2, 1024, 1024, 3, 0, 0, 0},
			{"small128", 4, 512, 128, 3, 0, 0, 0},
			{"block256x3", 1, 768, 256, 1, 0, 0, 0},
			{"perm", 2, 2048, 1024, 1, 128, 4, 4},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				in := sinFloats(c.rows*c.width, 0.37)
				signs := hadamardSigns(c.width)
				var perm uint32
				if c.hd > 0 {
					perm = uint32(c.hd) | uint32(c.nk)<<12 | uint32(c.rep)<<22
				}
				out := make([]float32, c.rows*c.width)
				for r := 0; r < c.rows; r++ {
					for b := 0; b < c.width/c.block; b++ {
						mslHadamard(in, out, signs, r, b, c.width, c.block, c.mode, perm, 256)
					}
				}
				for r := 0; r < c.rows; r++ {
					want := hadamardRef(in[r*c.width:(r+1)*c.width], signs, c.width, c.block, c.mode&1 != 0, c.mode&2 != 0, c.hd, c.nk, c.rep)
					for k := range want {
						require.InDelta(t, want[k], float64(out[r*c.width+k]), 1e-4, "row %d elem %d", r, k)
					}
				}
			})
		}
	})

	t.Run("HadamardTransform_MatchesOracle", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		cases := []struct {
			name               string
			rows, width, block int
			before, after      bool
			hd, nk, rep        int
		}{
			{"forward_5120", 3, 5120, 1024, true, false, 0, 0, 0},
			{"forward_17408", 2, 17408, 1024, true, false, 0, 0, 0},
			{"inverse_5120", 4, 5120, 1024, false, true, 0, 0, 0},
			{"unsigned_2048", 1, 2048, 1024, false, false, 0, 0, 0},
			{"small_block_256", 2, 1024, 256, true, false, 0, 0, 0},
			{"grouped_perm_6144", 3, 6144, 1024, true, false, 128, 16, 3},
		}
		// Blocks up to 128 fit one simdgroup's registers (block 32 is the 4-bit KV rotation), each in every sign mode,
		// with and without the value-head permutation.
		for _, block := range []int{1, 2, 32, 64, 128} {
			for mode := 0; mode < 4; mode++ {
				for _, perm := range []bool{false, true} {
					c := cases[0]
					c.name = fmt.Sprintf("block%d_before=%v_after=%v_perm=%v", block, mode&1 != 0, mode&2 != 0, perm)
					c.rows, c.width, c.block, c.before, c.after = 3, 6144, block, mode&1 != 0, mode&2 != 0
					c.hd, c.nk, c.rep = 0, 0, 0
					if perm {
						c.hd, c.nk, c.rep = 128, 16, 3
					}
					cases = append(cases, c)
				}
			}
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				x := sinFloats(c.rows*c.width, 0.0073)
				signs := hadamardSigns(c.width)
				dIn := h.AllocAndUploadFloats(t, x)
				dOut := h.AllocDevice(t, int64(c.rows*c.width*4))
				dS := h.AllocAndUploadFloats(t, signs)
				defer func() { _ = h.Driver.Free(dIn); _ = h.Driver.Free(dOut); _ = h.Driver.Free(dS) }()
				mode := uint32(0)
				if c.before {
					mode |= 1
				}
				if c.after {
					mode |= 2
				}
				perm := uint32(0)
				if c.hd > 0 {
					perm = uint32(c.hd) | uint32(c.nk)<<12 | uint32(c.rep)<<22
				}
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "hadamard_transform_kernel",
					[3]uint32{uint32(c.width / c.block), uint32(c.rows), 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dIn, dOut, dS},
					[]any{uint32(c.rows), uint32(c.width), uint32(c.block), mode, perm}))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dOut, c.rows*c.width)
				for r := 0; r < c.rows; r++ {
					want := hadamardRef(x[r*c.width:(r+1)*c.width], signs, c.width, c.block, c.before, c.after, c.hd, c.nk, c.rep)
					for k, wv := range want {
						require.InDelta(t, wv, float64(got[r*c.width+k]), 2e-5, "row %d elem %d", r, k)
					}
				}
			})
		}
	})

	t.Run("HadamardOp_CompiledMatchesOracle", func(t *testing.T) {
		const rows, width, block = 4, 6144, 1024
		for _, inPlace := range []bool{true, false} {
			t.Run(fmt.Sprintf("inPlace=%v", inPlace), func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				x := sinFloats(rows*width, 0.0091)
				signs := hadamardSigns(width)
				act := make([]float32, 2*rows*width+64)
				copy(act, x)
				dA := bh.AllocFloats(t, act)
				defer d.Free(dA)
				dS := bh.AllocFloats(t, append(make([]float32, 64), signs...))
				defer d.Free(dS)
				outOff, hd, nk, rep, perm := uint64(0), 0, 0, 0, uint32(0)
				if !inPlace {
					outOff, hd, nk, rep = uint64(rows*width), 128, 16, 3
					perm = uint32(hd) | uint32(nk)<<12 | uint32(rep)<<22
				}
				pb := gprogram.NewProgramBuilder()
				pb.Hadamard(0, outOff, rows, width, block, gprogram.HADAMARD_SIGNS_BEFORE, 64, perm)
				prog, err := pb.Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dA, HadamardSigns: dS})
				require.NoError(t, err)
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				out := make([]float32, rows*width)
				require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dA.Offset(int64(outOff)*4, int64(rows*width)*4)))
				for r := 0; r < rows; r++ {
					want := hadamardRef(x[r*width:(r+1)*width], signs, width, block, true, false, hd, nk, rep)
					for k, wv := range want {
						require.InDelta(t, wv, float64(out[r*width+k]), 2e-5, "row %d elem %d", r, k)
					}
				}
			})
		}
	})

	t.Run("TorchHadamardTransform", func(t *testing.T) {
		cases := []hadamardCase{
			{name: "forward_5120", rows: 3, width: 5120, block: 1024, before: true},
			{name: "forward_17408", rows: 2, width: 17408, block: 1024, before: true},
			{name: "inverse_5120", rows: 4, width: 5120, block: 1024, after: true},
			{name: "both_signs_2048", rows: 2, width: 2048, block: 1024, before: true, after: true},
			{name: "unsigned_2048", rows: 1, width: 2048, block: 1024},
			{name: "single_block_1024", rows: 5, width: 1024, block: 1024, before: true},
			{name: "block_256", rows: 2, width: 1024, block: 256, before: true},
			{name: "block_64", rows: 3, width: 640, block: 64, before: true, after: true},
			{name: "inplace_forward_3072", rows: 3, width: 3072, block: 1024, before: true, inPlace: true},
			{name: "grouped_perm_6144", rows: 3, width: 6144, block: 1024, before: true, hd: 128, nk: 16, rep: 3},
			{name: "grouped_perm_inverse_1024", rows: 2, width: 1024, block: 256, after: true, hd: 64, nk: 4, rep: 4},
			{name: "grouped_perm_both_4096", rows: 1, width: 4096, block: 1024, before: true, after: true, hd: 128, nk: 8, rep: 4},
		}
		xs, signs, ref := hadamardInputs(t, cases)
		h := harness.New(t)
		defer h.Close()

		for c, k := range cases {
			t.Run(k.name, func(t *testing.T) {
				dIn := h.AllocAndUploadFloats(t, xs[c])
				dS := h.AllocAndUploadFloats(t, signs[c])
				dOut := dIn
				if !k.inPlace {
					dOut = h.AllocDevice(t, int64(k.rows*k.width*4))
					defer func() { _ = h.Driver.Free(dOut) }()
				}
				defer func() { _ = h.Driver.Free(dIn); _ = h.Driver.Free(dS) }()
				mode := uint32(0)
				if k.before {
					mode |= 1
				}
				if k.after {
					mode |= 2
				}
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "hadamard_transform_kernel",
					[3]uint32{uint32(k.width / k.block), uint32(k.rows), 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dIn, dOut, dS},
					[]any{uint32(k.rows), uint32(k.width), uint32(k.block), mode, k.perm()}))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dOut, k.rows*k.width), ref[fmt.Sprintf("y%d", c)].Data, 2e-5,
					"hadamard "+k.name)
			})
		}
	})

	t.Run("TorchHadamardOp", func(t *testing.T) {
		// OP_HADAMARD via the compiled program: signs at a float offset in HadamardSigns, permutation needs a separate output region.
		cases := []hadamardCase{
			{name: "inplace_before_6144", rows: 4, width: 6144, block: 1024, before: true, inPlace: true},
			{name: "inplace_both_2048", rows: 3, width: 2048, block: 512, before: true, after: true, inPlace: true},
			{name: "perm_before_6144", rows: 4, width: 6144, block: 1024, before: true, hd: 128, nk: 16, rep: 3},
			{name: "perm_after_2048", rows: 2, width: 2048, block: 256, after: true, hd: 64, nk: 8, rep: 4},
		}
		xs, signs, ref := hadamardInputs(t, cases)

		for c, k := range cases {
			t.Run(k.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				n := k.rows * k.width
				act := make([]float32, 2*n+64)
				copy(act, xs[c])
				dA := bh.AllocFloats(t, act)
				defer d.Free(dA)
				const signsOff = 64
				dS := bh.AllocFloats(t, append(make([]float32, signsOff), signs[c]...))
				defer d.Free(dS)
				outOff := uint64(0)
				if !k.inPlace {
					outOff = uint64(n)
				}
				flags := uint32(0)
				if k.before {
					flags |= gprogram.HADAMARD_SIGNS_BEFORE
				}
				if k.after {
					flags |= gprogram.HADAMARD_SIGNS_AFTER
				}
				pb := gprogram.NewProgramBuilder()
				pb.Hadamard(0, outOff, k.rows, k.width, k.block, flags, signsOff, k.perm())
				prog, err := pb.Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dA, HadamardSigns: dS})
				require.NoError(t, err)
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				got := pq2DownloadAct(t, d, dA, int64(outOff), n)
				assertClose(t, got, ref[fmt.Sprintf("y%d", c)].Data, 2e-5, "hadamard op "+k.name)
			})
		}
	})
}

func mslHadamard(in, out, signs []float32, row, b, width, block int, mode, perm uint32, nthr int) {
	sh := make([]float32, 1024)
	base := row * width
	sBefore, sAfter := mode&1 != 0, mode&2 != 0
	hd, nk, rep := int(perm&0xFFF), int((perm>>12)&0x3FF), int((perm>>22)&0x3FF)
	doPerm := perm != 0 && hd > 0 && nk > 0 && rep > 1
	for tid := 0; tid < nthr; tid++ {
		for i := tid; i < block; i += nthr {
			k := b*block + i
			src := k
			if doPerm {
				hdI, r2 := k%hd, k/hd
				src = hdI + hd*(r2/rep+nk*(r2%rep))
			}
			v := in[base+src]
			if sBefore {
				v *= signs[k]
			}
			sh[i] = v
		}
	}
	for h := 1; h < block; h <<= 1 {
		for tid := 0; tid < nthr; tid++ {
			for t := tid; t < block>>1; t += nthr {
				i := ((t &^ (h - 1)) << 1) | (t & (h - 1))
				x, y := sh[i], sh[i+h]
				sh[i], sh[i+h] = x+y, x-y
			}
		}
	}
	scale := float32(1.0 / math.Sqrt(float64(block)))
	for tid := 0; tid < nthr; tid++ {
		for i := tid; i < block; i += nthr {
			k := b*block + i
			v := sh[i] * scale
			if sAfter {
				v *= signs[k]
			}
			out[base+k] = v
		}
	}
}

func hadamardRef(in, signs []float32, width, block int, before, after bool, hd, nk, rep int) []float64 {
	v := make([]float64, width)
	for k := 0; k < width; k++ {
		src := k
		if hd > 0 {
			hdI := k % hd
			r2 := k / hd
			src = hdI + hd*(r2/rep+nk*(r2%rep))
		}
		v[k] = float64(in[src])
		if before {
			v[k] *= float64(signs[k])
		}
	}
	out := make([]float64, width)
	scale := 1 / math.Sqrt(float64(block))
	for b := 0; b < width/block; b++ {
		for r := 0; r < block; r++ {
			var acc float64
			for c := 0; c < block; c++ {
				if bits.OnesCount(uint(r&c))%2 == 0 {
					acc += v[b*block+c]
				} else {
					acc -= v[b*block+c]
				}
			}
			acc *= scale
			if after {
				acc *= float64(signs[b*block+r])
			}
			out[b*block+r] = acc
		}
	}
	return out
}

func hadamardSigns(n int) []float32 {
	s := make([]float32, n)
	st := uint32(12345)
	for i := range s {
		st ^= st << 13
		st ^= st >> 17
		st ^= st << 5
		s[i] = 1
		if st&0x100 != 0 {
			s[i] = -1
		}
	}
	return s
}

const hadamardTorchScript = `
import math, numpy as np, torch, protocol
ins, p, _ = protocol.load()
def sylvester(n):
    A = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.kron(A, H)
    return H / math.sqrt(n)
out = {}
for c, cs in enumerate(p["cases"]):
    rows, width, block = cs["rows"], cs["width"], cs["block"]
    x = torch.from_numpy(ins["x%d" % c].astype(np.float64)).reshape(rows, width)
    s = torch.from_numpy(ins["s%d" % c].astype(np.float64)).reshape(1, width)
    if cs["hd"] > 0:
        x = x.reshape(rows, cs["rep"], cs["nk"], cs["hd"]).transpose(1, 2).reshape(rows, width)
    if cs["before"]:
        x = x * s
    H = sylvester(block)
    y = torch.matmul(x.reshape(rows, width // block, block), H.T).reshape(rows, width)
    if cs["after"]:
        y = y * s
    out["y%d" % c] = y.numpy()
protocol.save(**out)
`

type hadamardCase struct {
	name               string
	rows, width, block int
	before, after      bool
	hd, nk, rep        int
	inPlace            bool
}

func (c hadamardCase) perm() uint32 {
	if c.hd == 0 {
		return 0
	}
	return uint32(c.hd) | uint32(c.nk)<<12 | uint32(c.rep)<<22
}

// hadamardInputs generates the activations and sign vectors and runs the torch reference for all cases.
func hadamardInputs(t *testing.T, cases []hadamardCase) (xs, signs [][]float32, ref map[string]torchref.Tensor) {
	t.Helper()
	env := torchref.Shared(t)
	inputs := map[string]torchref.Tensor{}
	paramCases := []map[string]any{}
	for c, k := range cases {
		x := harness.GenerateRandomFloats(int64(9000+c), k.rows*k.width, -1, 1)
		s := hadamardSigns(k.width)
		xs, signs = append(xs, x), append(signs, s)
		inputs[fmt.Sprintf("x%d", c)] = torchref.T(x, k.rows, k.width)
		inputs[fmt.Sprintf("s%d", c)] = torchref.T(s, k.width)
		paramCases = append(paramCases, map[string]any{
			"rows": k.rows, "width": k.width, "block": k.block, "before": k.before, "after": k.after,
			"hd": k.hd, "nk": k.nk, "rep": k.rep,
		})
	}
	ref = env.Run(t, hadamardTorchScript, map[string]any{"cases": paramCases}, inputs)
	return xs, signs, ref
}
