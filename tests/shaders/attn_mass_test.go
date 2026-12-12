package shaders

import (
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/require"
)

func TestAttnBlockMassKernel(t *testing.T) {
	cases := []attnMassCase{
		{name: "global", nHeads: 8, nKV: 2, hd: 128, T: 16, base: 40, valid: 16, qStart: 50, qEnd: 56, nLast: 3, nBlocks: 3, blockLen: 12, firstSeg: 1},
		{name: "global_hd256_softcap", nHeads: 4, nKV: 2, hd: 256, T: 8, base: 60, valid: 8, qStart: 62, qEnd: 68, nLast: 2, softcap: 30, nBlocks: 4, blockLen: 13, firstSeg: 2},
		{name: "window", nHeads: 8, nKV: 2, hd: 128, window: 24, T: 16, base: 40, valid: 16, qStart: 50, qEnd: 56, nLast: 3, nBlocks: 3, blockLen: 12, firstSeg: 1},
		{name: "ring", nHeads: 4, nKV: 1, hd: 64, window: 20, ring: 48, T: 8, base: 70, valid: 8, qStart: 72, qEnd: 76, nLast: 1, nBlocks: 4, blockLen: 14, firstSeg: 1},
		{name: "padded_tile", nHeads: 8, nKV: 4, hd: 128, T: 16, base: 40, valid: 7, qStart: 44, qEnd: 47, nLast: 2, nBlocks: 3, blockLen: 12, firstSeg: 1},
		{name: "renorm_lenexp_weights", nHeads: 8, nKV: 2, hd: 128, T: 16, base: 40, valid: 16, qStart: 50, qEnd: 56, nLast: 3, renorm: true, lenExp: 1,
			weights: []float32{1, 0.5}, scale: []float32{0.5, 2, 1, 1, 1}, nBlocks: 3, blockLen: 12, firstSeg: 1},
		{name: "sink", nHeads: 8, nKV: 2, hd: 128, T: 16, base: 40, valid: 16, qStart: 50, qEnd: 56, nLast: 3, nBlocks: 3, blockLen: 12, firstSeg: 1, sink: []float32{2, -1, 0.5, 4, -30, 1, 0, 3}},
		{name: "reduced_only_zero_weight_heads", nHeads: 8, nKV: 2, hd: 128, T: 16, base: 40, valid: 16, qStart: 50, qEnd: 56, nLast: 3, nBlocks: 3, blockLen: 12, firstSeg: 1, noDetail: true, weights: []float32{1, 0}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { runAttnBlockMassCase(t, c) })
	}
}

func TestAttnBlockMassQ8_0Kernel(t *testing.T) {
	cases := []attnMassCase{
		{name: "q8_0_k", nHeads: 8, nKV: 2, hd: 128, T: 16, base: 40, valid: 16, qStart: 50, qEnd: 56, nLast: 3, nBlocks: 3, blockLen: 12, firstSeg: 1, kvFmt: "q8_0"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { runAttnBlockMassCase(t, c) })
	}
}

func TestAttnBlockMassQ4_1Kernel(t *testing.T) {
	cases := []attnMassCase{
		{name: "q4_1_k_window_hd256", nHeads: 4, nKV: 2, hd: 256, window: 24, T: 8, base: 60, valid: 8, qStart: 62, qEnd: 68, nLast: 2, softcap: 30, nBlocks: 4, blockLen: 13, firstSeg: 2, kvFmt: "q4_1"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) { runAttnBlockMassCase(t, c) })
	}
}

type attnMassCase struct {
	name                    string
	nHeads, nKV, hd, window int
	ring                    int
	T, base, valid          int
	qStart, qEnd, nLast     int
	softcap                 float32
	renorm                  bool
	lenExp                  float32
	weights                 []float32
	scale                   []float32
	nBlocks, blockLen       int
	firstSeg                int
	kvFmt                   string    // "" (fp32), "q8_0" or "q4_1": the K cache format the kernel reads
	sink                    []float32 // learned per-head sink logits (nil: none)
	noDetail                bool      // run without the detail flag (reduced vector only)
}

func runAttnBlockMassCase(t *testing.T, c attnMassCase) {
	bh := harness.NewRaw(t)
	defer bh.Close()
	d := bh.D
	rows := c.T
	maxSeq := 512
	qElems := rows * c.nHeads * c.hd
	headStride := maxSeq
	if c.ring > 0 {
		headStride = c.ring
	}
	kFloats := c.nKV * headStride * c.hd
	scale := float32(1.0 / math.Sqrt(float64(c.hd)))
	nSlots := 2

	// segments: [0,firstSeg) other | block | separator | block | ... | question from qStart
	cfg := backend.AttnMassConfig{NBlocks: c.nBlocks, QStart: c.qStart, QEnd: c.qEnd, NLast: c.nLast, NSlots: nSlots, MaxHeads: c.nHeads,
		Renorm: c.renorm, LenExp: c.lenExp, Scale: c.scale, Detail: !c.noDetail}
	if c.weights != nil {
		for s := 0; s < nSlots; s++ {
			row := make([]float32, c.nHeads)
			for h := range row {
				row[h] = c.weights[s] / float32(c.nHeads)
			}
			cfg.Weight = append(cfg.Weight, row)
		}
	}
	p := c.firstSeg
	cfg.SegStart, cfg.SegBucket = []int{0}, []int{c.nBlocks}
	for b := 0; b < c.nBlocks; b++ {
		cfg.SegStart, cfg.SegBucket = append(cfg.SegStart, p), append(cfg.SegBucket, b)
		p += c.blockLen
		cfg.SegStart, cfg.SegBucket = append(cfg.SegStart, p), append(cfg.SegBucket, c.nBlocks)
		p++
	}
	require.LessOrEqual(t, p, c.qStart-1)
	cfg.SegStart, cfg.SegBucket = append(cfg.SegStart, c.qStart), append(cfg.SegBucket, c.nBlocks+1)
	img, err := cfg.Encode()
	require.NoError(t, err)

	q := harness.GenerateRandomFloats(31, qElems, -1, 1)
	kv := harness.GenerateRandomFloats(32, kFloats*2, -1, 1)
	pos := make([]int32, rows)
	for r := 0; r < c.T; r++ {
		pp := c.base + r
		if r >= c.valid {
			pp = c.base + c.valid - 1
		}
		pos[r] = int32(pp)
	}
	dAct := bh.AllocFloats(t, q)
	defer d.Free(dAct)
	// the K the kernel reads: fp32, or the host-quantized blocks (the reference then uses the dequantized values)
	bufsK := gcompile.PlannedBuffers{}
	var dKV backend.DevicePtr
	if c.kvFmt == "" {
		dKV = bh.AllocFloats(t, kv)
		defer d.Free(dKV)
	} else {
		blkBytes := 36
		if c.kvFmt == "q4_1" {
			blkBytes = 24
		}
		raw := make([]byte, 0, kFloats/32*blkBytes)
		for r := 0; r < kFloats/32; r++ {
			blk, deq := amQuantBlock(c.kvFmt, kv[r*32:(r+1)*32])
			raw = append(raw, blk...)
			copy(kv[r*32:(r+1)*32], deq)
		}
		var err error
		dKV, err = d.Alloc(int64(len(raw)))
		require.NoError(t, err)
		defer d.Free(dKV)
		require.NoError(t, d.MemcpyH2D(dKV, raw))
		bufsK.KVQuant, bufsK.KVQuantFmt, bufsK.KVQuantBlkBytes = dKV, c.kvFmt, blkBytes
	}
	var dSink backend.DevicePtr
	if c.sink != nil {
		dSink = bh.AllocFloats(t, c.sink)
		defer d.Free(dSink)
	}
	st := make([]uint32, 16)
	st[0], st[1], st[3], st[13] = uint32(c.base), uint32(maxSeq), uint32(rows), uint32(c.T)
	dState, err := d.Alloc(64)
	require.NoError(t, err)
	defer d.Free(dState)
	require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
	dPos, err := d.Alloc(int64(rows) * 4)
	require.NoError(t, err)
	defer d.Free(dPos)
	require.NoError(t, d.MemcpyH2D(dPos, unsafe.Slice((*byte)(unsafe.Pointer(&pos[0])), rows*4)))
	dMass, err := d.Alloc(int64(len(img)))
	require.NoError(t, err)
	defer d.Free(dMass)
	require.NoError(t, d.MemcpyH2D(dMass, img))

	// two layer slots on the same cache (same queries and keys: identical numbers, the slot weight differs)
	pb := gprogram.NewProgramBuilder()
	for slot := 0; slot < nSlots; slot++ {
		if c.sink != nil {
			pb.AttnBlockMassSink(0, 0, rows, c.nHeads, c.nKV, c.hd, scale, c.softcap, c.window, c.ring, slot, 0)
		} else {
			pb.AttnBlockMass(0, 0, rows, c.nHeads, c.nKV, c.hd, scale, c.softcap, c.window, c.ring, slot)
		}
	}
	prog, err := pb.Build()
	require.NoError(t, err)
	pbufs := bufsK
	pbufs.ActPool, pbufs.State, pbufs.SeqPos, pbufs.AttnMass, pbufs.RowsPerSeq = dAct, dState, dPos, dMass, c.T
	if c.kvFmt == "" {
		pbufs.KV = dKV
	}
	if c.sink != nil {
		pbufs.Weights = dSink
	}
	compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, pbufs)
	require.NoError(t, err)
	require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
	require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, d.SynchronizeDevice())
	got := make([]byte, len(img))
	require.NoError(t, d.MemcpyD2H(got, dMass))
	res := cfg.Decode(got, true)

	// A float64 host reference of the definition (backend/attnmass.go)
	nB := cfg.Buckets()
	wantDet := make([]float64, cfg.DetailFloats())
	wantRed := [2][]float64{make([]float64, nB), make([]float64, nB)}
	gqa := c.nHeads / c.nKV
	for row := 0; row < rows; row++ {
		pp := int(pos[row])
		if row > 0 && pos[row-1] == pos[row] {
			continue
		}
		if pp < c.qStart || pp >= c.qEnd {
			continue
		}
		lo := 0
		if c.window > 0 && pp+1 > c.window {
			lo = pp + 1 - c.window
		}
		for h := 0; h < c.nHeads; h++ {
			qv := q[(row*c.nHeads+h)*c.hd : (row*c.nHeads+h+1)*c.hd]
			kh := h / gqa
			sc := map[int]float64{}
			mx := math.Inf(-1)
			if c.sink != nil {
				mx = float64(c.sink[h])
			}
			for k := lo; k <= pp; k++ {
				sl := k
				if c.ring > 0 {
					sl = k % c.ring
				}
				kk := kv[kh*headStride*c.hd+sl*c.hd:]
				var dot float64
				for i := 0; i < c.hd; i++ {
					dot += float64(qv[i]) * float64(kk[i])
				}
				s := dot * float64(scale)
				if c.softcap > 0 {
					s = float64(c.softcap) * math.Tanh(s/float64(c.softcap))
				}
				sc[k] = s
				mx = math.Max(mx, s)
			}
			e := make([]float64, len(cfg.SegStart))
			var l, lb float64
			for k := lo; k <= pp; k++ {
				si := 0
				for i := range cfg.SegStart {
					if cfg.SegStart[i] <= k {
						si = i
					}
				}
				v := math.Exp(sc[k] - mx)
				e[si] += v
				l += v
				if cfg.SegBucket[si] < c.nBlocks {
					lb += v
				}
			}
			if c.sink != nil {
				l += math.Exp(float64(c.sink[h]) - mx)
			}
			for g := 0; g < 2; g++ {
				if g == 1 && (c.nLast == 0 || pp < c.qEnd-c.nLast) {
					continue
				}
				for slot := 0; slot < nSlots; slot++ {
					w := 1.0
					if c.weights != nil {
						w = float64(c.weights[slot])
					}
					for i := range cfg.SegStart {
						bk := cfg.SegBucket[i]
						wantDet[cfg.DetailIndex(g, slot, h, bk)] += e[i] / l
						if bk < c.nBlocks && lb > 0 {
							wantDet[cfg.DetailIndex(g+2, slot, h, bk)] += e[i] / lb
						}
						den, v := l, e[i]
						if c.renorm {
							if bk >= c.nBlocks {
								continue
							}
							den = lb
						}
						if den <= 0 {
							continue
						}
						if bk < c.nBlocks && c.lenExp != 0 {
							end := pp + 1
							if i+1 < len(cfg.SegStart) {
								end = cfg.SegStart[i+1]
							}
							v /= math.Pow(float64(end-cfg.SegStart[i]), float64(c.lenExp))
						}
						if bk < len(c.scale) {
							v *= float64(c.scale[bk])
						}
						wantRed[g][bk] += w / float64(c.nHeads) * v / den
					}
				}
			}
		}
	}
	var sum float64
	for i, w := range wantDet {
		if c.noDetail {
			require.Zero(t, res.Detail[i], "detail[%d] must stay empty without the detail flag", i)
			sum += w
			continue
		}
		require.InDelta(t, w, float64(res.Detail[i]), 2e-4+2e-3*math.Abs(w), "detail[%d]", i)
		sum += w
	}
	require.Greater(t, sum, 0.0, "reference counted no rows")
	for g := 0; g < 2; g++ {
		for b := 0; b < nB; b++ {
			require.InDelta(t, wantRed[g][b], float64(res.Reduced[g][b]), 2e-4+2e-3*math.Abs(wantRed[g][b]), "reduced[%d][%d]", g, b)
		}
	}
}

func amQuantBlock(format string, v []float32) ([]byte, []float32) {
	deq := make([]float32, 32)
	if format == "q8_0" {
		var amax float32
		for _, x := range v {
			amax = float32(math.Max(float64(amax), math.Abs(float64(x))))
		}
		scale := amax / 127
		var inv float32
		if scale > 0 {
			inv = 1 / scale
		}
		b := make([]byte, 36)
		binary.LittleEndian.PutUint32(b, math.Float32bits(scale))
		for i, x := range v {
			q := int(math.Round(float64(x * inv)))
			q = int(math.Max(-127, math.Min(127, float64(q))))
			b[4+i] = byte(int8(q))
			deq[i] = float32(q) * scale
		}
		return b, deq
	}
	mn, mx := v[0], v[0]
	for _, x := range v {
		mn, mx = float32(math.Min(float64(mn), float64(x))), float32(math.Max(float64(mx), float64(x)))
	}
	d := (mx - mn) / 15
	var inv float32
	if d > 0 {
		inv = 1 / d
	}
	b := make([]byte, 24)
	binary.LittleEndian.PutUint32(b, math.Float32bits(d))
	binary.LittleEndian.PutUint32(b[4:], math.Float32bits(mn))
	for i, x := range v {
		q := int(math.Round(float64((x - mn) * inv)))
		q = int(math.Max(0, math.Min(15, float64(q))))
		if i%2 == 0 {
			b[8+i/2] |= byte(q)
		} else {
			b[8+i/2] |= byte(q) << 4
		}
		deq[i] = float32(q)*d + mn
	}
	return b, deq
}
