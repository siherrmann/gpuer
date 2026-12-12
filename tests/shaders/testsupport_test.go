// Package shaders checks the kernels of every backend on the real GPU of the
// machine the tests run on, grouped by the kernel family they exercise rather
// than by the source file that dispatches them. Every case is checked against
// a reference: a Go oracle in the test, or PyTorch through tests/torchref.
package shaders

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/memhead"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func seqTTS(n, salt int) []float32 {
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = float32(float64((i*37+salt*11)%19)/7.0 - 1.3)
	}
	return out
}

func assertCloseF64(t *testing.T, got []float32, want []float64, tol float64, what string) {
	t.Helper()
	require.Equal(t, len(want), len(got), "%s: length", what)
	var worst float64
	worstAt := -1
	for i := range want {
		d := math.Abs(float64(got[i]) - want[i])
		if d > worst {
			worst, worstAt = d, i
		}
	}
	assert.LessOrEqualf(t, worst, tol, "%s: max|diff| %g at index %d (got %g want %g)",
		what, worst, worstAt, float64(got[maxiTTS(worstAt, 0)]), want[maxiTTS(worstAt, 0)])
}

func assertCloseF32(t *testing.T, got, want []float32, tol float64, what string) {
	t.Helper()
	w := make([]float64, len(want))
	for i := range want {
		w[i] = float64(want[i])
	}
	assertCloseF64(t, got, w, tol, what)
}

func maxiTTS(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func itoaTTS(i int) string {
	if i == 0 {
		return "0"
	}
	var b []byte
	for i > 0 {
		b = append([]byte{byte('0' + i%10)}, b...)
		i /= 10
	}
	return string(b)
}

type deltaRuleState [][]float64

func sigmoid(x float64) float64 { return 1.0 / (1.0 + math.Exp(-x)) }

var batchedSeqPosBuf backend.DevicePtr

// runBatchedSplitB1 runs the production split (partial+merge) decode kernels at B=1.
func encodeBatchedPMPair(tb testing.TB, bh *harness.Raw, icb backend.PlannedCommandBuffer, r int,
	actBuf, dKV, dState backend.DevicePtr, qDim, scratch, kBase, vBase, kBytes int64,
	consts []backend.DevicePtr, grid, tg [3]uint32) {
	tb.Helper()
	fnP, err := bh.ICBKernel("flash_decode_partial_kernel")
	require.NoError(tb, err)
	fnM, err := bh.ICBKernel("flash_decode_merge_kernel")
	require.NoError(tb, err)
	off := qDim + qDim

	cmd := icb.CommandAtIndex(2 * r)
	cmd.SetComputePipelineState(fnP)
	cmd.SetKernelBuffer(actBuf.Offset(0, qDim*4), 0, 0)
	cmd.SetKernelBuffer(dKV.Offset(kBase*4, kBytes), 0, 1)
	cmd.SetKernelBuffer(dKV.Offset(vBase*4, kBytes), 0, 2)
	cmd.SetKernelBuffer(actBuf.Offset(off*4, scratch*4), 0, 3)
	cmd.SetKernelBuffer(dState, 0, 4)
	for i, cb := range consts {
		cmd.SetKernelBuffer(cb, 0, 5+i)
	}
	cmd.SetKernelBuffer(batchedSeqPosBuf, 0, 13)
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

func f32ToFP16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16(bits>>16) & 0x8000
	exp := int((bits>>23)&0xFF) - 127
	mant := bits & 0x7FFFFF
	if exp > 15 {
		return sign | 0x7C00
	}
	if exp < -25 {
		return sign
	}
	if exp < -14 {
		// subnormal half: value = frac * 2^-24
		full := mant | 0x800000
		shift := uint(-14 - exp + 13)
		frac := full >> shift
		rem := full & ((1 << shift) - 1)
		halfway := uint32(1) << (shift - 1)
		if rem > halfway || (rem == halfway && frac&1 == 1) {
			frac++
		}
		return sign | uint16(frac)
	}
	h := uint32(exp+15)<<10 | mant>>13
	rem := mant & 0x1FFF
	if rem > 0x1000 || (rem == 0x1000 && h&1 == 1) {
		h++
	}
	return sign | uint16(h)
}

// fp16BitsToF64 decodes binary16 exactly.
func fp16BitsToF64(h uint16) float64 {
	sign := 1.0
	if h&0x8000 != 0 {
		sign = -1.0
	}
	exp := int(h>>10) & 0x1F
	frac := float64(h & 0x3FF)
	if exp == 0 {
		return sign * frac * math.Pow(2, -24)
	}
	return sign * (1 + frac/1024) * math.Pow(2, float64(exp-15))
}

// fp16Weights returns the packed little-endian fp16 bytes and the exactly decoded float64 values.
func fp16Weights(src []float32) ([]byte, []float64) {
	raw := make([]byte, 2*len(src))
	ref := make([]float64, len(src))
	for i, v := range src {
		b := f32ToFP16Bits(v)
		raw[2*i], raw[2*i+1] = byte(b), byte(b>>8)
		ref[i] = fp16BitsToF64(b)
	}
	return raw, ref
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [4]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}

func oracleQ4_0(row []byte, x []float32, inDim int) float64 {
	var acc float64
	for b := 0; b*32 < inDim; b++ {
		blk := row[b*18 : b*18+18]
		d := float64(half2float(binary.LittleEndian.Uint16(blk[0:2])))
		for j := 0; j < 32 && b*32+j < inDim; j++ {
			q := blk[2+j%16]
			v := int(q & 0x0F)
			if j >= 16 {
				v = int(q >> 4)
			}
			acc += d * float64(v-8) * float64(x[b*32+j])
		}
	}
	return acc
}

func oracleQ8_0(row []byte, x []float32, inDim int) float64 {
	var acc float64
	for b := 0; b*32 < inDim; b++ {
		blk := row[b*34 : b*34+34]
		d := float64(half2float(binary.LittleEndian.Uint16(blk[0:2])))
		for j := 0; j < 32 && b*32+j < inDim; j++ {
			acc += d * float64(int8(blk[2+j])) * float64(x[b*32+j])
		}
	}
	return acc
}

func scaleMinK4(j int, sc []byte) (byte, byte) {
	if j < 4 {
		return sc[j] & 63, sc[j+4] & 63
	}
	return (sc[j+4] & 0x0F) | ((sc[j-4] >> 6) << 4), (sc[j+4] >> 4) | ((sc[j] >> 6) << 4)
}

func oracleQ5_K(row []byte, x []float32, inDim int) float64 {
	var acc float64
	for sb := 0; sb*256 < inDim; sb++ {
		blk := row[sb*176 : sb*176+176]
		d := float64(half2float(binary.LittleEndian.Uint16(blk[0:2])))
		dmin := float64(half2float(binary.LittleEndian.Uint16(blk[2:4])))
		scales, qh, qs := blk[4:16], blk[16:48], blk[48:176]
		for j := 0; j < 256 && sb*256+j < inDim; j++ {
			s := j / 32
			l := j % 32
			sc, mn := scaleMinK4(s, scales)
			nib := qs[(s/2)*32+l]
			q := int(nib & 0x0F)
			if s%2 == 1 {
				q = int(nib >> 4)
			}
			q |= int((qh[l]>>uint(s))&1) << 4
			acc += (float64(q)*d*float64(sc) - dmin*float64(mn)) * float64(x[sb*256+j])
		}
	}
	return acc
}

func oracleQ6_K(row []byte, x []float32, inDim int) float64 {
	var acc float64
	for sb := 0; sb*256 < inDim; sb++ {
		blk := row[sb*210 : sb*210+210]
		ql, qh, scales := blk[0:128], blk[128:192], blk[192:208]
		d := float64(half2float(binary.LittleEndian.Uint16(blk[208:210])))
		for n := 0; n < 256; n += 128 {
			for l := 0; l < 32; l++ {
				is := n/16 + l/16
				qlA, qlB, qhX := ql[n/2+l], ql[n/2+l+32], qh[n/4+l]
				q := []int{
					int(qlA&0x0F|((qhX>>0)&3)<<4) - 32,
					int(qlB&0x0F|((qhX>>2)&3)<<4) - 32,
					int(qlA>>4|((qhX>>4)&3)<<4) - 32,
					int(qlB>>4|((qhX>>6)&3)<<4) - 32,
				}
				for t := 0; t < 4; t++ {
					p := sb*256 + n + l + 32*t
					if p >= inDim {
						continue
					}
					acc += d * float64(int8(scales[is+2*t])) * float64(q[t]) * float64(x[p])
				}
			}
		}
	}
	return acc
}

func downloadFloatsTB(t testing.TB, d interface {
	MemcpyD2H(dst []byte, src backend.DevicePtr) error
}, ptr backend.DevicePtr, count int) []float32 {
	out := make([]float32, count)
	require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), count*4), ptr))
	return out
}

type fusedLayerOffsets struct {
	hiddenIn, normIn, actQ, actK, actV, attnOut, partials, woOut,
	ffnIn, ffnGate, ffnUp, ffnActOut,
	pleGate, pleVec, highwayOut,
	total uint64
}

func fusedLayerActOffsets() fusedLayerOffsets {
	qDim := uint64(fixtures.ATTN_N_HEADS * fixtures.ATTN_HEAD_DIM)
	kvDim := uint64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_HEAD_DIM)
	scratchFloats := uint64(fixtures.ATTN_N_HEADS * 16 * (fixtures.ATTN_HEAD_DIM + 2))

	var o fusedLayerOffsets
	o.hiddenIn = 0
	o.normIn = o.hiddenIn + fixtures.ATTN_HIDDEN_DIM
	o.actQ = o.normIn + fixtures.ATTN_HIDDEN_DIM
	o.actK = o.actQ + qDim
	o.actV = o.actK + kvDim
	o.attnOut = o.actV + kvDim
	o.partials = o.attnOut + qDim
	o.woOut = o.partials + scratchFloats
	o.ffnIn = o.woOut + fixtures.ATTN_HIDDEN_DIM
	o.ffnGate = o.ffnIn + fixtures.ATTN_HIDDEN_DIM
	o.ffnUp = o.ffnGate + fixtures.MLP_INTER_DIM
	o.ffnActOut = o.ffnUp + fixtures.MLP_INTER_DIM

	o.pleGate = o.ffnActOut + fixtures.MLP_INTER_DIM
	o.pleVec = o.pleGate + fixtures.FUSED_PLE_DIM
	o.highwayOut = o.pleVec + fixtures.FUSED_PLE_DIM
	o.total = o.highwayOut + fixtures.ATTN_HIDDEN_DIM
	return o
}

func seedFusedLayerActivations(o fusedLayerOffsets) []float32 {
	seed := make([]float32, o.total)
	for i := range seed {
		seed[i] = 0.01 * float32(i%13-6)
	}

	for i := uint64(0); i < fixtures.FUSED_PLE_DIM; i++ {
		seed[o.pleVec+i] = 0.02 * float32((i*7)%11-5)
	}
	return seed
}

func truncF32ToBF16Bytes(w []float32) []byte {
	out := make([]byte, len(w)*2)
	for i, f := range w {
		bits := math.Float32bits(f)
		bf16 := uint16(bits >> 16)
		out[2*i] = byte(bf16)
		out[2*i+1] = byte(bf16 >> 8)
	}
	return out
}

// pcg is a tiny deterministic normal generator (the shader tests avoid math/rand's global state).
type pcg struct{ s uint64 }

func (p *pcg) u() float64 {
	p.s = p.s*6364136223846793005 + 1442695040888963407
	return (float64(p.s>>11) + 0.5) / (1 << 53)
}

func (p *pcg) norm() float64 { return math.Sqrt(-2*math.Log(p.u())) * math.Cos(2*math.Pi*p.u()) }

type mhOracle struct {
	d, V, dp int
	kbC      float64
	omega    []float64
	mu       []float64
	keys     [][]float64 // unit centred
	toks     []int
	live     []bool
	p        memhead.Params
	cap      float64
}

func (o *mhOracle) unit(x []float32) []float64 {
	v := make([]float64, o.d)
	s := 0.0
	for i := range v {
		v[i] = float64(x[i])
		if o.mu != nil {
			v[i] -= o.mu[i]
		}
		s += v[i] * v[i]
	}
	s = math.Sqrt(s + 1e-12*float64(o.d))
	for i := range v {
		v[i] /= s
	}
	return v
}

func (o *mhOracle) add(rows [][]float32, toks []int) {
	if o.mu == nil {
		o.mu = make([]float64, o.d)
		for _, r := range rows {
			for i := range o.mu {
				o.mu[i] += float64(r[i]) / float64(len(rows))
			}
		}
	}
	for i, r := range rows {
		o.keys = append(o.keys, o.unit(r))
		o.toks = append(o.toks, toks[i])
		o.live = append(o.live, true)
	}
}

func (o *mhOracle) phi(u []float64) []float64 {
	f := make([]float64, o.dp)
	for j := range f {
		s := 0.0
		for i := 0; i < o.d; i++ {
			s += o.omega[j*o.d+i] * u[i]
		}
		f[j] = math.Exp(math.Sqrt(o.kbC)*s-o.kbC) / math.Sqrt(float64(o.dp))
	}
	return f
}

// apply returns log p' for one row (raw logits, raw head input).
func (o *mhOracle) apply(h []float32, logits []float32) ([]float64, bool) {
	q := o.unit(h)
	R := make([]float64, o.V)
	Ze := 0.0
	n := 0.0
	dict := map[int]int{}
	for i, k := range o.keys {
		if !o.live[i] || o.toks[i] < 0 {
			continue
		}
		n++
		dict[o.toks[i]] = 1
		s := 0.0
		for j := range q {
			s += q[j] * k[j]
		}
		w := math.Exp(float64(o.p.KbE) * (s - 1))
		if w > 1e-30 {
			R[o.toks[i]] += w
			Ze += w
		}
	}
	// coarse: N(t) = phi(q) . sum over live places with token t of phi(k)
	pq := o.phi(q)
	Nt := map[int]float64{}
	N0 := 0.0
	for i, k := range o.keys {
		if !o.live[i] || o.toks[i] < 0 {
			continue
		}
		pk := o.phi(k)
		s := 0.0
		for j := range pq {
			s += pq[j] * pk[j]
		}
		Nt[o.toks[i]] += s
		N0 += s
	}
	x := make([]float64, o.V)
	mx := math.Inf(-1)
	for v := range x {
		x[v] = float64(logits[v])
		if o.cap > 0 {
			x[v] = o.cap * math.Tanh(x[v]/o.cap)
		}
		mx = math.Max(mx, x[v])
	}
	sum := 0.0
	for _, y := range x {
		sum += math.Exp(y - mx)
	}
	lse := mx + math.Log(sum)
	pmax := 1 / sum
	c0 := float64(o.p.Kappa) / math.Max(1-pmax+float64(o.p.Eps), 1e-6)
	wE, wC := float64(o.p.GammaE)*Ze, float64(o.p.GammaC)*math.Max(N0, 0)/math.Max(n, 1)
	if wE+wC <= 1e-9*c0 {
		return nil, false
	}
	out := make([]float64, o.V)
	for v := range out {
		p := math.Exp(x[v] - lse)
		num := c0*p + float64(o.p.GammaE)*R[v] + float64(o.p.GammaC)/math.Max(n, 1)*math.Max(Nt[v], 0)
		out[v] = math.Log(math.Max(num/(c0+wE+wC), 1e-30))
	}
	return out, true
}

const (
	Q_4K_BLOCK_BYTES = 144 // bytes per Q4_K super-block
)

func f16ToF32(u uint16) float32 {
	sign := uint32(u&0x8000) << 16
	exp := uint32(u>>10) & 0x1F
	mant := uint32(u & 0x3FF)
	switch {
	case exp == 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}

		f := float64(mant) / 1024.0 * math.Pow(2, -14)
		v := float32(f)
		if sign != 0 {
			v = -v
		}
		return v
	case exp == 0x1F:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7F800000)
		}
		return math.Float32frombits(sign | 0x7FC00000)
	default:
		e := exp + (127 - 15)
		return math.Float32frombits(sign | (e << 23) | (mant << 13))
	}
}

func f32ToF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & 0x8000)
	exp := int32((b>>23)&0xFF) - 127 + 15
	mant := b & 0x7FFFFF
	if (b>>23)&0xFF == 0xFF {
		if mant != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	}
	if exp >= 0x1F {
		return sign | 0x7C00
	}
	if exp <= 0 {
		return sign
	}

	half := sign | uint16(exp<<10) | uint16(mant>>13)
	if mant&0x1000 != 0 && (mant&0x2FFF != 0) {
		half++
	}
	return half
}

func refQ4KWeight(block []byte, inSb int) float32 {
	d := f16ToF32(uint16(block[0]) | uint16(block[1])<<8)
	dmin := f16ToF32(uint16(block[2]) | uint16(block[3])<<8)
	scales := block[4:16]
	qs := block[16:144]

	b := inSb / 32
	l := inSb % 32

	var sc, mVal float32
	if b < 4 {
		sc = d * float32(scales[b]&0x3F)
		mVal = dmin * float32(scales[4+b]&0x3F)
	} else {
		j := b - 4
		sc = d * float32((scales[8+j]&0x0F)|((scales[j]>>2)&0x30))
		mVal = dmin * float32((scales[8+j]>>4)|((scales[4+j]>>2)&0x30))
	}
	pair := b / 2
	qByte := qs[pair*32+l]
	var q byte
	if b%2 == 0 {
		q = qByte & 0x0F
	} else {
		q = qByte >> 4
	}
	return float32(q)*sc - mVal
}

func packQ4KMatrix(t *testing.T, w []float32, rows, cols int) ([]byte, []float32) {
	t.Helper()
	require.Equal(t, 0, cols%256, "Q4_K requires cols %% 256 == 0")
	require.Equal(t, rows*cols, len(w))
	blocksPerRow := cols / 256
	out := make([]byte, rows*blocksPerRow*Q_4K_BLOCK_BYTES)
	ref := make([]float32, rows*cols)

	for r := 0; r < rows; r++ {
		for blk := 0; blk < blocksPerRow; blk++ {
			base := (r*blocksPerRow + blk) * Q_4K_BLOCK_BYTES
			w256 := w[r*cols+blk*256 : r*cols+blk*256+256]

			var scF, minF [8]float64
			for b := 0; b < 8; b++ {
				lo, hi := 0.0, 0.0
				for i := 0; i < 32; i++ {
					v := float64(w256[b*32+i])
					if v < lo {
						lo = v
					}
					if v > hi {
						hi = v
					}
				}
				rng := hi - lo
				if rng < 1e-9 {
					rng = 1e-6
				}
				scF[b] = rng / 15.0
				minF[b] = -lo
			}
			maxSc, maxMin := 1e-6, 1e-6
			for b := 0; b < 8; b++ {
				if scF[b] > maxSc {
					maxSc = scF[b]
				}
				if minF[b] > maxMin {
					maxMin = minF[b]
				}
			}
			d16 := f32ToF16(float32(maxSc / 63.0))
			dmin16 := f32ToF16(float32(maxMin / 63.0))
			dQ := float64(f16ToF32(d16))
			dminQ := float64(f16ToF32(dmin16))
			if dQ < 1e-12 {
				dQ = 1e-12
			}
			if dminQ < 1e-12 {
				dminQ = 1e-12
			}

			var sc6, min6 [8]int
			for b := 0; b < 8; b++ {
				sc6[b] = clampi(int(math.Round(scF[b]/dQ)), 1, 63)
				min6[b] = clampi(int(math.Round(minF[b]/dminQ)), 0, 63)
			}

			out[base+0] = byte(d16)
			out[base+1] = byte(d16 >> 8)
			out[base+2] = byte(dmin16)
			out[base+3] = byte(dmin16 >> 8)

			scales := out[base+4 : base+16]
			for j := 0; j < 4; j++ {
				scales[j] = byte((sc6[j] & 0x3F) | ((sc6[j+4] >> 4 & 0x3) << 6))
				scales[j+4] = byte((min6[j] & 0x3F) | ((min6[j+4] >> 4 & 0x3) << 6))
				scales[j+8] = byte((sc6[j+4] & 0x0F) | ((min6[j+4] & 0x0F) << 4))
			}

			qs := out[base+16 : base+144]
			for b := 0; b < 8; b++ {
				effSc := dQ * float64(sc6[b])
				effM := dminQ * float64(min6[b])
				for l := 0; l < 32; l++ {
					v := float64(w256[b*32+l])
					q := clampi(int(math.Round((v+effM)/effSc)), 0, 15)
					idx := (b/2)*32 + l
					if b%2 == 0 {
						qs[idx] = (qs[idx] &^ 0x0F) | byte(q)
					} else {
						qs[idx] = (qs[idx] & 0x0F) | byte(q<<4)
					}
				}
			}

			for i := 0; i < 256; i++ {
				ref[r*cols+blk*256+i] = refQ4KWeight(out[base:base+144], i)
			}
		}
	}
	return out, ref
}

func refQ6KWeight(block []byte, inSb int) float32 {
	ql := block[0:128]
	qh := block[128:192]
	scales := block[192:208]
	d := f16ToF32(uint16(block[208]) | uint16(block[209])<<8)

	n := (inSb / 128) * 128
	rem := inSb % 128
	g := rem / 32
	lane := rem % 32

	qlOff := n / 2
	qhOff := n / 4
	scOff := n / 16
	is := scOff + lane/16

	var q, scIdx int
	switch g {
	case 0:
		q = int(ql[qlOff+lane]&0x0F) | (int(qh[qhOff+lane]&0x3) << 4)
		q -= 32
		scIdx = is + 0
	case 1:
		q = int(ql[qlOff+lane+32]&0x0F) | (int((qh[qhOff+lane]>>2)&0x3) << 4)
		q -= 32
		scIdx = is + 2
	case 2:
		q = int(ql[qlOff+lane]>>4) | (int((qh[qhOff+lane]>>4)&0x3) << 4)
		q -= 32
		scIdx = is + 4
	default:
		q = int(ql[qlOff+lane+32]>>4) | (int((qh[qhOff+lane]>>6)&0x3) << 4)
		q -= 32
		scIdx = is + 6
	}
	return d * float32(int8(scales[scIdx])) * float32(q)
}

func packQ6KMatrix(t *testing.T, w []float32, rows, cols int) ([]byte, []float32) {
	const q6kBlockBytes = 210
	t.Helper()
	require.Equal(t, 0, cols%256, "Q6_K requires cols %% 256 == 0")
	require.Equal(t, rows*cols, len(w))
	blocksPerRow := cols / 256
	out := make([]byte, rows*blocksPerRow*q6kBlockBytes)
	ref := make([]float32, rows*cols)

	scaleBytes := [16]int8{5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5, 6, 7, 8, 4, 5}

	for r := 0; r < rows; r++ {
		for blk := 0; blk < blocksPerRow; blk++ {
			base := (r*blocksPerRow + blk) * q6kBlockBytes
			w256 := w[r*cols+blk*256 : r*cols+blk*256+256]

			maxAbs := 1e-6
			for _, v := range w256 {
				if a := math.Abs(float64(v)); a > maxAbs {
					maxAbs = a
				}
			}
			maxScale := 0
			for _, s := range scaleBytes {
				if int(s) > maxScale {
					maxScale = int(s)
				}
			}
			d16 := f32ToF16(float32(maxAbs / (31.0 * float64(maxScale))))
			dQ := float64(f16ToF32(d16))
			if dQ < 1e-12 {
				dQ = 1e-12
			}
			out[base+208] = byte(d16)
			out[base+209] = byte(d16 >> 8)
			sc := out[base+192 : base+208]
			for i := 0; i < 16; i++ {
				sc[i] = byte(scaleBytes[i])
			}
			ql := out[base : base+128]
			qh := out[base+128 : base+192]

			for i := 0; i < 256; i++ {
				n := (i / 128) * 128
				rem := i % 128
				g := rem / 32
				lane := rem % 32
				qlOff := n / 2
				qhOff := n / 4
				scOff := n / 16
				is := scOff + lane/16
				var scIdx int
				switch g {
				case 0:
					scIdx = is + 0
				case 1:
					scIdx = is + 2
				case 2:
					scIdx = is + 4
				default:
					scIdx = is + 6
				}
				effSc := dQ * float64(scaleBytes[scIdx])
				q6 := clampi(int(math.Round(float64(w256[i])/effSc))+32, 0, 63)
				lo4 := byte(q6 & 0x0F)
				hi2 := byte((q6 >> 4) & 0x3)
				switch g {
				case 0:
					ql[qlOff+lane] = (ql[qlOff+lane] &^ 0x0F) | lo4
					qh[qhOff+lane] = (qh[qhOff+lane] &^ 0x03) | hi2
				case 1:
					ql[qlOff+lane+32] = (ql[qlOff+lane+32] &^ 0x0F) | lo4
					qh[qhOff+lane] = (qh[qhOff+lane] &^ 0x0C) | (hi2 << 2)
				case 2:
					ql[qlOff+lane] = (ql[qlOff+lane] & 0x0F) | (lo4 << 4)
					qh[qhOff+lane] = (qh[qhOff+lane] &^ 0x30) | (hi2 << 4)
				default:
					ql[qlOff+lane+32] = (ql[qlOff+lane+32] & 0x0F) | (lo4 << 4)
					qh[qhOff+lane] = (qh[qhOff+lane] &^ 0xC0) | (hi2 << 6)
				}
			}
			for i := 0; i < 256; i++ {
				ref[r*cols+blk*256+i] = refQ6KWeight(out[base:base+210], i)
			}
		}
	}
	return out, ref
}

func clampi(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func allFinite(xs []float32) bool {
	for _, x := range xs {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return false
		}
	}
	return true
}

func refGEMV(in, w []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	for o := 0; o < rows; o++ {
		var acc float64
		for i := 0; i < cols; i++ {
			acc += float64(in[i]) * float64(w[o*cols+i])
		}
		out[o] = float32(acc)
	}
	return out
}

func uploadAct(t *testing.T, h *harness.Harness, r *gengine.VMRunner, floatOffset uint64, data []float32) {
	t.Helper()
	dst := r.ActivationPool().Offset(int64(floatOffset)*4, int64(len(data))*4)
	err := h.Driver.MemcpyH2D(dst, unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4))
	require.NoError(t, err)
}

func downloadAct(t *testing.T, h *harness.Harness, r *gengine.VMRunner, floatOffset uint64, count int) []float32 {
	t.Helper()
	return h.DownloadFloats(t, r.ActivationPool().Offset(int64(floatOffset)*4, int64(count)*4), count)
}

func sinFloats(n int, freq float64) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(math.Sin(float64(i)*freq)) * 0.5
	}
	return x
}

func q4_0Blocks(inDim, outDim int, seed uint32) []byte {
	nb := (inDim + 31) / 32
	out := make([]byte, outDim*nb*18)
	st := seed | 1
	next := func() uint32 { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st }
	for i := 0; i < outDim*nb; i++ {
		b := out[i*18:]

		d := 0.002 + float32(next()%1000)/1000.0*0.028
		binary.LittleEndian.PutUint16(b[0:2], halfBits(d))
		for j := 0; j < 16; j++ {
			b[2+j] = byte(next() & 0xFF)
		}
	}
	return out
}

func q8_0Blocks(inDim, outDim int, seed uint32) []byte {
	nb := (inDim + 31) / 32
	out := make([]byte, outDim*nb*34)
	st := seed | 1
	next := func() uint32 { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st }
	for i := 0; i < outDim*nb; i++ {
		b := out[i*34:]
		d := 0.001 + float32(next()%1000)/1000.0*0.01
		binary.LittleEndian.PutUint16(b[0:2], halfBits(d))
		for j := 0; j < 32; j++ {
			b[2+j] = byte(int8(int(next()%255) - 127))
		}
	}
	return out
}

func q4_1Blocks(inDim, outDim int, seed uint32) []byte {
	nb := (inDim + 31) / 32
	out := make([]byte, outDim*nb*20)
	st := seed | 1
	next := func() uint32 { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st }
	for i := 0; i < outDim*nb; i++ {
		b := out[i*20:]
		d := 0.002 + float32(next()%1000)/1000.0*0.03
		m := (float32(next()%2000) - 1000) / 1000.0 * 0.2
		binary.LittleEndian.PutUint16(b[0:2], halfBits(d))
		binary.LittleEndian.PutUint16(b[2:4], halfBits(m))
		for j := 0; j < 16; j++ {
			b[4+j] = byte(next())
		}
	}
	return out
}

func q4_1Weight(row []byte, k int) float64 {
	blk := row[(k/32)*20 : (k/32)*20+20]
	d := float64(half2float(binary.LittleEndian.Uint16(blk[0:2])))
	m := float64(half2float(binary.LittleEndian.Uint16(blk[2:4])))
	j := k % 32
	by := blk[4+j%16]
	q := int(by & 0x0F)
	if j >= 16 {
		q = int(by >> 4)
	}
	return d*float64(q) + m
}

func half2float(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1F
	mant := uint32(h & 0x3FF)
	switch {
	case exp == 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		e := -1
		for mant&0x400 == 0 {
			mant <<= 1
			e--
		}
		mant &= 0x3FF
		fexp := uint32(127-15+e) + 1
		return math.Float32frombits(sign | (fexp << 23) | (mant << 13))
	case exp == 0x1F:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7F800000)
		}
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	default:
		fexp := exp + (127 - 15)
		return math.Float32frombits(sign | (fexp << 23) | (mant << 13))
	}
}

func halfBits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int32((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 0x1F {
		return sign | 0x7C00
	}

	rounded := mant + 0x1000
	if rounded&0x800000 != 0 {
		exp++
		rounded = 0
	}
	return sign | uint16(exp)<<10 | uint16(rounded>>13)
}

type smpCfg struct {
	temp, topP, minP, rep, freq, pres float32
	topK                              int
}

type smpEnv struct {
	t  *testing.T
	bh *harness.Raw
	rs backend.RoundSampler
}

func (e *smpEnv) up(b []byte) backend.DevicePtr {
	if len(b) < 16 {
		b = append(b, make([]byte, 16-len(b))...)
	}
	p, err := e.bh.D.Alloc(int64(len(b)))
	require.NoError(e.t, err)
	require.NoError(e.t, e.bh.D.MemcpyH2D(p, b))
	return p
}

type smpIn struct {
	rows, tile, k int
	topV          []float32 // rows*tile*k
	topI          []int32
	meta          []int32 // rows*16
	tree          []int32 // rows*2*tile
	hist          []int32 // rows*histCap
	histCap       int
	gScores       []float32
	gIdx          []int32
	gWidth        int
	seed          uint64
}

func (in *smpIn) setMeta(s int, flags int32, c smpCfg, histLen, nodes int, pos, key int32) {
	m := in.meta[s*backend.SamplerMetaInts : (s+1)*backend.SamplerMetaInts]
	m[backend.SamplerMetaFlags], m[backend.SamplerMetaTopK] = flags, int32(c.topK)
	m[backend.SamplerMetaHistLen], m[backend.SamplerMetaNodes] = int32(histLen), int32(nodes)
	m[backend.SamplerMetaPos], m[backend.SamplerMetaKey] = pos, key
	f := func(v float32) int32 { return int32(math.Float32bits(v)) }
	m[backend.SamplerMetaTemp], m[backend.SamplerMetaTopP], m[backend.SamplerMetaMinP] = f(c.temp), f(c.topP), f(c.minP)
	m[backend.SamplerMetaRep], m[backend.SamplerMetaFreq], m[backend.SamplerMetaPres] = f(c.rep), f(c.freq), f(c.pres)
}

// run launches the kernel and returns the result records.
func (e *smpEnv) run(in *smpIn) []int32 {
	t := e.t
	stride := backend.SamplerOutStride(in.tile)
	dOut, err := e.bh.D.Alloc(int64(in.rows*stride) * 4)
	require.NoError(t, err)
	a := backend.SampleRoundArgs{Rows: in.rows, Tile: in.tile, K: in.k, HistCap: in.histCap, GramWidth: in.gWidth,
		TopV: e.up(f32Bytes(in.topV)), TopI: e.up(i32Bytes(in.topI)), Meta: e.up(i32Bytes(in.meta)),
		Tree: e.up(i32Bytes(in.tree)), Hist: e.up(i32Bytes(in.hist)),
		GramScores: e.up(f32Bytes(in.gScores)), GramIdx: e.up(i32Bytes(in.gIdx)), Out: dOut, Seed: in.seed}
	require.NoError(t, e.rs.SampleRound(e.bh.Ctx, a))
	require.NoError(t, e.bh.D.CommitDeferred(e.bh.Ctx.Stream))
	require.NoError(t, e.bh.D.SynchronizeDevice())
	out := make([]int32, in.rows*stride)
	require.NoError(t, e.bh.D.MemcpyD2H(i32Bytes(out), dOut))
	return out
}

func audioRefAssertClose(t *testing.T, got, want []float32, atol, rtol float64) {
	t.Helper()
	require.Equal(t, len(want), len(got), "length mismatch")
	bad, worst := 0, -1
	var worstDiff float64
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if math.IsNaN(d) || d > atol+rtol*math.Abs(float64(want[i])) {
			bad++
			if worst < 0 || math.IsNaN(d) || d > worstDiff {
				worst, worstDiff = i, d
			}
		}
	}
	if bad > 0 {
		assert.Failf(t, "mismatch vs torch", "%d/%d elements outside atol=%g rtol=%g; worst at %d: got %v want %v (diff %v)",
			bad, len(want), atol, rtol, worst, got[worst], want[worst], worstDiff)
	}
}

func audioRefSignal(seed int64, batch, n int) []float32 {
	noise := harness.GenerateRandomFloats(seed, batch*n, -0.5, 0.5)
	out := make([]float32, batch*n)
	for b := 0; b < batch; b++ {
		for i := 0; i < n; i++ {
			f := 0.03 + 0.01*float64(b)
			out[b*n+i] = noise[b*n+i] + float32(0.8*math.Sin(f*float64(i)*(1+float64(i)/float64(4*n))+float64(b)))
		}
	}
	return out
}

type conv2dCase struct {
	name                             string
	batch, inChan, outChan, inH, inW int
	kH, kW, sH, sW, pH, pW           int
}

func (c conv2dCase) params() map[string]any {
	return map[string]any{"B": c.batch, "IC": c.inChan, "OC": c.outChan, "IH": c.inH, "IW": c.inW,
		"KH": c.kH, "KW": c.kW, "SH": c.sH, "SW": c.sW, "PH": c.pH, "PW": c.pW}
}

func (c conv2dCase) outDims() (int, int) {
	return (c.inH+2*c.pH-c.kH)/c.sH + 1, (c.inW+2*c.pW-c.kW)/c.sW + 1
}

const denseRefScript = `
import numpy as np, torch, protocol
ins, p, blobs = protocol.load()

def decode(fmt, raw, n):
    if fmt == "fp32":
        return torch.from_numpy(raw.view("<f4")[:n].copy())
    u = raw.view("<u2")[:n]
    if fmt == "fp16":
        return torch.from_numpy(u.view("<f2").copy())
    if fmt == "bf16":
        return torch.from_numpy(u.view("<i2").copy()).view(torch.bfloat16)
    raise ValueError(fmt)

Ws = []
for i, w in enumerate(p["weights"]):
    t = decode(w["fmt"], blobs["w%d" % i], w["out"] * w["in"])
    Ws.append(t.to(torch.float64).reshape(w["out"], w["in"]))

outs = {}
for j, c in enumerate(p["cases"]):
    W = Ws[c["w"]]
    X = torch.from_numpy(ins["x%d" % j].astype(np.float64)).reshape(c["m"], W.shape[1])
    outs["y%d" % j] = torch.matmul(X, W.t()).numpy()
protocol.save(**outs)
`

// denseWeight is one weight matrix [outDim][inDim] in the on-device byte format of fmt.
type denseWeight struct {
	fmt           string // "fp16" | "bf16" | "fp32"
	inDim, outDim int
	raw           []byte
}

// denseCase is one activation block [m][inDim] multiplied by weight w.
type denseCase struct {
	w int
	m int
	x []float32
}

// denseElemBytes returns the size in bytes of one weight element of fmt.
func denseElemBytes(fmtName string) int {
	if fmtName == "fp32" {
		return 4
	}
	return 2
}

func makeDenseWeight(fmtName string, seed int64, inDim, outDim int, wide bool) denseWeight {
	n := inDim * outDim
	wf := harness.GenerateRandomFloats(seed, n, -1, 1)
	if wide {
		e := harness.GenerateRandomFloats(seed+1, n, -4, 0)
		for i := range wf {
			wf[i] *= float32(math.Pow(10, float64(e[i])))
		}
	}
	var raw []byte
	switch fmtName {
	case "fp16":
		raw, _ = fp16Weights(wf)
	case "bf16":
		raw = truncF32ToBF16Bytes(wf)
	default:
		raw = make([]byte, 4*n)
		copy(raw, floatsToBytes(wf))
	}
	return denseWeight{fmt: fmtName, inDim: inDim, outDim: outDim, raw: raw}
}

// torchDenseReference runs the torch script once for all weights and cases and returns y per case.
func torchDenseReference(t *testing.T, ws []denseWeight, cases []denseCase) [][]float32 {
	t.Helper()
	env := torchref.Shared(t)
	wp := make([]map[string]any, len(ws))
	blobs := map[string][]byte{}
	for i, w := range ws {
		require.Equal(t, w.inDim*w.outDim*denseElemBytes(w.fmt), len(w.raw), "weight %d byte size", i)
		wp[i] = map[string]any{"fmt": w.fmt, "in": w.inDim, "out": w.outDim}
		blobs[fmt.Sprintf("w%d", i)] = w.raw
	}
	cp := make([]map[string]any, len(cases))
	ins := map[string]torchref.Tensor{}
	for j, c := range cases {
		require.Equal(t, c.m*ws[c.w].inDim, len(c.x), "case %d activation size", j)
		cp[j] = map[string]any{"w": c.w, "m": c.m}
		ins[fmt.Sprintf("x%d", j)] = torchref.T(c.x, c.m, ws[c.w].inDim)
	}
	res := env.RunWithBlobs(t, denseRefScript, map[string]any{"weights": wp, "cases": cp}, ins, blobs)
	out := make([][]float32, len(cases))
	for j, c := range cases {
		y, ok := res[fmt.Sprintf("y%d", j)]
		require.True(t, ok, "reference output y%d missing", j)
		require.Equal(t, c.m*ws[c.w].outDim, len(y.Data), "reference output y%d size", j)
		out[j] = y.Data
	}
	return out
}

// assertCloseRMS requires every element of got to be finite and within relTol*RMS(want) of want.
func assertCloseRMS(t *testing.T, got, want []float32, relTol float64, what string) {
	t.Helper()
	require.Equal(t, len(want), len(got), "%s: length", what)
	var ss float64
	for _, v := range want {
		ss += float64(v) * float64(v)
	}
	rms := math.Sqrt(ss / float64(len(want)))
	tol := relTol*rms + 1e-7
	worstIdx, worst := 0, 0.0
	for i := range want {
		g := float64(got[i])
		if math.IsNaN(g) || math.IsInf(g, 0) {
			require.Failf(t, "non-finite", "%s: element %d is %v", what, i, g)
		}
		if d := math.Abs(g - float64(want[i])); d > worst {
			worst, worstIdx = d, i
		}
	}
	if worst > tol {
		require.Failf(t, "mismatch", "%s: worst difference %.3e at index %d (got %v, want %v); tolerance %.3e (RMS %.3e)",
			what, worst, worstIdx, got[worstIdx], want[worstIdx], tol, rms)
	}
}

const tailPad = 4096

func uploadPadded(t *testing.T, h *harness.Harness, raw []byte, lead int) backend.DevicePtr {
	t.Helper()
	buf := make([]byte, lead+len(raw)+tailPad)
	copy(buf[lead:], raw)
	return h.AllocAndUploadBytes(t, buf)
}

func floatsToBytes(f []float32) []byte {
	if len(f) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), 4*len(f))
}

var eltSizes = []int{1, 7, 255, 256, 257, 1000, 4099, 100003}

const (
	pyEltAdd = `
result = (a + b).numpy()
`
	pyEltMul = `
result = (a * b).numpy()
`
	pyEltScale = `
outs = []
off = 0
for i, n in enumerate(sizes.tolist()):
    outs.append(x[off:off + n] * params[i])
    off += n
result = torch.cat(outs).numpy()
`
	pyEltResidualAdd = `
result = (accum + residual).numpy()
`
	pyEltBiasAdd = `
d = dims.tolist()
io, bo = 0, 0
outs = []
for r, c in zip(d[0::2], d[1::2]):
    xm = x[io:io + r * c].view(r, c)
    bv = bias[bo:bo + c].view(1, c)
    outs.append((xm + bv).reshape(-1))
    io += r * c
    bo += c
result = torch.cat(outs).numpy()
`
	pyEltBiasAddNCHW = `
d = dims.tolist()
io, bo = 0, 0
outs = []
for nb, ch, sp in zip(d[0::3], d[1::3], d[2::3]):
    xm = x[io:io + nb * ch * sp].view(nb, ch, sp)
    bv = bias[bo:bo + ch].view(1, ch, 1)
    outs.append((xm + bv).reshape(-1))
    io += nb * ch * sp
    bo += ch
result = torch.cat(outs).numpy()
`
	pyEltSqrt = `
result = torch.sqrt(x).numpy()
`
	pyEltExp = `
result = torch.exp(x).numpy()
`
	pyEltClamp = `
outs = []
off = 0
for i, n in enumerate(sizes.tolist()):
    outs.append(torch.clamp(x[off:off + n], min=params[2 * i].item(), max=params[2 * i + 1].item()))
    off += n
result = torch.cat(outs).numpy()
`
	pyEltAddAndScale = `
outs = []
off = 0
for i, n in enumerate(sizes.tolist()):
    outs.append((a[off:off + n] + b[off:off + n]) * params[i])
    off += n
result = torch.cat(outs).numpy()
`
	pyEltLogEpsilon = `
outs = []
off = 0
for i, n in enumerate(sizes.tolist()):
    outs.append(torch.log(x[off:off + n] + params[i]))
    off += n
result = torch.cat(outs).numpy()
`
	pyEltRowScale = `
d = dims.tolist()
io, so = 0, 0
outs = []
for r, c in zip(d[0::2], d[1::2]):
    xm = x[io:io + r * c].view(r, c)
    sv = scale[so:so + r].view(r, 1)
    outs.append((xm * sv).reshape(-1))
    io += r * c
    so += r
result = torch.cat(outs).numpy()
`
)

func eltConcat(base int64, lens []int, lo, hi float32) []float32 {
	var out []float32
	for i, n := range lens {
		out = append(out, harness.GenerateRandomFloats(base+int64(i), n, lo, hi)...)
	}
	return out
}

func eltInt32(v []int) []int32 {
	out := make([]int32, len(v))
	for i, x := range v {
		out[i] = int32(x)
	}
	return out
}

func eltSum(v []int) int {
	s := 0
	for _, x := range v {
		s += x
	}
	return s
}

func eltAssertClose(t *testing.T, got, want []float32, rtol, atol float64) {
	require.Equal(t, len(want), len(got), "length mismatch")
	bad, worst, worstIdx := 0, 0.0, -1
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		if math.IsNaN(g) != math.IsNaN(w) || (math.IsInf(w, 0) && g != w) {
			bad++
			worstIdx = i
			continue
		}
		if math.IsNaN(w) || math.IsInf(w, 0) {
			continue
		}
		excess := math.Abs(g-w) - (atol + rtol*math.Abs(w))
		if excess > 0 {
			bad++
			if excess > worst {
				worst, worstIdx = excess, i
			}
		}
	}
	msg := ""
	if worstIdx >= 0 {
		msg = fmt.Sprintf("worst at %d: got %v want %v", worstIdx, got[worstIdx], want[worstIdx])
	}
	assert.Equal(t, 0, bad, "%d of %d elements out of tolerance (rtol %g atol %g); %s", bad, len(want), rtol, atol, msg)
}

func eltUpload(t *testing.T, h *harness.Harness, v []float32) backend.DevicePtr {
	p := h.AllocAndUploadFloats(t, v)
	t.Cleanup(func() { _ = h.Driver.Free(p) })
	return p
}

func eltAlloc(t *testing.T, h *harness.Harness, n int) backend.DevicePtr {
	p := h.AllocDevice(t, int64(n*4))
	t.Cleanup(func() { _ = h.Driver.Free(p) })
	return p
}

// eltSegment returns the [off, off+n) window of v.
func eltSegment(v []float32, off, n int) []float32 { return v[off : off+n] }

func int32Bytes(v []int32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(x))
	}
	return b
}

// tgdLinearCase is one y[m,n] = x[m,k] @ W[n,k]^T problem.
type tgdLinearCase struct {
	name    string
	m, k, n int
}

// tgdLinearScript: y = F.linear(x, W) in float64, one output per case.
const tgdLinearScript = `
import numpy as np, torch, protocol
import torch.nn.functional as F
ins, p, _ = protocol.load()
outs = {}
for i, c in enumerate(p["cases"]):
    x = torch.from_numpy(ins["x%d" % i]).double()
    w = torch.from_numpy(ins["w%d" % i]).double()
    outs["y%d" % i] = F.linear(x, w).float().numpy()
protocol.save(**outs)
`

func tgdLinearData(t *testing.T, env *torchref.Env, seed int64, cases []tgdLinearCase) (xs, ws, refs [][]float32) {
	t.Helper()
	inputs := map[string]torchref.Tensor{}
	params := make([]map[string]any, len(cases))
	for i, c := range cases {
		x := harness.GenerateRandomFloats(seed+int64(2*i), c.m*c.k, -1, 1)
		w := harness.GenerateRandomFloats(seed+int64(2*i+1), c.n*c.k, -0.5, 0.5)
		xs, ws = append(xs, x), append(ws, w)
		inputs[fmt.Sprintf("x%d", i)] = torchref.T(x, c.m, c.k)
		inputs[fmt.Sprintf("w%d", i)] = torchref.T(w, c.n, c.k)
		params[i] = map[string]any{"m": c.m, "k": c.k, "n": c.n}
	}
	out := env.Run(t, tgdLinearScript, map[string]any{"cases": params}, inputs)
	for i, c := range cases {
		y := out[fmt.Sprintf("y%d", i)]
		require.Equal(t, []int{c.m, c.n}, y.Shape, "%s: reference shape", c.name)
		refs = append(refs, y.Data)
	}
	return xs, ws, refs
}

func tgdAssertClose(t *testing.T, got, want []float32, relTol float64, what string) {
	t.Helper()
	for i, v := range got {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			require.Failf(t, "non-finite output", "%s: got[%d] = %v (want %v)", what, i, v, want[min(i, len(want)-1)])
		}
	}
	assertClose(t, got, want, relTol, what)
}

func tgdRunCompiled(t *testing.T, bh *harness.Raw, x, w []float32, m, k, n int) []float32 {
	t.Helper()
	d := bh.D
	act := make([]float32, m*k+m*n+64)
	copy(act, x)
	dA := bh.AllocFloats(t, act)
	defer d.Free(dA)
	dW := bh.AllocFloats(t, w)
	defer d.Free(dW)

	outOff := m * k
	pb := gprogram.NewProgramBuilder()
	if m == 1 {
		pb.QuantizedGEMV(0, 0, uint64(outOff), k, n, gprogram.QUANT_FP_32)
	} else {
		pb.QuantizedGEMM(0, 0, uint64(outOff), m, k, n, gprogram.QUANT_FP_32)
	}
	prog, err := pb.Build()
	require.NoError(t, err)
	compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dA, Weights: dW})
	require.NoError(t, err)
	require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
	require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, d.SynchronizeDevice())

	out := make([]float32, m*n)
	require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4),
		dA.Offset(int64(outOff)*4, int64(m*n)*4)))
	return out
}

type tgdMM struct {
	name        string
	m, n, k     int
	ta, tb      bool
	lda, ldb    int
	ldc         int
	alpha, beta float32
	cNaN        bool // C window starts as NaN (beta == 0 must ignore it)
}

// shapes returns the stored row counts and leading dimensions of A and B.
func (c *tgdMM) shapes() (aRows, aLd, bRows, bLd int) {
	aRows, aLd = c.m, c.k
	if c.ta {
		aRows, aLd = c.k, c.m
	}
	bRows, bLd = c.k, c.n
	if c.tb {
		bRows, bLd = c.n, c.k
	}
	if c.lda > aLd {
		aLd = c.lda
	}
	if c.ldb > bLd {
		bLd = c.ldb
	}
	return
}

func (c *tgdMM) ldcEff() int {
	if c.ldc > c.n {
		return c.ldc
	}
	return c.n
}

const kvtSentinel = float32(-7)

func kvtSentinelPlane(n int) []float32 {
	p := make([]float32, n)
	for i := range p {
		p[i] = kvtSentinel
	}
	return p
}

func kvtU32Bytes(v []uint32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

func kvtB2U(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

func kvtDispatch(t *testing.T, bh *harness.Raw, kernel backend.KernelName, args []backend.DevicePtr, grid, tg [3]uint32) {
	t.Helper()
	fn, err := bh.ICBKernel(kernel)
	require.NoError(t, err)
	icb, err := bh.D.NewPlannedCommandBuffer(1)
	require.NoError(t, err)
	if r, ok := icb.(interface{ Release() }); ok {
		defer r.Release() // frees the cached graph exec after the sync below
	}
	cmd := icb.CommandAtIndex(0)
	cmd.SetComputePipelineState(fn)
	for i, a := range args {
		cmd.SetKernelBuffer(a, 0, i)
	}
	cmd.ConcurrentDispatchThreadgroups(grid, tg)
	require.NoError(t, bh.D.ExecutePlannedBulk(icb, 1, bh.Ctx.Stream, args))
	require.NoError(t, bh.D.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, bh.D.SynchronizeDevice())
}

type kvStoreCase struct {
	name     string
	nKV, hd  int
	batched  bool    // flags bit1
	seqPos   []int32 // bound seqPos buffer (batched only); nil = unbound -> tokenPos
	rows, T  int
	tokenPos int
	maxSeq   int
	ring     int // ring length R (flags bit0, window arg = R); 0 = linear
	window   int // window arg when not a ring
	pad      int // extra floats after each sequence region (stride > plane)
	guard    int // >0: caches are bound as sub-pointers at offset guard*4 inside a larger buffer with guard regions
}

func (c kvStoreCase) slots() int {
	if c.ring > 0 {
		return c.ring
	}
	return c.maxSeq
}

func (c kvStoreCase) seqs() int {
	if c.batched {
		return c.rows / c.T
	}
	return 1
}

func (c kvStoreCase) perSeq() int { return c.nKV*c.slots()*c.hd + c.pad }

// kvtFused holds the device buffers shared by the two fused kernels.
type kvtFused struct {
	t                       *testing.T
	bh                      *harness.Raw
	q, k, v, wq, wk, kc, vc backend.DevicePtr
	state                   backend.DevicePtr
	nH, nKV, hd             int
	owned                   []backend.DevicePtr
}

func newKvtFused(t *testing.T, bh *harness.Raw, c kvtFuseCase, in func(string) []float32) *kvtFused {
	t.Helper()
	plane := c.nKV * c.slots() * c.hd
	f := &kvtFused{t: t, bh: bh, nH: c.nH, nKV: c.nKV, hd: c.hd}
	up := func(x []float32) backend.DevicePtr {
		p := bh.AllocFloats(t, x)
		f.owned = append(f.owned, p)
		return p
	}
	f.q, f.k, f.v, f.wq, f.wk = up(in("q")), up(in("k")), up(in("v")), up(in("wq")), up(in("wk"))
	f.kc, f.vc = up(kvtSentinelPlane(plane)), up(kvtSentinelPlane(plane))
	st := make([]uint32, 16)
	st[0], st[1], st[3] = uint32(c.tokenPos), uint32(c.maxSeq), 1
	var err error
	f.state, err = bh.D.Alloc(64)
	require.NoError(t, err)
	f.owned = append(f.owned, f.state)
	require.NoError(t, bh.D.MemcpyH2D(f.state, kvtU32Bytes(st)))
	return f
}

func (f *kvtFused) Close() {
	for _, p := range f.owned {
		f.bh.D.Free(p)
	}
}

func (f *kvtFused) constU(v uint32) backend.DevicePtr {
	p := fixtures.MkC(f.t, f.bh, v)
	f.owned = append(f.owned, p)
	return p
}

func (f *kvtFused) constF(v float32) backend.DevicePtr {
	p := fixtures.MkCF(f.t, f.bh, v)
	f.owned = append(f.owned, p)
	return p
}

// qkNorm dispatches qknorm_kvstore_kernel.
func (f *kvtFused) qkNorm(eps float32, normType uint32, window int, circular bool) {
	args := []backend.DevicePtr{f.q, f.k, f.wq, f.wk, f.v, f.vc, f.state,
		f.constU(uint32(f.nH)), f.constU(uint32(f.nKV)), f.constU(uint32(f.hd)), f.constF(eps),
		f.constU(normType), f.constU(uint32(window)), f.constU(kvtB2U(circular))}
	kvtDispatch(f.t, f.bh, "qknorm_kvstore_kernel", args, [3]uint32{16, 1, 1}, [3]uint32{32, 1, 1})
}

// rope dispatches rope_neox_kvstore_kernel.
func (f *kvtFused) rope(theta float32, rotDim, window int, circular bool) {
	if rotDim <= 0 {
		rotDim = f.hd
	}
	args := []backend.DevicePtr{f.q, f.k, f.kc, f.state,
		f.constU(uint32(f.nH)), f.constU(uint32(f.nKV)), f.constU(uint32(f.hd)), f.constF(theta),
		f.constF(float32(rotDim)), f.constU(uint32(window)), f.constU(kvtB2U(circular))}
	grid := uint32((f.nH*(rotDim/2) + 127) / 128)
	kvtDispatch(f.t, f.bh, "rope_neox_kvstore_kernel", args, [3]uint32{grid, 1, 1}, [3]uint32{128, 1, 1})
}

func (f *kvtFused) get(p backend.DevicePtr, n int) []float32 {
	return downloadFloatsTB(f.t, f.bh.D, p, n)
}

type kvtFuseCase struct {
	name             string
	nH, nKV, hd, rot int
	theta, eps       float32
	normType         uint32 // 0 = Gemma (1+w), 1 = plain w
	tokenPos, maxSeq int
	window           int
	circular         bool
	scale            float32 // input scale (0 = 1); small values make eps dominate mean(x^2)
	hfBase           float64 // >0: kernel theta is hfBase^(rot/hd) and the reference is HF-style proportional partial RoPE
}

func (c kvtFuseCase) slots() int {
	if c.circular && c.window > 0 {
		return c.window
	}
	return c.maxSeq
}

func (c kvtFuseCase) params() map[string]any {
	rot := c.rot
	if rot == 0 {
		rot = c.hd
	}
	return map[string]any{
		"nH": c.nH, "nKV": c.nKV, "hd": c.hd, "rot": rot, "theta": float64(c.thetaF()), "eps": float64(c.eps),
		"gemma": c.normType == 0, "tokenPos": c.tokenPos, "maxSeq": c.maxSeq, "S": c.slots(),
		"ring": c.circular && c.window > 0, "window": c.window, "hf": c.hfBase > 0, "base": c.hfBase,
	}
}

func kvtFuseInputs(cases []kvtFuseCase, base int64) map[string]torchref.Tensor {
	in := map[string]torchref.Tensor{}
	for ci, c := range cases {
		s := base + int64(ci)*10
		sc := c.scale
		if sc == 0 {
			sc = 1
		}
		sv := func(x []float32) []float32 {
			for i := range x {
				x[i] *= sc
			}
			return x
		}
		in[fmt.Sprintf("q%d", ci)] = torchref.T(sv(harness.GenerateRandomFloats(s, c.nH*c.hd, -2, 2)), c.nH, c.hd)
		in[fmt.Sprintf("k%d", ci)] = torchref.T(sv(harness.GenerateRandomFloats(s+1, c.nKV*c.hd, -2, 2)), c.nKV, c.hd)
		in[fmt.Sprintf("v%d", ci)] = torchref.T(sv(harness.GenerateRandomFloats(s+2, c.nKV*c.hd, -2, 2)), c.nKV, c.hd)
		in[fmt.Sprintf("wq%d", ci)] = torchref.T(harness.GenerateRandomFloats(s+3, c.hd, -0.5, 1.5), c.hd)
		in[fmt.Sprintf("wk%d", ci)] = torchref.T(harness.GenerateRandomFloats(s+4, c.hd, -0.5, 1.5), c.hd)
	}
	return in
}

const kvtRefPrelude = `
import math
import torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
SENT = float(p["sent"])

def rms(x, w, eps):
    return F.rms_norm(x.double(), (x.shape[-1],), None if w is None else w.double(), eps)

def rope_neox(x, pos, rot, theta):
    # Kernel contract: rotate the pairs (x[i], x[i + hd/2]) for i < rot/2 by
    # pos * theta^(-2i/rot) as a complex multiplication; every other dim passes through
    # untouched. For partial rotary this equals the upstream (HF proportional) definition only
    # when the caller passes theta = base^(rot/hd) (the GGUF loader does for Gemma-4 global
    # layers); rope_hf below pins that against an independent definition.
    H, hd = x.shape
    halfHead, halfRot = hd // 2, rot // 2
    inv = theta ** (-(2.0 * torch.arange(halfRot, dtype=torch.float64)) / rot)
    rot_c = torch.polar(torch.ones(halfRot, dtype=torch.float64), pos * inv)
    z = torch.complex(x[:, :halfRot].double(), x[:, halfHead:halfHead + halfRot].double()) * rot_c
    y = x.double().clone()
    y[:, :halfRot] = z.real
    y[:, halfHead:halfHead + halfRot] = z.imag
    return y

def rope_hf(x, pos, rot, base):
    # HF / llama.cpp proportional partial RoPE (Gemma-4 global layers): rotate_half over the FULL
    # head, inv_freq = base^(-2i/hd) for i < rot/2 and 0 for the rest (identity there).
    H, hd = x.shape
    inv = torch.zeros(hd // 2, dtype=torch.float64)
    inv[: rot // 2] = base ** (-(2.0 * torch.arange(rot // 2, dtype=torch.float64)) / hd)
    ang = pos * inv
    cos, sin = torch.cos(ang), torch.sin(ang)
    xd = x.double()
    x1, x2 = xd[:, : hd // 2], xd[:, hd // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

def rope_any(x, c):
    if c["hf"]:
        return rope_hf(x, c["tokenPos"], c["rot"], c["base"])
    return rope_neox(x, c["tokenPos"], c["rot"], c["theta"])

def writes(c):
    return c["ring"] or c["tokenPos"] < c["maxSeq"]

def slot_of(c):
    return c["tokenPos"] % c["window"] if c["ring"] else c["tokenPos"]
`

func (c kvtFuseCase) thetaF() float32 {
	if c.hfBase > 0 {
		return float32(math.Pow(c.hfBase, float64(c.rot)/float64(c.hd)))
	}
	return c.theta
}

func unary(t *testing.T, env *torchref.Env, h *harness.Harness,
	name, expr string, n int, lo, hi float32,
	call func(in, out backend.DevicePtr, n int) error, relTol float64) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		x := harness.GenerateRandomFloats(int64(len(name))*7919+11, n, lo, hi)
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32)
protocol.save(y=`+expr+`)
`, nil, map[string]torchref.Tensor{"x": torchref.T(x, n)})

		dIn := h.AllocAndUploadFloats(t, x)
		dOut := h.AllocDevice(t, int64(n*4))
		defer func() { _ = h.Driver.Free(dIn); _ = h.Driver.Free(dOut) }()
		require.NoError(t, call(dIn, dOut, n))
		h.Synchronize(t)
		assertClose(t, h.DownloadFloats(t, dOut, n), ref["y"].Data, relTol, name)
	})
}

func assertClose(t *testing.T, got, want []float32, relTol float64, what string) {
	t.Helper()
	require.Equal(t, len(want), len(got), "%s: length", what)
	for i := range got {
		// A plain check per element: a testify call per element costs ~0.3 us, 40 s for a VAE-sized tensor.
		if math.IsNaN(float64(got[i])) || math.IsNaN(float64(want[i])) {
			require.Failf(t, "NaN", "%s: NaN at index %d (got %v, want %v)", what, i, got[i], want[i])
		}
	}
	var maxAbs float64
	for _, v := range want {
		if a := math.Abs(float64(v)); a > maxAbs {
			maxAbs = a
		}
	}
	tol := maxAbs*relTol + 1e-6
	worstIdx, worst := 0, 0.0
	for i := range want {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if d > worst {
			worst, worstIdx = d, i
		}
	}
	if worst > tol {

		require.Failf(t, "failed", "%s: worst elementwise difference %.3e at index %d (got %v, want %v); tolerance %.3e",
			what, worst, worstIdx, got[worstIdx], want[worstIdx], tol)
	}
}

// pq2DownloadAct reads count float32 from the activation pool starting at float offset off.
func pq2DownloadAct(t *testing.T, d backend.GPUDriver, pool backend.DevicePtr, off int64, count int) []float32 {
	t.Helper()
	out := make([]float32, count)
	require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), count*4), pool.Offset(off*4, int64(count)*4)))
	return out
}

const torchGemmRefScript = `
import numpy as np, torch, protocol, dequant
ins, p, blobs = protocol.load()
fmt = p["fmt"]
N, K, M = int(p["outDim"]), int(p["inDim"]), int(p["M"])
w = blobs["w"]
if fmt == "fp32":
    W = w.view("<f4").reshape(N, K).astype(np.float64)
elif fmt == "fp16":
    W = w.view("<f2").reshape(N, K).astype(np.float64)
elif fmt == "bf16":
    W = (w.view("<u2").astype(np.uint32) << 16).view("<f4").reshape(N, K).astype(np.float64)
elif fmt == "fp8":
    W = w.view(np.int8).reshape(N, K).astype(np.float64) / 127.0
else:
    W = dequant.dequant_matrix(fmt, w, N, K)
X = torch.from_numpy(np.asarray(ins["x"], dtype=np.float64).reshape(M, K))
Y = torch.matmul(X, torch.from_numpy(W).T)
protocol.save(y=Y.numpy())
`

// torchGemmFormat describes one weight format for the GEMM/QuantizedMatMul tests.
type torchGemmFormat struct {
	name     string // dequant.py / reference-script name
	prog     gprogram.VMQuantType
	eager    backend.QuantType
	blkBytes int // bytes per block (0: dense, elemSize bytes per element)
	blkElems int
	elemSize int // dense formats only
}

var torchGemmFormats = []torchGemmFormat{
	{"fp32", gprogram.QUANT_FP_32, backend.QUANT_FP_32, 0, 1, 4},
	{"fp16", gprogram.QUANT_FP_16, backend.QUANT_FP_16, 0, 1, 2},
	{"bf16", gprogram.QUANT_BF_16, backend.QUANT_BF_16, 0, 1, 2},
	{"q8_0", gprogram.QUANT_Q_8_0, backend.QUANT_Q_8_0, 34, 32, 0},
	{"q4_0", gprogram.QUANT_Q_4_0, backend.QUANT_Q_4_0, 18, 32, 0},
	{"q4_K", gprogram.QUANT_Q_4_K, backend.QUANT_Q_4_K, 144, 256, 0},
	{"q5_K", gprogram.QUANT_Q_5_K, backend.QUANT_Q_5_K, 176, 256, 0},
	{"q6_K", gprogram.QUANT_Q_6_K, backend.QUANT_Q_6_K, 210, 256, 0},
}

func torchGemmWeightBytes(f torchGemmFormat, n, k int, seed int64) []byte {
	if f.blkBytes > 0 {
		nb := (k + f.blkElems - 1) / f.blkElems
		w := make([]byte, n*nb*f.blkBytes)
		fixtures.FillWellFormedKBlocks(w, f.blkBytes)
		return w
	}
	vals := harness.GenerateRandomFloats(seed, n*k, -0.5, 0.5)
	out := make([]byte, n*k*f.elemSize)
	for i, v := range vals {
		switch f.name {
		case "fp32":
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
		case "bf16":
			binary.LittleEndian.PutUint16(out[i*2:], uint16(math.Float32bits(v)>>16))
		case "fp16":
			binary.LittleEndian.PutUint16(out[i*2:], torchGemmHalfBits(v))
		}
	}
	return out
}

func torchGemmHalfBits(v float32) uint16 {
	var sign uint16
	if v < 0 {
		sign, v = 0x8000, -v
	}
	if v < 6.103515625e-05 {
		return sign
	}
	frac, e := math.Frexp(float64(v)) // v = frac * 2^e, frac in [0.5, 1)
	exp := e - 1                      // v = (2*frac) * 2^exp, 2*frac in [1, 2)
	mant := int(math.Round((2*frac - 1) * 1024))
	if mant == 1024 {
		mant, exp = 0, exp+1
	}
	return sign | uint16((exp+15)<<10) | uint16(mant)
}

func assertExactF32(t *testing.T, got, want []float32, what string) {
	t.Helper()
	require.Equal(t, len(want), len(got), "%s: length", what)
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			require.Failf(t, "mismatch", "%s: first difference at index %d (got %v, want %v)", what, i, got[i], want[i])
		}
	}
}

type windowedCase struct {
	name                   string
	segs                   []int32
	heads, hd              int
	queryStart, queryCount int
	scale                  float32 // 0 = 1/sqrt(hd)
}

func (c windowedCase) tokens() int { return int(c.segs[len(c.segs)-1]) }

func (c windowedCase) attnScale() float32 {
	if c.scale != 0 {
		return c.scale
	}
	return float32(1.0 / math.Sqrt(float64(c.hd)))
}

// treeShape is a draft tree given by parent indices (-1 = child of the root), or with block
// set a block-diffusion tile: slot r sits at position base + r and every slot sees every
// slot of the tile.
type treeShape struct {
	parents []int
	block   bool
}

func (ts treeShape) slots() int { return len(ts.parents) + 1 }

// ancestors returns, for slot r (0 = root), the visibility row over the slots.
func (ts treeShape) mask() [][]bool {
	n := ts.slots()
	m := make([][]bool, n)
	if ts.block {
		for r := range m {
			m[r] = make([]bool, n)
			for c := range m[r] {
				m[r][c] = true
			}
		}
		return m
	}
	m[0] = make([]bool, n)
	m[0][0] = true
	for i, p := range ts.parents {
		r := i + 1
		m[r] = append([]bool(nil), m[p+1]...)
		m[r][r] = true
	}
	return m
}

func (ts treeShape) depths() []int {
	d := make([]int, ts.slots())
	if ts.block {
		for r := range d {
			d[r] = r
		}
		return d
	}
	for i, p := range ts.parents {
		d[i+1] = d[p+1] + 1
	}
	return d
}

func f32Bytes(f []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
}

func i32Bytes(f []int32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func abs64(f float64) float64 {
	if f < 0 {
		return -f
	}
	return f
}

func trSeq(seed int64, n int, lo, hi float32) []float32 {
	return harness.GenerateRandomFloats(seed, n, lo, hi)
}

func trFlag(b bool) int32 {
	if b {
		return 1
	}
	return 0
}

// trUp uploads v and frees the buffer when the test ends.
func trUp(t *testing.T, h *harness.Harness, v []float32) backend.DevicePtr {
	t.Helper()
	return trUpBytes(t, h, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
}

func trUpI32(t *testing.T, h *harness.Harness, v []int32) backend.DevicePtr {
	t.Helper()
	return trUpBytes(t, h, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
}

func trUpU16(t *testing.T, h *harness.Harness, v []uint16) backend.DevicePtr {
	t.Helper()
	return trUpBytes(t, h, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*2))
}

func trUpBytes(t *testing.T, h *harness.Harness, b []byte) backend.DevicePtr {
	t.Helper()
	p := h.AllocAndUploadBytes(t, b)
	t.Cleanup(func() { _ = h.Driver.Free(p) })
	return p
}

// trZeros allocates a zeroed device buffer of n bytes.
func trZeros(t *testing.T, h *harness.Harness, n int) backend.DevicePtr {
	t.Helper()
	return trUpBytes(t, h, make([]byte, n))
}

func trDownU16(t *testing.T, h *harness.Harness, p backend.DevicePtr, n int) []uint16 {
	t.Helper()
	out := make([]uint16, n)
	require.NoError(t, h.Driver.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), n*2), p))
	return out
}

func trDownU32(t *testing.T, h *harness.Harness, p backend.DevicePtr, n int) []uint32 {
	t.Helper()
	out := make([]uint32, n)
	require.NoError(t, h.Driver.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), n*4), p))
	return out
}

// trRun launches kernel with bufs first and scalars after, then waits for the device.
func trRun(t *testing.T, h *harness.Harness, kernel string, grid, block [3]uint32, bufs []backend.DevicePtr, scalars ...any) {
	t.Helper()
	require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, kernel, grid, block, bufs, scalars))
	h.Synchronize(t)
}

// trG1 is the block count of a 1D launch with 256 threads per block.
func trG1(n int) [3]uint32 {
	return [3]uint32{uint32(max((n+255)/256, 1)), 1, 1}
}

// trNeedWaveKernels skips unless the device has the wave-level training kernels of backend.RocmOnlyTrainingKernels:
// they exist on ROCm only and only as gfx12 WMMA kernels (other targets compile them as empty stubs), which the rocm
// driver reports as DenseAttentionWMMA. Elsewhere the base kernel each one is a variant of does the work and is tested
// on every training platform (TestHadamardTrainKernel, TestDeltaFwdD128Kernel, TestDeltaBwdD128Kernel).
func trNeedWaveKernels(t *testing.T, h *harness.Harness) {
	t.Helper()
	d, ok := h.Driver.(interface{ DenseAttentionWMMA() bool })
	if h.Driver.Name() != "rocm" || !ok || !d.DenseAttentionWMMA() {
		t.Skipf("needs the ROCm gfx12 matrix units (DenseAttentionWMMA) of the wave training kernels; running backend is %q", h.Driver.Name())
	}
}

// trNear asserts |got-want| <= atol + rtol*|want| for every element, reporting the worst one.
func trNear(t *testing.T, got []float32, want []float64, atol, rtol float64, what string) {
	t.Helper()
	require.Equal(t, len(want), len(got), what)
	worst, at := 0.0, -1
	for i := range want {
		e := math.Abs(float64(got[i])-want[i]) - rtol*math.Abs(want[i])
		if e > worst || math.IsNaN(e) {
			worst, at = e, i
		}
	}
	if at >= 0 {
		assert.LessOrEqual(t, worst, atol, fmt.Sprintf("%s: index %d got %g want %g", what, at, got[at], want[at]))
	}
}

func trBF16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	u += 0x7fff + (u>>16)&1
	return uint16(u >> 16)
}

func trBF16Val(b uint16) float32 { return math.Float32frombits(uint32(b) << 16) }

func trBF16Round(f float32) float32 { return trBF16Val(trBF16Bits(f)) }

// trF16Val widens IEEE half bits (normal and subnormal range) to float32.
func trF16Val(h uint16) float32 {
	sign := float64(1)
	if h&0x8000 != 0 {
		sign = -1
	}
	e := int(h>>10) & 0x1f
	m := float64(h & 0x3ff)
	if e == 0 {
		return float32(sign * m * math.Pow(2, -24))
	}
	return float32(sign * (1 + m/1024) * math.Pow(2, float64(e-15)))
}

func trAct(x float64, kind int) float64 {
	switch kind {
	case 0:
		return x / (1 + math.Exp(-x))
	case 1:
		return 0.5 * x * (1 + math.Erf(x*math.Sqrt2/2))
	case 2:
		return 0.5 * x * (1 + math.Tanh(0.7978845608028654*(x+0.044715*x*x*x)))
	case 3:
		return math.Max(x, 0)
	}
	return 1 / (1 + math.Exp(-x))
}

func trActGrad(x float64, kind int) float64 {
	switch kind {
	case 0:
		s := 1 / (1 + math.Exp(-x))
		return s * (1 + x*(1-s))
	case 1:
		return 0.5*(1+math.Erf(x*math.Sqrt2/2)) + x*math.Exp(-0.5*x*x)*0.3989422804014327
	case 2:
		const c = 0.7978845608028654
		th := math.Tanh(c * (x + 0.044715*x*x*x))
		return 0.5*(1+th) + 0.5*x*(1-th*th)*c*(1+3*0.044715*x*x)
	case 3:
		if x > 0 {
			return 1
		}
		return 0
	}
	s := 1 / (1 + math.Exp(-x))
	return s * (1 - s)
}

// trF16Bits rounds a finite float32 to IEEE half bits, round to nearest even; subnormals flush to zero and large values saturate to 65504.
func trF16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	sign := uint16(u>>16) & 0x8000
	if u&0x7fffffff == 0 {
		return sign
	}
	exp := int(u>>23&0xff) - 127 + 15
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7bff
	}
	mant := u & 0x7fffff
	m10 := mant >> 13
	if rem := mant & 0x1fff; rem > 0x1000 || (rem == 0x1000 && m10&1 == 1) {
		m10++
	}
	if m10 == 0x400 {
		m10 = 0
		exp++
	}
	return sign | uint16(exp)<<10 | uint16(m10)
}

// trNearScaled asserts |got-want| <= frac * max|want| for every element (for f16 pipelines whose error scales with the tensor).
func trNearScaled(t *testing.T, got []float32, want []float64, frac float64, what string) {
	t.Helper()
	var mx float64
	for _, v := range want {
		mx = math.Max(mx, math.Abs(v))
	}
	trNear(t, got, want, frac*mx+1e-6, 0, what)
}

// trToF16 rounds v to half precision and returns the bits and the widened values.
func trToF16(v []float32) ([]uint16, []float32) {
	bits, vals := make([]uint16, len(v)), make([]float32, len(v))
	for i, x := range v {
		bits[i] = trF16Bits(x)
		vals[i] = trF16Val(bits[i])
	}
	return bits, vals
}

// trTransposeF16 turns bits [T, C] into [C, TP] with zero padding past T.
func trTransposeF16(bits []uint16, rows, cols, tp int) []uint16 {
	out := make([]uint16, cols*tp)
	for t := 0; t < rows; t++ {
		for c := 0; c < cols; c++ {
			out[c*tp+t] = bits[t*cols+c]
		}
	}
	return out
}

type trFlashCase struct {
	name                   string
	t, nH, nKV, window     int
	bidir, useSeg, hasSink bool
	scale, capV            float32
}

// trFlashCases are the masking and head layouts every fused attention kernel is checked on.
func trFlashCases(hd int) []trFlashCase {
	s := float32(1 / math.Sqrt(float64(hd)))
	return []trFlashCase{
		{"Causal", 40, 2, 2, 0, false, false, false, s, 0},
		{"SlidingWindow", 40, 2, 2, 7, false, false, false, s, 0},
		{"Bidirectional", 40, 2, 2, 0, true, false, false, s, 0},
		{"Softcap", 40, 2, 2, 0, false, false, false, 4 * s, 3},
		{"GroupedQueryHeads", 40, 4, 2, 0, false, false, false, s, 0},
		{"Sinks", 40, 2, 2, 0, false, false, true, s, 0},
		{"PackedSegments", 40, 2, 2, 0, false, true, false, s, 0},
	}
}

// trFlashData holds the f16 operands (bits and widened values) and the optional segment and sink inputs of one case.
type trFlashData struct {
	tc                          trFlashCase
	hd, tp                      int
	q, k, v, dO                 []float32
	qBits, kBits, vBits, dOBits []uint16
	seg, segEnd, sinks          []float32
}

func trFlashNew(hd int, tc trFlashCase) *trFlashData {
	d := &trFlashData{tc: tc, hd: hd, tp: (tc.t + 63) &^ 63}
	d.qBits, d.q = trToF16(trSeq(401, tc.t*tc.nH*hd, -1, 1))
	d.kBits, d.k = trToF16(trSeq(402, tc.t*tc.nKV*hd, -1, 1))
	d.vBits, d.v = trToF16(trSeq(403, tc.t*tc.nKV*hd, -1, 1))
	d.dOBits, d.dO = trToF16(trSeq(404, tc.t*tc.nH*hd, -1, 1))
	d.seg, d.segEnd = make([]float32, tc.t), make([]float32, tc.t)
	for i := range d.seg {
		d.seg[i], d.segEnd[i] = 0, 25
		if i >= 25 {
			d.seg[i], d.segEnd[i] = 25, float32(tc.t)
		}
	}
	d.sinks = trSeq(405, tc.nH, -1, 1)
	return d
}

type trFlashRef struct {
	o, lse, dq, dk, dv []float64
}

// trFlashReference runs the attention forward (o, lse including the sink) and, with the data's dO, the backward in float64 on the f16-rounded operands.
func trFlashReference(d *trFlashData) trFlashRef {
	tc, hd := d.tc, d.hd
	qw, kw := tc.nH*hd, tc.nKV*hd
	r := trFlashRef{o: make([]float64, tc.t*qw), lse: make([]float64, tc.t*tc.nH), dq: make([]float64, tc.t*qw), dk: make([]float64, tc.t*kw), dv: make([]float64, tc.t*kw)}
	for h := 0; h < tc.nH; h++ {
		kvh := h / (tc.nH / tc.nKV)
		for i := 0; i < tc.t; i++ {
			lo, hi := 0, i+1
			if tc.bidir {
				hi = tc.t
			} else {
				if tc.window > 0 && i-tc.window+1 > 0 {
					lo = i - tc.window + 1
				}
				if tc.useSeg {
					lo = max(lo, int(d.seg[i]))
				}
			}
			sc := make([]float64, tc.t)
			mx := math.Inf(-1)
			for j := lo; j < hi; j++ {
				var dot float64
				for c := 0; c < hd; c++ {
					dot += float64(d.q[i*qw+h*hd+c]) * float64(d.k[j*kw+kvh*hd+c])
				}
				sc[j] = dot * float64(tc.scale)
				if tc.capV > 0 {
					sc[j] = float64(tc.capV) * math.Tanh(sc[j]/float64(tc.capV))
				}
				mx = math.Max(mx, sc[j])
			}
			if tc.hasSink {
				mx = math.Max(mx, float64(d.sinks[h]))
			}
			var sum float64
			for j := lo; j < hi; j++ {
				sum += math.Exp(sc[j] - mx)
			}
			if tc.hasSink {
				sum += math.Exp(float64(d.sinks[h]) - mx)
			}
			lse := mx + math.Log(sum)
			r.lse[i*tc.nH+h] = lse
			p := make([]float64, tc.t)
			for j := lo; j < hi; j++ {
				p[j] = math.Exp(sc[j] - lse)
				for c := 0; c < hd; c++ {
					r.o[i*qw+h*hd+c] += p[j] * float64(d.v[j*kw+kvh*hd+c])
				}
			}
			var delta float64
			for c := 0; c < hd; c++ {
				delta += float64(d.dO[i*qw+h*hd+c]) * r.o[i*qw+h*hd+c]
			}
			for j := lo; j < hi; j++ {
				var dp float64
				for c := 0; c < hd; c++ {
					dp += float64(d.dO[i*qw+h*hd+c]) * float64(d.v[j*kw+kvh*hd+c])
				}
				ds := p[j] * (dp - delta) * float64(tc.scale)
				if tc.capV > 0 {
					rr := sc[j] / float64(tc.capV)
					ds *= 1 - rr*rr
				}
				for c := 0; c < hd; c++ {
					r.dq[i*qw+h*hd+c] += ds * float64(d.k[j*kw+kvh*hd+c])
					r.dk[j*kw+kvh*hd+c] += ds * float64(d.q[i*qw+h*hd+c])
					r.dv[j*kw+kvh*hd+c] += p[j] * float64(d.dO[i*qw+h*hd+c])
				}
			}
		}
	}
	return r
}

var testTree = treeShape{parents: []int{-1, -1, 0, 0, 1, 2, 4}}

// testBlock is a block-diffusion tile of 8 slots (parents only sets its width).
var testBlock = treeShape{parents: make([]int, 7), block: true}

// treeSeqPos packs the five tree arrays for B sequences of tile width T.
func treeSeqPos(ts treeShape, bases []int) []int32 {
	B, T := len(bases), ts.slots()
	BT := B * T
	out := make([]int32, 5*BT)
	m, dep := ts.mask(), ts.depths()
	for b := 0; b < B; b++ {
		for r := 0; r < T; r++ {
			bt := b*T + r
			out[bt] = int32(bases[b] + dep[r])
			out[BT+bt] = int32(bases[b] + r)
			var lo, hi uint32
			for c := 0; c < T; c++ {
				if m[r][c] {
					if c < 32 {
						lo |= 1 << uint(c)
					} else {
						hi |= 1 << uint(c-32)
					}
				}
			}
			out[2*BT+bt] = int32(lo)
			out[3*BT+bt] = int32(hi)
			out[4*BT+bt] = int32(bases[b])
		}
	}
	return out
}

func hostTreeAttention(s fixtures.BatchedShape, ts treeShape, bases []int, q, kv []float32, B int) []float32 {
	T := ts.slots()
	hd, nH, nKV := int(s.HeadDim), int(s.NHeads), int(s.NKVHeads)
	kvSeq := int(s.KvSeq())
	m, dep := ts.mask(), ts.depths()
	out := make([]float32, B*T*nH*hd)
	for b := 0; b < B; b++ {
		for r := 0; r < T; r++ {
			pos := bases[b] + dep[r]
			sStart := 0
			if int(s.WindowSize) > 0 && pos+1 > int(s.WindowSize) {
				sStart = pos + 1 - int(s.WindowSize)
			}
			for h := 0; h < nH; h++ {
				kvh := h / (nH / nKV)
				qv := q[((b*T+r)*nH+h)*hd:]
				var slots []int
				for sl := sStart; sl < bases[b]+T; sl++ {
					if sl >= bases[b] && !m[r][sl-bases[b]] {
						continue
					}
					slots = append(slots, sl)
				}
				sc := make([]float64, len(slots))
				mx := math.Inf(-1)
				for i, sl := range slots {
					var dot float64
					off := b*kvSeq + (kvh*int(s.MaxSeqLen)+sl)*hd
					for d := 0; d < hd; d++ {
						dot += float64(qv[d]) * float64(kv[off+d])
					}
					sc[i] = dot / 16
					mx = math.Max(mx, sc[i])
				}
				var sum float64
				acc := make([]float64, hd)
				for i, sl := range slots {
					w := math.Exp(sc[i] - mx)
					sum += w
					off := B*kvSeq + b*kvSeq + (kvh*int(s.MaxSeqLen)+sl)*hd
					for d := 0; d < hd; d++ {
						acc[d] += w * float64(kv[off+d])
					}
				}
				for d := 0; d < hd; d++ {
					out[((b*T+r)*nH+h)*hd+d] = float32(acc[d] / sum)
				}
			}
		}
	}
	return out
}

func randF32(n int, seed uint64, scale float32) []float32 {
	out := make([]float32, n)
	x := seed*6364136223846793005 + 1442695040888963407
	for i := range out {
		x = x*6364136223846793005 + 1442695040888963407
		out[i] = (float32(x>>40)/float32(1<<24) - 0.5) * 2 * scale
	}
	return out
}

func quantizeKV(format string, v []float32) ([]byte, []float32) {
	var out []byte
	deq := make([]float32, len(v))
	put := func(f float32) {
		b := math.Float32bits(f)
		out = append(out, byte(b), byte(b>>8), byte(b>>16), byte(b>>24))
	}
	for o := 0; o < len(v); o += 32 {
		blk := v[o : o+32]
		if format == "q8_0" {
			var amax float32
			for _, x := range blk {
				amax = float32(math.Max(float64(amax), math.Abs(float64(x))))
			}
			scale := amax / 127
			var inv float32
			if scale > 0 {
				inv = 1 / scale
			}
			put(scale)
			for i, x := range blk {
				q := int(math.Round(float64(x * inv)))
				q = max(-127, min(127, q))
				out = append(out, byte(int8(q)))
				deq[o+i] = float32(q) * scale
			}
			continue
		}
		mn, mx := blk[0], blk[0]
		for _, x := range blk {
			mn, mx = float32(math.Min(float64(mn), float64(x))), float32(math.Max(float64(mx), float64(x)))
		}
		d := (mx - mn) / 15
		var inv float32
		if d > 0 {
			inv = 1 / d
		}
		put(d)
		put(mn)
		qs := make([]int, 32)
		for i, x := range blk {
			q := int(math.Round(float64((x - mn) * inv)))
			qs[i] = max(0, min(15, q))
			deq[o+i] = float32(qs[i])*d + mn
		}
		for i := 0; i < 32; i += 2 {
			out = append(out, byte(qs[i]|qs[i+1]<<4))
		}
	}
	return out, deq
}

// dequantKV decodes KV blocks of the given format.
func dequantKV(format string, b []byte) []float32 {
	f := func(o int) float32 {
		return math.Float32frombits(uint32(b[o]) | uint32(b[o+1])<<8 | uint32(b[o+2])<<16 | uint32(b[o+3])<<24)
	}
	var out []float32
	if format == "q8_0" {
		for o := 0; o+36 <= len(b); o += 36 {
			s := f(o)
			for i := 0; i < 32; i++ {
				out = append(out, float32(int8(b[o+4+i]))*s)
			}
		}
		return out
	}
	for o := 0; o+24 <= len(b); o += 24 {
		d, m := f(o), f(o+4)
		for i := 0; i < 16; i++ {
			out = append(out, float32(b[o+8+i]&15)*d+m, float32(b[o+8+i]>>4)*d+m)
		}
	}
	return out
}

// flashPrefillWMMA reports whether d has the FlashPrefillWMMA capability, under which the compiler takes the tiled
// prefill attention kernel for RowsPerSeq rows; without it the same program compiles to the split-KV base kernels.
func flashPrefillWMMA(d backend.GPUDriver) bool {
	w, ok := d.(interface{ FlashPrefillWMMA() bool })
	return ok && w.FlashPrefillWMMA()
}

// requireTreeAttention requires the tree-verification attention kernels, which every GPU platform defines: a driver
// that does not report them loaded is a broken build, not a missing capability.
func requireTreeAttention(t *testing.T, bh *harness.Raw) {
	t.Helper()
	ta, ok := bh.D.(interface{ TreeAttention() bool })
	require.True(t, ok && ta.TreeAttention(), "driver %s does not report its tree attention kernels", bh.D.Name())
}
