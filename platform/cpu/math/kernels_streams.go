package math

import (
	"fmt"
	stdmath "math"
	"sort"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
)

// The ops of core/engine/program/streams.go: residual streams, the squared ReLU behind a soft bound, the delta product
// and attention over selected tokens. The CPU mirror of rocm/shaders/streams.hip.

func init() {
	regKernel(backend.KERNEL_CLAMPED_SQUARE_RELU, clampedSquareReLU)
	regKernel(backend.KERNEL_STREAM_READ, streamRead)
	regKernel(backend.KERNEL_STREAM_WRITE, streamWrite)
	regKernel(backend.KERNEL_DELTA_PRODUCT, deltaProduct)
	for _, f := range []string{"", "q8_0", "q4_1"} {
		sel, att := backend.TokenSelectKernel(f), backend.FlashAttentionMaskedKernel(f)
		regKernel(sel, func(a *kargs) error { return tokenSelect(a, string(sel), f) })
		regKernel(att, func(a *kargs) error { return flashAttentionMasked(a, string(att), f) })
	}
}

// bufNeed is a buffer of a kernel call: how many elements it has and how many the kernel reads or writes.
type bufNeed struct {
	what       string
	have, want int
}

// needBufs reports the first argument error of a, a non-positive dimension, or the first buffer that is too short.
func needBufs(a *kargs, name string, dims []int, bufs ...bufNeed) error {
	if a.err != nil {
		return a.err
	}
	for _, d := range dims {
		if d <= 0 {
			return fmt.Errorf("cpu %s: non-positive dimension in %v", name, dims)
		}
	}
	for _, b := range bufs {
		if err := attnNeed(name, b.what, b.have, b.want); err != nil {
			return err
		}
	}
	return nil
}

// invRMS is 1 / sqrt(mean(x^2) + eps).
func invRMS(x []float32, eps float32) float32 {
	return float32(1 / stdmath.Sqrt(float64(dotF32(x, x))/float64(len(x))+float64(eps)))
}

// squareReLU is the squared positive part of x behind the soft bound bound*tanh(x/bound).
func squareReLU(x, bound float32) float32 {
	p := max(bound*float32(stdmath.Tanh(float64(x/bound))), 0)
	return p * p
}

// clampedSquareReLU is clamped_square_relu_kernel: squareReLU of n values in place.
func clampedSquareReLU(a *kargs) error {
	x, n, bound := a.f32(0), a.n(1), a.fl(2)
	if err := needBufs(a, backend.KERNEL_CLAMPED_SQUARE_RELU, []int{n}, bufNeed{"x", len(x), n}); err != nil {
		return err
	}
	parallelMACs(n, 16, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x[i] = squareReLU(x[i], bound)
		}
	})
	return nil
}

// streamRead is stream_read_kernel: the RMSNorm of the weighted sum of the streams.
func streamRead(a *kargs) error {
	res, w, norm, out := a.f32(0), a.f32(1), a.f32(2), a.f32(3)
	rows, s, h, eps := a.n(4), a.n(5), a.n(6), a.fl(7)
	if err := needBufs(a, backend.KERNEL_STREAM_READ, []int{rows, s, h}, bufNeed{"streams", len(res), rows * s * h},
		bufNeed{"weights", len(w), s}, bufNeed{"norm", len(norm), h}, bufNeed{"out", len(out), rows * h}); err != nil {
		return err
	}
	parallelMACs(rows, (s+2)*h, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			o := out[r*h : (r+1)*h]
			clear(o)
			for i, v := range w[:s] {
				axpyF32(v, res[(r*s+i)*h:][:h], o)
			}
			inv := invRMS(o, eps)
			for i := range o {
				o[i] *= inv * norm[i]
			}
		}
	})
	return nil
}

// streamWrite is stream_write_kernel: the streams mixed with each other plus the weighted block output.
func streamWrite(a *kargs) error {
	res, mix, w, u := a.f32(0), a.f32(1), a.f32(2), a.f32(3)
	rows, s, h := a.n(4), a.n(5), a.n(6)
	if err := needBufs(a, backend.KERNEL_STREAM_WRITE, []int{rows, s, h}, bufNeed{"streams", len(res), rows * s * h},
		bufNeed{"mix", len(mix), s * s}, bufNeed{"weights", len(w), s}, bufNeed{"block output", len(u), rows * h}); err != nil {
		return err
	}
	parallelMACs(rows, s*(s+1)*h, func(lo, hi int) {
		old := make([]float32, s*h)
		for r := lo; r < hi; r++ {
			x := res[r*s*h : (r+1)*s*h]
			copy(old, x)
			clear(x)
			for i := 0; i < s; i++ {
				o := x[i*h : (i+1)*h]
				for j := 0; j < s; j++ {
					axpyF32(mix[i*s+j], old[j*h:(j+1)*h], o)
				}
				axpyF32(w[i], u[r*h:(r+1)*h], o)
			}
		}
	})
	return nil
}

// unitInto writes src scaled to unit length (x / sqrt(sum(x^2) + 1e-6)) to dst.
func unitInto(dst, src []float32) {
	inv := float32(1 / stdmath.Sqrt(float64(dotF32(src, src))+1e-6))
	for i, v := range src {
		dst[i] = v * inv
	}
}

// deltaProduct is delta_product_kernel: per head and row the state decays once, takes the delta-rule updates and is
// read by the query. A padding row (negative position) gives zeros and leaves the state alone, a repeated one repeats
// the output of the row before it.
func deltaProduct(a *kargs) error {
	const key, value = program.DELTA_PRODUCT_KEY, program.DELTA_PRODUCT_VALUE
	state, mixed, ctrl := a.f32(0), a.f32(1), a.f32(2)
	bias, scale, norm, out, seqPos := a.f32(3), a.f32(4), a.f32(5), a.f32(6), a.i32(7)
	t, seqs, heads, updates, decayMin, eps := a.n(8), a.n(9), a.n(10), a.n(11), a.fl(12), a.fl(13)
	d := program.DeltaProduct{Heads: heads, Updates: updates}
	rows, mixedDim, ctrlDim := seqs*t, d.MixedDim(), d.ControlDim()
	if err := needBufs(a, backend.KERNEL_DELTA_PRODUCT, []int{t, seqs, heads, updates}, bufNeed{"state", len(state), seqs * d.StateFloats()},
		bufNeed{"mixed", len(mixed), rows * mixedDim}, bufNeed{"control", len(ctrl), rows * ctrlDim}, bufNeed{"decay bias", len(bias), heads},
		bufNeed{"decay scale", len(scale), heads}, bufNeed{"norm", len(norm), heads * value}, bufNeed{"out", len(out), rows * heads * value},
		bufNeed{"seqPos", len(seqPos), rows}); err != nil {
		return err
	}
	parallelMACs(seqs*heads, t*(2*updates+1)*key*value, func(lo, hi int) {
		k, delta := make([]float32, key), make([]float32, value)
		for b := lo; b < hi; b++ {
			seq, h := b/heads, b%heads
			s := state[b*key*value : (b+1)*key*value]
			for i := 0; i < t; i++ {
				row := seq*t + i
				o := out[(row*heads+h)*value:][:value]
				clear(o)
				if seqPos[row] < 0 {
					continue
				}
				if i > 0 && seqPos[row] == seqPos[row-1] {
					copy(o, out[((row-1)*heads+h)*value:][:value])
					continue
				}
				m, c := mixed[row*mixedDim:(row+1)*mixedDim], ctrl[row*ctrlDim:(row+1)*ctrlDim]
				logDecay := float32(stdmath.Log1p(stdmath.Exp(float64(c[h]+bias[h])))) * scale[h]
				if decayMin < 0 {
					logDecay = min(max(logDecay, decayMin), 0)
				}
				decay := float32(stdmath.Exp(float64(logDecay)))
				for j := range s {
					s[j] *= decay
				}
				for u := 0; u < updates; u++ {
					unitInto(k, m[(heads*(1+u)+h)*key:][:key])
					clear(delta)
					for j, v := range k {
						axpyF32(v, s[j*value:(j+1)*value], delta)
					}
					beta := sigmoid32(c[heads*(1+u)+h])
					for j, v := range m[heads*(1+updates)*key+(heads*u+h)*value:][:value] {
						delta[j] = (v - delta[j]) * beta
					}
					for j, v := range k {
						axpyF32(v, delta, s[j*value:(j+1)*value])
					}
				}
				unitInto(k, m[h*key:][:key])
				for j, v := range k {
					axpyF32(v, s[j*value:(j+1)*value], o)
				}
				for j, g := range c[heads*(1+updates)+h*value:][:value] {
					o[j] *= g * sigmoid32(g) / float32(stdmath.Sqrt(key))
				}
				inv := invRMS(o, eps)
				for j := range o {
					o[j] *= inv * norm[h*value+j]
				}
			}
		}
	})
	return nil
}

// kvSeqBase is the float offset of sequence b in the KV pool: state[12] floats a sequence or, when that is 0, whole.
func kvSeqBase(a *kargs, stateArg, b, whole int) int {
	if perSeq := attnState(a, stateArg, 12); perSeq > 0 {
		return b * perSeq
	}
	return b * whole
}

// tokenSelect is token_select_kernel: marks, per row, the topK visible tokens with the largest weighted sum of
// relu(<q_h, key>), the first ones on ties; every visible token while there are no more than topK. The keys are the
// K plane of an index layer of the KV pool: one head of d floats per position, fp32 or quantized.
func tokenSelect(a *kargs, name, quant string) error {
	q, w, scores, mask, seqPos := a.f32(0), a.f32(1), a.f32(3), a.u32(4), a.i32(6)
	first, rows, heads, d, topK, slots := a.n(7), a.n(8), a.n(9), a.n(10), a.n(11), a.n(12)
	T, words, end := max(attnState(a, 5, 13), 1), program.TokenMaskWords(slots), first+rows
	keys := newQSAPlane(a, 2, quant, d)
	if err := needBufs(a, name, []int{rows, heads, d, topK, slots}, bufNeed{"q", len(q), end * heads * d}, bufNeed{"head weights", len(w), end * heads},
		bufNeed{"index keys", keys.floats(), kvSeqBase(a, 5, (end-1)/T, slots*d) + slots*d}, bufNeed{"seqPos", len(seqPos), end},
		bufNeed{"scores", len(scores), rows * slots}, bufNeed{"mask", len(mask), end * words}); err != nil {
		return err
	}
	if quant != "" && d%32 != 0 {
		return fmt.Errorf("cpu %s: keys of %d dims in a quantized pool", name, d)
	}
	parallelMACs(rows, heads*d*slots, func(lo, hi int) {
		all, key := make([]int, slots), make([]float32, d)
		for i := lo; i < hi; i++ {
			r := first + i
			m := mask[r*words : (r+1)*words]
			clear(m)
			n := min(max(int(seqPos[r])+1, 0), slots)
			sc, order := scores[i*slots:][:n], all[:n]
			for p := range order {
				order[p] = p
			}
			if n > topK {
				base := kvSeqBase(a, 5, r/T, slots*d)
				for p := range sc {
					keys.read(base+p*d, key)
					sc[p] = 0
					for h := 0; h < heads; h++ {
						sc[p] += max(dotF32(key, q[(r*heads+h)*d:][:d]), 0) * w[r*heads+h]
					}
				}
				sort.SliceStable(order, func(i, j int) bool { return sc[order[i]] > sc[order[j]] })
				order = order[:topK]
			}
			for _, p := range order {
				m[p/32] |= 1 << (p % 32)
			}
		}
	})
	return nil
}

// flashAttentionMasked is flash_attention_masked_kernel and, for a quantized KV pool, its _q8_0 / _q4_1 forms: softmax
// attention of every query head over the positions the row's mask marks, up to the row's own; a padding row gives zeros.
func flashAttentionMasked(a *kargs, name, quant string) error {
	q, mask, out, seqPos := a.f32(0), a.u32(3), a.f32(4), a.i32(6)
	rows, heads, kv, d, slots, scale := a.n(7), a.n(8), a.n(9), a.n(10), a.n(11), a.fl(12)
	T, words := max(attnState(a, 5, 13), 1), program.TokenMaskWords(slots)
	if err := needBufs(a, name, []int{rows, heads, kv, d, slots}, bufNeed{"q", len(q), rows * heads * d}, bufNeed{"mask", len(mask), rows * words},
		bufNeed{"out", len(out), rows * heads * d}, bufNeed{"seqPos", len(seqPos), rows}); err != nil {
		return err
	}
	rd, err := newKVRows(a, quant, d)
	if err != nil {
		return err
	}
	if err := kvExtent(name, rd, kvSeqBase(a, 5, (rows-1)/T, kv*slots*d)+kv*slots*d); err != nil {
		return err
	}
	perKV := max(heads/kv, 1)
	parallelMACs(rows*heads, slots*d, func(lo, hi int) {
		pos, score := make([]int, 0, slots), make([]float32, 0, slots)
		k, v, buf := make([][]float32, 1), make([][]float32, 1), make([]float32, rd.scratch())
		for g := lo; g < hi; g++ {
			r, h := g/heads, g%heads
			o := out[g*d : (g+1)*d]
			clear(o)
			n := min(int(seqPos[r])+1, slots)
			base := kvSeqBase(a, 5, r/T, kv*slots*d) + h/perKV*slots*d
			pos, score = pos[:0], score[:0]
			top := float32(stdmath.Inf(-1))
			for i := 0; i < n; i++ {
				if mask[r*words+i/32]>>(i%32)&1 == 0 {
					continue
				}
				pos = append(pos, i)
				rd.tile(base, pos[len(pos)-1:], k, v, buf)
				s := dotF32(q[g*d:(g+1)*d], k[0]) * scale
				score, top = append(score, s), max(top, s)
			}
			var sum float32
			for j, s := range score {
				score[j] = float32(stdmath.Exp(float64(s - top)))
				sum += score[j]
			}
			for j := range pos {
				rd.tile(base, pos[j:j+1], k, v, buf)
				axpyF32(score[j]/sum, v[0], o)
			}
		}
	})
	return nil
}
