package math

import (
	"fmt"
	stdmath "math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// The CPU platform's device sampler (backend.RoundSampler): the Go twin of
// sampler_round_kernel in platform/rocm/shaders/sampler.hip (the reference for the
// algorithm, the argument layout and the counter-based RNG; see there for the
// semantics). One work item per sequence over the worker pool.

func init() {
	regKernel(backend.KERNEL_SAMPLER_ROUND, samplerRound)
}

var _ backend.RoundSampler = (*MathEngine)(nil)

// SampleRound runs the sampler over a.Rows sequences.
func (e *MathEngine) SampleRound(ctx backend.DriverContext, a backend.SampleRoundArgs) error {
	if a.Rows < 1 {
		return nil
	}
	if a.K < 1 || a.K > backend.SamplerMaxCandidates || a.Tile < 1 || a.Tile > backend.SamplerMaxTile {
		return fmt.Errorf("sampler_round: K=%d (max %d), tile=%d (max %d)", a.K, backend.SamplerMaxCandidates, a.Tile, backend.SamplerMaxTile)
	}
	return e.DispatchKernel(ctx, backend.KERNEL_SAMPLER_ROUND, [3]uint32{intconv.To[uint32](a.Rows), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{a.TopV, a.TopI, a.Meta, a.Tree, a.Hist, a.GramScores, a.GramIdx, a.Out},
		[]any{int32(a.Tile), int32(a.K), intconv.To[int32](a.HistCap), intconv.To[int32](a.GramWidth), intconv.Wrap[uint32](a.Seed), uint32(a.Seed >> 32)})
}

const (
	smpLim = float32(-3.0e38)
	smpNeg = float32(-3.4028234e38)
)

func smpMix(z uint64) uint64 {
	z += 0x9E3779B97F4A7C15
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

// SamplerUniform is the sampler's counter-based random number: a uniform in [0,1) with
// 24 bits that depends only on (seed, key, pos, draw). Exported for the tests and for
// callers that need the same stream on the host (none in the decode path).
func SamplerUniform(seed uint64, key, pos, draw int32) float32 {
	z := smpMix(seed ^ (uint64(intconv.Wrap[uint32](key))<<32 | uint64(intconv.Wrap[uint32](pos))))
	z = smpMix(z + uint64(intconv.Wrap[uint32](draw))*0xD1B54A32D192ED03)
	return float32(uint32(z>>40)) * 5.9604644775390625e-8
}

// smpScratch is one worker's per-sequence state.
type smpScratch struct {
	l   [backend.SamplerMaxCandidates]float32
	sl  [backend.SamplerMaxCandidates]float32
	sid [backend.SamplerMaxCandidates]int32
	p   [backend.SamplerMaxCandidates]float32
}

// prepare fills l with the candidates' logits after penalties (and temperature when
// doTemp); smpNeg marks unused entries.
func (s *smpScratch) prepare(topV []float32, topI []int32, row, K int, hist, path []int32, rep, freq, pres, temp float32, doTemp bool) {
	for c := 0; c < backend.SamplerMaxCandidates; c++ {
		v := smpNeg
		if c < K {
			id, x := topI[row*K+c], topV[row*K+c]
			if id >= 0 && x == x && x > smpLim {
				v = x
				if rep > 1.0 || freq != 0 || pres != 0 {
					cnt := 0
					for _, h := range hist {
						if h == id {
							cnt++
						}
					}
					for _, h := range path {
						if h == id {
							cnt++
						}
					}
					if cnt > 0 {
						if rep > 1.0 {
							if v > 0 {
								v = v / rep
							} else {
								v = v * rep
							}
						}
						if freq != 0 || pres != 0 {
							v = v - (float32(float32(cnt)*freq) + pres)
						}
					}
				}
				if doTemp && temp != 1.0 {
					v = v * (float32(1.0) / temp)
				}
			}
		}
		s.l[c] = v
	}
}

// argmax returns the candidate position of the largest logit (first on ties), or -1.
func (s *smpScratch) argmax() int {
	best := -1
	var bv float32
	for c := 0; c < backend.SamplerMaxCandidates; c++ {
		if s.l[c] > smpLim && (best < 0 || s.l[c] > bv) {
			best, bv = c, s.l[c]
		}
	}
	return best
}

func samplerRound(a *kargs) error {
	topV, topI, meta, tree, hist := a.f32(0), a.i32(1), a.i32(2), a.i32(3), a.i32(4)
	gScores, gIdx, out := a.f32(5), a.i32(6), a.i32(7)
	T, K, histCap, gWidth := a.n(8), a.n(9), a.n(10), a.n(11)
	seed := uint64(a.un(12)) | uint64(a.un(13))<<32
	if a.err != nil {
		return a.err
	}
	rows := int(a.kc.Grid[0])
	ostride := backend.SamplerOutStride(T)
	if len(out) < rows*ostride || len(tree) < rows*2*T || len(topV) < rows*T*K || len(topI) < rows*T*K {
		return fmt.Errorf("sampler_round: buffers too small for %d rows (tile %d, K %d)", rows, T, K)
	}
	parallelFor(rows, 1, func(lo, hi int) {
		var s smpScratch
		for r := lo; r < hi; r++ {
			samplerSeq(&s, r, topV, topI, meta[r*backend.SamplerMetaInts:(r+1)*backend.SamplerMetaInts],
				tree[r*2*T:(r+1)*2*T], hist, gScores, gIdx, out[r*ostride:(r+1)*ostride], T, K, histCap, gWidth, seed)
		}
	})
	return nil
}

func samplerSeq(s *smpScratch, seq int, topV []float32, topI []int32, mt, tree, hist []int32, gScores []float32, gIdx []int32, o []int32, T, K, histCap, gWidth int, seed uint64) {
	f := func(i int) float32 { return stdmath.Float32frombits(intconv.Wrap[uint32](mt[i])) }
	flags, topK := mt[backend.SamplerMetaFlags], int(mt[backend.SamplerMetaTopK])
	histLen := min(int(mt[backend.SamplerMetaHistLen]), histCap)
	nNodes := min(int(mt[backend.SamplerMetaNodes]), min(T-1, backend.SamplerMaxTile-1))
	pos, key := mt[backend.SamplerMetaPos], mt[backend.SamplerMetaKey]
	temp, topP, minP := f(backend.SamplerMetaTemp), f(backend.SamplerMetaTopP), f(backend.SamplerMetaMinP)
	rep, freq, pres := f(backend.SamplerMetaRep), f(backend.SamplerMetaFreq), f(backend.SamplerMetaPres)
	trTok, trPar := tree[:T], tree[T:2*T]
	var hs []int32
	if histCap > 0 && len(hist) >= (seq+1)*histCap {
		hs = hist[seq*histCap : seq*histCap+histLen]
	}

	if flags&backend.SamplerFlagSkip != 0 {
		o[0], o[1] = 0, 0
		return
	}
	if flags&backend.SamplerFlagGrammar != 0 {
		best, have := int32(0), false
		var bv float32
		for i := 0; i < gWidth; i++ {
			id := gIdx[seq*gWidth+i]
			if id < 0 {
				continue
			}
			if v := gScores[seq*gWidth+i]; !have || v > bv {
				best, bv, have = id, v, true
			}
		}
		o[0], o[1], o[2] = 0, 1, best
		for k := 0; k < T; k++ {
			o[2+T+k], o[2+2*T+k] = 0, best
		}
		return
	}

	if temp <= 0 {
		var choice [backend.SamplerMaxTile + 1]int32
		for slot := 0; slot <= nNodes; slot++ {
			s.prepare(topV, topI, seq*T+slot, K, hs, nil, rep, freq, pres, 1, false)
			if c := s.argmax(); c >= 0 {
				choice[slot] = topI[(seq*T+slot)*K+c]
			}
		}
		slot, nAcc := 0, 0
		var bonus int32
		for {
			want := choice[slot] // #nosec G602 -- slot is a node of the tree, choice has an entry for every node
			next := -1
			for i := 0; i < nNodes; i++ {
				if int(trPar[i]) == slot && trTok[i] == want {
					next = i
					break
				}
			}
			if next < 0 || nAcc >= backend.SamplerMaxTile-1 {
				bonus = want
				break
			}
			o[2+nAcc], o[2+T+nAcc] = trTok[next], int32(next)
			nAcc++
			slot = next + 1
		}
		o[0], o[1] = int32(nAcc), int32(nAcc+1)
		o[2+nAcc] = bonus
		for k := 0; k < T; k++ {
			o[2+2*T+k] = choice[min(k, nNodes)]
		}
		return
	}

	var path, acc [backend.SamplerMaxTile]int32
	slot, nAcc, draw := 0, 0, int32(0)
	var bonus int32
	for {
		s.prepare(topV, topI, seq*T+slot, K, hs, path[:nAcc], rep, freq, pres, temp, true)
		// rank by logit (ties: earlier candidate first)
		cnt := 0
		for c := 0; c < backend.SamplerMaxCandidates; c++ {
			v := s.l[c]
			if v <= smpLim {
				continue
			}
			r := 0
			for j := 0; j < backend.SamplerMaxCandidates; j++ {
				if w := s.l[j]; w > smpLim && (w > v || (w == v && j < c)) {
					r++
				}
			}
			s.sl[r], s.sid[r] = v, topI[(seq*T+slot)*K+c]
			cnt++
		}
		m := cnt
		if topK > 0 && topK < m {
			m = topK
		}
		if m > 0 {
			var sum float32
			for i := 0; i < m; i++ {
				s.p[i] = float32(stdmath.Exp(float64(s.sl[i] - s.sl[0])))
				sum += s.p[i]
			}
			inv := float32(1) / float32(m)
			if sum > 0 {
				inv = 1 / sum
			}
			for i := 0; i < m; i++ {
				s.p[i] *= inv
			}
			cut := m
			if minP > 0 {
				thr := minP * s.p[0]
				for i := 1; i < m; i++ {
					if s.p[i] < thr {
						cut = i
						break
					}
				}
			}
			useP := topP > 0 && topP < 1
			if useP {
				var cum float32
				lim := cut
				for i := 0; i < lim; i++ {
					cum += s.p[i]
					if cum >= topP {
						cut = i + 1
						break
					}
				}
			}
			if cut < m || useP {
				var sp float32
				for i := 0; i < cut; i++ {
					sp += s.p[i]
				}
				if sp > 0 {
					inv2 := 1 / sp
					if inv2 != 1 {
						for i := 0; i < cut; i++ {
							s.p[i] *= inv2
						}
					}
				}
			}
			m = cut
		}
		var tot float32
		for i := 0; i < m; i++ {
			tot += s.p[i]
		}
		picked := -1
		for i := 0; i < nNodes && picked < 0; i++ {
			if int(trPar[i]) != slot {
				continue
			}
			x := trTok[i]
			var px float32
			for j := 0; j < m; j++ {
				if s.sid[j] == x {
					px = s.p[j]
				}
			}
			u := SamplerUniform(seed, key, pos, draw)
			draw++
			if tot > 0 && u < px/tot {
				picked = i
				break
			}
			for j := 0; j < m; j++ {
				if s.sid[j] == x {
					tot -= s.p[j]
					s.p[j] = 0
				}
			}
		}
		if picked < 0 {
			switch {
			case m == 0:
				bonus = 0
			case tot <= 0:
				bonus = s.sid[0]
			default:
				target := SamplerUniform(seed, key, pos, draw) * tot
				draw++
				var cum float32
				last := s.sid[0]
				found := false
				for j := 0; j < m; j++ {
					if s.p[j] <= 0 {
						continue
					}
					last = s.sid[j]
					cum += s.p[j]
					if target <= cum {
						bonus, found = s.sid[j], true
						break
					}
				}
				if !found {
					bonus = last
				}
			}
			break
		}
		acc[nAcc], path[nAcc] = int32(picked), trTok[picked]
		slot, nAcc = picked+1, nAcc+1
		if nAcc >= backend.SamplerMaxTile-1 {
			break
		}
	}
	o[0], o[1] = int32(nAcc), int32(nAcc+1)
	for k := 0; k < T; k++ {
		o[2+k], o[2+T+k] = 0, 0
	}
	for k := 0; k < nAcc; k++ {
		o[2+k], o[2+T+k] = path[k], acc[k]
	}
	o[2+nAcc] = bonus
	for k := 0; k < T; k++ {
		o[2+2*T+k] = o[2+min(k, nAcc)]
	}
}
