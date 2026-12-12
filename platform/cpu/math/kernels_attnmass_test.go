package math

import (
	gomath "math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestAttnBlockMass(t *testing.T) {
	const nHeads, nKV, hd, maxSeq, pos = 2, 1, 4, 16, 5
	cfg := backend.AttnMassConfig{
		SegStart: []int{0, 2, 4, 5}, SegBucket: []int{2, 0, 1, 3}, NBlocks: 2,
		QStart: pos, QEnd: pos + 1, NLast: 1, NSlots: 1, MaxHeads: nHeads, Detail: true,
	}
	q := kaRand(11, nHeads*hd, -1, 1)
	kc := kaRand(12, nKV*maxSeq*hd, -1, 1)
	scale := float32(0.5)

	run := func(cfg backend.AttnMassConfig, state []uint32, slot int) (backend.AttnMassResult, error) {
		img, err := cfg.Encode()
		require.NoError(t, err)
		err = callKernel(t, string(backend.KERNEL_ATTN_BLOCK_MASS), [3]uint32{1, nHeads, 1}, [3]uint32{32, 1, 1},
			f32Ptr(q), f32Ptr(kc), kaBytesPtr(img), u32Ptr(state),
			1, nHeads, nKV, hd, 0, scale, float32(0), 0, slot)
		return cfg.Decode(img, true), err
	}
	state := func() []uint32 {
		s := make([]uint32, 16)
		s[0], s[1], s[13] = pos, maxSeq, 1
		return s
	}

	t.Run("segment mass matches the softmax definition", func(t *testing.T) {
		res, err := run(cfg, state(), 0)
		require.NoError(t, err)
		wantRed := make([]float64, cfg.Buckets())
		for h := 0; h < nHeads; h++ {
			var sc [pos + 1]float64
			mx := gomath.Inf(-1)
			for s := range sc {
				for i := 0; i < hd; i++ {
					sc[s] += float64(q[h*hd+i]) * float64(kc[s*hd+i])
				}
				sc[s] *= float64(scale)
				mx = gomath.Max(mx, sc[s])
			}
			var l float64
			e := make([]float64, cfg.Buckets())
			for s := range sc {
				v := gomath.Exp(sc[s] - mx)
				l += v
				for i := len(cfg.SegStart) - 1; i >= 0; i-- {
					if cfg.SegStart[i] <= s {
						e[cfg.SegBucket[i]] += v
						break
					}
				}
			}
			for b := range e {
				assert.InDelta(t, e[b]/l, res.Detail[cfg.DetailIndex(0, 0, h, b)], 1e-5, "head %d bucket %d", h, b)
				assert.InDelta(t, e[b]/l, res.Detail[cfg.DetailIndex(1, 0, h, b)], 1e-5, "last-row group head %d bucket %d", h, b)
				wantRed[b] += e[b] / l / nHeads
			}
		}
		for b := range wantRed {
			assert.InDelta(t, wantRed[b], res.Reduced[0][b], 1e-5, "reduced bucket %d", b)
		}
		var total float64
		for _, v := range res.Reduced[0] {
			total += float64(v)
		}
		assert.InDelta(t, 1, total, 1e-5)
	})
	t.Run("query outside the counted range adds nothing", func(t *testing.T) {
		c := cfg
		c.QStart, c.QEnd = pos+1, pos+2
		res, err := run(c, state(), 0)
		require.NoError(t, err)
		assert.Equal(t, make([]float32, c.Buckets()), res.Reduced[0])
	})
	t.Run("invalid accumulator header", func(t *testing.T) {
		_, err := run(cfg, state(), 3)
		assert.Error(t, err)
	})
	t.Run("tree tile is rejected", func(t *testing.T) {
		s := state()
		s[14] = 1
		_, err := run(cfg, s, 0)
		assert.Error(t, err)
	})
	// reads the K cache of the pool format: the dequantized cache must give the same masses as the fp32 kernel run on that dequantized cache
	for _, fmtName := range []string{"q8_0", "q4_1"} {
		t.Run("quantized K cache "+fmtName, func(t *testing.T) {
			blkBytes := 36
			if fmtName == "q4_1" {
				blkBytes = 24
			}
			const hdQ = 32
			qq := kaRand(21, nHeads*hdQ, -1, 1)
			kf := kaRand(22, nKV*maxSeq*hdQ, -1, 1)
			kb := make([]byte, nKV*maxSeq*blkBytes)
			deq := make([]float32, len(kf))
			for r := 0; r < nKV*maxSeq; r++ {
				kvQuantBlock(fmtName, kf[r*hdQ:(r+1)*hdQ], kb[r*blkBytes:(r+1)*blkBytes])
				if fmtName == "q4_1" {
					kvDequantQ4_1(kb[r*blkBytes:], deq[r*hdQ:(r+1)*hdQ])
				} else {
					kvDequantQ8_0(kb[r*blkBytes:], deq[r*hdQ:(r+1)*hdQ])
				}
			}
			call := func(name string, kptr any) backend.AttnMassResult {
				img, err := cfg.Encode()
				require.NoError(t, err)
				require.NoError(t, callKernel(t, name, [3]uint32{1, nHeads, 1}, [3]uint32{32, 1, 1},
					f32Ptr(qq), kptr, kaBytesPtr(img), u32Ptr(state()), 1, nHeads, nKV, hdQ, 0, scale, float32(0), 0, 0))
				return cfg.Decode(img, true)
			}
			want := call(string(backend.KERNEL_ATTN_BLOCK_MASS), f32Ptr(deq))
			got := call(string(backend.AttnMassKernel(fmtName)), kaBytesPtr(kb))
			for b := range want.Reduced[0] {
				assert.InDelta(t, want.Reduced[0][b], got.Reduced[0][b], 1e-6, "bucket %d", b)
			}
			assert.Greater(t, want.Reduced[0][0]+want.Reduced[0][1], float32(0))
		})
	}
	t.Run("sink takes denominator mass; weight 0 is skipped without the detail flag", func(t *testing.T) {
		img, err := cfg.Encode()
		require.NoError(t, err)
		base := cfg.Decode(img, true)
		_ = base
		sink := []float32{3, -30}
		img, _ = cfg.Encode()
		require.NoError(t, callKernel(t, string(backend.KERNEL_ATTN_BLOCK_MASS), [3]uint32{1, nHeads, 1}, [3]uint32{32, 1, 1},
			f32Ptr(q), f32Ptr(kc), kaBytesPtr(img), u32Ptr(state()), 1, nHeads, nKV, hd, 0, scale, float32(0), 0, 0, f32Ptr(sink)))
		with := cfg.Decode(img, true)
		img2, _ := cfg.Encode()
		require.NoError(t, callKernel(t, string(backend.KERNEL_ATTN_BLOCK_MASS), [3]uint32{1, nHeads, 1}, [3]uint32{32, 1, 1},
			f32Ptr(q), f32Ptr(kc), kaBytesPtr(img2), u32Ptr(state()), 1, nHeads, nKV, hd, 0, scale, float32(0), 0, 0))
		without := cfg.Decode(img2, true)
		// head 0 has a large sink (logit 3): its row sums to well below 1; head 1 a tiny one (-30): unchanged
		var s0, s1, n1 float64
		for b := 0; b < cfg.Buckets(); b++ {
			s0 += float64(with.Detail[cfg.DetailIndex(0, 0, 0, b)])
			s1 += float64(with.Detail[cfg.DetailIndex(0, 0, 1, b)])
			n1 += float64(without.Detail[cfg.DetailIndex(0, 0, 1, b)])
		}
		assert.Less(t, s0, 0.99)
		assert.InDelta(t, n1, s1, 1e-6)
		assert.InDelta(t, 1, n1, 1e-5)

		// no detail flag: the reduced vector is unchanged, the detail tensor stays empty, a head of weight 0 adds nothing
		c := cfg
		c.Detail = false
		c.Weight = [][]float32{{0.5, 0}}
		img3, err := c.Encode()
		require.NoError(t, err)
		require.NoError(t, callKernel(t, string(backend.KERNEL_ATTN_BLOCK_MASS), [3]uint32{1, nHeads, 1}, [3]uint32{32, 1, 1},
			f32Ptr(q), f32Ptr(kc), kaBytesPtr(img3), u32Ptr(state()), 1, nHeads, nKV, hd, 0, scale, float32(0), 0, 0))
		r3 := c.Decode(img3, true)
		for b := 0; b < c.Buckets(); b++ {
			assert.InDelta(t, 0.5*float64(without.Detail[cfg.DetailIndex(0, 0, 0, b)]), r3.Reduced[0][b], 1e-6)
			assert.Zero(t, r3.Detail[cfg.DetailIndex(0, 0, 0, b)])
		}
	})
	t.Run("accumulator buffer too small", func(t *testing.T) {
		err := callKernel(t, string(backend.KERNEL_ATTN_BLOCK_MASS), [3]uint32{1, nHeads, 1}, [3]uint32{32, 1, 1},
			f32Ptr(q), f32Ptr(kc), f32Ptr(make([]float32, 64)), u32Ptr(state()),
			1, nHeads, nKV, hd, 0, scale, float32(0), 0, 0)
		assert.Error(t, err)
	})
}
