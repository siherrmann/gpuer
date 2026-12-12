package agg

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// zipfStream returns n keys drawn from a Zipf distribution over [1, universe].
func zipfStream(seed int64, n int, universe uint64) []uint64 {
	r := rand.New(rand.NewSource(seed))
	z := rand.NewZipf(r, 1.2, 1, universe-1)
	out := make([]uint64, n)
	for i := range out {
		out[i] = z.Uint64() + 1
	}
	return out
}

// exactCounts is the oracle the sketches are measured against.
func exactCounts(keys []uint64) map[uint64]uint64 {
	m := map[uint64]uint64{}
	for _, k := range keys {
		m[k]++
	}
	return m
}

func TestTopK_k(t *testing.T) {
	t.Run("keeps a configured counter count", func(t *testing.T) {
		assert.Equal(t, 8, TopK{K: 8}.k())
	})

	t.Run("is at least one", func(t *testing.T) {
		assert.Equal(t, 1, TopK{}.k())
		assert.Equal(t, 1, TopK{K: -5}.k())
	})
}

func TestTopK_kb(t *testing.T) {
	t.Run("is four bytes only when asked for four", func(t *testing.T) {
		assert.Equal(t, 4, TopK{KeyBytes: 4}.kb())
	})

	t.Run("defaults to eight bytes", func(t *testing.T) {
		assert.Equal(t, 8, TopK{}.kb())
		assert.Equal(t, 8, TopK{KeyBytes: 2}.kb())
	})
}

func TestTopK_cb(t *testing.T) {
	t.Run("keeps a configured count width", func(t *testing.T) {
		assert.Equal(t, 2, TopK{CountBytes: 2}.cb())
	})

	t.Run("defaults to four bytes", func(t *testing.T) {
		assert.Equal(t, 4, TopK{}.cb())
	})
}

func TestTopK_Identity(t *testing.T) {
	t.Run("has no counters and no error", func(t *testing.T) {
		id := TopK{K: 4}.Identity()
		assert.Empty(t, id.E)
		assert.Zero(t, id.D)
	})

	t.Run("owns its memory", func(t *testing.T) {
		tk := TopK{K: 4}
		a, b := tk.Identity(), tk.Identity()
		tk.Add(&a, 1, 1)
		assert.Empty(t, b.E)
	})
}

func TestTopK_Clone(t *testing.T) {
	t.Run("copies the counters and the error", func(t *testing.T) {
		s := Heavy{D: 3, E: []Entry{{1, 5}}}
		assert.Equal(t, s, TopK{K: 4}.Clone(s))
	})

	t.Run("does not share the counter slice", func(t *testing.T) {
		tk := TopK{K: 4}
		s := Heavy{E: []Entry{{1, 5}}}
		c := tk.Clone(s)
		c.E[0].Count = 99
		assert.Equal(t, uint64(5), s.E[0].Count)
	})

	t.Run("gives an independent state", func(t *testing.T) {
		assertCloneIndependent(t, fxTopK(8))
	})
}

func TestTopK_Merge(t *testing.T) {
	t.Run("sums the counters of a shared key", func(t *testing.T) {
		tk := TopK{K: 4}
		dst := Heavy{E: []Entry{{1, 2}}}
		tk.Merge(&dst, Heavy{E: []Entry{{1, 3}, {2, 1}}})
		assert.Equal(t, []Entry{{1, 5}, {2, 1}}, dst.E)
		assert.Zero(t, dst.D)
	})

	t.Run("keeps the counters in canonical order", func(t *testing.T) {
		tk := TopK{K: 4}
		dst := tk.Identity()
		tk.Merge(&dst, Heavy{E: []Entry{{9, 1}, {3, 7}, {4, 7}}})
		assert.Equal(t, []Entry{{3, 7}, {4, 7}, {9, 1}}, dst.E)
	})

	t.Run("subtracts the K+1-th count and records it as the error", func(t *testing.T) {
		tk := TopK{K: 2}
		dst := tk.Identity()
		tk.Merge(&dst, Heavy{E: []Entry{{1, 10}, {2, 7}, {3, 3}}})
		assert.Equal(t, []Entry{{1, 7}, {2, 4}}, dst.E)
		assert.Equal(t, uint64(3), dst.D)
	})

	t.Run("adds the errors of both sides", func(t *testing.T) {
		tk := TopK{K: 4}
		dst := Heavy{D: 2, E: []Entry{{1, 1}}}
		tk.Merge(&dst, Heavy{D: 5, E: []Entry{{2, 1}}})
		assert.Equal(t, uint64(7), dst.D)
	})

	t.Run("obeys the monoid laws while at most K keys are present", func(t *testing.T) {
		assertMonoidLaws(t, fxTopK(8))
		assertMergeKeepsSrc(t, fxTopK(8))
	})

	t.Run("stays commutative and within K beyond K distinct keys", func(t *testing.T) {
		f := fxTopK(100)
		r := rand.New(rand.NewSource(3))
		for i := 0; i < 500; i++ {
			x, y := f.state(r, 5+r.Intn(30)), f.state(r, 5+r.Intn(30))
			require.True(t, f.eq(f.merged(x, y), f.merged(y, x)), "not commutative beyond K")
			require.LessOrEqual(t, len(f.merged(x, y).E), 8, "more than K counters")
		}
	})
}

func TestTopK_Add(t *testing.T) {
	t.Run("counts the occurrences of a key", func(t *testing.T) {
		tk := TopK{K: 4}
		s := tk.Identity()
		tk.Add(&s, 7, 3)
		tk.Add(&s, 7, 2)
		assert.Equal(t, []Entry{{7, 5}}, s.E)
	})

	t.Run("ignores a weight of zero", func(t *testing.T) {
		tk := TopK{K: 4}
		s := tk.Identity()
		tk.Add(&s, 7, 0)
		assert.Empty(t, s.E)
	})

	t.Run("masks the key to the encoded key width", func(t *testing.T) {
		tk := TopK{K: 4, KeyBytes: 4}
		s := tk.Identity()
		tk.Add(&s, 1<<40|7, 1)
		assert.Equal(t, []Entry{{7, 1}}, s.E)
	})
}

func TestTopK_Lower(t *testing.T) {
	tk := TopK{K: 4}
	h := Heavy{D: 3, E: []Entry{{1, 5}}}

	t.Run("is the stored counter of a tracked key", func(t *testing.T) {
		assert.Equal(t, uint64(5), tk.Lower(h, 1))
	})

	t.Run("is zero for a key that is not tracked", func(t *testing.T) {
		assert.Zero(t, tk.Lower(h, 2))
	})
}

func TestTopK_Upper(t *testing.T) {
	tk := TopK{K: 4}
	h := Heavy{D: 3, E: []Entry{{1, 5}}}

	t.Run("is the lower bound plus the error", func(t *testing.T) {
		assert.Equal(t, uint64(8), tk.Upper(h, 1))
	})

	t.Run("is the error alone for an untracked key", func(t *testing.T) {
		assert.Equal(t, uint64(3), tk.Upper(h, 2))
	})

	t.Run("brackets the true weight and keeps D within N/(K+1)", func(t *testing.T) {
		keys := zipfStream(11, 200000, 5000)
		truth := exactCounts(keys)
		n := uint64(len(keys))
		for _, k := range []int{8, 16, 64} {
			tk := TopK{K: k, KeyBytes: 4, CountBytes: 4}
			r := rand.New(rand.NewSource(int64(k)))
			parts := make([]Heavy, 12)
			for i := range parts {
				parts[i] = tk.Identity()
			}
			for _, key := range keys {
				tk.Add(&parts[r.Intn(len(parts))], key, 1)
			}
			for len(parts) > 1 { // a random merge tree
				i, j := r.Intn(len(parts)), r.Intn(len(parts))
				if i == j {
					continue
				}
				tk.Merge(&parts[i], parts[j])
				parts = append(parts[:j], parts[j+1:]...)
			}
			h := parts[0]
			require.LessOrEqualf(t, h.D*uint64(k+1), n, "K=%d: D exceeds N/(K+1)", k)
			for key, f := range truth {
				lo, up := tk.Lower(h, key), tk.Upper(h, key)
				require.LessOrEqualf(t, lo, f, "K=%d key %d: lower bound above the truth", k, key)
				require.LessOrEqualf(t, f, up, "K=%d key %d: upper bound below the truth", k, key)
				if f > n/uint64(k+1) {
					require.NotZerof(t, lo, "K=%d: heavy key %d missing", k, key)
				}
			}
		}
	})
}

func TestTopK_Width(t *testing.T) {
	t.Run("is the error plus K key-count pairs", func(t *testing.T) {
		assert.Equal(t, 4+8*(4+4), TopK{K: 8, KeyBytes: 4, CountBytes: 4}.Width())
		assert.Equal(t, 2+8*(4+2), TopK{K: 8, KeyBytes: 4, CountBytes: 2}.Width())
	})
}

func TestTopK_Version(t *testing.T) {
	t.Run("is one", func(t *testing.T) {
		assert.Equal(t, uint8(1), TopK{}.Version())
	})
}

func TestTopK_Spec(t *testing.T) {
	t.Run("carries K and both encoded widths", func(t *testing.T) {
		assert.Equal(t, []byte{idTopK, 1, 8, 4, 4}, TopK{K: 8, KeyBytes: 4, CountBytes: 4}.Spec())
	})
}

func TestTopK_Put(t *testing.T) {
	tk := TopK{K: 2, KeyBytes: 4, CountBytes: 2}

	t.Run("writes the error and then the counters in canonical order", func(t *testing.T) {
		got := tk.Put(nil, Heavy{D: 1, E: []Entry{{5, 2}, {9, 7}}})
		require.Len(t, got, tk.Width())
		assert.Equal(t, uint64(1), getU(got, 2))
		assert.Equal(t, uint64(9), getU(got[2:], 4))
		assert.Equal(t, uint64(7), getU(got[6:], 2))
	})

	t.Run("zero-fills the unused slots", func(t *testing.T) {
		got := tk.Put(nil, Heavy{E: []Entry{{5, 2}}})
		assert.Equal(t, make([]byte, 6), got[8:])
	})

	t.Run("panics on more than K counters", func(t *testing.T) {
		assert.PanicsWithValue(t, "agg: TopK has more than K entries", func() {
			tk.Put(nil, Heavy{E: []Entry{{1, 3}, {2, 2}, {3, 1}}})
		})
	})

	t.Run("appends exactly Width bytes", func(t *testing.T) {
		assertPutWidth(t, fxTopK(8))
	})
}

func TestTopK_Get(t *testing.T) {
	tk := TopK{K: 2, KeyBytes: 4, CountBytes: 2}

	t.Run("reads the counters back", func(t *testing.T) {
		s := Heavy{D: 1, E: []Entry{{9, 7}, {5, 2}}}
		got, n, err := tk.Get(tk.Put(nil, s))
		require.NoError(t, err)
		assert.Equal(t, s.E, got.E)
		assert.Equal(t, uint64(1), got.D)
		assert.Equal(t, tk.Width(), n)
	})

	t.Run("reports ErrShort below the width", func(t *testing.T) {
		_, _, err := tk.Get(make([]byte, tk.Width()-1))
		assert.ErrorIs(t, err, ErrShort)
	})

	t.Run("reports ErrCorrupt for a key in a zero-count slot", func(t *testing.T) {
		b := tk.Put(nil, Heavy{E: []Entry{{9, 7}}})
		b[8] = 3 // key of the unused slot
		_, _, err := tk.Get(b)
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("reports ErrCorrupt for counters out of canonical order", func(t *testing.T) {
		b := tk.Put(nil, Heavy{E: []Entry{{9, 7}, {5, 2}}})
		b[12], b[13] = 0xff, 0xff // the second slot now counts more than the first
		_, _, err := tk.Get(b)
		assert.ErrorIs(t, err, ErrCorrupt)
	})

	t.Run("round trips what Put wrote", func(t *testing.T) {
		assertGetRoundTrip(t, fxTopK(8))
	})

	t.Run("decodes arbitrary bytes without panicking", func(t *testing.T) {
		assertRandomBytesDecode(t, fxTopK(8))
	})
}
