package chunkstore

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// randToks draws n token ids out of a realistic vocabulary.
func randToks(r *rand.Rand, n int) []int32 {
	t := make([]int32, n)
	for i := range t {
		t[i] = int32(r.Intn(50000))
	}
	return t
}

// chunkKeys is the set of free-chunk keys a token stream splits into.
func chunkKeys(toks []int32, fp Fingerprint, forced []int) map[ChunkKey]bool {
	m := map[ChunkKey]bool{}
	for _, s := range Split(toks, DefaultCDC, forced) {
		m[FreeKey(fp, toks[s[0]:s[1]])] = true
	}
	return m
}

func TestSplitmix(t *testing.T) {
	t.Run("is stable for a value", func(t *testing.T) {
		assert.Equal(t, splitmix(42), splitmix(42))
	})

	t.Run("neighbouring values land far apart", func(t *testing.T) {
		// The boundary decision reads the top 32 bits, so neighbouring token
		// ids must not produce neighbouring hashes.
		seen := map[uint64]bool{}
		for x := uint64(0); x < 64; x++ {
			seen[splitmix(x)>>58] = true
		}
		assert.Greater(t, len(seen), 30)
	})

	t.Run("zero is not a fixed point", func(t *testing.T) {
		assert.NotZero(t, splitmix(0))
	})
}

func TestGear(t *testing.T) {
	t.Run("is stable for a token", func(t *testing.T) {
		assert.Equal(t, gear(7), gear(7))
	})

	t.Run("two tokens hash differently", func(t *testing.T) {
		assert.NotEqual(t, gear(7), gear(8))
	})

	t.Run("a negative token id is a token id", func(t *testing.T) {
		assert.NotEqual(t, gear(-1), gear(1))
		assert.NotZero(t, gear(-1))
	})

	t.Run("the top bits spread over the token space", func(t *testing.T) {
		seen := map[uint64]bool{}
		for tok := int32(0); tok < 256; tok++ {
			seen[gear(tok)>>56] = true
		}
		assert.Greater(t, len(seen), 100)
	})
}

func TestChunkBoundaries(t *testing.T) {
	t.Run("covers the whole stream without a gap", func(t *testing.T) {
		toks := randToks(rand.New(rand.NewSource(1)), 200000)
		ends := ChunkBoundaries(toks, DefaultCDC, nil)
		require.NotEmpty(t, ends)
		prev := 0
		for i, e := range ends {
			require.Greaterf(t, e, prev, "boundary %d", i)
			prev = e
		}
		assert.Equal(t, len(toks), ends[len(ends)-1])
	})

	t.Run("the chunk sizes stay inside the limits", func(t *testing.T) {
		toks := randToks(rand.New(rand.NewSource(1)), 200000)
		sp := Split(toks, DefaultCDC, nil)
		sum := 0
		for i, s := range sp {
			l := s[1] - s[0]
			require.LessOrEqualf(t, l, DefaultCDC.Max, "chunk %d", i)
			if i < len(sp)-1 {
				require.GreaterOrEqualf(t, l, DefaultCDC.Min, "chunk %d", i)
			}
			sum += l
		}
		avg := float64(sum) / float64(len(sp))
		assert.InDeltaf(t, 512, avg, 140, "average chunk %.0f tokens, want about the target", avg)
	})

	t.Run("an edit invalidates only the chunks around it", func(t *testing.T) {
		r := rand.New(rand.NewSource(2))
		fp := NewFingerprint("t").Sum()
		toks := randToks(r, 100000)
		base := chunkKeys(toks, fp, nil)
		for _, kind := range []string{"replace", "insert", "delete"} {
			ed := append([]int32(nil), toks...)
			at := 50000
			switch kind {
			case "replace":
				for i := 0; i < 10; i++ {
					ed[at+i] = int32(60000 + i)
				}
			case "insert":
				ed = append(ed[:at], append([]int32{70001, 70002, 70003, 70004, 70005}, ed[at:]...)...)
			case "delete":
				ed = append(ed[:at], ed[at+7:]...)
			}
			after := chunkKeys(ed, fp, nil)
			changed := 0
			for k := range after {
				if !base[k] {
					changed++
				}
			}
			// A window of 64 tokens plus the chunk holding the edit and the
			// chunk the hash re-synchronises on: a handful out of about 200.
			require.LessOrEqualf(t, changed, 4, "%s: %d of %d chunks changed", kind, changed, len(after))
			require.Positivef(t, changed, "%s: the edit changed no chunk at all", kind)
		}
	})

	t.Run("a chunk never spans a forced boundary", func(t *testing.T) {
		toks := randToks(rand.New(rand.NewSource(3)), 5000)
		forced := []int{1000, 1010, 3000}
		ends := ChunkBoundaries(toks, DefaultCDC, forced)
		have := map[int]bool{}
		for _, e := range ends {
			have[e] = true
		}
		for _, f := range forced {
			require.Truef(t, have[f], "forced boundary %d missing in %v", f, ends)
		}
		assert.Equal(t, len(toks), ends[len(ends)-1])
	})

	t.Run("a forced boundary may leave a chunk under the minimum", func(t *testing.T) {
		toks := randToks(rand.New(rand.NewSource(4)), 1000)
		ends := ChunkBoundaries(toks, DefaultCDC, []int{5, 10})
		assert.Equal(t, 5, ends[0])
		assert.Equal(t, 10, ends[1])
	})

	t.Run("an empty stream has no boundary", func(t *testing.T) {
		assert.Nil(t, ChunkBoundaries(nil, DefaultCDC, nil))
	})

	t.Run("a stream under the minimum is one chunk", func(t *testing.T) {
		toks := randToks(rand.New(rand.NewSource(5)), 10)
		assert.Equal(t, []int{10}, ChunkBoundaries(toks, DefaultCDC, nil))
	})

	t.Run("parameters that make no sense are replaced by the defaults", func(t *testing.T) {
		toks := randToks(rand.New(rand.NewSource(6)), 5000)
		assert.Equal(t, ChunkBoundaries(toks, DefaultCDC, nil), ChunkBoundaries(toks, CDCParams{}, nil))
	})

	t.Run("a target below the minimum is raised above it", func(t *testing.T) {
		toks := randToks(rand.New(rand.NewSource(7)), 5000)
		assert.NotPanics(t, func() {
			ChunkBoundaries(toks, CDCParams{Target: 10, Min: 100, Max: 200}, nil)
		})
	})

	t.Run("a maximum below the target is raised to it", func(t *testing.T) {
		toks := randToks(rand.New(rand.NewSource(8)), 5000)
		for i, s := range Split(toks, CDCParams{Target: 300, Min: 100, Max: 50}, nil) {
			require.LessOrEqualf(t, s[1]-s[0], 300, "chunk %d", i)
		}
	})

	t.Run("a boundary depends on the trailing window only, not on where the chunk began", func(t *testing.T) {
		// This is why an edit re-synchronises: the same trailing tokens decide
		// the same way whatever precedes them.
		r := rand.New(rand.NewSource(9))
		tail := randToks(r, 4000)
		a := append(randToks(r, 137), tail...)
		b := append(randToks(r, 701), tail...)
		keysA := chunkKeys(a, NewFingerprint("t").Sum(), nil)
		keysB := chunkKeys(b, NewFingerprint("t").Sum(), nil)
		shared := 0
		for k := range keysA {
			if keysB[k] {
				shared++
			}
		}
		assert.Greater(t, shared, 3, "the shared tail must mostly produce the same chunks")
	})
}

func TestSplit(t *testing.T) {
	t.Run("is the boundaries as spans", func(t *testing.T) {
		toks := randToks(rand.New(rand.NewSource(1)), 5000)
		ends := ChunkBoundaries(toks, DefaultCDC, nil)
		spans := Split(toks, DefaultCDC, nil)
		require.Len(t, spans, len(ends))
		s := 0
		for i, e := range ends {
			require.Equalf(t, [2]int{s, e}, spans[i], "span %d", i)
			s = e
		}
	})

	t.Run("an empty stream is no span", func(t *testing.T) {
		assert.Empty(t, Split(nil, DefaultCDC, nil))
	})
}

func BenchmarkChunkBoundaries(b *testing.B) {
	toks := randToks(rand.New(rand.NewSource(1)), 1<<20)
	b.SetBytes(int64(len(toks)) * 4)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		ChunkBoundaries(toks, DefaultCDC, nil)
	}
}
