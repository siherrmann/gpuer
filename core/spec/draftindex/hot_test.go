package draftindex

import (
	"fmt"
	"math/rand"
	"runtime"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// bruteHot is the brute-force oracle of Hot.Lookup: every end position of the
// text is a candidate, and the match length is compared token by token.
func bruteHot(text, ctx []uint32, minLen, contLen int) (matchLen, count int, conts []string) {
	n := len(ctx)
	type cand struct{ end, ml int }
	var cs []cand
	for e := 1; e+1 < len(text); e++ {
		if text[e] == Sep || text[e-1] == Sep {
			continue
		}
		ml := 0
		for ml < maxCompare && e-ml >= 0 && n-1-ml >= 0 && text[e-ml] == ctx[n-1-ml] && text[e-ml] != Sep {
			ml++
		}
		if ml >= max(minLen, 2) {
			cs = append(cs, cand{e, ml})
			matchLen = max(matchLen, ml)
		}
	}
	thr := min(matchLen, 16)
	for _, c := range cs {
		if c.ml < thr {
			continue
		}
		count++
		st := c.end + 1
		en := min(st+contLen, len(text))
		for i := st; i < en; i++ {
			if text[i] == Sep {
				en = i
				break
			}
		}
		if en > st {
			conts = append(conts, fmt.Sprint(text[st:en]))
		}
	}
	sort.Strings(conts)
	return
}

// sortedConts renders continuations as sorted strings, so two sets compare.
func sortedConts(c [][]uint32) []string {
	var out []string
	for _, x := range c {
		out = append(out, fmt.Sprint(x))
	}
	sort.Strings(out)
	return out
}

// longestRepeatedSuffix is the brute-force oracle of Hot.SelfMatch.
func longestRepeatedSuffix(text []uint32) int {
	want := 0
	for l := 1; l < len(text); l++ {
		suf := text[len(text)-l:]
		for i := 0; i+l < len(text); i++ {
			ok := true
			for j := 0; j < l; j++ {
				if text[i+j] != suf[j] {
					ok = false
					break
				}
			}
			if ok {
				want = l
				break
			}
		}
	}
	return want
}

// hotOf is a hot tier of unbounded capacity holding the given tokens.
func hotOf(toks ...uint32) *Hot {
	h := NewHot(0)
	h.Append(toks...)
	return h
}

func TestNewHot(t *testing.T) {
	t.Run("starts empty", func(t *testing.T) {
		h := NewHot(16)
		assert.Zero(t, h.Len())
		assert.Empty(t, h.Text())
		assert.Zero(t, h.Rebuilds())
		assert.Zero(t, h.SelfMatch())
	})

	t.Run("a capacity of zero or less is the default", func(t *testing.T) {
		assert.Equal(t, 1<<20, NewHot(0).cap)
		assert.Equal(t, 1<<20, NewHot(-5).cap)
	})
}

func TestHot_reset(t *testing.T) {
	t.Run("empties the tier and its structures", func(t *testing.T) {
		h := hotOf(1, 2, 3, 1, 2)
		h.reset()
		assert.Zero(t, h.Len())
		assert.Zero(t, h.last)
		assert.Len(t, h.slen, 1, "only the automaton's root is left")
		assert.Zero(t, h.SelfMatch())
	})

	t.Run("the tier works again afterwards", func(t *testing.T) {
		h := hotOf(1, 2, 3)
		h.reset()
		h.Append(4, 5, 4, 5)
		assert.Equal(t, []uint32{4, 5, 4, 5}, h.Text())
		assert.Equal(t, 2, h.SelfMatch())
	})
}

func TestHot_Len(t *testing.T) {
	t.Run("is the number of tokens held", func(t *testing.T) {
		assert.Equal(t, 3, hotOf(1, 2, 3).Len())
	})

	t.Run("never passes the capacity", func(t *testing.T) {
		h := NewHot(100)
		h.Append(randText(rand.New(rand.NewSource(1)), 1000, 50, false)...)
		assert.LessOrEqual(t, h.Len(), 100)
	})
}

func TestHot_Rebuilds(t *testing.T) {
	t.Run("is nothing while the tier has room", func(t *testing.T) {
		assert.Zero(t, hotOf(1, 2, 3).Rebuilds())
	})

	t.Run("counts the evictions", func(t *testing.T) {
		h := NewHot(100)
		h.Append(make([]uint32, 1000)...)
		assert.Positive(t, h.Rebuilds())
	})
}

func TestHot_Text(t *testing.T) {
	t.Run("is the tokens in append order", func(t *testing.T) {
		assert.Equal(t, []uint32{3, 1, 2}, hotOf(3, 1, 2).Text())
	})

	t.Run("after an eviction it is the newest half of the capacity", func(t *testing.T) {
		h := NewHot(100)
		h.Append(make([]uint32, 101)...)
		assert.Len(t, h.Text(), 51, "half the capacity, plus the token that triggered it")
	})
}

func TestHot_Append(t *testing.T) {
	t.Run("appends in order", func(t *testing.T) {
		h := NewHot(0)
		h.Append(1, 2)
		h.Append(3)
		assert.Equal(t, []uint32{1, 2, 3}, h.Text())
	})

	t.Run("appending nothing changes nothing", func(t *testing.T) {
		h := hotOf(1, 2)
		h.Append()
		assert.Equal(t, []uint32{1, 2}, h.Text())
	})

	// The tier is sized in tokens, so its bytes per token is what a tenant
	// costs: a regression here is a regression in that.
	t.Run("stays under 400 bytes per token", func(t *testing.T) {
		stream := codeLike(rand.New(rand.NewSource(1)), 1<<20)
		var a, b runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&a)
		h := NewHot(1 << 20)
		h.Append(stream...)
		runtime.GC()
		runtime.ReadMemStats(&b)
		per := float64(b.HeapAlloc-a.HeapAlloc) / float64(h.Len())
		t.Logf("%d tokens, %.1f MB, %.0f bytes/token, %d states",
			h.Len(), float64(b.HeapAlloc-a.HeapAlloc)/1e6, per, len(h.slen))
		assert.LessOrEqual(t, per, 400.0)
		runtime.KeepAlive(h)
	})

	t.Run("evicts to make room past the capacity", func(t *testing.T) {
		h := NewHot(1000)
		var dropped []uint32
		h.onEvict = func(d []uint32) { dropped = append(dropped, d...) }
		all := randText(rand.New(rand.NewSource(1)), 5000, 50, false)
		h.Append(all...)
		require.LessOrEqual(t, h.Len(), 1000)
		require.Positive(t, h.Rebuilds())
		assert.Equal(t, all, append(append([]uint32(nil), dropped...), h.Text()...),
			"what was dropped plus what is held is what was appended")
	})
}

func TestHot_evict(t *testing.T) {
	t.Run("keeps the newest half of the capacity", func(t *testing.T) {
		h := NewHot(10)
		h.Append(0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
		h.evict()
		assert.Equal(t, []uint32{5, 6, 7, 8, 9}, h.Text())
	})

	t.Run("hands the dropped tokens to the eviction hook", func(t *testing.T) {
		h := NewHot(10)
		var dropped []uint32
		h.onEvict = func(d []uint32) { dropped = append(dropped, d...) }
		h.Append(0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
		h.evict()
		assert.Equal(t, []uint32{0, 1, 2, 3, 4}, dropped)
	})

	t.Run("rebuilds the lookup structures consistently", func(t *testing.T) {
		h := NewHot(1000)
		h.Append(randText(rand.New(rand.NewSource(1)), 5000, 50, false)...)
		ctx := h.Text()[200:210]
		wm, wc, _ := bruteHot(h.Text(), ctx, 2, 16)
		res := h.Lookup(ctx, 2, 1<<20, 16, 1<<20)
		assert.Equal(t, wm, res.MatchLen)
		assert.Equal(t, wc, res.Count)
	})
}

func TestSkey(t *testing.T) {
	t.Run("packs the state above the token", func(t *testing.T) {
		assert.Equal(t, uint64(3)<<32|7, skey(3, 7))
	})

	t.Run("is injective over states and tokens", func(t *testing.T) {
		seen := map[uint64]bool{}
		for s := int32(0); s < 8; s++ {
			for tok := uint32(0); tok < 8; tok++ {
				k := skey(s, tok)
				require.Falsef(t, seen[k], "state %d token %d collides", s, tok)
				seen[k] = true
			}
		}
	})
}

func TestHot_next(t *testing.T) {
	t.Run("follows the edge of the automaton", func(t *testing.T) {
		h := hotOf(1, 2)
		assert.Positive(t, h.next(0, 1), "the root has an edge for the first token")
	})

	t.Run("is -1 where there is no edge", func(t *testing.T) {
		assert.Equal(t, int32(-1), hotOf(1, 2).next(0, 99))
	})
}

func TestHot_setNext(t *testing.T) {
	t.Run("adds an edge the lookup finds", func(t *testing.T) {
		h := NewHot(0)
		h.setNext(0, 42, 7)
		assert.Equal(t, int32(7), h.next(0, 42))
	})

	t.Run("a second write replaces the target", func(t *testing.T) {
		h := NewHot(0)
		h.setNext(0, 42, 7)
		h.setNext(0, 42, 9)
		assert.Equal(t, int32(9), h.next(0, 42))
		assert.Len(t, h.etok, 1, "the edge is reused, not duplicated")
	})
}

func TestHot_add(t *testing.T) {
	t.Run("the automaton recognises every suffix", func(t *testing.T) {
		h := hotOf(1, 2, 3, 1, 2)
		for start := 0; start < h.Len(); start++ {
			st := int32(0)
			for _, tok := range h.Text()[start:] {
				st = h.next(st, tok)
				require.GreaterOrEqualf(t, st, int32(0), "suffix from %d is not recognised", start)
			}
		}
	})

	t.Run("the bigram chain links the occurrences of a pair", func(t *testing.T) {
		h := hotOf(1, 2, 9, 1, 2)
		e, ok := h.chain.get(uint64(1)<<32 | 2)
		require.True(t, ok)
		assert.Equal(t, int32(4), e, "the newest occurrence is the head")
		assert.Equal(t, int32(1), h.prev[e], "and it links back to the earlier one")
	})

	t.Run("the first token has no predecessor", func(t *testing.T) {
		assert.Equal(t, int32(-1), hotOf(1).prev[0])
	})
}

func TestHot_SelfMatch(t *testing.T) {
	t.Run("is nothing for an empty tier", func(t *testing.T) {
		assert.Zero(t, NewHot(0).SelfMatch())
	})

	t.Run("is the longest suffix that occurs earlier", func(t *testing.T) {
		assert.Equal(t, 2, hotOf(1, 2, 3, 1, 2).SelfMatch())
		assert.Zero(t, hotOf(1, 2, 3).SelfMatch())
	})

	t.Run("agrees with the reference on random texts", func(t *testing.T) {
		r := rand.New(rand.NewSource(7))
		for iter := 0; iter < 60; iter++ {
			text := randText(r, 30+r.Intn(200), 2+r.Intn(6), iter%2 == 0)
			require.Equalf(t, longestRepeatedSuffix(text), hotOf(text...).SelfMatch(), "iteration %d", iter)
		}
	})
}

func TestHot_Lookup(t *testing.T) {
	t.Run("finds the continuation of a repeated context", func(t *testing.T) {
		h := hotOf(1, 2, 3, 4, 5, 1, 2)
		res := h.Lookup([]uint32{1, 2}, 2, 8, 3, 512)
		assert.Equal(t, 2, res.MatchLen)
		assert.Equal(t, 1, res.Count)
		assert.Equal(t, [][]uint32{{3, 4, 5}}, res.Conts)
		assert.Equal(t, float32(1), res.Weight)
	})

	t.Run("finds nothing for a context that never occurred", func(t *testing.T) {
		assert.Equal(t, Result{}, hotOf(1, 2, 3, 4, 5).Lookup([]uint32{7, 8}, 2, 8, 3, 512))
	})

	t.Run("needs a context of at least two tokens", func(t *testing.T) {
		h := hotOf(1, 2, 3, 1, 2)
		assert.Equal(t, Result{}, h.Lookup([]uint32{2}, 2, 8, 3, 512))
		assert.Equal(t, Result{}, h.Lookup(nil, 2, 8, 3, 512))
	})

	t.Run("a tier of under three tokens knows nothing", func(t *testing.T) {
		assert.Equal(t, Result{}, hotOf(1, 2).Lookup([]uint32{1, 2}, 2, 8, 3, 512))
	})

	t.Run("a context ending on a separator is not matched", func(t *testing.T) {
		h := hotOf(1, 2, 3, 1, 2, 3)
		assert.Equal(t, Result{}, h.Lookup([]uint32{2, Sep}, 2, 8, 3, 512))
		assert.Equal(t, Result{}, h.Lookup([]uint32{Sep, 2}, 2, 8, 3, 512))
	})

	t.Run("the tail of the text is not an occurrence of itself", func(t *testing.T) {
		// A candidate needs at least one continuation token, so the newest
		// occurrence of the context cannot be the one at the very end.
		h := hotOf(1, 2, 3, 9, 9, 1, 2)
		res := h.Lookup([]uint32{1, 2}, 2, 8, 3, 512)
		assert.Equal(t, 1, res.Count)
	})

	t.Run("a match shorter than minLen is dropped", func(t *testing.T) {
		h := hotOf(1, 2, 3, 4, 5, 1, 2)
		assert.Equal(t, Result{}, h.Lookup([]uint32{9, 1, 2}, 3, 8, 3, 512))
	})

	t.Run("a continuation stops at a separator", func(t *testing.T) {
		h := hotOf(1, 2, 3, Sep, 7, 8, 1, 2)
		res := h.Lookup([]uint32{1, 2}, 2, 8, 8, 512)
		assert.Equal(t, [][]uint32{{3}}, res.Conts)
	})

	t.Run("reads at most maxOcc continuations but counts them all", func(t *testing.T) {
		var toks []uint32
		for i := 0; i < 10; i++ {
			toks = append(toks, 1, 2, uint32(100+i))
		}
		res := hotOf(toks...).Lookup([]uint32{1, 2}, 2, 3, 1, 512)
		assert.Len(t, res.Conts, 3)
		assert.Equal(t, 10, res.Count)
		assert.Equal(t, float32(10)/3, res.Weight)
	})

	t.Run("the scan limit bounds how far back it looks", func(t *testing.T) {
		var toks []uint32
		for i := 0; i < 10; i++ {
			toks = append(toks, 1, 2, uint32(100+i))
		}
		res := hotOf(toks...).Lookup([]uint32{1, 2}, 2, 1<<20, 1, 3)
		assert.LessOrEqual(t, res.Count, 3)
	})

	t.Run("a longer match wins over a more frequent short one", func(t *testing.T) {
		// Only candidates within 16 of the best match length are counted, so a
		// single long repeat beats many two-token ones.
		h := hotOf(1, 2, 1, 2, 1, 2, 7, 8, 1, 2, 9, 7, 8, 1, 2)
		res := h.Lookup([]uint32{7, 8, 1, 2}, 2, 8, 2, 512)
		assert.Equal(t, 4, res.MatchLen)
		assert.Equal(t, 1, res.Count)
		assert.Equal(t, [][]uint32{{9, 7}}, res.Conts)
	})

	t.Run("agrees with the reference on random texts and queries", func(t *testing.T) {
		r := rand.New(rand.NewSource(7))
		for iter := 0; iter < 200; iter++ {
			text := randText(r, 30+r.Intn(400), 2+r.Intn(6), iter%2 == 0)
			h := hotOf(text...)
			for q := 0; q < 20; q++ {
				cl := 2 + r.Intn(24)
				var ctx []uint32
				if r.Intn(2) == 0 && len(text) > cl+1 { // a real substring, usually matching
					s := r.Intn(len(text) - cl)
					ctx = append(ctx, text[s:s+cl]...)
				} else {
					ctx = randText(r, cl, 4, false)
				}
				wm, wc, wconts := bruteHot(text, ctx, 2, 16)
				res := h.Lookup(ctx, 2, 1<<20, 16, 1<<20)
				require.Equalf(t, wm, res.MatchLen, "iteration %d, context %v", iter, ctx)
				if wm > 0 {
					require.Equalf(t, wc, res.Count, "iteration %d, context %v", iter, ctx)
				}
				require.Equalf(t, wconts, sortedConts(res.Conts), "iteration %d, context %v", iter, ctx)
			}
		}
	})

	t.Run("the continuations survive an eviction", func(t *testing.T) {
		h := NewHot(8)
		h.Append(1, 2, 3, 4, 5, 1, 2)
		res := h.Lookup([]uint32{1, 2}, 2, 8, 3, 512)
		h.Append(6, 7, 8, 9)
		require.Positive(t, h.Rebuilds())
		assert.Equal(t, [][]uint32{{3, 4, 5}}, res.Conts)
	})
}

func TestU64tbl_reset(t *testing.T) {
	t.Run("empties the table without dropping its memory", func(t *testing.T) {
		var tbl u64tbl
		tbl.put(1, 7)
		cap := len(tbl.keys)
		tbl.reset()
		_, ok := tbl.get(1)
		assert.False(t, ok)
		assert.Zero(t, tbl.n)
		assert.Len(t, tbl.keys, cap, "the slots are reused")
	})
}

func TestHash64(t *testing.T) {
	t.Run("is stable for a key", func(t *testing.T) {
		assert.Equal(t, hash64(42), hash64(42))
	})

	t.Run("spreads neighbouring keys", func(t *testing.T) {
		// Both the state and the token of a key change in low bits, so the low
		// bits of the hash must not follow them.
		seen := map[uint64]bool{}
		for k := uint64(0); k < 64; k++ {
			h := hash64(k) & 63
			seen[h] = true
		}
		assert.Greater(t, len(seen), 30)
	})
}

func TestU64tbl_get(t *testing.T) {
	t.Run("finds what was put", func(t *testing.T) {
		var tbl u64tbl
		tbl.put(7, 42)
		v, ok := tbl.get(7)
		assert.True(t, ok)
		assert.Equal(t, int32(42), v)
	})

	t.Run("does not find a key that was never put", func(t *testing.T) {
		var tbl u64tbl
		tbl.put(7, 42)
		_, ok := tbl.get(8)
		assert.False(t, ok)
	})

	t.Run("an empty table finds nothing", func(t *testing.T) {
		var tbl u64tbl
		_, ok := tbl.get(0)
		assert.False(t, ok)
	})
}

func TestU64tbl_put(t *testing.T) {
	t.Run("a second put of a key replaces the value", func(t *testing.T) {
		var tbl u64tbl
		tbl.put(7, 1)
		tbl.put(7, 2)
		v, _ := tbl.get(7)
		assert.Equal(t, int32(2), v)
		assert.Equal(t, 1, tbl.n)
	})

	t.Run("holds many keys through its growth", func(t *testing.T) {
		var tbl u64tbl
		const n = 5000
		for i := 0; i < n; i++ {
			tbl.put(uint64(i)*2654435761, int32(i))
		}
		assert.Equal(t, n, tbl.n)
		for i := 0; i < n; i++ {
			v, ok := tbl.get(uint64(i) * 2654435761)
			require.Truef(t, ok, "key %d", i)
			require.Equalf(t, int32(i), v, "key %d", i)
		}
	})

	t.Run("the zero key is a key", func(t *testing.T) {
		var tbl u64tbl
		tbl.put(0, 5)
		v, ok := tbl.get(0)
		assert.True(t, ok)
		assert.Equal(t, int32(5), v)
	})
}

func TestU64tbl_grow(t *testing.T) {
	t.Run("the first growth allocates the initial slots", func(t *testing.T) {
		var tbl u64tbl
		tbl.grow()
		assert.Len(t, tbl.keys, 1024)
	})

	t.Run("doubles and keeps every entry", func(t *testing.T) {
		var tbl u64tbl
		for i := 0; i < 600; i++ {
			tbl.put(uint64(i), int32(i))
		}
		before := len(tbl.keys)
		tbl.grow()
		assert.Equal(t, 2*before, len(tbl.keys))
		assert.Equal(t, 600, tbl.n)
		for i := 0; i < 600; i++ {
			v, ok := tbl.get(uint64(i))
			require.Truef(t, ok, "key %d", i)
			require.Equalf(t, int32(i), v, "key %d", i)
		}
	})
}

func BenchmarkHot_Append(b *testing.B) {
	stream := codeLike(rand.New(rand.NewSource(1)), 1<<20)
	h := NewHot(1 << 20)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		h.Append(stream[i%len(stream)])
	}
}

func BenchmarkHot_Lookup(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	stream := codeLike(r, 1<<20)
	h := NewHot(1 << 20)
	h.Append(stream...)
	qs := queries(r, stream, 4096)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		h.Lookup(qs[i%len(qs)], 2, 64, 16, 512)
	}
}
