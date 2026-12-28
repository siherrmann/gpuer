package draftindex

import (
	"fmt"
	"math/rand"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// bruteSeg is the brute-force oracle of Segment.Lookup: the longest suffix of
// ctx (up to 16 tokens) that occurs at all, with every occurrence's
// continuation.
func bruteSeg(stream, ctx []uint32, minLen, contLen int) (best, count int, conts []string) {
	n := len(ctx)
	for m := min(n, sampleKey); m >= minLen; m-- {
		pat := ctx[n-m:]
		c := 0
		var cc []string
		for i := 0; i+m <= len(stream); i++ {
			ok := true
			for j := 0; j < m; j++ {
				if stream[i+j] != pat[j] {
					ok = false
					break
				}
			}
			if !ok {
				continue
			}
			c++
			st := i + m
			if st >= len(stream) {
				continue
			}
			en := min(st+contLen, len(stream))
			for k := st; k < en; k++ {
				if stream[k] == Sep {
					en = k
					break
				}
			}
			if en > st {
				cc = append(cc, fmt.Sprint(stream[st:en]))
			}
		}
		if c > 0 {
			sort.Strings(cc)
			return m, c, cc
		}
	}
	return 0, 0, nil
}

// checkSegment runs random lookups against the oracle.
func checkSegment(t *testing.T, seg *Segment, stream []uint32, r *rand.Rand, queries int) {
	t.Helper()
	for q := 0; q < queries; q++ {
		cl := 2 + r.Intn(20)
		var ctx []uint32
		if r.Intn(3) != 0 && len(stream) > cl+1 {
			s := r.Intn(len(stream) - cl)
			ctx = append(ctx, stream[s:s+cl]...)
			for i, v := range ctx {
				if v == Sep {
					ctx[i] = 0
				}
			}
		} else {
			ctx = randText(r, cl, 5, false)
		}
		wb, wc, wconts := bruteSeg(stream, ctx, 2, 16)
		res, err := seg.Lookup(ctx, 2, 1<<20, 16)
		require.NoErrorf(t, err, "context %v", ctx)
		require.Equalf(t, wb, res.MatchLen, "context %v", ctx)
		require.Equalf(t, wc, res.Count, "context %v", ctx)
		require.Equalf(t, wconts, sortedConts(res.Conts), "context %v", ctx)
	}
}

// abracadabra is a stream whose repeats are short enough to check by hand.
var abracadabra = []uint32{1, 2, 3, 1, 4, 1, 5, 1, 2, 3, 1, Sep}

func TestBuildSegment(t *testing.T) {
	t.Run("holds the stream, its suffix array and its samples", func(t *testing.T) {
		s := BuildSegment(abracadabra)
		assert.Equal(t, len(abracadabra), s.N)
		assert.Equal(t, abracadabra, s.tok)
		assert.Equal(t, BuildSuffixArray(abracadabra), s.sa)
		assert.Len(t, s.samLen, 1, "one sample per 256 suffixes")
	})

	t.Run("an empty stream is an empty segment", func(t *testing.T) {
		s := BuildSegment(nil)
		assert.Zero(t, s.N)
		assert.Empty(t, s.samLen)
	})
}

func TestSegment_buildSamples(t *testing.T) {
	t.Run("one sample per sampleEvery suffixes", func(t *testing.T) {
		stream := randText(rand.New(rand.NewSource(3)), 1000, 8, false)
		s := BuildSegment(stream)
		assert.Len(t, s.samLen, (1000+sampleEvery-1)/sampleEvery)
		assert.Len(t, s.samples, len(s.samLen)*sampleKey)
	})

	t.Run("a sample is the first tokens of its suffix", func(t *testing.T) {
		stream := randText(rand.New(rand.NewSource(3)), 1000, 8, false)
		s := BuildSegment(stream)
		for i := range s.samLen {
			p := int(s.sa[i*sampleEvery])
			l := int(s.samLen[i])
			require.Equalf(t, stream[p:p+l], s.samples[i*sampleKey:i*sampleKey+l], "sample %d", i)
		}
	})

	t.Run("a suffix shorter than a sample keeps its own length", func(t *testing.T) {
		s := BuildSegment([]uint32{5})
		require.Len(t, s.samLen, 1)
		assert.Equal(t, uint8(1), s.samLen[0])
	})
}

func TestSegment_cmpSample(t *testing.T) {
	s := BuildSegment(abracadabra)

	t.Run("zero when the sample starts with the pattern", func(t *testing.T) {
		key := s.samples[:s.samLen[0]]
		assert.Zero(t, s.cmpSample(0, key[:1]))
	})

	t.Run("negative when the sample sorts below the pattern", func(t *testing.T) {
		assert.Equal(t, -1, s.cmpSample(0, []uint32{1 << 30}))
	})

	t.Run("positive when the sample sorts above the pattern", func(t *testing.T) {
		assert.Equal(t, 1, s.cmpSample(0, []uint32{0}))
	})

	t.Run("a pattern longer than the sample sorts above it", func(t *testing.T) {
		short := BuildSegment([]uint32{5})
		assert.Equal(t, -1, short.cmpSample(0, []uint32{5, 5}))
	})
}

func TestSegment_tokRun(t *testing.T) {
	t.Run("is a window of the stream", func(t *testing.T) {
		got, err := BuildSegment(abracadabra).tokRun(3, 4)
		require.NoError(t, err)
		assert.Equal(t, []uint32{1, 4, 1, 5}, got)
	})

	t.Run("reads it from the log for a disk segment", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
		seg, err := st.add("t", abracadabra, 0)
		require.NoError(t, err)
		require.Nil(t, seg.tok, "the stream is not resident")
		got, err := seg.tokRun(3, 4)
		require.NoError(t, err)
		assert.Equal(t, []uint32{1, 4, 1, 5}, got)
	})
}

func TestSegment_saRun(t *testing.T) {
	t.Run("is a window of the suffix array", func(t *testing.T) {
		s := BuildSegment(abracadabra)
		got, err := s.saRun(0, 3)
		require.NoError(t, err)
		assert.Equal(t, s.sa[:3], got)
	})

	t.Run("reads it from the log for a disk segment", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
		seg, err := st.add("t", abracadabra, 0)
		require.NoError(t, err)
		got, err := seg.saRun(0, 3)
		require.NoError(t, err)
		assert.Equal(t, BuildSuffixArray(append(abracadabra[:len(abracadabra):len(abracadabra)], Sep))[:3], got)
	})
}

func TestBytesU32(t *testing.T) {
	t.Run("reads the little-endian words", func(t *testing.T) {
		assert.Equal(t, []uint32{1, 256}, bytesU32([]byte{1, 0, 0, 0, 0, 1, 0, 0}))
	})

	t.Run("of nothing is nothing", func(t *testing.T) {
		assert.Nil(t, bytesU32(nil))
	})

	t.Run("copies when the bytes are not word aligned", func(t *testing.T) {
		b := make([]byte, 9)
		b[1] = 1
		assert.Equal(t, []uint32{1, 0}, bytesU32(b[1:]))
	})

	t.Run("round trips u32Bytes", func(t *testing.T) {
		in := []uint32{1, 2, 1 << 31}
		assert.Equal(t, in, bytesU32(u32Bytes(in)))
	})
}

func TestU32Bytes(t *testing.T) {
	t.Run("views the words as four bytes each", func(t *testing.T) {
		assert.Equal(t, []byte{1, 0, 0, 0, 0, 1, 0, 0}, u32Bytes([]uint32{1, 256}))
	})

	t.Run("of nothing is nothing", func(t *testing.T) {
		assert.Nil(t, u32Bytes(nil))
	})
}

func TestSegment_readBytes(t *testing.T) {
	st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
	stream := randText(rand.New(rand.NewSource(5)), 4000, 30, false)
	seg, err := st.add("t", stream, 0)
	require.NoError(t, err)

	t.Run("reads a range inside one page", func(t *testing.T) {
		b, err := seg.readBytes(kindTok, 8, 8)
		require.NoError(t, err)
		assert.Equal(t, stream[2:4], bytesU32(b))
	})

	t.Run("reads a range spanning pages", func(t *testing.T) {
		b, err := seg.readBytes(kindTok, pageBytes-8, 32)
		require.NoError(t, err)
		start := (pageBytes - 8) / 4
		assert.Equal(t, stream[start:start+8], bytesU32(b))
	})

	t.Run("reports a range past the record", func(t *testing.T) {
		_, err := seg.readBytes(kindTok, (seg.N+100)*4, 4)
		assert.Error(t, err)
	})
}

func TestSegment_cmpAt(t *testing.T) {
	s := BuildSegment(abracadabra)

	t.Run("zero when the suffix starts with the pattern", func(t *testing.T) {
		c, err := s.cmpAt(0, []uint32{1, 2, 3})
		require.NoError(t, err)
		assert.Zero(t, c)
	})

	t.Run("negative when the suffix sorts below the pattern", func(t *testing.T) {
		c, err := s.cmpAt(0, []uint32{1, 9})
		require.NoError(t, err)
		assert.Equal(t, -1, c)
	})

	t.Run("positive when the suffix sorts above the pattern", func(t *testing.T) {
		c, err := s.cmpAt(1, []uint32{1})
		require.NoError(t, err)
		assert.Equal(t, 1, c)
	})

	t.Run("a suffix shorter than the pattern sorts below it", func(t *testing.T) {
		c, err := s.cmpAt(s.N-1, []uint32{Sep, Sep})
		require.NoError(t, err)
		assert.Equal(t, -1, c)
	})
}

func TestSegment_bound(t *testing.T) {
	s := BuildSegment(abracadabra)

	t.Run("the lower bound is the first suffix at or above the pattern", func(t *testing.T) {
		lo, err := s.bound([]uint32{1, 2}, false)
		require.NoError(t, err)
		assert.Equal(t, uint32(0), s.sa[lo], "the suffix starting at 0 is the first with prefix 1,2")
	})

	t.Run("the upper bound is the first suffix past the pattern", func(t *testing.T) {
		lo, err := s.bound([]uint32{1, 2}, false)
		require.NoError(t, err)
		hi, err := s.bound([]uint32{1, 2}, true)
		require.NoError(t, err)
		assert.Equal(t, 2, hi-lo, "1,2 occurs twice")
	})

	t.Run("a pattern that does not occur has an empty interval", func(t *testing.T) {
		lo, err := s.bound([]uint32{9, 9}, false)
		require.NoError(t, err)
		hi, err := s.bound([]uint32{9, 9}, true)
		require.NoError(t, err)
		assert.Equal(t, lo, hi)
	})

	t.Run("works over several sample blocks", func(t *testing.T) {
		stream := randText(rand.New(rand.NewSource(9)), 3000, 4, false)
		seg := BuildSegment(stream)
		pat := stream[100:104]
		lo, err := seg.bound(pat, false)
		require.NoError(t, err)
		hi, err := seg.bound(pat, true)
		require.NoError(t, err)
		_, want, _ := bruteSeg(stream, pat, len(pat), 1)
		assert.Equal(t, want, hi-lo)
	})
}

func TestSegment_Range(t *testing.T) {
	s := BuildSegment(abracadabra)

	t.Run("is the interval of the suffixes starting with the pattern", func(t *testing.T) {
		lo, hi, err := s.Range([]uint32{1, 2, 3})
		require.NoError(t, err)
		require.Equal(t, 2, hi-lo)
		for i := lo; i < hi; i++ {
			p := int(s.sa[i])
			require.Equalf(t, []uint32{1, 2, 3}, abracadabra[p:p+3], "suffix at %d", p)
		}
	})

	t.Run("is empty for a pattern that does not occur", func(t *testing.T) {
		lo, hi, err := s.Range([]uint32{7, 7})
		require.NoError(t, err)
		assert.Equal(t, lo, hi)
	})

	t.Run("an empty pattern or segment is an empty interval", func(t *testing.T) {
		lo, hi, err := s.Range(nil)
		require.NoError(t, err)
		assert.Zero(t, lo)
		assert.Zero(t, hi)
		lo, hi, err = BuildSegment(nil).Range([]uint32{1})
		require.NoError(t, err)
		assert.Zero(t, lo)
		assert.Zero(t, hi)
	})
}

func TestSegment_Count(t *testing.T) {
	s := BuildSegment(abracadabra)

	t.Run("counts the occurrences of the pattern", func(t *testing.T) {
		n, err := s.Count([]uint32{1, 2, 3})
		require.NoError(t, err)
		assert.Equal(t, 2, n)
		n, err = s.Count([]uint32{1})
		require.NoError(t, err)
		assert.Equal(t, 5, n)
	})

	t.Run("is nothing for a pattern that does not occur", func(t *testing.T) {
		n, err := s.Count([]uint32{9})
		require.NoError(t, err)
		assert.Zero(t, n)
	})

	t.Run("counts a pattern longer than a sample", func(t *testing.T) {
		stream := make([]uint32, 1000)
		for i := range stream {
			stream[i] = 7
		}
		s := BuildSegment(stream)
		for _, m := range []int{2, sampleKey, sampleKey + 4} {
			n, err := s.Count(stream[:m])
			require.NoError(t, err)
			assert.Equalf(t, 1000-m+1, n, "pattern of %d", m)
		}
	})
}

func TestSegment_Lookup(t *testing.T) {
	t.Run("finds the longest matching suffix and its continuations", func(t *testing.T) {
		res, err := BuildSegment(abracadabra).Lookup([]uint32{9, 1, 2, 3}, 2, 8, 2)
		require.NoError(t, err)
		assert.Equal(t, 3, res.MatchLen)
		assert.Equal(t, 2, res.Count)
		assert.Equal(t, []string{"[1 4]", "[1]"}, sortedConts(res.Conts))
		assert.Equal(t, float32(1), res.Weight)
	})

	t.Run("finds nothing for a context that does not occur", func(t *testing.T) {
		res, err := BuildSegment(abracadabra).Lookup([]uint32{90, 91}, 2, 8, 2)
		require.NoError(t, err)
		assert.Zero(t, res.MatchLen)
		assert.Empty(t, res.Conts)
	})

	t.Run("an empty segment or a context under minLen knows nothing", func(t *testing.T) {
		res, err := BuildSegment(nil).Lookup([]uint32{1, 2}, 2, 8, 2)
		require.NoError(t, err)
		assert.Equal(t, Result{}, res)
		res, err = BuildSegment(abracadabra).Lookup([]uint32{1}, 2, 8, 2)
		require.NoError(t, err)
		assert.Equal(t, Result{}, res)
	})

	t.Run("a continuation stops at a separator", func(t *testing.T) {
		res, err := BuildSegment([]uint32{1, 2, 7, Sep, 5, 1, 2}).Lookup([]uint32{1, 2}, 2, 8, 8)
		require.NoError(t, err)
		assert.Equal(t, []string{"[7]"}, sortedConts(res.Conts), "the occurrence at the tail has no continuation")
	})

	t.Run("reads at most maxOcc continuations but counts them all", func(t *testing.T) {
		var stream []uint32
		for i := 0; i < 20; i++ {
			stream = append(stream, 1, 2, uint32(100+i))
		}
		res, err := BuildSegment(stream).Lookup([]uint32{1, 2}, 2, 4, 1)
		require.NoError(t, err)
		assert.Equal(t, 20, res.Count)
		assert.Len(t, res.Conts, 4)
		assert.Equal(t, float32(5), res.Weight)
	})

	t.Run("reports its disk reads", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1; o.PageCachePages = 0 })
		stream := randText(rand.New(rand.NewSource(5)), 4000, 30, false)
		seg, err := st.add("t", stream, 0)
		require.NoError(t, err)
		res, err := seg.Lookup(stream[100:112], 2, 8, 8)
		require.NoError(t, err)
		assert.Positive(t, res.MatchLen)
		assert.Positive(t, res.Reads)
		assert.Positive(t, res.Bytes)
	})

	t.Run("agrees with the reference over several sample blocks", func(t *testing.T) {
		r := rand.New(rand.NewSource(11))
		for iter := 0; iter < 40; iter++ {
			n := 50 + r.Intn(3000)
			stream := append(randText(r, n, 2+r.Intn(5), true), Sep)
			checkSegment(t, BuildSegment(stream), stream, r, 30)
		}
	})

	t.Run("a disk segment answers exactly as the resident one", func(t *testing.T) {
		r := rand.New(rand.NewSource(12))
		stream := append(randText(r, 4000, 6, true), Sep)
		ram := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = 1 << 20 })
		disk := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
		a, err := ram.add("t", stream, 0)
		require.NoError(t, err)
		b, err := disk.add("t", stream, 0)
		require.NoError(t, err)
		require.NotNil(t, a.tok)
		require.Nil(t, b.tok)
		for q := 0; q < 50; q++ {
			ctx := stream[r.Intn(len(stream)-20):][:12]
			ra, err := a.Lookup(ctx, 2, 16, 8)
			require.NoError(t, err)
			rb, err := b.Lookup(ctx, 2, 16, 8)
			require.NoError(t, err)
			ra.Reads, ra.Bytes, rb.Reads, rb.Bytes = 0, 0, 0, 0
			require.Equalf(t, ra, rb, "query %d, context %v", q, ctx)
		}
	})
}

func TestNewPageCache(t *testing.T) {
	t.Run("starts empty with the given bound", func(t *testing.T) {
		c := newPageCache(8)
		assert.Empty(t, c.pages)
		assert.Equal(t, 8, c.max)
	})
}

func TestPageCache_get(t *testing.T) {
	t.Run("serves the second read from the cache", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
		stream := randText(rand.New(rand.NewSource(5)), 4000, 30, false)
		seg, err := st.add("t", stream, 0)
		require.NoError(t, err)
		a, err := st.pc.get(seg, kindTok, seg.loc.Tok, 0)
		require.NoError(t, err)
		reads := seg.reads.Load()
		b, err := st.pc.get(seg, kindTok, seg.loc.Tok, 0)
		require.NoError(t, err)
		assert.Equal(t, a, b)
		assert.Equal(t, reads, seg.reads.Load(), "no second read of the same page")
	})

	t.Run("reports a page past the record", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
		seg, err := st.add("t", abracadabra, 0)
		require.NoError(t, err)
		_, err = st.pc.get(seg, kindTok, seg.loc.Tok, 99)
		assert.ErrorContains(t, err, "past record end")
	})

	t.Run("a nil cache still reads", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
		seg, err := st.add("t", abracadabra, 0)
		require.NoError(t, err)
		var c *pageCache
		b, err := c.get(seg, kindTok, seg.loc.Tok, 0)
		require.NoError(t, err)
		assert.NotEmpty(t, b)
	})

	t.Run("stays within its page bound", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1; o.PageCachePages = 4 })
		stream := randText(rand.New(rand.NewSource(5)), 20000, 30, false)
		seg, err := st.add("t", stream, 0)
		require.NoError(t, err)
		for pg := 0; pg < 20; pg++ {
			_, err := st.pc.get(seg, kindTok, seg.loc.Tok, pg)
			require.NoErrorf(t, err, "page %d", pg)
		}
		assert.LessOrEqual(t, len(st.pc.pages), 4)
	})
}

func TestPageCache_dropSegment(t *testing.T) {
	t.Run("forgets the pages of that segment", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
		a, err := st.add("t", abracadabra, 0)
		require.NoError(t, err)
		b, err := st.add("t", []uint32{7, 8, 9, 7, 8, Sep}, 0)
		require.NoError(t, err)
		_, err = st.pc.get(a, kindTok, a.loc.Tok, 0)
		require.NoError(t, err)
		_, err = st.pc.get(b, kindTok, b.loc.Tok, 0)
		require.NoError(t, err)
		require.Len(t, st.pc.pages, 2)
		st.pc.dropSegment(a)
		require.Len(t, st.pc.pages, 1)
		for k := range st.pc.pages {
			assert.Same(t, b, k.seg)
		}
	})

	t.Run("a nil cache is nothing to drop from", func(t *testing.T) {
		var c *pageCache
		assert.NotPanics(t, func() { c.dropSegment(nil) })
	})
}

func BenchmarkSegment_Lookup(b *testing.B) {
	for _, c := range []struct {
		name   string
		ram    int
		direct bool
	}{
		{"resident", 8 << 20, false},
		{"disk cached", -1, false},
		{"disk unbuffered", -1, true},
	} {
		b.Run(c.name, func(b *testing.B) {
			r := rand.New(rand.NewSource(2))
			stream := codeLike(r, 4<<20)
			o := Options{Dir: b.TempDir(), RAMSegmentTokens: c.ram, Direct: c.direct}
			o.fill()
			st, err := openStore(o)
			if err != nil {
				b.Fatal(err)
			}
			defer st.close()
			seg, err := st.add("t", stream, 0)
			if err != nil {
				b.Fatal(err)
			}
			qs := queries(r, stream, 4096)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := seg.Lookup(qs[i%len(qs)], 2, 64, 16); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
