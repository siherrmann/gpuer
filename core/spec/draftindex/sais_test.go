package draftindex

import (
	"math/rand"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// naiveSA is the reference suffix array: every suffix, sorted by comparison.
func naiveSA(t []uint32) []uint32 {
	sa := make([]uint32, len(t))
	for i := range sa {
		sa[i] = uint32(i)
	}
	sort.Slice(sa, func(a, b int) bool {
		x, y := t[sa[a]:], t[sa[b]:]
		for i := 0; i < len(x) && i < len(y); i++ {
			if x[i] != y[i] {
				return x[i] < y[i]
			}
		}
		return len(x) < len(y)
	})
	return sa
}

// randText draws n tokens of the given alphabet, sprinkled with Sep when asked.
func randText(r *rand.Rand, n, alpha int, sep bool) []uint32 {
	t := make([]uint32, n)
	for i := range t {
		t[i] = uint32(r.Intn(alpha))
		if sep && r.Intn(17) == 0 {
			t[i] = Sep
		}
	}
	return t
}

// fibonacciWord is the classic worst case of a suffix-array builder: every
// suffix shares a long prefix with another one.
func fibonacciWord(n int) []uint32 {
	w := []uint32{0}
	for len(w) < n {
		w = append(w, 1)
		prev := append([]uint32(nil), w...)
		for _, v := range prev[:len(prev)/2] {
			w = append(w, v)
		}
	}
	return w
}

func TestBuildSuffixArray(t *testing.T) {
	t.Run("of nothing is nothing", func(t *testing.T) {
		assert.Nil(t, BuildSuffixArray(nil))
		assert.Empty(t, BuildSuffixArray([]uint32{}))
	})

	t.Run("sorts the suffixes of a text by hand", func(t *testing.T) {
		// "banana" over the alphabet a=1, b=2, n=3: the suffixes in order are
		// a(5), ana(3), anana(1), banana(0), na(4), nana(2).
		assert.Equal(t, []uint32{5, 3, 1, 0, 4, 2}, BuildSuffixArray([]uint32{2, 1, 3, 1, 3, 1}))
	})

	t.Run("one token is its own suffix array", func(t *testing.T) {
		assert.Equal(t, []uint32{0}, BuildSuffixArray([]uint32{5}))
	})

	t.Run("agrees with the reference on random texts", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		for iter := 0; iter < 600; iter++ {
			n := 1 + r.Intn(300)
			alpha := []int{1, 2, 3, 4, 20, 1000}[r.Intn(6)]
			tx := randText(r, n, alpha, iter%3 == 0)
			require.Equalf(t, naiveSA(tx), BuildSuffixArray(tx),
				"iteration %d: n=%d alphabet=%d", iter, n, alpha)
		}
	})

	t.Run("agrees with the reference on the structured worst cases", func(t *testing.T) {
		repeat := make([]uint32, 1000)
		period := make([]uint32, 999)
		for i := range period {
			period[i] = uint32(i % 3)
		}
		cases := map[string][]uint32{
			"one token repeated":  repeat,
			"a short period":      period,
			"a single token":      {5},
			"the same token":      {5, 5},
			"sparse large tokens": {1 << 30, 7, 1 << 30, 3},
			"a Fibonacci word":    fibonacciWord(3000),
		}
		for name, tx := range cases {
			require.Equalf(t, naiveSA(tx), BuildSuffixArray(tx), "case %q", name)
		}
	})

	t.Run("agrees with the reference on an alphabet past the table path", func(t *testing.T) {
		r := rand.New(rand.NewSource(2))
		tx := make([]uint32, 5000)
		for i := range tx {
			tx[i] = uint32(r.Intn(40)) << 26 // forces the map-based ranking
		}
		assert.Equal(t, naiveSA(tx), BuildSuffixArray(tx))
	})

	t.Run("a document separator sorts above every token", func(t *testing.T) {
		tx := []uint32{1, Sep, 1}
		assert.Equal(t, naiveSA(tx), BuildSuffixArray(tx))
	})
}

func TestRankAlphabet(t *testing.T) {
	t.Run("maps the tokens to a dense order-preserving alphabet", func(t *testing.T) {
		s, k := rankAlphabet([]uint32{10, 3, 7, 3})
		assert.Equal(t, []int32{3, 1, 2, 1, 0}, s, "the sentinel 0 closes the text")
		assert.Equal(t, 4, k)
	})

	t.Run("the separator ranks above every token", func(t *testing.T) {
		s, k := rankAlphabet([]uint32{5, Sep, 9})
		assert.Equal(t, []int32{1, 3, 2, 0}, s)
		assert.Equal(t, 4, k, "one rank more for the separator")
	})

	t.Run("takes the map path for a sparse large alphabet", func(t *testing.T) {
		// The table path allocates max+1 entries, so tokens past 1<<24 go
		// through the map instead; the ranking must come out the same.
		s, k := rankAlphabet([]uint32{40 << 26, 1 << 26, 40 << 26})
		assert.Equal(t, []int32{2, 1, 2, 0}, s)
		assert.Equal(t, 3, k)
	})

	t.Run("of nothing is the sentinel alone", func(t *testing.T) {
		s, k := rankAlphabet(nil)
		assert.Equal(t, []int32{0}, s)
		assert.Equal(t, 1, k)
	})
}

func TestSortU32(t *testing.T) {
	t.Run("sorts ascending", func(t *testing.T) {
		a := []uint32{5, 1, 9, 1, 0}
		sortU32(a)
		assert.Equal(t, []uint32{0, 1, 1, 5, 9}, a)
	})

	t.Run("sorts across every byte of the key", func(t *testing.T) {
		// Four radix passes of 8 bits: a value differing only in the top byte
		// must still land in order.
		a := []uint32{1 << 24, 1, 1 << 16, 1 << 8, 0xffffffff}
		sortU32(a)
		assert.Equal(t, []uint32{1, 1 << 8, 1 << 16, 1 << 24, 0xffffffff}, a)
	})

	t.Run("agrees with the reference on random input", func(t *testing.T) {
		r := rand.New(rand.NewSource(4))
		for iter := 0; iter < 50; iter++ {
			a := make([]uint32, r.Intn(500))
			for i := range a {
				a[i] = r.Uint32()
			}
			want := append([]uint32(nil), a...)
			sort.Slice(want, func(i, j int) bool { return want[i] < want[j] })
			sortU32(a)
			require.Equalf(t, want, a, "iteration %d", iter)
		}
	})

	t.Run("an empty slice is sorted", func(t *testing.T) {
		assert.NotPanics(t, func() { sortU32(nil) })
	})
}

func TestSaisRec(t *testing.T) {
	// saisRec works on a ranked text closed by the sentinel 0, and writes n+1
	// entries: the sentinel suffix first, then the text's own suffixes.
	t.Run("the sentinel suffix sorts first", func(t *testing.T) {
		s, k := rankAlphabet([]uint32{2, 1, 3, 1, 3, 1})
		sa := make([]int32, len(s))
		saisRec(s, sa, k)
		assert.Equal(t, int32(len(s)-1), sa[0])
	})

	t.Run("sorts the suffixes of the ranked text", func(t *testing.T) {
		s, k := rankAlphabet([]uint32{2, 1, 3, 1, 3, 1})
		sa := make([]int32, len(s))
		saisRec(s, sa, k)
		assert.Equal(t, []int32{6, 5, 3, 1, 0, 4, 2}, sa)
	})

	t.Run("a text of only the sentinel is one suffix", func(t *testing.T) {
		sa := make([]int32, 1)
		saisRec([]int32{0}, sa, 1)
		assert.Equal(t, []int32{0}, sa)
	})

	t.Run("recurses when the LMS substrings are not unique", func(t *testing.T) {
		// A periodic text names the same LMS substring several times, which is
		// what sends saisRec into its recursive call.
		tx := make([]uint32, 300)
		for i := range tx {
			tx[i] = uint32(i % 3)
		}
		s, k := rankAlphabet(tx)
		sa := make([]int32, len(s))
		saisRec(s, sa, k)
		want := naiveSA(tx)
		for i, v := range want {
			require.Equalf(t, int32(v), sa[i+1], "suffix %d", i)
		}
	})
}

func BenchmarkBuildSuffixArray(b *testing.B) {
	r := rand.New(rand.NewSource(3))
	const n = 4 << 20
	tx := make([]uint32, n)
	for i := range tx { // code-like: Zipf over a 32k vocabulary with repeats
		tx[i] = uint32(rand.NewZipf(r, 1.2, 4, 32000).Uint64())
	}
	b.SetBytes(n)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		BuildSuffixArray(tx)
	}
	b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
}
