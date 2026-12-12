package agg

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fixture drives the shared laws of one aggregate: a descriptor, how to draw
// the state of a single observation, and how to compare two states.
type fixture[S any] struct {
	name string
	a    Agg[S]
	item func(r *rand.Rand) S
	eq   func(x, y S) bool
}

// state folds n drawn observations into a fresh identity.
func (f fixture[S]) state(r *rand.Rand, n int) S {
	acc := f.a.Identity()
	for i := 0; i < n; i++ {
		f.a.Merge(&acc, f.item(r))
	}
	return acc
}

// merged is x (+) y without touching either operand.
func (f fixture[S]) merged(x, y S) S {
	z := f.a.Clone(x)
	f.a.Merge(&z, y)
	return z
}

// assertMonoidLaws checks that Merge has the identity and is commutative and
// associative over drawn states.
func assertMonoidLaws[S any](t *testing.T, f fixture[S]) {
	t.Helper()
	r := rand.New(rand.NewSource(1))
	for trial := 0; trial < 200; trial++ {
		x, y, z := f.state(r, r.Intn(8)), f.state(r, r.Intn(8)), f.state(r, r.Intn(8))
		id := f.a.Identity()
		require.Truef(t, f.eq(f.merged(x, id), x), "%s: x (+) identity != x", f.name)
		require.Truef(t, f.eq(f.merged(id, x), x), "%s: identity (+) x != x", f.name)
		require.Truef(t, f.eq(f.merged(x, y), f.merged(y, x)), "%s: not commutative", f.name)
		require.Truef(t, f.eq(f.merged(f.merged(x, y), z), f.merged(x, f.merged(y, z))), "%s: not associative", f.name)
	}
}

// assertMergeKeepsSrc checks that Merge neither retains nor changes src.
func assertMergeKeepsSrc[S any](t *testing.T, f fixture[S]) {
	t.Helper()
	r := rand.New(rand.NewSource(8))
	for trial := 0; trial < 50; trial++ {
		x, y := f.state(r, 1+r.Intn(8)), f.state(r, 1+r.Intn(8))
		saved := f.a.Clone(y)
		dst := f.a.Clone(x)
		f.a.Merge(&dst, y)
		require.Truef(t, f.eq(y, saved), "%s: Merge changed src", f.name)
	}
}

// assertCloneIndependent checks that a clone owns its memory: merging into it
// must leave the original alone.
func assertCloneIndependent[S any](t *testing.T, f fixture[S]) {
	t.Helper()
	r := rand.New(rand.NewSource(9))
	for trial := 0; trial < 50; trial++ {
		x, y := f.state(r, 1+r.Intn(8)), f.state(r, 1+r.Intn(8))
		saved := f.a.Clone(x)
		c := f.a.Clone(x)
		require.Truef(t, f.eq(c, x), "%s: Clone is not equal to its original", f.name)
		f.a.Merge(&c, y)
		require.Truef(t, f.eq(x, saved), "%s: Merge into a clone changed the original", f.name)
	}
}

// assertPutWidth checks that Put appends exactly Width bytes and is
// deterministic for equal states.
func assertPutWidth[S any](t *testing.T, f fixture[S]) {
	t.Helper()
	r := rand.New(rand.NewSource(10))
	for trial := 0; trial < 100; trial++ {
		x := f.state(r, r.Intn(8))
		b := f.a.Put(nil, x)
		require.Lenf(t, b, f.a.Width(), "%s: Put wrote a different number of bytes than Width", f.name)
		require.Equalf(t, b, f.a.Put(nil, f.a.Clone(x)), "%s: Put is not deterministic", f.name)
		prefix := []byte{0xDE, 0xAD}
		require.Equalf(t, append(slices.Clone(prefix), b...), f.a.Put(prefix, x), "%s: Put does not append", f.name)
	}
}

// assertGetRoundTrip checks that Get decodes Put's bytes, consumes exactly
// Width of them and reports ErrShort for a buffer one byte too small.
func assertGetRoundTrip[S any](t *testing.T, f fixture[S]) {
	t.Helper()
	r := rand.New(rand.NewSource(11))
	for trial := 0; trial < 100; trial++ {
		x := f.state(r, r.Intn(8))
		b := f.a.Put(nil, x)
		got, n, err := f.a.Get(append(slices.Clone(b), 0xAA, 0xBB))
		require.NoErrorf(t, err, "%s", f.name)
		require.Equalf(t, len(b), n, "%s: Get consumed a different number of bytes", f.name)
		require.Truef(t, f.eq(got, x), "%s: round trip changed the state", f.name)
		if f.a.Width() > 0 {
			_, _, err = f.a.Get(b[:len(b)-1])
			require.ErrorIsf(t, err, ErrShort, "%s: a short buffer must report ErrShort", f.name)
		}
	}
}

// assertGroupLaws checks subtraction: (x+y)-y == x, x-x == identity, and that
// reverting one contribution equals aggregating the rest.
func assertGroupLaws[S any](t *testing.T, f fixture[S], g Group[S]) {
	t.Helper()
	r := rand.New(rand.NewSource(2))
	for trial := 0; trial < 200; trial++ {
		x, y := f.state(r, r.Intn(10)), f.state(r, r.Intn(10))
		z := f.merged(x, y)
		g.Sub(&z, y)
		require.Truef(t, f.eq(z, x), "%s: (x+y)-y != x", f.name)
		w := g.Clone(x)
		g.Sub(&w, x)
		require.Truef(t, f.eq(w, g.Identity()), "%s: x-x != identity", f.name)
	}
	items := make([]S, 50)
	for i := range items {
		items[i] = f.item(r)
	}
	all := mergeAll[S](f.a, items...)
	g.Sub(&all, items[17])
	rest := mergeAll[S](f.a, append(slices.Clone(items[:17]), items[18:]...)...)
	require.Truef(t, f.eq(all, rest), "%s: reverting one item != aggregate of the rest", f.name)
}

// assertDecodesArbitraryBytes checks that decoding arbitrary bytes never
// panics and that a successful decode re-encodes to a fixed point.
func assertDecodesArbitraryBytes[S any](t *testing.T, f fixture[S], data []byte) {
	t.Helper()
	s, n, err := f.a.Get(data)
	if err != nil {
		return
	}
	require.Equalf(t, f.a.Width(), n, "%s: Get consumed a different number of bytes than Width", f.name)
	b1 := f.a.Put(nil, s)
	s2, _, err := f.a.Get(b1)
	require.NoErrorf(t, err, "%s: re-decoding Put's own bytes failed", f.name)
	require.Equalf(t, b1, f.a.Put(nil, s2), "%s: the encoding is not idempotent", f.name)
}

// assertRandomBytesDecode runs the arbitrary-input check of one descriptor
// over random byte strings of every length up to the widest codec, so the
// property also holds under a plain `go test` without the fuzz engine.
func assertRandomBytesDecode[S any](t *testing.T, f fixture[S]) {
	t.Helper()
	r := rand.New(rand.NewSource(4))
	for i := 0; i < 3000; i++ {
		b := make([]byte, r.Intn(300))
		_, _ = r.Read(b)
		if i%3 == 0 { // biased towards zero padding, so TopK slots often parse
			for j := range b {
				if r.Intn(3) > 0 {
					b[j] = 0
				}
			}
		}
		assertDecodesArbitraryBytes(t, f, b)
	}
}

// allFixtures is every aggregate of the package, for the checks that have to
// hold for all of them at once (arbitrary input, distinct specs).
func allFixtures() []func(t *testing.T, data []byte) {
	return []func(t *testing.T, data []byte){
		func(t *testing.T, d []byte) { assertDecodesArbitraryBytes(t, fxCount(), d) },
		func(t *testing.T, d []byte) { assertDecodesArbitraryBytes(t, fxSum(), d) },
		func(t *testing.T, d []byte) { assertDecodesArbitraryBytes(t, fxMinMax(), d) },
		func(t *testing.T, d []byte) { assertDecodesArbitraryBytes(t, fxSumVec(false), d) },
		func(t *testing.T, d []byte) { assertDecodesArbitraryBytes(t, fxSumVec(true), d) },
		func(t *testing.T, d []byte) { assertDecodesArbitraryBytes(t, fxHist(), d) },
		func(t *testing.T, d []byte) { assertDecodesArbitraryBytes(t, fxTopK(8), d) },
		func(t *testing.T, d []byte) { assertDecodesArbitraryBytes(t, fxBloom(), d) },
	}
}

// Fixtures of every descriptor. The drawn values are dyadic so that fp32 sums
// are exact and associativity can be checked exactly.

func fxCount() fixture[uint64] {
	return fixture[uint64]{"Count", Count{Bytes: 4}, func(r *rand.Rand) uint64 { return uint64(r.Intn(1000)) },
		func(x, y uint64) bool { return x == y }}
}

func fxSum() fixture[int64] {
	return fixture[int64]{"Sum", Sum{}, func(r *rand.Rand) int64 { return r.Int63n(2000) - 1000 },
		func(x, y int64) bool { return x == y }}
}

func fxMinMax() fixture[Range] {
	return fixture[Range]{"MinMax", MinMax{}, func(r *rand.Rand) Range { v := r.Int63n(1<<40) - 1<<39; return Range{v, v} },
		func(x, y Range) bool { return x == y }}
}

func fxSumVec(f16 bool) fixture[VecSum] {
	sv := SumVec{Dim: 8, F16: f16}
	name := "SumVec/f32"
	if f16 {
		name = "SumVec/f16"
	}
	return fixture[VecSum]{name, sv, func(r *rand.Rand) VecSum {
		v := make([]float32, sv.Dim)
		for i := range v {
			v[i] = float32(r.Intn(33)-16) / 16
		}
		s := sv.Identity()
		sv.Add(&s, v)
		return s
	}, func(x, y VecSum) bool { return x.N == y.N && slices.Equal(x.Sum, y.Sum) }}
}

func fxHist() fixture[Counts] {
	h := Histogram{Buckets: 8, Bytes: 4}
	return fixture[Counts]{"Histogram", h, func(r *rand.Rand) Counts {
		s := h.Identity()
		h.Add(s, r.Intn(8), uint64(1+r.Intn(5)))
		return s
	}, func(x, y Counts) bool { return slices.Equal(x, y) }}
}

func fxTopK(universe int) fixture[Heavy] {
	tk := TopK{K: 8, KeyBytes: 4, CountBytes: 4}
	return fixture[Heavy]{"TopK", tk, func(r *rand.Rand) Heavy {
		s := tk.Identity()
		tk.Add(&s, uint64(1+r.Intn(universe)), uint64(1+r.Intn(3)))
		return s
	}, func(x, y Heavy) bool { return x.D == y.D && slices.Equal(x.E, y.E) }}
}

func fxBloom() fixture[Bits] {
	b := Bloom{Words: 4, K: 5}
	return fixture[Bits]{"Bloom", b, func(r *rand.Rand) Bits {
		s := b.Identity()
		b.Add(s, r.Uint64())
		return s
	}, func(x, y Bits) bool { return slices.Equal(x, y) }}
}

// assertPartitionsEqualWhole splits a drawn stream over random parts, merges
// the parts in random order and compares against folding the whole stream.
func assertPartitionsEqualWhole[S any](t *testing.T, f fixture[S]) {
	t.Helper()
	r := rand.New(rand.NewSource(3))
	for trial := 0; trial < 100; trial++ {
		n := 1 + r.Intn(300)
		items := make([]S, n)
		for i := range items {
			items[i] = f.item(r)
		}
		whole := mergeAll[S](f.a, items...)
		p := 1 + r.Intn(9)
		parts := make([]S, p)
		for i := range parts {
			parts[i] = f.a.Identity()
		}
		for _, it := range items {
			f.a.Merge(&parts[r.Intn(p)], it)
		}
		r.Shuffle(p, func(i, j int) { parts[i], parts[j] = parts[j], parts[i] })
		require.Truef(t, f.eq(mergeAll[S](f.a, parts...), whole), "%s: partition merge != whole (n=%d p=%d)", f.name, n, p)
	}
}

func TestMaxU(t *testing.T) {
	t.Run("is the largest value of n bytes", func(t *testing.T) {
		assert.Equal(t, uint64(0xff), maxU(1))
		assert.Equal(t, uint64(0xffff), maxU(2))
		assert.Equal(t, uint64(0xffffffff), maxU(4))
	})

	t.Run("is the uint64 maximum from eight bytes on", func(t *testing.T) {
		assert.Equal(t, uint64(math.MaxUint64), maxU(8))
		assert.Equal(t, uint64(math.MaxUint64), maxU(9))
	})
}

func TestPutU(t *testing.T) {
	t.Run("appends n little-endian bytes", func(t *testing.T) {
		assert.Equal(t, []byte{0x34, 0x12}, putU(nil, 0x1234, 2))
	})

	t.Run("keeps what is already in dst", func(t *testing.T) {
		assert.Equal(t, []byte{9, 1, 0}, putU([]byte{9}, 1, 2))
	})

	t.Run("saturates at the n-byte maximum", func(t *testing.T) {
		assert.Equal(t, []byte{0xff, 0xff}, putU(nil, 1<<40, 2))
	})

	t.Run("appends nothing for a width of zero", func(t *testing.T) {
		assert.Empty(t, putU(nil, 5, 0))
	})
}

func TestGetU(t *testing.T) {
	t.Run("reads n little-endian bytes", func(t *testing.T) {
		assert.Equal(t, uint64(0x1234), getU([]byte{0x34, 0x12}, 2))
	})

	t.Run("ignores the bytes past n", func(t *testing.T) {
		assert.Equal(t, uint64(1), getU([]byte{1, 0xff, 0xff}, 1))
	})

	t.Run("is the inverse of putU below the saturation point", func(t *testing.T) {
		for n := 1; n <= 8; n++ {
			v := uint64(0x0102030405060708) & maxU(n)
			assert.Equalf(t, v, getU(putU(nil, v, n), n), "width %d", n)
		}
	})
}

func TestSpec(t *testing.T) {
	t.Run("starts with the type id and the version", func(t *testing.T) {
		assert.Equal(t, []byte{idCount, 1}, spec(idCount, 1))
	})

	t.Run("appends the parameters as uvarints", func(t *testing.T) {
		assert.Equal(t, []byte{idSumVec, 1, 64, 0, 4}, spec(idSumVec, 1, 64, 0, 4))
		assert.Equal(t, []byte{idTopK, 1, 0x80, 0x02}, spec(idTopK, 1, 256))
	})

	t.Run("distinguishes differently parameterised descriptors", func(t *testing.T) {
		assert.NotEqual(t, SumVec{Dim: 64}.Spec(), SumVec{Dim: 32}.Spec())
		assert.NotEqual(t, SumVec{Dim: 64}.Spec(), SumVec{Dim: 64, F16: true}.Spec())
		assert.NotEqual(t, Histogram{Buckets: 8}.Spec(), TopK{K: 8}.Spec())
	})

	t.Run("gives every descriptor its own type id", func(t *testing.T) {
		specs := [][]byte{
			Count{}.Spec(), Sum{}.Spec(), MinMax{}.Spec(), SumVec{Dim: 1}.Spec(),
			Histogram{Buckets: 1}.Spec(), TopK{K: 1}.Spec(), Bloom{}.Spec(),
		}
		seen := map[byte]bool{}
		for _, s := range specs {
			require.GreaterOrEqual(t, len(s), 2)
			require.Falsef(t, seen[s[0]], "type id %d used twice", s[0])
			seen[s[0]] = true
		}
	})
}

func TestNormBytes(t *testing.T) {
	t.Run("keeps a width of one to eight", func(t *testing.T) {
		for n := 1; n <= 8; n++ {
			assert.Equal(t, n, normBytes(n, 4))
		}
	})

	t.Run("falls back to the default outside that range", func(t *testing.T) {
		assert.Equal(t, 4, normBytes(0, 4))
		assert.Equal(t, 4, normBytes(-1, 4))
		assert.Equal(t, 8, normBytes(9, 8))
	})
}

func TestMix64(t *testing.T) {
	t.Run("is a bijection on the values it is used with", func(t *testing.T) {
		seen := map[uint64]bool{}
		for i := uint64(0); i < 1<<16; i++ {
			h := mix64(i)
			require.Falsef(t, seen[h], "collision at %d", i)
			seen[h] = true
		}
	})

	t.Run("spreads neighbouring keys over the whole word", func(t *testing.T) {
		assert.NotEqual(t, mix64(1)>>32, mix64(2)>>32)
		assert.NotZero(t, mix64(1)&0xffffffff)
	})

	t.Run("keeps zero at zero", func(t *testing.T) {
		assert.Zero(t, mix64(0))
	})
}

// mergeAll folds parts into a fresh identity.
func mergeAll[S any](a Monoid[S], parts ...S) S {
	acc := a.Identity()
	for _, p := range parts {
		a.Merge(&acc, p)
	}
	return acc
}
