package page

import (
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/agg"
	"github.com/siherrmann/gpuer/core/graph"
)

// randRec is a record of 1..max random bytes.
func randRec(rnd *rand.Rand, max int) []byte {
	b := make([]byte, 1+rnd.Intn(max))
	rnd.Read(b)
	return b
}

// sumMerge is a HeadMerge that keeps the sum of the per-record counts in the page head.
func sumMerge(acc, part []byte) []byte {
	a := agg.Count{}
	var x uint64
	if acc != nil {
		x, _, _ = a.Get(acc)
	}
	y, _, _ := a.Get(part)
	a.Merge(&x, y)
	return a.Put(nil, x)
}

// newWriter creates a Writer in a temporary directory of the test.
func newWriter(t *testing.T, o WriterOptions) *Writer {
	t.Helper()
	w, err := NewWriter(filepath.Join(t.TempDir(), "w"), o)
	require.NoError(t, err)
	return w
}

// buildSmall writes n records of up to 200 bytes over several small pages with a
// counting head region, and returns the path of the sealed set with the records
// and the page every node landed on.
func buildSmall(t testing.TB, n int) (path string, recs map[int32][]byte, pageOf map[int32]int, pageBytes int) {
	t.Helper()
	pageBytes = 1024
	path = filepath.Join(t.TempDir(), "s")
	w, err := NewWriter(path, WriterOptions{PageBytes: pageBytes, SegNodes: 32, HeadBytes: 8, HeadMerge: sumMerge})
	require.NoError(t, err)
	rnd := rand.New(rand.NewSource(5))
	recs, pageOf = map[int32][]byte{}, map[int32]int{}
	for i := 0; i < n; i++ {
		rec := randRec(rnd, 200)
		p, err := w.Add(int32(i), rec, agg.Count{}.Put(nil, 1))
		require.NoError(t, err)
		recs[int32(i)], pageOf[int32(i)] = rec, p
	}
	require.NoError(t, w.Close())
	return
}

// openReader opens a sealed set and closes it when the test ends.
func openReader(t *testing.T, path string) *Reader {
	t.Helper()
	r, err := OpenReader(path, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = r.Close() })
	return r
}

// isPerm reports whether o is a permutation of 0..len(o)-1.
func isPerm(o []int32) bool {
	s := make([]bool, len(o))
	for _, v := range o {
		if v < 0 || int(v) >= len(o) || s[v] {
			return false
		}
		s[v] = true
	}
	return true
}

func abs(a int) int {
	if a < 0 {
		return -a
	}
	return a
}

// clique2 is two 6-node cliques joined by one edge: small enough to reason about
// by hand and clustered enough that a graph-affine layout must separate them.
func clique2() *graph.Graph {
	b := graph.NewBuilder(12)
	for c := int32(0); c < 2; c++ {
		for i := int32(0); i < 6; i++ {
			for j := i + 1; j < 6; j++ {
				b.Add(c*6+i, c*6+j, 1)
			}
		}
	}
	b.Add(0, 6, 0.01)
	return b.Build()
}

// cliquesDisjoint is clique2 without the bridge: two components.
func cliquesDisjoint() *graph.Graph {
	b := graph.NewBuilder(12)
	for c := int32(0); c < 2; c++ {
		for i := int32(0); i < 6; i++ {
			for j := i + 1; j < 6; j++ {
				b.Add(c*6+i, c*6+j, 1)
			}
		}
	}
	return b.Build()
}

// synthN is the planted synthetic graph of n nodes the layout and workload tests
// compare against, with a fixed seed.
func synthN(n int) *Synth {
	p := DefaultSynth(n)
	p.Seed = 5
	p.Dim = 8
	return GenSynth(p)
}
