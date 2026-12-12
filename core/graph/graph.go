package graph

import (
	"runtime"
	"sort"
	"sync"
)

// Graph is an undirected weighted graph in CSR form. Every undirected edge appears in both rows.
type Graph struct {
	Off []int64
	To  []int32
	W   []float32
}

// N is the node count.
func (g *Graph) N() int { return len(g.Off) - 1 }

// NNZ is the number of directed adjacency entries.
func (g *Graph) NNZ() int64 { return int64(len(g.To)) }

// Row returns the neighbours and weights of u (do not modify).
func (g *Graph) Row(u int32) ([]int32, []float32) {
	a, b := g.Off[u], g.Off[u+1]
	return g.To[a:b], g.W[a:b]
}

// Deg is the number of neighbours of u.
func (g *Graph) Deg(u int32) int { return int(g.Off[u+1] - g.Off[u]) }

// Builder collects edges and produces a symmetric, duplicate-merged CSR graph.
type Builder struct {
	n        int
	src, dst []int32
	w        []float32
}

// NewBuilder creates a builder for n nodes.
func NewBuilder(n int) *Builder { return &Builder{n: n} }

// Add adds the undirected edge (u,v) with weight w (self loops are ignored, duplicates are summed).
func (b *Builder) Add(u, v int32, w float32) {
	if u == v {
		return
	}
	b.src = append(b.src, u, v)
	b.dst = append(b.dst, v, u)
	b.w = append(b.w, w, w)
}

// Build returns the CSR graph. Rows are sorted by neighbour id.
func (b *Builder) Build() *Graph {
	off := make([]int64, b.n+2)
	for _, u := range b.src {
		off[u+2]++
	}
	for i := 2; i < len(off); i++ {
		off[i] += off[i-1]
	}
	to := make([]int32, len(b.src))
	ww := make([]float32, len(b.src))
	for i, u := range b.src {
		p := off[u+1]
		off[u+1]++
		to[p] = b.dst[i]
		ww[p] = b.w[i]
	}
	b.src, b.dst, b.w = nil, nil, nil
	// sort + merge duplicates per row, in parallel
	g := &Graph{Off: off[:b.n+1]}
	newLen := make([]int32, b.n)
	Par(b.n, func(lo, hi int) {
		for u := lo; u < hi; u++ {
			s, e := g.Off[u], g.Off[u+1]
			r := rowSorter{to[s:e], ww[s:e]}
			sort.Sort(r)
			k := int64(0)
			for i := s; i < e; i++ {
				if k > 0 && to[s+k-1] == to[i] {
					ww[s+k-1] += ww[i]
				} else {
					to[s+k], ww[s+k] = to[i], ww[i]
					k++
				}
			}
			newLen[u] = int32(k)
		}
	})
	// compact
	out := &Graph{Off: make([]int64, b.n+1)}
	var tot int64
	for u := 0; u < b.n; u++ {
		tot += int64(newLen[u])
		out.Off[u+1] = tot
	}
	out.To = make([]int32, tot)
	out.W = make([]float32, tot)
	Par(b.n, func(lo, hi int) {
		for u := lo; u < hi; u++ {
			s := g.Off[u]
			copy(out.To[out.Off[u]:out.Off[u+1]], to[s:s+int64(newLen[u])])
			copy(out.W[out.Off[u]:out.Off[u+1]], ww[s:s+int64(newLen[u])])
		}
	})
	return out
}

type rowSorter struct {
	to []int32
	w  []float32
}

func (r rowSorter) Len() int           { return len(r.to) }
func (r rowSorter) Less(i, j int) bool { return r.to[i] < r.to[j] }
func (r rowSorter) Swap(i, j int) {
	r.to[i], r.to[j] = r.to[j], r.to[i]
	r.w[i], r.w[j] = r.w[j], r.w[i]
}

// Workers bounds the parallelism of the library (default min(GOMAXPROCS, 12)).
var Workers = min(runtime.GOMAXPROCS(0), 12)

// Par runs f over [0,n) in contiguous chunks on Workers goroutines.
func Par(n int, f func(lo, hi int)) {
	w := Workers
	if n < 4096 || w < 2 {
		f(0, n)
		return
	}
	var wg sync.WaitGroup
	ch := (n + w - 1) / w
	for lo := 0; lo < n; lo += ch {
		hi := min(lo+ch, n)
		wg.Add(1)
		go func() { defer wg.Done(); f(lo, hi) }()
	}
	wg.Wait()
}

// arrivalOrder is the identity order 0..n-1.
func arrivalOrder(n int) []int32 {
	o := make([]int32, n)
	for i := range o {
		o[i] = int32(i)
	}
	return o
}
