package vec

import (
	"hash/fnv"
	"math"
)

// HashEmbedder gives every token a fixed pseudo-random unit vector.
type HashEmbedder struct {
	D     int
	cache map[string][]float32
}

// NewHashEmbedder creates the offline embedder.
func NewHashEmbedder(d int) *HashEmbedder { return &HashEmbedder{D: d, cache: map[string][]float32{}} }

// Dim implements Embedder.
func (h *HashEmbedder) Dim() int { return h.D }

// Token implements Embedder.
func (h *HashEmbedder) Token(tok string) []float32 {
	if v, ok := h.cache[tok]; ok {
		return v
	}
	f := fnv.New64a()
	_, _ = f.Write([]byte(tok))
	st := f.Sum64()
	v := make([]float32, h.D)
	var n float64
	for i := range v {
		st += 0x9e3779b97f4a7c15
		z := st
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		z ^= z >> 31
		u1 := (float64(z>>11) + 0.5) / (1 << 53)
		st += 0x9e3779b97f4a7c15
		z = st
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
		z = (z ^ (z >> 27)) * 0x94d049bb133111eb
		z ^= z >> 31
		u2 := float64(z>>11) / (1 << 53)
		g := math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
		v[i] = float32(g)
		n += g * g
	}
	inv := float32(1 / math.Sqrt(n))
	for i := range v {
		v[i] *= inv
	}
	h.cache[tok] = v
	return v
}
