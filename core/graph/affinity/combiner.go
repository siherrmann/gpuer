// Package affinity combines named, non-negative channel values into one edge
// affinity A(u,v) = sum_k w_k * ch_k(u,v), learns the channel weights online
// (logistic regression regularised toward hand-set weights) and keeps a
// degree-capped, symmetric, copy-on-write adjacency whose edges carry the
// per-channel values. It has no knowledge of what a channel means: the caller
// names the channels, supplies the values and the labels.
//
// The graph semantics are those of graph.Dyn (symmetric adds, per-node cap
// MaxDeg, the weakest edge of a node is evicted, a new edge that is not
// stronger than the weakest one is dropped), except that
//   - an edge stores its channel values and A is evaluated with the CURRENT
//     weights, so a weight update re-scores every edge at once;
//   - rows are immutable once published (an Add replaces the row), so a
//     Snapshot taken while a writer continues stays stable.
package affinity

import (
	"encoding/binary"
	"errors"
	"math"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Weights is an immutable, versioned channel weight vector. The Version is a
// counter that increases with every fit; store it next to anything that was
// scored with these weights (manifests, snapshots).
type Weights struct {
	Version uint64
	Names   []string
	W       []float64
}

// Score returns sum_k W[k]*x[k] (float32 arithmetic in channel order, like the
// scalar sum of graph.Dyn).
func (w Weights) Score(x []float32) float32 {
	if len(x) != len(w.W) {
		panic("affinity: channel count mismatch")
	}
	var s float32
	for k, v := range x {
		s += float32(w.W[k]) * v
	}
	return s
}

// Sample is one labelled pair: the channel values of the pair and its label
// (1 = the pair was co-retrieved in a grounded answer, 0 = not). Fractional
// labels in [0,1] are allowed.
type Sample struct {
	X []float32
	Y float32
}

// Combiner learns the channel weights.
//
// Model: P(y=1|x) = sigmoid(B + sum_k W[k]*x[k]) with W >= 0 (projected after
// every step, so A stays non-negative). Loss per batch: mean log loss
// + (L2/2) * sum_k (W[k]-Prior[k])^2, i.e. the weights are pulled toward the
// hand weighting they start from; the bias B is not regularised. The step is
// Adagrad (per-coordinate step lr/sqrt(sum g^2)), which is insensitive to the
// different scales of the channels and fully deterministic.
type Combiner struct {
	Names []string
	Prior []float64
	L2    float64
	W     []float64
	B     float64
	// Version counts Fit calls that changed the weights.
	Version uint64

	g2  []float64
	gb2 float64
}

// NewCombiner starts at the prior (hand weights). l2 is the pull toward the
// prior (0 = none; ~1e-3..1e-1 is typical for batches of 10^2..10^3).
func NewCombiner(names []string, prior []float64, l2 float64) *Combiner {
	if len(names) != len(prior) {
		panic("affinity: names/prior length mismatch")
	}
	c := &Combiner{
		Names: append([]string(nil), names...),
		Prior: append([]float64(nil), prior...),
		L2:    l2,
		W:     append([]float64(nil), prior...),
		g2:    make([]float64, len(prior)),
	}
	for i, p := range c.W {
		if p < 0 {
			c.W[i], c.Prior[i] = 0, 0
		}
	}
	return c
}

// Weights returns an immutable copy of the current weights.
func (c *Combiner) Weights() Weights {
	return Weights{Version: c.Version, Names: append([]string(nil), c.Names...), W: append([]float64(nil), c.W...)}
}

// Score is A for x under the current weights.
func (c *Combiner) Score(x []float32) float32 { return c.Weights().Score(x) }

// Predict is the modelled probability that a pair with channel values x is a
// positive.
func (c *Combiner) Predict(x []float32) float64 {
	z := c.B
	for k, v := range x {
		z += c.W[k] * float64(v)
	}
	return sigmoid(z)
}

func sigmoid(z float64) float64 {
	if z >= 0 {
		return 1 / (1 + math.Exp(-z))
	}
	e := math.Exp(z)
	return e / (1 + e)
}

// Fit performs one Adagrad step on the batch and returns the mean log loss
// before the step. An empty batch changes nothing (and keeps the version).
func (c *Combiner) Fit(batch []Sample, lr float64) float64 {
	if len(batch) == 0 {
		return 0
	}
	n := float64(len(batch))
	grad := make([]float64, len(c.W))
	var gb, loss float64
	for _, s := range batch {
		if len(s.X) != len(c.W) {
			panic("affinity: channel count mismatch")
		}
		p := c.Predict(s.X)
		y := float64(s.Y)
		loss -= y*math.Log(math.Max(p, 1e-12)) + (1-y)*math.Log(math.Max(1-p, 1e-12))
		d := p - y
		gb += d
		for k, v := range s.X {
			grad[k] += d * float64(v)
		}
	}
	const eps = 1e-8
	for k := range c.W {
		g := grad[k]/n + c.L2*(c.W[k]-c.Prior[k])
		c.g2[k] += g * g
		c.W[k] -= lr * g / (math.Sqrt(c.g2[k]) + eps)
		if c.W[k] < 0 {
			c.W[k] = 0
		}
	}
	gb /= n
	c.gb2 += gb * gb
	c.B -= lr * gb / (math.Sqrt(c.gb2) + eps)
	c.Version++
	return loss / n
}

// Marshal encodes the full learning state (weights, bias, prior, regularisation, the Adagrad accumulators and the version) so that a restored
// combiner continues exactly where this one stopped: version u64 | n u32 | L2 f64 | B f64 | gb2 f64 | n x (name len u16, name, W, Prior, g2 f64 bits).
func (c *Combiner) Marshal() []byte {
	b := binary.LittleEndian.AppendUint64(nil, c.Version)
	b = binary.LittleEndian.AppendUint32(b, intconv.To[uint32](len(c.W)))
	for _, f := range []float64{c.L2, c.B, c.gb2} {
		b = binary.LittleEndian.AppendUint64(b, math.Float64bits(f))
	}
	for k := range c.W {
		b = binary.LittleEndian.AppendUint16(b, intconv.To[uint16](len(c.Names[k])))
		b = append(b, c.Names[k]...)
		for _, f := range []float64{c.W[k], c.Prior[k], c.g2[k]} {
			b = binary.LittleEndian.AppendUint64(b, math.Float64bits(f))
		}
	}
	return b
}

// UnmarshalCombiner parses Marshal's output.
func UnmarshalCombiner(b []byte) (*Combiner, error) {
	bad := errors.New("affinity: corrupt combiner state")
	if len(b) < 12+24 {
		return nil, bad
	}
	c := &Combiner{Version: binary.LittleEndian.Uint64(b)}
	n := int(binary.LittleEndian.Uint32(b[8:]))
	f := func(o int) float64 { return math.Float64frombits(binary.LittleEndian.Uint64(b[o:])) }
	c.L2, c.B, c.gb2 = f(12), f(20), f(28)
	b = b[36:]
	for i := 0; i < n; i++ {
		if len(b) < 2 {
			return nil, bad
		}
		l := int(binary.LittleEndian.Uint16(b))
		if len(b) < 2+l+24 {
			return nil, bad
		}
		c.Names = append(c.Names, string(b[2:2+l]))
		o := 2 + l
		c.W = append(c.W, math.Float64frombits(binary.LittleEndian.Uint64(b[o:])))
		c.Prior = append(c.Prior, math.Float64frombits(binary.LittleEndian.Uint64(b[o+8:])))
		c.g2 = append(c.g2, math.Float64frombits(binary.LittleEndian.Uint64(b[o+16:])))
		b = b[o+24:]
	}
	if len(b) != 0 {
		return nil, bad
	}
	return c, nil
}
