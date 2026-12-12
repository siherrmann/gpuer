package shaders

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
)

// runHyperConnOp compiles the one op build appends against an activation pool holding act and a weights buffer
// holding weights, runs it, and returns the first n floats of the pool at outOff.
func runHyperConnOp(t *testing.T, act, weights []float32, outOff uint64, n int, build func(*gprogram.ProgramBuilder)) []float32 {
	t.Helper()
	h := harness.New(t)
	defer h.Close()
	dAct := h.AllocAndUploadFloats(t, act)
	defer h.Driver.Free(dAct)
	dW := h.AllocAndUploadFloats(t, append(weights, 0))
	defer h.Driver.Free(dW)
	b := gprogram.NewProgramBuilder()
	build(b)
	prog, err := b.Build()
	require.NoError(t, err)
	compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: dAct, Weights: dW})
	require.NoError(t, err)
	require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
	require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
	h.Synchronize(t)
	return h.DownloadFloats(t, dAct.Offset(int64(outOff)*4, int64(n)*4), n)
}

func hcSigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// TestHyperConn checks the hyper-connection kernels of Qwen4 (rmsnorm_grouped, hc_mix, sigmoid_gated_add,
// ple_ngram_gate) through the ICB compiler against float64 references, on Qwen4's widths (4 streams of 2048).
func TestHyperConn(t *testing.T) {
	const rows, streams, dim = 3, 4, 2048
	t.Run("RMSNormGrouped_EachStreamNormalisedWithItsOwnGain", func(t *testing.T) {
		in := harness.GenerateRandomFloats(51001, rows*streams*dim, -3, 3)
		gamma := harness.GenerateRandomFloats(51002, streams*dim, -0.5, 0.5)
		act := append(append([]float32{}, in...), make([]float32, len(in))...)
		got := runHyperConnOp(t, act, gamma, uint64(len(in)), len(in), func(b *gprogram.ProgramBuilder) {
			b.RMSNormGrouped(0, 0, uint64(len(in)), rows, streams, dim, 1e-6, 0)
		})
		for g := 0; g < rows*streams; g++ {
			var ss float64
			for c := 0; c < dim; c++ {
				ss += float64(in[g*dim+c]) * float64(in[g*dim+c])
			}
			inv := 1 / math.Sqrt(ss/dim+1e-6)
			for c := 0; c < dim; c++ {
				want := float64(in[g*dim+c]) * inv * (1 + float64(gamma[(g%streams)*dim+c]))
				require.InDeltaf(t, want, got[g*dim+c], 1e-4, "group %d element %d", g, c)
			}
		}
	})
	t.Run("HCMix_IsTheSigmoidWeightedMeanOfTheStreams", func(t *testing.T) {
		normed := harness.GenerateRandomFloats(51003, rows*streams*dim, -2, 2)
		mix := harness.GenerateRandomFloats(51004, rows*streams*dim, -4, 4)
		n := len(normed)
		act := append(append(append([]float32{}, normed...), mix...), make([]float32, rows*dim)...)
		got := runHyperConnOp(t, act, nil, uint64(2*n), rows*dim, func(b *gprogram.ProgramBuilder) {
			b.HCMix(0, uint64(n), uint64(2*n), rows, streams, dim)
		})
		for r := 0; r < rows; r++ {
			for c := 0; c < dim; c++ {
				var want float64
				for s := 0; s < streams; s++ {
					j := (r*streams+s)*dim + c
					want += hcSigmoid(float64(mix[j])) * float64(normed[j])
				}
				require.InDeltaf(t, want/streams, got[r*dim+c], 1e-5, "row %d element %d", r, c)
			}
		}
	})
	t.Run("SigmoidGatedAdd_AddsTheRowUnderAPerStreamGate", func(t *testing.T) {
		y := harness.GenerateRandomFloats(51005, rows*dim, -2, 2)
		logit := harness.GenerateRandomFloats(51006, rows*streams, -4, 4)
		acc := harness.GenerateRandomFloats(51007, rows*streams*dim, -1, 1)
		act := append(append(append([]float32{}, y...), logit...), acc...)
		accOff := uint64(len(y) + len(logit))
		got := runHyperConnOp(t, act, nil, accOff, len(acc), func(b *gprogram.ProgramBuilder) {
			b.SigmoidGatedAdd(0, uint64(len(y)), accOff, rows, streams, dim, 2)
		})
		for r := 0; r < rows; r++ {
			for s := 0; s < streams; s++ {
				g := 2 * hcSigmoid(float64(logit[r*streams+s]))
				for c := 0; c < dim; c++ {
					j := (r*streams+s)*dim + c
					require.InDeltaf(t, float64(acc[j])+float64(y[r*dim+c])*g, got[j], 1e-5, "row %d stream %d element %d", r, s, c)
				}
			}
		}
	})
	t.Run("PLENgramGate_GatesTheValuePerStream", func(t *testing.T) {
		n := rows * streams * dim
		key := harness.GenerateRandomFloats(51008, n, -1, 1)
		query := harness.GenerateRandomFloats(51009, n, -1, 1)
		value := harness.GenerateRandomFloats(51010, rows*dim, -2, 2)
		act := append(append(append(append([]float32{}, key...), query...), value...), make([]float32, n)...)
		outOff := uint64(2*n + len(value))
		got := runHyperConnOp(t, act, nil, outOff, n, func(b *gprogram.ProgramBuilder) {
			b.PLENgramGate(0, uint64(n), uint64(2*n), outOff, rows, streams, dim)
		})
		for rs := 0; rs < rows*streams; rs++ {
			var d float64
			for c := 0; c < dim; c++ {
				d += float64(key[rs*dim+c]) * float64(query[rs*dim+c])
			}
			d /= math.Sqrt(dim)
			g := math.Copysign(math.Sqrt(math.Max(math.Abs(d), 1e-6)), d)
			for c := 0; c < dim; c++ {
				want := hcSigmoid(g) * float64(value[(rs/streams)*dim+c])
				assert.InDeltaf(t, want, got[rs*dim+c], 1e-5, "row-stream %d element %d", rs, c)
			}
		}
	})
}
