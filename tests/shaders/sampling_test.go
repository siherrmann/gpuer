package shaders

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/require"
)

func TestGatherLogits(t *testing.T) {
	t.Run("TorchGatherLogits", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		for _, c := range []struct {
			name  string
			B, V  int
			n     int
			extra bool // sprinkle invalid / duplicate indices
		}{
			{"single_n1", 1, 4096, 1, false},
			{"single_n9", 1, 4096, 9, false},
			{"unused_slots", 1, 1000, 10, true},
			{"batched_gemma_vocab", 3, 262144, 8, false},
			{"batch17_n5_invalid", 17, 4096, 5, true},
			{"batch16_n33", 16, 777, 33, true},
		} {
			t.Run(c.name, func(t *testing.T) {
				logits := harness.GenerateRandomFloats(8801, c.B*c.V, -20, 20)
				total := c.B * c.n
				rnd := harness.GenerateRandomFloats(8802, total, 0, float32(c.V)-0.5)
				idx := make([]int32, total)
				for i := range idx {
					idx[i] = int32(rnd[i])
					if c.extra {
						switch i % 7 {
						case 1:
							idx[i] = -1
						case 3:
							idx[i] = int32(c.V) // first out-of-range
						case 5:
							if i > 0 {
								idx[i] = idx[i-1] // duplicate
							}
						}
					}
				}
				idxF := make([]float32, total)
				for i, v := range idx {
					idxF[i] = float32(v)
				}
				ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
B, V, n = int(p["B"]), int(p["V"]), int(p["n"])
x = torch.tensor(ins["x"], dtype=torch.float32).reshape(B, V)
idx = torch.tensor(ins["idx"]).to(torch.int64).reshape(B, n)
valid = (idx >= 0) & (idx < V)
g = torch.gather(x, 1, idx.clamp(0, V - 1))
g = torch.where(valid, g, torch.full_like(g, float("-inf")))
protocol.save(out=g.reshape(-1))
`, map[string]any{"B": c.B, "V": c.V, "n": c.n},
					map[string]torchref.Tensor{
						"x":   torchref.T(logits, c.B, c.V),
						"idx": torchref.T(idxF, c.B, c.n),
					})
				want := ref["out"].Data
				require.Len(t, want, total)

				dL := h.AllocAndUploadFloats(t, logits)
				dI := h.AllocAndUploadBytes(t, int32Bytes(idx))
				dO := h.AllocDevice(t, int64(total*4))
				defer func() {
					_ = h.Driver.Free(dL)
					_ = h.Driver.Free(dI)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.GatherLogits(h.Ctx, dL, dI, dO, c.n, c.V, c.B))
				h.Synchronize(t)

				got := h.DownloadFloats(t, dO, total)
				for i := range want {
					if math.IsInf(float64(want[i]), -1) {
						require.Truef(t, math.IsInf(float64(got[i]), -1),
							"%s: slot %d (index %d) must be -Inf, got %g", c.name, i, idx[i], got[i])
						continue
					}
					require.Equal(t, want[i], got[i], fmt.Sprintf("%s: slot %d (index %d)", c.name, i, idx[i]))
				}
			})
		}
	})
}
