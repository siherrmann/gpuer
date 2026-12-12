package bench

// Cost per command of a compiled program made of tiny kernels.

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
)

// BenchmarkCompileProgram_LaunchCost measures the cost per command of a
// compiled program made of tiny kernels, so the launch cost is not hidden by
// the work of the kernels themselves.
func BenchmarkCompileProgram_LaunchCost(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	for _, n := range []int{250, 500, 1000, 2000} {
		for _, dim := range []int{2048, 1 << 20} {
			act := make([]float32, 3*dim)
			dAct := bh.AllocFloats(b, act)
			dW, err := d.Alloc(256)
			require.NoError(b, err)
			kb := gprogram.NewProgramBuilder()
			for i := 0; i < n; i++ {
				kb = kb.ResidualAdd(0, uint64(dim), uint64(2*dim), dim, 1.0)
			}
			prog, err := kb.Build()
			require.NoError(b, err)
			c, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dAct, Weights: dW})
			require.NoError(b, err)
			run := func() time.Duration {
				t0 := time.Now()
				require.NoError(b, d.ExecutePlannedBulk(c.ICB, c.NumCommands, bh.Ctx.Stream, c.Resources))
				require.NoError(b, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(b, d.SynchronizeDevice())
				return time.Since(t0)
			}
			run()
			best := run()
			for i := 0; i < 5; i++ {
				if v := run(); v < best {
					best = v
				}
			}
			fmt.Printf("nodes=%4d (cmds %d) dim=%8d: %.2f ms = %.2f us/node\n", n, c.NumCommands, dim, float64(best.Microseconds())/1000, float64(best.Microseconds())/float64(c.NumCommands))
			d.Free(dAct)
			d.Free(dW)
		}
	}
}
