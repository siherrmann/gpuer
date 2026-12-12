// Package rmsnorm_test is the black box test of the getting-started example:
// it builds example/rmsnorm and checks the numbers the program prints.
package rmsnorm_test

import (
	"context"
	"math"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Test_main builds and runs the example/rmsnorm binary (black box) and
// compares its output to a CPU reference, on whatever platform the machine has.
func Test_main(t *testing.T) {
	t.Run("prints platform and normalized output", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 240*time.Second)
		defer cancel()

		bin := filepath.Join(t.TempDir(), "rmsnorm.exe")
		build := exec.CommandContext(ctx, "go", "build", "-o", bin, "../../example/rmsnorm")
		bout, err := build.CombinedOutput()
		require.NoError(t, err, "build: %s", bout)

		outB, err := exec.CommandContext(ctx, bin).CombinedOutput()
		require.NoError(t, err, "run: %s", outB)
		out := string(outB)

		assert.True(t, strings.HasPrefix(out, "platform: "), "output: %q", out)
		assert.Contains(t, out, "in:  [1 2 3 4 5 6 7 8]")

		m := regexp.MustCompile(`out: \[([^\]]*)\]`).FindStringSubmatch(out)
		require.Len(t, m, 2, "output: %q", out)
		fields := strings.Fields(m[1])
		require.Len(t, fields, 8)

		in := []float64{1, 2, 3, 4, 5, 6, 7, 8}
		var sum float64
		for _, v := range in {
			sum += v * v
		}
		rms := math.Sqrt(sum/float64(len(in)) + 1e-5)
		for i, f := range fields {
			got, perr := strconv.ParseFloat(f, 64)
			require.NoError(t, perr)
			assert.InDelta(t, in[i]/rms, got, 1e-3, "element %d", i)
		}
	})
}
