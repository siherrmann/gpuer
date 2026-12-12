// Package field_test trains a small radiance field on the GPU of the machine through core/field and checks that it
// learns the scene: a striped sphere seen from 30 cameras, judged on views it never saw.
package field_test

import (
	"context"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/field"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
)

// Scene and training of the test: 24 x 24 pixel views from 2.5 units away with a 35 degree field of view.
const (
	views     = 30
	unseen    = 3
	pixels    = 24
	camDist   = 2.5
	trainStep = 600
)

var fov = 35 * math.Pi / 180

func TestField_Step(t *testing.T) {
	t.Run("learns the striped sphere and renders unseen views", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		ctx := context.Background()

		cfg := field.Config{
			Levels: 8, Features: 2, Log2Table: 14, BaseRes: 4, MaxRes: 96, Hidden: 16,
			Rays: 512, Samples: 32, Steps: 64, LR: 1e-2, GridLR: 3e-2, AlphaWeight: 0.1,
			Box: field.Box{Lo: [3]float32{-1, -1, -1}, Size: 2}, Grid: 16, Occupancy: fixtures.SphereOccupancy(16, 0.65), Seed: 1,
		}
		f, err := field.New(ctx, h.Driver, h.MathEng, cfg)
		require.NoError(t, err)
		defer func() { assert.NoError(t, f.Close()) }()

		var train []fixtures.SphereView
		for _, cam := range fixtures.SphereCameras(views, camDist, 0) {
			train = append(train, fixtures.RenderSphere(cam, pixels, fov))
		}
		rng := rand.New(rand.NewSource(2))
		b := field.Batch{RayO: make([]float32, cfg.Rays*3), RayD: make([]float32, cfg.Rays*3), Target: make([]float32, cfg.Rays*4), Bg: make([]float32, cfg.Rays*3)}
		var first, last float64
		for step := range trainStep {
			for r := range cfg.Rays {
				v, p := train[rng.Intn(views)], rng.Intn(pixels*pixels)
				copy(b.RayO[r*3:r*3+3], v.RayO[p*3:p*3+3])
				copy(b.RayD[r*3:r*3+3], v.RayD[p*3:p*3+3])
				copy(b.Target[r*4:r*4+4], v.Target[p*4:p*4+4])
				for a := range 3 {
					b.Bg[r*3+a] = rng.Float32()
				}
			}
			loss, err := f.Step(ctx, b)
			require.NoError(t, err)
			require.False(t, math.IsNaN(loss), "step %d", step)
			if step == 0 {
				first = loss
			}
			last = loss
			if step%100 == 0 || step == trainStep-1 {
				t.Logf("step %3d loss %.6f", step, loss)
			}
		}
		assert.Less(t, last, first/5, "loss %.6f -> %.6f", first, last)

		var se float64
		var n int
		for _, cam := range fixtures.SphereCameras(unseen, camDist, 1.3) {
			v := fixtures.RenderSphere(cam, pixels, fov)
			rgb, _, err := f.Render(ctx, v.RayO, v.RayD, [3]float32{0, 0, 0})
			require.NoError(t, err)
			for p := range pixels * pixels {
				for a := range 3 {
					e := float64(rgb[p*3+a]) - float64(v.Target[p*4+a]*v.Target[p*4+3])
					se += e * e
					n++
				}
			}
		}
		psnr := 10 * math.Log10(float64(n)/se)
		t.Logf("PSNR on %d unseen views: %.2f dB", unseen, psnr)
		assert.Greater(t, psnr, 22.0)
	})
}
