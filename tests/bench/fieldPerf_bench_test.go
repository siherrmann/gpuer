package bench

import (
	"context"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/field"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
)

// BenchmarkField_Step measures one radiance field training step of core/field at field.DefaultConfig (4096 rays of
// 64 samples, 16 hash levels of 2^19 rows, 64 wide networks) on rays of the striped sphere scene; ns/op is the step
// time including the batch upload and the loss download.
func BenchmarkField_Step(b *testing.B) {
	h := harness.New(b)
	defer h.Close()
	ctx := context.Background()
	cfg := field.DefaultConfig()
	cfg.Box, cfg.Grid, cfg.Occupancy = field.Box{Lo: [3]float32{-1, -1, -1}, Size: 2}, 64, fixtures.SphereOccupancy(64, 0.65)
	f, err := field.New(ctx, h.Driver, h.MathEng, cfg)
	require.NoError(b, err)
	defer func() { require.NoError(b, f.Close()) }()

	var views []fixtures.SphereView
	for _, cam := range fixtures.SphereCameras(30, 2.5, 0) {
		views = append(views, fixtures.RenderSphere(cam, 128, 0.6))
	}
	rng := rand.New(rand.NewSource(1))
	batch := field.Batch{RayO: make([]float32, cfg.Rays*3), RayD: make([]float32, cfg.Rays*3), Target: make([]float32, cfg.Rays*4), Bg: make([]float32, cfg.Rays*3)}
	for r := range cfg.Rays {
		v, p := views[rng.Intn(len(views))], rng.Intn(128*128)
		copy(batch.RayO[r*3:r*3+3], v.RayO[p*3:p*3+3])
		copy(batch.RayD[r*3:r*3+3], v.RayD[p*3:p*3+3])
		copy(batch.Target[r*4:r*4+4], v.Target[p*4:p*4+4])
		batch.Bg[r*3] = rng.Float32()
	}
	for range 5 {
		_, err := f.Step(ctx, batch)
		require.NoError(b, err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := f.Step(ctx, batch); err != nil {
			b.Fatal(err)
		}
	}
}
