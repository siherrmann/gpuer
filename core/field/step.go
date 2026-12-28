package field

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// ErrBatch is returned for a batch or a ray set whose sizes do not match the field.
var ErrBatch = errors.New("batch does not match the field")

// Batch is one training batch of Config.Rays rays.
type Batch struct {
	// RayO are the ray origins, [Rays, 3].
	RayO []float32
	// RayD are the unit ray directions, [Rays, 3].
	RayD []float32
	// Target are the straight-alpha pixel colors, [Rays, 4] (RGB, alpha).
	Target []float32
	// Bg is the background each ray is composited on, [Rays, 3].
	Bg []float32
}

// Step runs one training step on b and returns its loss.
func (f *Field) Step(ctx context.Context, b Batch) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	rays := f.cfg.Rays
	if len(b.RayO) != rays*3 || len(b.RayD) != rays*3 || len(b.Target) != rays*4 || len(b.Bg) != rays*3 {
		return 0, fmt.Errorf("%w: %d origins, %d directions, %d targets, %d backgrounds for %d rays",
			ErrBatch, len(b.RayO), len(b.RayD), len(b.Target), len(b.Bg), rays)
	}
	if err := errors.Join(f.upload(f.rayO, b.RayO), f.upload(f.rayD, b.RayD), f.upload(f.bg, b.Bg), f.upload(f.target, b.Target)); err != nil {
		return 0, err
	}
	f.step++
	if err := f.forward(rays, intconv.To[uint32](f.step)); err != nil {
		return 0, err
	}
	if err := f.backward(); err != nil {
		return 0, err
	}
	if err := f.optimize(); err != nil {
		return 0, err
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	loss := make([]float32, rays)
	if err := f.download(loss, f.loss); err != nil {
		return 0, err
	}
	var sum float64
	for _, v := range loss {
		sum += float64(v)
	}
	return sum, nil
}

// forward marches rays rays (jittered by seed, midpoints for 0), evaluates both networks on their samples and
// composites color and acc.
func (f *Field) forward(rays int, seed uint32) error {
	c, r, n := f.cfg, f.r, rays*f.cfg.Samples
	L := f.layers
	if err := r.run1(backend.KERNEL_RAY_MARCH, rays, []backend.DevicePtr{f.rayO, f.rayD, f.occ, f.pos, f.dir, f.delta},
		intconv.To[int32](rays), intconv.To[int32](c.Samples), intconv.To[int32](c.Steps), intconv.To[int32](c.Grid), c.Box.Lo[0], c.Box.Lo[1], c.Box.Lo[2], c.Box.Size, seed); err != nil {
		return err
	}
	if err := r.run1(backend.KERNEL_HASHGRID_FWD, n*c.Levels, []backend.DevicePtr{f.pos, f.table, f.levelRes, f.feat},
		intconv.To[int32](n), intconv.To[int32](c.Levels), intconv.To[int32](c.Features), intconv.To[int32](c.Log2Table)); err != nil {
		return err
	}
	if err := L[layerDensityIn].forward(r, f.feat, n); err != nil {
		return err
	}
	if err := L[layerDensityOut].forward(r, L[layerDensityIn].output(), n); err != nil {
		return err
	}
	if err := r.run1(backend.KERNEL_SH_ENCODE, n, []backend.DevicePtr{f.dir, f.sh}, intconv.To[int32](n)); err != nil {
		return err
	}
	if err := r.run1(backend.KERNEL_COPY_COLS, n*GeoFeatures, []backend.DevicePtr{L[layerDensityOut].output(), f.colIn},
		intconv.To[int32](n), int32(GeoFeatures), int32(ColorIn), int32(0)); err != nil {
		return err
	}
	if err := r.run1(backend.KERNEL_COPY_COLS, n*SHCoeffs, []backend.DevicePtr{f.sh, f.colIn},
		intconv.To[int32](n), int32(SHCoeffs), int32(ColorIn), int32(GeoFeatures)); err != nil {
		return err
	}
	in := f.colIn
	for _, l := range L[layerColorIn:] {
		if err := l.forward(r, in, n); err != nil {
			return err
		}
		in = l.output()
	}
	return r.run1(backend.KERNEL_VOLUME_RENDER_FWD, rays, []backend.DevicePtr{L[layerDensityOut].output(), L[layerColorOut].output(), f.delta, f.bg, f.color, f.acc},
		intconv.To[int32](rays), intconv.To[int32](c.Samples), int32(GeoFeatures), int32(ColorOut))
}

// backward computes the loss of the last forward over a full batch and the gradients of every parameter.
func (f *Field) backward() error {
	c, r, n, rays, h := f.cfg, f.r, f.n, f.cfg.Rays, f.cfg.Hidden
	L := f.layers
	if err := r.run1(backend.KERNEL_VOLUME_LOSS, rays, []backend.DevicePtr{f.color, f.acc, f.target, f.bg, f.dColor, f.dAcc, f.loss},
		intconv.To[int32](rays), c.AlphaWeight); err != nil {
		return err
	}
	if err := r.fill(f.dGeo, n*GeoFeatures, 0); err != nil {
		return err
	}
	if err := r.run1(backend.KERNEL_VOLUME_RENDER_BWD, rays,
		[]backend.DevicePtr{L[layerDensityOut].output(), L[layerColorOut].output(), f.delta, f.bg, f.dColor, f.dAcc, f.dGeo, f.dRgb},
		intconv.To[int32](rays), intconv.To[int32](c.Samples), int32(GeoFeatures), int32(ColorOut)); err != nil {
		return err
	}
	// The color network's input gradient is only needed for the geometry columns; it adds to the density gradient
	// the renderer left in column 0.
	for _, s := range []struct {
		l              *linear
		dy, dx         backend.DevicePtr
		cols           int
		accumulateInto bool
	}{
		{L[layerColorOut], f.dRgb, f.dH3, h, false},
		{L[layerColorHidden], f.dH3, f.dH2, h, false},
		{L[layerColorIn], f.dH2, f.dGeo, GeoFeatures, true},
		{L[layerDensityOut], f.dGeo, f.dH0, h, false},
		{L[layerDensityIn], f.dH0, f.dFeat, c.encWidth(), false},
	} {
		if err := s.l.backward(r, s.dy, s.dx, s.cols, s.cols, s.accumulateInto, n); err != nil {
			return err
		}
	}
	if err := r.fill(f.dTable, c.tableRows()*c.Features, 0); err != nil {
		return err
	}
	return r.run1(backend.KERNEL_HASHGRID_BWD, n*c.Levels, []backend.DevicePtr{f.pos, f.dFeat, f.levelRes, f.dTable},
		intconv.To[int32](n), intconv.To[int32](c.Levels), intconv.To[int32](c.Features), intconv.To[int32](c.Log2Table))
}

// optimize applies one AdamW step to every layer and to the hash table.
func (f *Field) optimize() error {
	bc1 := float32(1 - math.Pow(adamBeta1, float64(f.step)))
	bc2 := float32(1 - math.Pow(adamBeta2, float64(f.step)))
	for _, l := range f.layers {
		if err := l.adam(f.r, f.cfg.LR, bc1, bc2); err != nil {
			return err
		}
	}
	return f.r.adam(f.table, f.dTable, f.mTable, f.vTable, f.cfg.tableRows()*f.cfg.Features, f.cfg.GridLR, bc1, bc2)
}
