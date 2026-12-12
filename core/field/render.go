package field

import (
	"context"
	"fmt"
)

// Render renders rays (origins and unit directions, [rays, 3] each) on the constant background bg, in chunks of
// Config.Rays with samples at the step midpoints, and returns their RGB [rays, 3] and opacity [rays].
func (f *Field) Render(ctx context.Context, rayO, rayD []float32, bg [3]float32) (rgb, opacity []float32, err error) {
	if len(rayO)%3 != 0 || len(rayD) != len(rayO) {
		return nil, nil, fmt.Errorf("%w: %d origins and %d directions", ErrBatch, len(rayO), len(rayD))
	}
	total := len(rayO) / 3
	rgb, opacity = make([]float32, total*3), make([]float32, total)
	bgs := make([]float32, f.cfg.Rays*3)
	for i := range bgs {
		bgs[i] = bg[i%3]
	}
	if err := f.upload(f.bg, bgs); err != nil {
		return nil, nil, err
	}
	for start := 0; start < total; start += f.cfg.Rays {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		end := min(start+f.cfg.Rays, total)
		if err := f.upload(f.rayO, rayO[start*3:end*3]); err != nil {
			return nil, nil, err
		}
		if err := f.upload(f.rayD, rayD[start*3:end*3]); err != nil {
			return nil, nil, err
		}
		if err := f.forward(end-start, 0); err != nil {
			return nil, nil, err
		}
		if err := f.download(rgb[start*3:end*3], f.color); err != nil {
			return nil, nil, err
		}
		if err := f.download(opacity[start:end], f.acc); err != nil {
			return nil, nil, err
		}
	}
	return rgb, opacity, nil
}
