package field

import (
	"errors"
	"fmt"
	"math"
)

// The fixed widths of the networks. The bf16 GEMM needs ld % 8 == 0 for its row-K operands and ld % 4 == 0 for its
// K-major ones, so every width a layer reads or writes is a multiple of 8: the color output is padded from 3 to 8.
const (
	// GeoFeatures is the width of the density network's output; column 0 is the raw density.
	GeoFeatures = 16
	// SHCoeffs is the number of spherical-harmonics coefficients of the view direction (degree 4).
	SHCoeffs = 16
	// ColorIn is the width of the color network's input: the geometry features followed by the SH coefficients.
	ColorIn = GeoFeatures + SHCoeffs
	// ColorOut is the width of the color network's output; columns 0..2 are the raw RGB.
	ColorOut = 8
)

// ErrConfig is returned for a configuration the field cannot be built from.
var ErrConfig = errors.New("invalid field config")

// Box is the axis-aligned cube [Lo, Lo + Size]^3 the field lives in.
type Box struct {
	// Lo is the lower corner.
	Lo [3]float32
	// Size is the edge length.
	Size float32
}

// Config describes a field and its training.
type Config struct {
	// Levels is the number of hash grid levels.
	Levels int
	// Features is the number of features per level (at most 8).
	Features int
	// Log2Table is log2 of the table rows per level.
	Log2Table int
	// BaseRes is the resolution of the coarsest level.
	BaseRes int
	// MaxRes is the resolution of the finest level.
	MaxRes int
	// Hidden is the width of the hidden layers.
	Hidden int
	// Rays is the number of rays per training batch and per render chunk.
	Rays int
	// Samples is the number of sample slots per ray.
	Samples int
	// Steps is the number of march steps across the box diagonal.
	Steps int
	// LR is the learning rate of the networks.
	LR float32
	// GridLR is the learning rate of the hash table.
	GridLR float32
	// AlphaWeight weighs the opacity term of the loss.
	AlphaWeight float32
	// Box is the region the field covers.
	Box Box
	// Grid is the edge of the occupancy grid.
	Grid int
	// Occupancy holds Grid^3 cells, index (x*Grid + y)*Grid + z; a cell above 0.5 is sampled.
	Occupancy []float32
	// Seed makes the initial weights reproducible.
	Seed int64
}

// DefaultConfig is the configuration of the paper-sized field; Box, Grid and Occupancy are the caller's.
func DefaultConfig() Config {
	return Config{
		Levels: 16, Features: 2, Log2Table: 19, BaseRes: 16, MaxRes: 2048, Hidden: 64,
		Rays: 4096, Samples: 64, Steps: 1024, LR: 3e-3, GridLR: 1e-2, AlphaWeight: 0.1,
	}
}

// Validate reports a configuration the field cannot be built from, wrapping ErrConfig.
func (c Config) Validate() error {
	switch {
	case c.Levels < 1 || c.Levels > 64:
		return fmt.Errorf("%w: levels %d not in [1, 64]", ErrConfig, c.Levels)
	case c.Features < 1 || c.Features > 8:
		return fmt.Errorf("%w: features %d not in [1, 8]", ErrConfig, c.Features)
	case c.Levels*c.Features%8 != 0:
		return fmt.Errorf("%w: levels*features %d is not a multiple of 8", ErrConfig, c.Levels*c.Features)
	case c.Log2Table < 4 || c.Log2Table > 24:
		return fmt.Errorf("%w: log2Table %d not in [4, 24]", ErrConfig, c.Log2Table)
	case c.BaseRes < 1 || c.MaxRes < c.BaseRes || c.MaxRes > 1<<16:
		return fmt.Errorf("%w: resolutions %d..%d", ErrConfig, c.BaseRes, c.MaxRes)
	case c.Hidden < 8 || c.Hidden > 1024 || c.Hidden%8 != 0:
		return fmt.Errorf("%w: hidden %d is not a multiple of 8 in [8, 1024]", ErrConfig, c.Hidden)
	case c.Rays < 1 || c.Rays > 1<<24 || c.Samples < 1 || c.Samples > 1<<24 || c.Steps < 1 || c.Steps > 1<<20 ||
		int64(c.Rays)*int64(c.Samples) > 1<<24:
		return fmt.Errorf("%w: rays %d, samples %d, steps %d", ErrConfig, c.Rays, c.Samples, c.Steps)
	case !(c.LR > 0) || !(c.GridLR > 0) || !(c.AlphaWeight >= 0):
		return fmt.Errorf("%w: learning rates %g, %g and alpha weight %g", ErrConfig, c.LR, c.GridLR, c.AlphaWeight)
	case !(c.Box.Size > 0) || math.IsInf(float64(c.Box.Size), 0):
		return fmt.Errorf("%w: box size %g", ErrConfig, c.Box.Size)
	case c.Grid < 1 || c.Grid > 1024:
		return fmt.Errorf("%w: grid %d not in [1, 1024]", ErrConfig, c.Grid)
	case len(c.Occupancy) != c.Grid*c.Grid*c.Grid:
		return fmt.Errorf("%w: occupancy has %d cells, want %d", ErrConfig, len(c.Occupancy), c.Grid*c.Grid*c.Grid)
	case int64(c.Rays)*int64(c.Samples)*int64(max(c.Hidden, c.encWidth(), ColorIn)) > math.MaxInt32 ||
		int64(c.tableRows())*int64(c.Features) > math.MaxInt32:
		return fmt.Errorf("%w: a buffer exceeds the int32 element count of the kernels", ErrConfig)
	}
	return nil
}

// encWidth is the width of the hash encoding, the input of the density network.
func (c Config) encWidth() int { return c.Levels * c.Features }

// tableRows is the number of hash table rows over all levels.
func (c Config) tableRows() int { return c.Levels << c.Log2Table }

// levelResolutions are floor(BaseRes * growth^l), with growth chosen so that the last level is MaxRes; the 1e-6
// keeps rounding in growth^l from flooring an exact resolution such as MaxRes one below.
func (c Config) levelResolutions() []float32 {
	res := make([]float32, c.Levels)
	growth := 1.0
	if c.Levels > 1 {
		growth = math.Exp((math.Log(float64(c.MaxRes)) - math.Log(float64(c.BaseRes))) / float64(c.Levels-1))
	}
	for l := range res {
		res[l] = float32(math.Floor(float64(c.BaseRes)*math.Pow(growth, float64(l)) + 1e-6))
	}
	return res
}
