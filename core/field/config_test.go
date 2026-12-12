package field

import (
	"errors"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestDefaultConfig(t *testing.T) {
	t.Run("paper sized field with the caller's region left open", func(t *testing.T) {
		c := DefaultConfig()
		assert.Equal(t, 16, c.Levels)
		assert.Equal(t, 2, c.Features)
		assert.Equal(t, 19, c.Log2Table)
		assert.Equal(t, 16, c.BaseRes)
		assert.Equal(t, 2048, c.MaxRes)
		assert.Equal(t, 64, c.Hidden)
		assert.Equal(t, 4096, c.Rays)
		assert.Equal(t, 64, c.Samples)
		assert.Equal(t, 1024, c.Steps)
		assert.Equal(t, float32(3e-3), c.LR)
		assert.Equal(t, float32(1e-2), c.GridLR)
		assert.Equal(t, float32(0.1), c.AlphaWeight)
		assert.Zero(t, c.Grid)
		assert.Nil(t, c.Occupancy)
	})
	t.Run("valid once the region is set", func(t *testing.T) {
		c := DefaultConfig()
		c.Box, c.Grid, c.Occupancy = Box{Size: 1}, 2, make([]float32, 8)
		assert.NoError(t, c.Validate())
	})
}

func TestConfig_Validate(t *testing.T) {
	t.Run("accepts the test config", func(t *testing.T) {
		assert.NoError(t, testConfig().Validate())
	})
	for _, tc := range []struct {
		name   string
		modify func(c *Config)
	}{
		{"rejects no levels", func(c *Config) { c.Levels = 0 }},
		{"rejects more than 8 features", func(c *Config) { c.Features = 16 }},
		{"rejects an encoding width that is not a multiple of 8", func(c *Config) { c.Features = 3 }},
		{"rejects a tiny table", func(c *Config) { c.Log2Table = 2 }},
		{"rejects a max resolution below the base", func(c *Config) { c.MaxRes = 1 }},
		{"rejects a hidden width that is not a multiple of 8", func(c *Config) { c.Hidden = 12 }},
		{"rejects no rays", func(c *Config) { c.Rays = 0 }},
		{"rejects no steps", func(c *Config) { c.Steps = 0 }},
		{"rejects a NaN learning rate", func(c *Config) { c.LR = float32(math.NaN()) }},
		{"rejects a negative alpha weight", func(c *Config) { c.AlphaWeight = -1 }},
		{"rejects an empty box", func(c *Config) { c.Box.Size = 0 }},
		{"rejects an infinite box", func(c *Config) { c.Box.Size = float32(math.Inf(1)) }},
		{"rejects an occupancy of the wrong size", func(c *Config) { c.Occupancy = c.Occupancy[:7] }},
		{"rejects batches beyond the int32 range of the kernels", func(c *Config) { c.Rays, c.Samples, c.Hidden = 1<<14, 1<<10, 1024 }},
		{"rejects a table beyond the int32 range of the kernels", func(c *Config) { c.Levels, c.Log2Table, c.Features = 64, 24, 8 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := testConfig()
			tc.modify(&c)
			assert.True(t, errors.Is(c.Validate(), ErrConfig))
		})
	}
}

func FuzzConfig_Validate(f *testing.F) {
	f.Add(16, 2, 19, 16, 2048, 64, 4096, 64, 1024, 8)
	f.Add(2, 4, 4, 2, 4, 8, 3, 2, 8, 2)
	f.Fuzz(func(t *testing.T, levels, features, log2Table, baseRes, maxRes, hidden, rays, samples, steps, grid int) {
		if grid < 0 || grid > 64 {
			return
		}
		c := Config{Levels: levels, Features: features, Log2Table: log2Table, BaseRes: baseRes, MaxRes: maxRes, Hidden: hidden,
			Rays: rays, Samples: samples, Steps: steps, LR: 1, GridLR: 1, Box: Box{Size: 1}, Grid: grid, Occupancy: make([]float32, grid*grid*grid)}
		if c.Validate() != nil {
			return
		}
		n := int64(c.Rays) * int64(c.Samples)
		assert.LessOrEqual(t, n*int64(max(c.Hidden, c.encWidth(), ColorIn)), int64(math.MaxInt32))
		assert.LessOrEqual(t, int64(c.tableRows())*int64(c.Features), int64(math.MaxInt32))
		assert.Len(t, c.levelResolutions(), c.Levels)
	})
}

func TestConfig_encWidth(t *testing.T) {
	t.Run("levels times features", func(t *testing.T) {
		assert.Equal(t, 32, DefaultConfig().encWidth())
	})
}

func TestConfig_tableRows(t *testing.T) {
	t.Run("rows of every level", func(t *testing.T) {
		assert.Equal(t, 16<<19, DefaultConfig().tableRows())
	})
}

func TestConfig_levelResolutions(t *testing.T) {
	t.Run("grows geometrically from base to max", func(t *testing.T) {
		res := DefaultConfig().levelResolutions()
		assert.Len(t, res, 16)
		assert.Equal(t, float32(16), res[0])
		assert.Equal(t, float32(2048), res[15])
		for l := 1; l < len(res); l++ {
			assert.Greater(t, res[l], res[l-1])
			assert.Equal(t, float32(math.Floor(float64(res[l]))), res[l])
		}
	})
	t.Run("one level is the base resolution", func(t *testing.T) {
		c := testConfig()
		c.Levels = 1
		assert.Equal(t, []float32{2}, c.levelResolutions())
	})
	t.Run("small test field", func(t *testing.T) {
		assert.Equal(t, []float32{2, 4}, testConfig().levelResolutions())
	})
}
