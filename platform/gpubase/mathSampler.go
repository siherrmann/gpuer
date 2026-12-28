package gpubase

import (
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

var _ backend.RoundSampler = (*MathEngineBase)(nil)

// SampleRound runs the device sampler (sampler_round_kernel in shaders/sampler.*): one
// 256-thread block per sequence turns the top-K candidates of its tile rows into the
// round's tokens (see backend.RoundSampler for the contract).
func (e *MathEngineBase) SampleRound(ctx backend.DriverContext, a backend.SampleRoundArgs) error {
	if a.Rows < 1 {
		return nil
	}
	if a.K < 1 || a.K > backend.SamplerMaxCandidates || a.Tile < 1 || a.Tile > backend.SamplerMaxTile {
		return fmt.Errorf("sampler_round: K=%d (max %d), tile=%d (max %d)", a.K, backend.SamplerMaxCandidates, a.Tile, backend.SamplerMaxTile)
	}
	fn := e.getKernel(backend.KERNEL_SAMPLER_ROUND)
	if fn == nil {
		return errors.New("sampler_round_kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, a.Rows, 1, 1, 256, 1, 1, 0, ctx.Stream,
		a.TopV, a.TopI, a.Meta, a.Tree, a.Hist, a.GramScores, a.GramIdx, a.Out,
		int32(a.Tile), int32(a.K), intconv.To[int32](a.HistCap), intconv.To[int32](a.GramWidth), intconv.Wrap[uint32](a.Seed), uint32(a.Seed>>32))
}
