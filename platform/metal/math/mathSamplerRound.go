//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathSamplerRound.go: the device sampler on Metal (backend.RoundSampler). The kernel
// is shaders/sampler.metal. UNTESTED ON HARDWARE (written on a machine without a Mac;
// the reference is platform/rocm/shaders/sampler.hip, the CPU twin in platform/cpu/math).

const samplerRoundKernel = backend.KERNEL_SAMPLER_ROUND

var _ backend.RoundSampler = (*MathEngine)(nil)

// SamplerRoundSupported reports whether the compiled library carries the kernel.
func (e *MathEngine) SamplerRoundSupported() bool {
	if err := e.initLoader(); err != nil {
		return false
	}
	return e.getKernelPS(samplerRoundKernel) != 0
}

// SampleRound runs the sampler: one threadgroup per sequence (see backend.RoundSampler).
func (e *MathEngine) SampleRound(ctx backend.DriverContext, a backend.SampleRoundArgs) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	if a.Rows < 1 {
		return nil
	}
	if a.K < 1 || a.K > backend.SamplerMaxCandidates || a.Tile < 1 || a.Tile > backend.SamplerMaxTile {
		return fmt.Errorf("sampler_round: K=%d (max %d), tile=%d (max %d)", a.K, backend.SamplerMaxCandidates, a.Tile, backend.SamplerMaxTile)
	}
	ps := e.getKernelPS(samplerRoundKernel)
	if ps == 0 {
		return fmt.Errorf("%s not found", samplerRoundKernel)
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32(a.Rows), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{a.TopV, a.TopI, a.Meta, a.Tree, a.Hist, a.GramScores, a.GramIdx, a.Out},
		[]any{int32(a.Tile), int32(a.K), int32(a.HistCap), int32(a.GramWidth), uint32(a.Seed), uint32(a.Seed >> 32)}, e.getQueue(ctx))
}
