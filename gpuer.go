package gpuer

import (
	"fmt"
	"io"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"
	"github.com/siherrmann/gpuer/platform/cuda"
	cudamath "github.com/siherrmann/gpuer/platform/cuda/math"
	"github.com/siherrmann/gpuer/platform/rocm"
	rocmmath "github.com/siherrmann/gpuer/platform/rocm/math"
)

// Gpuer is one initialised platform: its driver, its math engine and its
// memory manager, closed together by Close.
type Gpuer struct {
	Driver backend.GPUDriver
	Engine backend.MathEngine
	mem    backend.MemoryManager
}

// Memory is the memory manager of the platform, nil when none was wired.
func (g *Gpuer) Memory() backend.MemoryManager {
	return g.mem
}

// Option configures top-level Gpuer initialization.
type Option func(*gpuerConfig)

type gpuerConfig struct {
	qos backend.GPUQoS
}

// WithQoS runs the platform at a quality-of-service class other than the
// background default.
func WithQoS(qos backend.GPUQoS) Option {
	return func(c *gpuerConfig) {
		c.qos = qos
	}
}

// New initialises a platform, at the background quality-of-service class
// unless WithQoS says otherwise. PLATFORM_AUTO resolves to the backend of this
// machine (DetectPlatform). The CPU backend is the one that always works; a
// missing vendor library or an unknown platform is an error, never a silent
// fallback.
func New(platform Platform, opts ...Option) (*Gpuer, error) {
	cfg := gpuerConfig{qos: backend.QO_S_BACKGROUND}
	for _, opt := range opts {
		opt(&cfg)
	}
	qos := cfg.qos
	if platform == PLATFORM_AUTO {
		platform = DetectPlatform()
	}

	var d backend.GPUDriver
	var e backend.MathEngine
	var m backend.MemoryManager
	var err error

	switch platform {
	case PLATFORM_CPU:
		drv := cpu.NewDriver()
		drv.SetQoS(qos)
		if err = drv.Init(); err != nil {
			return nil, fmt.Errorf("failed to initialize CPU driver: %w", err)
		}
		me := cpumath.NewMathEngine(drv)
		m = cpu.NewMemoryManager(drv)
		d = drv
		e = me

	case PLATFORM_CUDA:
		drv := cuda.NewDriver()
		drv.SetQoS(qos)
		if err = drv.Init(); err != nil {
			return nil, fmt.Errorf("failed to initialize CUDA driver: %w", err)
		}
		me, err := cudamath.NewMathEngine(drv)
		if err != nil {
			return nil, fmt.Errorf("failed to initialize CUDA math engine: %w", err)
		}
		m = cuda.NewMemoryManager(drv)
		d = drv
		e = me

	case PLATFORM_METAL:
		d, e, m, err = newMetalEngine(qos)
		if err != nil {
			return nil, err
		}

	case PLATFORM_RO_CM:
		drv := rocm.NewDriver()
		drv.SetQoS(qos)
		if err = drv.Init(); err != nil {
			return nil, fmt.Errorf("failed to initialize ROCm driver: %w", err)
		}
		me, err := rocmmath.NewMathEngine(drv)
		if err != nil {
			return nil, fmt.Errorf("failed to initialize ROCm math engine: %w", err)
		}
		m = rocm.NewMemoryManager(drv)
		d = drv
		e = me

	default:
		return nil, fmt.Errorf("unsupported platform: %d", platform)
	}

	return &Gpuer{
		Driver: d,
		Engine: e,
		mem:    m,
	}, nil
}

// NewFromDriver wires a driver, math engine and memory manager the caller
// built itself, for a test or an embedding that does its own detection.
func NewFromDriver(d backend.GPUDriver, e backend.MathEngine, m backend.MemoryManager) *Gpuer {
	return &Gpuer{
		Driver: d,
		Engine: e,
		mem:    m,
	}
}

// Close releases the memory manager, the engine and the driver and clears
// them, so a second Close is a no-op. It returns the first error it saw.
func (g *Gpuer) Close() error {
	var firstErr error
	if g.mem != nil {
		if err := g.mem.Close(); err != nil {
			firstErr = err
		}
		g.mem = nil
	}
	if g.Engine != nil {
		if closer, ok := g.Engine.(io.Closer); ok {
			if err := closer.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		g.Engine = nil
	}
	if g.Driver != nil {
		if closer, ok := g.Driver.(io.Closer); ok {
			if err := closer.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		g.Driver = nil
	}
	return firstErr
}
