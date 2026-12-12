package gpuer

import (
	"fmt"
	"runtime"
	"strings"

	"github.com/siherrmann/gpuer/platform/cuda"
	"github.com/siherrmann/gpuer/platform/rocm"
)

const (
	PLATFORM_AUTO  Platform = iota // the backend of this machine, see DetectPlatform
	PLATFORM_CPU                   // the portable Go backend, available everywhere
	PLATFORM_CUDA                  // NVIDIA, through the CUDA driver library
	PLATFORM_METAL                 // Apple Silicon, through Metal (darwin only)
	PLATFORM_RO_CM                 // AMD, through the HIP runtime library
)

// Platform: the hardware-backend enum, its string forms, and auto-detection.
// Split out of gpuer.go so that file is the Gpuer type and its lifecycle,
// matching the one-file-per-concern layout of github.com/siherrmann/queuer.

// Platform defines the hardware compute backends supported by gpuer.
type Platform int

// String is the name the command line and ParsePlatform use.
func (p Platform) String() string {
	switch p {
	case PLATFORM_AUTO:
		return "auto"
	case PLATFORM_CPU:
		return "cpu"
	case PLATFORM_CUDA:
		return "cuda"
	case PLATFORM_METAL:
		return "metal"
	case PLATFORM_RO_CM:
		return "rocm"
	default:
		return "unknown"
	}
}

// ParsePlatform is the inverse of Platform.String, case and space insensitive.
// An empty name is PLATFORM_AUTO; an unknown one is an error.
func ParsePlatform(name string) (Platform, error) {
	name = strings.ToLower(strings.TrimSpace(name))
	switch name {
	case "", "auto":
		return PLATFORM_AUTO, nil
	case "cpu":
		return PLATFORM_CPU, nil
	case "cuda":
		return PLATFORM_CUDA, nil
	case "metal":
		return PLATFORM_METAL, nil
	case "rocm":
		return PLATFORM_RO_CM, nil
	default:
		return PLATFORM_AUTO, fmt.Errorf("unknown platform: %q", name)
	}
}

// Gpuer represents the initialized compute engine, memory manager, and driver.

// DetectPlatform is the backend of this machine: Metal on darwin, else CUDA,
// then ROCm, then the CPU backend.
func DetectPlatform() Platform {
	return detectPlatformOS(runtime.GOOS)
}

func detectPlatformOS(goos string) Platform {
	switch goos {
	case "darwin":
		return PLATFORM_METAL
	case "linux", "windows":
		if err := cuda.LoadSymbols(); err == nil {
			return PLATFORM_CUDA
		}
		if err := rocm.LoadSymbols(); err == nil {
			return PLATFORM_RO_CM
		}
		return PLATFORM_CPU
	default:
		return PLATFORM_CPU
	}
}
