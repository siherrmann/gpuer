package gpuer

import (
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/platform/cuda"
	"github.com/siherrmann/gpuer/platform/rocm"
)

func TestPlatform_String(t *testing.T) {
	tests := []struct {
		name     string
		platform Platform
		want     string
	}{
		{"auto", PLATFORM_AUTO, "auto"},
		{"cpu", PLATFORM_CPU, "cpu"},
		{"cuda", PLATFORM_CUDA, "cuda"},
		{"metal", PLATFORM_METAL, "metal"},
		{"rocm", PLATFORM_RO_CM, "rocm"},
		{"unknown", Platform(999), "unknown"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.platform.String())
		})
	}
}

func TestParsePlatform(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		want      Platform
		expectErr bool
	}{
		{"empty string", "", PLATFORM_AUTO, false},
		{"auto lowercase", "auto", PLATFORM_AUTO, false},
		{"auto spaces", "  auto  ", PLATFORM_AUTO, false},
		{"cpu", "cpu", PLATFORM_CPU, false},
		{"cuda", "cuda", PLATFORM_CUDA, false},
		{"metal", "metal", PLATFORM_METAL, false},
		{"rocm", "rocm", PLATFORM_RO_CM, false},
		{"invalid name", "opencl", PLATFORM_AUTO, true},
		{"upper case CUDA", "CUDA", PLATFORM_CUDA, false},
		{"mixed case Metal", "Metal", PLATFORM_METAL, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, err := ParsePlatform(tt.input)
			if tt.expectErr {
				assert.ErrorContains(t, err, "unknown platform")
				assert.Equal(t, PLATFORM_AUTO, p)
			} else {
				require.NoError(t, err)
				assert.Equal(t, tt.want, p)
			}
		})
	}
}

func TestDetectPlatform(t *testing.T) {
	t.Run("detects platform matching OS", func(t *testing.T) {
		p := DetectPlatform()
		if runtime.GOOS == "darwin" {
			assert.Equal(t, PLATFORM_METAL, p)
		} else {
			assert.Equal(t, expectedDetectedPlatform(), p)
		}
	})
}

func TestDetectPlatformOS(t *testing.T) {
	t.Run("darwin is metal", func(t *testing.T) {
		assert.Equal(t, PLATFORM_METAL, detectPlatformOS("darwin"))
	})

	for _, goos := range []string{"linux", "windows"} {
		t.Run(goos+" is cuda, rocm or cpu", func(t *testing.T) {
			assert.Equal(t, expectedDetectedPlatform(), detectPlatformOS(goos))
		})
	}

	for _, goos := range []string{"freebsd", "openbsd", ""} {
		t.Run("other os "+goos+" falls back to cpu", func(t *testing.T) {
			assert.Equal(t, PLATFORM_CPU, detectPlatformOS(goos))
		})
	}
}

// expectedDetectedPlatform mirrors the documented probe order of
// detectPlatformOS for linux and windows: CUDA, then ROCm, then CPU.
func expectedDetectedPlatform() Platform {
	if cuda.LoadSymbols() == nil {
		return PLATFORM_CUDA
	}
	if rocm.LoadSymbols() == nil {
		return PLATFORM_RO_CM
	}
	return PLATFORM_CPU
}
