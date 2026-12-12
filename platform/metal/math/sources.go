package math

import (
	"embed"
	"fmt"
	"strings"
)

// Platform-independent part of the Metal kernel library: the embedded MSL sources and their concatenation. Deliberately free of
// build tags so that the source / kernel-name consistency can be unit-tested on any host (sources_test.go). All inference kernels
// are ONE library: since W35 there is no separate verify / packed library (their files kv_tree.metal and packed.metal
// live in shaders/ like every other kernel). UNTESTED ON APPLE HARDWARE.

//go:embed shaders/*.metal
var shadersFS embed.FS

// librarySource returns the concatenated MSL source of the inference library: common.metal first (shared helpers), then every other
// file of shaders/ in file-name order. The order matters where a file instantiates templates / uses helpers of another one
// (quantization_moe.metal after quantization.metal, attention_sink.metal and kv_quant.metal after attention.metal); the
// file names are chosen so that the alphabetical order satisfies this, and sources_test.go pins it.
func librarySource() (string, error) {
	var sb strings.Builder
	common, err := shadersFS.ReadFile("shaders/common.metal")
	if err != nil {
		return "", fmt.Errorf("failed to read embedded common.metal: %w", err)
	}
	sb.Write(common)
	sb.WriteString("\n")
	files, err := shadersFS.ReadDir("shaders")
	if err != nil {
		return "", fmt.Errorf("failed to read embedded shaders directory: %w", err)
	}
	for _, file := range files {
		if file.IsDir() || file.Name() == "common.metal" {
			continue
		}
		content, err := shadersFS.ReadFile("shaders/" + file.Name())
		if err != nil {
			return "", fmt.Errorf("failed to read embedded shader %s: %w", file.Name(), err)
		}
		sb.Write(content)
		sb.WriteString("\n")
	}
	return sb.String(), nil
}
