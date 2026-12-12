//go:build metal || darwin

package math

import (
	"embed"
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// The trainer kernels (gpuer/trainer) live in their own Metal library, compiled the first time one of
// them is dispatched. They are ports of platform/rocm/shaders/training_*.hip written without access to
// Apple hardware, so they must not be able to break the inference library: a compile error here fails the
// trainer's dispatch ("kernel not found or failed compilation") and nothing else.

//go:embed training/*.metal
var trainingFS embed.FS

// trainingSources is the order the files are concatenated in: each uses what the ones before it define.
var trainingSources = []string{
	"common.metal",
	"training_elementwise.metal",
	"training_norm.metal",
	"training_rope.metal",
	"training_transform.metal",
	"training_loss.metal",
	"training_optim.metal",
	"training_field.metal",
	"training_gemm2.metal",
	"training_moe.metal",
	"training_attention.metal",
	"training_attention_gemm.metal",
	"training_deltanet.metal",
	"training_lora.metal",
	"training_flash.metal",
}

var trainingKernels = func() map[string]bool {
	m := map[string]bool{}
	for _, n := range backend.TrainingKernelNames() {
		m[n] = true
	}
	return m
}()

// libraryFor is the library that defines kernelName.
func (e *MathEngine) libraryFor(kernelName string) (uintptr, error) {
	if !trainingKernels[kernelName] {
		return e.library, nil
	}
	e.trainMu.Lock()
	defer e.trainMu.Unlock()
	if e.trainLibrary != 0 {
		return e.trainLibrary, nil
	}
	var src string
	for _, name := range trainingSources {
		b, err := trainingFS.ReadFile("training/" + name)
		if err != nil {
			return 0, fmt.Errorf("reading embedded trainer shader %s: %w", name, err)
		}
		src += string(b) + "\n"
	}
	lib, err := e.loader.CompileLibrary(e.driver.DeviceHandle(), src)
	if err != nil {
		return 0, fmt.Errorf("failed to compile the trainer MSL library: %w", err)
	}
	e.trainLibrary = lib
	return lib, nil
}
