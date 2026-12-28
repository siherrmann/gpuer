package torchref

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// supportFiles are the Python modules copied next to every script (importable by name). extract_ref.py additionally reads
// the config directory extract_cfg/ (copied as a whole) and the checkpoints mounted at /models.
var supportFiles = []string{"protocol.py", "dequant.py", "extract_ref.py", "xbase_ref.py"}

// copySupport copies the helper modules and extract_cfg/ into the work directory.
func copySupport(pkgDir, work string) error {
	for _, mod := range supportFiles {
		src, err := os.ReadFile(filepath.Join(pkgDir, mod)) // #nosec G304 -- a file of the test setup
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(work, mod), src, 0o644); err != nil { // #nosec G703 G306 -- a file of the test setup; the container runs as another user and must reach the folder
			return err
		}
	}
	cfgDir := filepath.Join(pkgDir, "extract_cfg")
	ents, err := os.ReadDir(cfgDir)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Join(work, "extract_cfg"), 0o777); err != nil { // #nosec G301 -- the container runs as another user and must reach the folder
		return err
	}
	for _, e := range ents {
		b, err := os.ReadFile(filepath.Join(cfgDir, e.Name())) // #nosec G304 -- a file of the test setup
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(work, "extract_cfg", e.Name()), b, 0o644); err != nil { // #nosec G703 G306 -- a file of the test setup; the container runs as another user and must reach the folder
			return err
		}
	}
	return nil
}

// Probe reports whether the container interpreter can import every named Python module (used by tests that need more than numpy+torch,
// e.g. the gliner/glirel stack of requirements-extract.txt). The error text names the first missing module.
func (e *Env) Probe(modules ...string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	code := "import " + strings.Join(modules, ", ")
	c, reader, err := e.container.Exec(ctx, []string{"python3", "-c", code})
	if err != nil {
		return err
	}
	out, _ := io.ReadAll(reader)
	if c != 0 {
		return fmt.Errorf("exit %d: %s", c, lastLine(string(out)))
	}
	return nil
}

func lastLine(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.LastIndexByte(s, '\n'); i >= 0 {
		return s[i+1:]
	}
	return s
}

// RequireModules skips t with a clear message when the reference environment lacks the modules.
func (e *Env) RequireModules(t *testing.T, modules ...string) {
	t.Helper()
	if err := e.Probe(modules...); err != nil {
		t.Skipf("torchref: python modules %v unavailable (%v); the container image lacks them; add gpuer/tests/torchref/requirements-extract.txt to the Dockerfile "+
			"and rebuild the container image (Dockerfile) with it", modules, err)
	}
}

// modelsDir is the host directory with the GLiNER/GLiREL checkpoints, modelrunner/.cache/grapher-models next to this
// module; "" when it does not exist.
func modelsDir(pkgDir string) string {
	d := filepath.Join(pkgDir, "..", "..", "..", "modelrunner", ".cache", "grapher-models")
	if abs, err := filepath.Abs(d); err == nil {
		if st, err := os.Stat(abs); err == nil && st.IsDir() {
			return abs
		}
	}
	return ""
}
