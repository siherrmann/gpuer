// Package torchref runs PyTorch reference computations in a container and
// returns the results to a Go test.
//
// Why this exists: every numeric gate in tests/shaders compares a Metal kernel
// either against another Metal kernel or against a float64 oracle written in
// this repo. Both have the same blind spot — a misunderstanding of what a layer
// is supposed to compute is shared by the kernel and the oracle, so the test
// agrees with the bug. That is not hypothetical here: cpuQ4KGemv encoded a
// non-ggml Q4_K sub-block layout for several rounds and its test passed the
// whole time, because the test data left 10 of 12 scale bytes at zero, which
// made the wrong layout unobservable.
//
// PyTorch is an independent implementation written by other people, so it does
// not share this repo's misunderstandings. That is the entire value.
//
// Cost and gating: the container is built once (Docker caches the image) and
// started once per test binary, then reused for every reference call. Tests
// skip cleanly when no Docker daemon is reachable, so this never becomes a
// hard requirement for running the suite — the existing oracles remain the
// first line of defence and these are the cross-check.
package torchref

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/moby/moby/api/types/container"
	"github.com/moby/moby/api/types/mount"
	"github.com/testcontainers/testcontainers-go"
	"github.com/testcontainers/testcontainers-go/wait"
)

// Env is a started reference container plus the host directory bind-mounted
// into it as /work.
type Env struct {
	container testcontainers.Container
	work      string
	// runs numbers the per-call folders under work. Every call gets a fresh
	// one: a bind mount (Docker on macOS above all) can serve a rewritten
	// file with its old length, so a file name is never written twice.
	runs atomic.Uint64
}

var (
	shared     *Env
	sharedErr  error
	sharedOnce sync.Once
)

// Shared returns the process-wide reference container (started on first use) or skips t when no Docker daemon is reachable.
func Shared(t *testing.T) *Env {
	t.Helper()
	sharedOnce.Do(func() {
		shared, sharedErr = start()
	})
	if sharedErr != nil {
		t.Skipf("PyTorch reference environment unavailable (%v); "+
			"start Docker to run the cross-checks", sharedErr)
	}
	return shared
}

func start() (*Env, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()

	_, thisFile, _, _ := runtime.Caller(0)
	pkgDir := filepath.Dir(thisFile)

	work, err := os.MkdirTemp("", "torchref-*")
	if err != nil {
		return nil, err
	}
	if err := os.Chmod(work, 0o777); err != nil { // #nosec G302 -- the container runs as another user and must reach the folder
		return nil, err
	}
	if err := copySupport(pkgDir, work); err != nil {
		return nil, err
	}

	req := testcontainers.ContainerRequest{
		FromDockerfile: testcontainers.FromDockerfile{
			Context:    pkgDir,
			Dockerfile: "Dockerfile",
			KeepImage:  true,
		},
		WaitingFor: wait.ForExec([]string{"python3", "-c", "import torch"}).WithStartupTimeout(10 * time.Minute),
		HostConfigModifier: func(hc *container.HostConfig) {
			// Mounts, not Binds: a "C:\path:/target" bind string is rejected on Windows hosts (the drive colon)
			hc.Mounts = append(hc.Mounts, mount.Mount{Type: mount.TypeBind, Source: work, Target: "/work"})
			if m := modelsDir(pkgDir); m != "" {
				hc.Mounts = append(hc.Mounts, mount.Mount{Type: mount.TypeBind, Source: m, Target: "/models", ReadOnly: true})
			}
		},
	}
	c, err := testcontainers.GenericContainer(ctx, testcontainers.GenericContainerRequest{
		ContainerRequest: req,
		Started:          true,
	})
	if err != nil {
		_ = os.RemoveAll(work)
		return nil, err
	}
	return &Env{container: c, work: work}, nil
}

// Tensor is a flat float32 buffer plus its shape.
type Tensor struct {
	Shape []int
	Data  []float32
}

// T is a tensor of this shape over data, in row-major order.
func T(data []float32, shape ...int) Tensor { return Tensor{Shape: shape, Data: data} }

// Run executes a reference script in the container and returns the tensors it
// wrote, for a script that needs no weight blobs.
func (e *Env) Run(t *testing.T, script string, params map[string]any, inputs map[string]Tensor) map[string]Tensor {
	return e.RunWithBlobs(t, script, params, inputs, nil)
}

// RunWithBlobs executes a reference script in the container with the input
// tensors and the raw weight blobs it asks for, and returns the tensors it
// wrote. The reference values come from PyTorch, never from gpuer.
func (e *Env) RunWithBlobs(t *testing.T, script string, params map[string]any,
	inputs map[string]Tensor, blobs map[string][]byte) map[string]Tensor {
	t.Helper()

	name := fmt.Sprintf("run-%d", e.runs.Add(1))
	dir := filepath.Join(e.work, name)
	if err := os.Mkdir(dir, 0o777); err != nil { // #nosec G301 -- the container runs as another user and must reach the folder
		t.Fatalf("torchref: run folder: %v", err)
	}
	// The container user writes the outputs here; Mkdir's mode is cut by the umask.
	if err := os.Chmod(dir, 0o777); err != nil { // #nosec G302 -- the container runs as another user and must reach the folder
		t.Fatalf("torchref: run folder: %v", err)
	}
	defer func() { _ = os.RemoveAll(dir) }()

	manifest := map[string]any{}
	blobNames := []string{}
	for name, b := range blobs {
		if err := os.WriteFile(filepath.Join(dir, name+".u8"), b, 0o644); err != nil { // #nosec G306 -- the container runs as another user and must reach the folder
			t.Fatalf("torchref: write blob %s: %v", name, err)
		}
		blobNames = append(blobNames, name)
	}
	manifest["blobs"] = blobNames
	shapes := map[string][]int{}
	for name, tensor := range inputs {
		if err := writeF32(filepath.Join(dir, name+".bin"), tensor.Data); err != nil {
			t.Fatalf("torchref: write %s: %v", name, err)
		}
		shapes[name] = tensor.Shape
	}
	manifest["tensors"] = shapes
	if params == nil {
		params = map[string]any{}
	}
	manifest["params"] = params
	blob, err := json.Marshal(manifest)
	if err != nil {
		t.Fatalf("torchref: manifest: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "in.json"), blob, 0o644); err != nil { // #nosec G306 -- the container runs as another user and must reach the folder
		t.Fatalf("torchref: write manifest: %v", err)
	}

	// The helper modules stay in /work itself; protocol.py finds the run folder next to the script.
	full := "import sys; sys.path.insert(0, " + strconv.Quote("/work") + ")\n" + script
	if err := os.WriteFile(filepath.Join(dir, "script.py"), []byte(full), 0o644); err != nil { // #nosec G306 -- the container runs as another user and must reach the folder
		t.Fatalf("torchref: write script: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	c, reader, err := e.container.Exec(ctx, []string{"python3", "/work/" + name + "/script.py"})
	if err != nil {
		t.Fatalf("torchref: exec: %v", err)
	}
	outBytes, _ := io.ReadAll(reader)
	code, out := c, string(outBytes)
	if code != 0 {
		t.Fatalf("torchref: script failed (exit %d):\n%s", code, out)
	}

	mblob, err := os.ReadFile(filepath.Join(dir, "out.json")) // #nosec G304 -- a file of the test setup
	if err != nil {
		t.Fatalf("torchref: script produced no output manifest (stdout:\n%s)", out)
	}
	var outMan struct {
		Tensors map[string][]int `json:"tensors"`
	}
	if err := json.Unmarshal(mblob, &outMan); err != nil {
		t.Fatalf("torchref: output manifest: %v", err)
	}
	res := map[string]Tensor{}
	for name, shape := range outMan.Tensors {
		data, err := readF32(filepath.Join(dir, "out_"+name+".bin"))
		if err != nil {
			t.Fatalf("torchref: read %s: %v", name, err)
		}
		res[name] = Tensor{Shape: shape, Data: data}
	}
	return res
}

func writeF32(path string, v []float32) error {
	buf := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(f))
	}
	return os.WriteFile(path, buf, 0o644) // #nosec G306 -- the container runs as another user and must reach the folder
}

func readF32(path string) ([]float32, error) {
	buf, err := os.ReadFile(path) // #nosec G304 -- a file of the test setup
	if err != nil {
		return nil, err
	}
	out := make([]float32, len(buf)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*i:]))
	}
	return out, nil
}
