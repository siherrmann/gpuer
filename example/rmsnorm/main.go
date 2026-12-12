// Command rmsnorm is gpuer's minimal getting-started example: initialize the
// GPU platform, upload a small tensor, run one real kernel (RMSNorm) on it,
// and read the result back. This file is compiled by CI (see
// .github/workflows/coverage.yml) so it can't drift from the real API.
package main

import (
	"fmt"
	"log"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
)

func main() {
	g, err := gpuer.New(gpuer.PLATFORM_AUTO)
	if err != nil {
		log.Fatalf("gpuer.New: %v", err)
	}

	stream, err := g.Driver.CreateStream()
	if err != nil {
		log.Fatalf("CreateStream: %v", err)
	}
	defer func() { _ = g.Driver.DestroyStream(stream) }()

	ctx := backend.DriverContext{Driver: g.Driver, Stream: stream}

	const hiddenDim = 8
	in := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	gamma := []float32{1, 1, 1, 1, 1, 1, 1, 1}

	dIn, err := backend.AllocSlice(g.Driver, in)
	if err != nil {
		log.Fatalf("AllocSlice(in): %v", err)
	}
	dGamma, err := backend.AllocSlice(g.Driver, gamma)
	if err != nil {
		log.Fatalf("AllocSlice(gamma): %v", err)
	}
	dOut, err := g.Driver.Alloc(int64(hiddenDim) * 4)
	if err != nil {
		log.Fatalf("Alloc(out): %v", err)
	}

	if err := g.Engine.RMSNorm(ctx, dIn, dGamma, dOut, 1, hiddenDim, 1e-5); err != nil {
		log.Fatalf("RMSNorm: %v", err)
	}
	if err := g.Driver.SynchronizeDevice(); err != nil {
		log.Fatalf("SynchronizeDevice: %v", err)
	}

	out := make([]float32, hiddenDim)
	if err := backend.ReadSlice(g.Driver, dOut, out); err != nil {
		log.Fatalf("ReadSlice: %v", err)
	}

	fmt.Printf("platform: %s\nin:  %v\nout: %v\n", g.Driver.Name(), in, out)
}
