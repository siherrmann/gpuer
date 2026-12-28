package field

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

// Device is the memory side of a GPU the field needs; backend.GPUDriver satisfies it.
type Device interface {
	// Name is the platform name, which selects the GEMM tile (backend.Gemm2Tile).
	Name() string
	// Alloc allocates size bytes of device memory.
	Alloc(size int64) (backend.DevicePtr, error)
	// Free releases memory from Alloc.
	Free(ptr backend.DevicePtr) error
	// MemcpyH2D copies host bytes to the device.
	MemcpyH2D(dst backend.DevicePtr, src []byte) error
	// MemcpyD2H copies device bytes to the host after all earlier work.
	MemcpyD2H(dst []byte, src backend.DevicePtr) error
	// SynchronizeDevice waits for all work on the device.
	SynchronizeDevice() error
}

// Dispatcher launches kernels by name; backend.MathEngine satisfies it.
type Dispatcher interface {
	// DispatchKernel launches kernelName with the buffers first and the scalars after.
	DispatchKernel(ctx backend.DriverContext, kernelName string, grid, threadgroup [3]uint32, buffers []backend.DevicePtr, args []any, tgMemBytes ...int) error
}

// ErrWeights is returned by SetWeights for weights of the wrong shape.
var ErrWeights = errors.New("weights do not match the field")

// Layer indices of Field.layers: L0 and L1 are the density network, L2 to L4 the color network.
const (
	layerDensityIn = iota
	layerDensityOut
	layerColorIn
	layerColorHidden
	layerColorOut
	layerCount
)

// Weights are the trainable parameters of a field: the hash table and, per layer, the weight [out, in] and bias [out].
type Weights struct {
	// Table is the hash table, [Levels * 2^Log2Table, Features].
	Table []float32
	// W are the layer weights, row-major [out, in].
	W [layerCount][]float32
	// B are the layer biases.
	B [layerCount][]float32
}

// Field is a radiance field and its training state on the device. A Field is not safe for concurrent use.
type Field struct {
	cfg  Config
	dev  Device
	r    runner
	n    int // sample points per batch: Rays * Samples
	step int

	bufs []backend.DevicePtr

	table, dTable, mTable, vTable, levelRes, occ backend.DevicePtr
	layers                                       [layerCount]*linear

	rayO, rayD, bg, target           backend.DevicePtr
	pos, dir, delta, feat, sh, colIn backend.DevicePtr
	color, acc, dColor, dAcc, loss   backend.DevicePtr
	dGeo, dRgb, dFeat, dH0, dH2, dH3 backend.DevicePtr
}

// buffer is one device allocation of a Field, filled in by New.
type buffer struct {
	p     *backend.DevicePtr
	bytes int
}

// New allocates a field on dev, initialises its weights from cfg.Seed and uploads the occupancy grid.
func New(ctx context.Context, dev Device, disp Dispatcher, cfg Config) (*Field, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	tile, threads := backend.Gemm2Tile(dev.Name())
	f := &Field{cfg: cfg, dev: dev, r: runner{disp: disp, tile: tile, threads: threads}, n: cfg.Rays * cfg.Samples}
	h, enc, n, rays, rows := cfg.Hidden, cfg.encWidth(), f.n, cfg.Rays, cfg.tableRows()*cfg.Features
	f.layers = [layerCount]*linear{
		newLinear(enc, h, true), newLinear(h, GeoFeatures, false),
		newLinear(ColorIn, h, true), newLinear(h, h, true), newLinear(h, ColorOut, false),
	}
	bufs := []buffer{
		{&f.table, rows * 4}, {&f.dTable, rows * 4}, {&f.mTable, rows * 4}, {&f.vTable, rows * 4},
		{&f.levelRes, cfg.Levels * 4}, {&f.occ, len(cfg.Occupancy) * 4},
		{&f.rayO, rays * 12}, {&f.rayD, rays * 12}, {&f.bg, rays * 12}, {&f.target, rays * 16},
		{&f.pos, n * 12}, {&f.dir, n * 12}, {&f.delta, n * 4}, {&f.feat, n * enc * 4}, {&f.sh, n * SHCoeffs * 4}, {&f.colIn, n * ColorIn * 4},
		{&f.color, rays * 12}, {&f.acc, rays * 4}, {&f.dColor, rays * 12}, {&f.dAcc, rays * 4}, {&f.loss, rays * 4},
		{&f.dGeo, n * GeoFeatures * 4}, {&f.dRgb, n * ColorOut * 4}, {&f.dFeat, n * enc * 4}, {&f.dH0, n * h * 4}, {&f.dH2, n * h * 4}, {&f.dH3, n * h * 4},
	}
	for _, l := range f.layers {
		bufs = append(bufs, l.buffers(n)...)
	}
	for _, b := range bufs {
		p, err := dev.Alloc(int64(b.bytes))
		if err != nil {
			return nil, errors.Join(fmt.Errorf("allocating %d bytes: %w", b.bytes, err), f.Close())
		}
		*b.p = p
		f.bufs = append(f.bufs, p)
	}
	if err := errors.Join(f.upload(f.levelRes, cfg.levelResolutions()), f.upload(f.occ, cfg.Occupancy), f.SetWeights(ctx, f.initialWeights())); err != nil {
		return nil, errors.Join(err, f.Close())
	}
	return f, nil
}

// Close frees every device buffer of the field.
func (f *Field) Close() error {
	var errs []error
	for _, p := range f.bufs {
		errs = append(errs, f.dev.Free(p))
	}
	f.bufs = nil
	return errors.Join(errs...)
}

// initialWeights are the reproducible starting weights: table uniform in ±1e-4, layer weights He-normal, biases 0.
func (f *Field) initialWeights() Weights {
	rng := rand.New(rand.NewSource(f.cfg.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	w := Weights{Table: make([]float32, f.cfg.tableRows()*f.cfg.Features)}
	for i := range w.Table {
		w.Table[i] = (rng.Float32()*2 - 1) * 1e-4
	}
	for i, l := range f.layers {
		std := math.Sqrt(2 / float64(l.in))
		w.W[i] = make([]float32, l.in*l.out)
		for j := range w.W[i] {
			w.W[i][j] = float32(rng.NormFloat64() * std)
		}
		w.B[i] = make([]float32, l.out)
	}
	return w
}

// Weights downloads the current parameters.
func (f *Field) Weights(ctx context.Context) (Weights, error) {
	if err := ctx.Err(); err != nil {
		return Weights{}, err
	}
	w := Weights{Table: make([]float32, f.cfg.tableRows()*f.cfg.Features)}
	errs := []error{f.download(w.Table, f.table)}
	for i, l := range f.layers {
		w.W[i], w.B[i] = make([]float32, l.in*l.out), make([]float32, l.out)
		errs = append(errs, f.download(w.W[i], l.w), f.download(w.B[i], l.b))
	}
	if err := errors.Join(errs...); err != nil {
		return Weights{}, err
	}
	return w, nil
}

// SetWeights uploads w as the parameters and resets the optimizer state.
func (f *Field) SetWeights(ctx context.Context, w Weights) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(w.Table) != f.cfg.tableRows()*f.cfg.Features {
		return fmt.Errorf("%w: table has %d values, want %d", ErrWeights, len(w.Table), f.cfg.tableRows()*f.cfg.Features)
	}
	for i, l := range f.layers {
		if len(w.W[i]) != l.in*l.out || len(w.B[i]) != l.out {
			return fmt.Errorf("%w: layer %d has %d weights and %d biases, want %d and %d", ErrWeights, i, len(w.W[i]), len(w.B[i]), l.in*l.out, l.out)
		}
	}
	errs := []error{f.upload(f.table, w.Table), f.r.fill(f.mTable, len(w.Table), 0), f.r.fill(f.vTable, len(w.Table), 0)}
	for i, l := range f.layers {
		errs = append(errs, f.upload(l.w, w.W[i]), f.upload(l.b, w.B[i]),
			f.r.fill(l.mw, l.in*l.out, 0), f.r.fill(l.vw, l.in*l.out, 0), f.r.fill(l.mb, l.out, 0), f.r.fill(l.vb, l.out, 0))
	}
	f.step = 0
	if err := errors.Join(errs...); err != nil {
		return err
	}
	return f.dev.SynchronizeDevice()
}

// upload copies v to the start of p, after the device finished the work that may still read p.
func (f *Field) upload(p backend.DevicePtr, v []float32) error {
	if len(v) == 0 {
		return nil
	}
	if err := f.dev.SynchronizeDevice(); err != nil {
		return err
	}
	if err := f.dev.MemcpyH2D(p, membytes.Of(v)); err != nil {
		return fmt.Errorf("uploading %d floats: %w", len(v), err)
	}
	return nil
}

// download copies len(dst) floats from the start of p.
func (f *Field) download(dst []float32, p backend.DevicePtr) error {
	if err := f.dev.MemcpyD2H(membytes.Of(dst), p); err != nil {
		return fmt.Errorf("downloading %d floats: %w", len(dst), err)
	}
	return nil
}

// runner launches the kernels of a field.
type runner struct {
	disp          Dispatcher
	tile, threads int // edge and block size of the bf16 GEMM (backend.Gemm2Tile)
}

// run launches kernel on grid with block threads in x.
func (r runner) run(kernel string, grid [3]uint32, block int, bufs []backend.DevicePtr, args ...any) error {
	if err := r.disp.DispatchKernel(backend.DriverContext{}, kernel, grid, [3]uint32{intconv.To[uint32](block), 1, 1}, bufs, args); err != nil {
		return fmt.Errorf("%s: %w", kernel, err)
	}
	return nil
}

// run1 launches a grid-stride kernel over n items with 256 threads per block.
func (r runner) run1(kernel string, n int, bufs []backend.DevicePtr, args ...any) error {
	return r.run(kernel, [3]uint32{uint32(min(max((n+255)/256, 1), 65535)), 1, 1}, 256, bufs, args...)
}

// fill sets n floats of p to v.
func (r runner) fill(p backend.DevicePtr, n int, v float32) error {
	return r.run1(backend.KERNEL_FILL, n, []backend.DevicePtr{p}, intconv.To[int32](n), v)
}

// gemm launches one bf16 GEMM C[M,N] (+)= op(A) . op(B) with ksplit partials of kslice each at C + s*M*N.
func (r runner) gemm(kernel string, a, b, c backend.DevicePtr, m, n, k, lda, ldb, ldc int, accumulate bool, ksplit, kslice int) error {
	tiles := ((m + r.tile - 1) / r.tile) * ((n + r.tile - 1) / r.tile)
	acc := int32(0)
	if accumulate {
		acc = 1
	}
	return r.run(kernel, [3]uint32{intconv.To[uint32](tiles), intconv.To[uint32](ksplit), 1}, r.threads, []backend.DevicePtr{a, b, c},
		intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](k), intconv.To[int32](lda), intconv.To[int32](ldb), intconv.To[int32](ldc), acc, uint64(0), uint64(0), uint64(0), int32(1), intconv.To[int32](ksplit), intconv.To[int32](kslice), intconv.To[uint64](m*n))
}
