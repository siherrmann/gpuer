package gpubase

import (
	"encoding/binary"
	"errors"
	"math"
	"strconv"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/siherrmann/gpuer/platform/gpubase/mocks"
)

// vendorState steers a mocks.MockBLASVendor: injected failures and the last SetStream argument.
type vendorState struct {
	failCreate    bool
	failSetStream bool
	failSgemm     bool
	setStreamArg  uintptr
}

// newBLASVendorMock returns a BLASVendor mock steered by the returned vendorState.
func newBLASVendorMock(t *testing.T) (*mocks.MockBLASVendor, *vendorState) {
	t.Helper()
	st := &vendorState{}
	v := mocks.NewMockBLASVendor(t)

	v.EXPECT().Create(mock.Anything).RunAndReturn(func(handle *uintptr) int {
		if st.failCreate {
			return 1
		}
		*handle = 0xB1A5
		return 0
	}).Once()

	v.EXPECT().SetStream(mock.Anything, mock.Anything).RunAndReturn(func(handle, stream uintptr) int {
		st.setStreamArg = stream
		if st.failSetStream {
			return 1
		}
		return 0
	}).Maybe()

	v.EXPECT().Sgemm(mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything).
		RunAndReturn(func(handle uintptr, transa, transb, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
			if st.failSgemm {
				return 1
			}
			return 0
		}).Maybe()

	v.EXPECT().Destroy(mock.Anything).Return().Maybe()
	v.EXPECT().Label().Return("Fake").Maybe()

	return v, st
}

// newTestEngine builds an engine on the CPU driver with a non-empty kernel blob, so every kernel name resolves.
func newTestEngine(t *testing.T) (*cpu.Driver, *MathEngineBase, *vendorState) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	vendor, st := newBLASVendorMock(t)
	e, err := NewMathEngineBase(d, vendor, []byte{0x01})
	require.NoError(t, err)
	require.NotNil(t, e)
	return d, e, st
}

// launch is one recorded LaunchKernel call.
type launch struct {
	name   string
	grid   [3]int
	block  [3]int
	shared int
	stream backend.Stream
	args   []any
}

// fakeFn is a resolved kernel handle carrying only its name.
type fakeFn struct{ name string }

func (f *fakeFn) Handle() uintptr { return 1 }
func (f *fakeFn) Name() string    { return f.name }

// fakeStream is a stream with a chosen handle.
type fakeStream struct{ h uintptr }

func (s *fakeStream) Handle() uintptr { return s.h }

// recDriver is a real CPU driver whose kernel launches are recorded instead of executed, with injectable failures.
type recDriver struct {
	*cpu.Driver
	mu           sync.Mutex
	launches     []launch
	freed        []backend.DevicePtr
	allocs       int
	loadCalls    int
	syncCalls    int
	cores        int
	launchErr    error
	launchErrFor map[string]error
	allocErr     error
	allocBudget  int
	loadErr      error
	syncErr      error
	missingFuncs map[string]bool
}

func newRecDriver(t *testing.T) *recDriver {
	t.Helper()
	d := &recDriver{Driver: cpu.NewDriver()}
	require.NoError(t, d.Init())
	return d
}

func (d *recDriver) Alloc(size int64) (backend.DevicePtr, error) {
	d.mu.Lock()
	d.allocs++
	if d.allocErr != nil {
		if d.allocBudget <= 0 {
			err := d.allocErr
			d.mu.Unlock()
			return nil, err
		}
		d.allocBudget--
	}
	d.mu.Unlock()
	return d.Driver.Alloc(size)
}

// failAllocsAfter lets k more allocations succeed, then fails every one.
func (d *recDriver) failAllocsAfter(k int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.allocErr = errors.New("out of device memory")
	d.allocBudget = k
}

func (d *recDriver) Free(ptr backend.DevicePtr) error {
	d.mu.Lock()
	d.freed = append(d.freed, ptr)
	d.mu.Unlock()
	return d.Driver.Free(ptr)
}

func (d *recDriver) SynchronizeDevice() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.syncCalls++
	return d.syncErr
}

func (d *recDriver) CoreCount() int {
	if d.cores > 0 {
		return d.cores
	}
	return d.Driver.CoreCount()
}

func (d *recDriver) LoadModule(data []byte) (backend.Module, error) {
	d.mu.Lock()
	d.loadCalls++
	err := d.loadErr
	d.mu.Unlock()
	if err != nil {
		return nil, err
	}
	return d.Driver.LoadModule(data)
}

func (d *recDriver) GetFunction(mod backend.Module, name string) (backend.Function, error) {
	if d.missingFuncs[name] {
		return nil, errors.New("no such function " + name)
	}
	return &fakeFn{name: name}, nil
}

func (d *recDriver) LaunchKernel(fn backend.Function, gx, gy, gz, bx, by, bz, shared int, stream backend.Stream, args ...any) error {
	name := ""
	if n, ok := fn.(interface{ Name() string }); ok {
		name = n.Name()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.launches = append(d.launches, launch{
		name: name, grid: [3]int{gx, gy, gz}, block: [3]int{bx, by, bz},
		shared: shared, stream: stream, args: args,
	})
	if err, ok := d.launchErrFor[name]; ok {
		return err
	}
	return d.launchErr
}

func (d *recDriver) recorded() []launch {
	d.mu.Lock()
	defer d.mu.Unlock()
	return append([]launch(nil), d.launches...)
}

func (d *recDriver) reset() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.launches = nil
}

// featureDriver adds the optional driver interfaces MathEngineBase probes.
type featureDriver struct {
	*recDriver
	rows     int
	wmma     bool
	current  int
	released int
}

func (f *featureDriver) GEMMRowsPerBlock() int    { return f.rows }
func (f *featureDriver) DenseAttentionWMMA() bool { return f.wmma }
func (f *featureDriver) EnsureCurrent() func() {
	f.current++
	return func() { f.released++ }
}

// newVendor returns a BLASVendor mock that only answers Label.
func newVendor(t *testing.T) *mocks.MockBLASVendor {
	t.Helper()
	v := mocks.NewMockBLASVendor(t)
	v.EXPECT().Label().Return("Fake").Maybe()
	return v
}

// engineWith builds an engine on d whose kernel table holds exactly names.
func engineWith(t *testing.T, d backend.GPUDriver, names ...string) *MathEngineBase {
	t.Helper()
	e := &MathEngineBase{
		Driver:        d,
		Vendor:        newVendor(t),
		Kernels:       make(map[string]backend.Function),
		ZeroBiasCache: make(map[int]backend.DevicePtr),
	}
	for _, n := range names {
		e.Kernels[n] = &fakeFn{name: n}
	}
	return e
}

// allocBufs allocates n 4 KiB device buffers.
func allocBufs(t *testing.T, d backend.GPUDriver, n int) []backend.DevicePtr {
	t.Helper()
	out := make([]backend.DevicePtr, n)
	for i := range out {
		p, err := d.Alloc(4096)
		require.NoError(t, err)
		out[i] = p
	}
	return out
}

func putF32(t *testing.T, d backend.GPUDriver, p backend.DevicePtr, vals []float32) {
	t.Helper()
	b := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	require.NoError(t, d.MemcpyH2D(p, b))
}

func getF32(t *testing.T, d backend.GPUDriver, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	b := make([]byte, n*4)
	require.NoError(t, d.MemcpyD2H(b, p))
	out := make([]float32, n)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}

// sgemmCall is one captured vendor Sgemm invocation.
type sgemmCall struct {
	handle     uintptr
	transa     int
	transb     int
	m, n, k    int
	alpha      float32
	a          uintptr
	lda        int
	b          uintptr
	ldb        int
	beta       float32
	c          uintptr
	ldc        int
	callsTotal int
}

// captureSgemm records every Sgemm call on v (returning ret) and accepts SetStream.
func captureSgemm(v *mocks.MockBLASVendor, ret int) *[]sgemmCall {
	calls := &[]sgemmCall{}
	v.EXPECT().Sgemm(mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything).
		RunAndReturn(func(handle uintptr, transa, transb, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
			*calls = append(*calls, sgemmCall{handle, transa, transb, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc, len(*calls) + 1})
			return ret
		}).Maybe()
	return calls
}

// opSpec describes a simple one-kernel dispatch op for runOpTests.
type opSpec struct {
	kernel     string
	call       func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error
	grid       [3]int
	block      [3]int
	shared     int
	nargs      int
	missingMsg string
	extra      func(t *testing.T, l launch)
}

// runOpTests checks a dispatch op's contract: launch geometry and arg count, missing kernel, launch errors.
func runOpTests(t *testing.T, s opSpec) {
	t.Helper()
	t.Run("launches primary kernel with expected geometry", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, s.kernel)
		p := allocBufs(t, d, 8)
		st := &fakeStream{h: 7}
		require.NoError(t, s.call(e, backend.DriverContext{Driver: d, Stream: st}, p))
		ls := d.recorded()
		require.Len(t, ls, 1)
		l := ls[0]
		assert.Equal(t, s.kernel, l.name)
		assert.Equal(t, s.grid, l.grid)
		assert.Equal(t, s.block, l.block)
		assert.Equal(t, s.shared, l.shared)
		assert.Len(t, l.args, s.nargs)
		assert.Same(t, st, l.stream)
		if s.extra != nil {
			s.extra(t, l)
		}
	})
	t.Run("missing kernel", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 8)
		err := s.call(e, backend.DriverContext{Driver: d}, p)
		require.Error(t, err)
		assert.ErrorContains(t, err, "not loaded")
		if s.missingMsg != "" {
			assert.ErrorContains(t, err, s.missingMsg)
		}
		assert.Empty(t, d.recorded())
	})
	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		boom := errors.New("launch boom")
		d.launchErr = boom
		e := engineWith(t, d, s.kernel)
		p := allocBufs(t, d, 8)
		assert.ErrorIs(t, s.call(e, backend.DriverContext{Driver: d}, p), boom)
	})
}

// launchOnce runs call on an engine holding kernels and returns the single recorded launch.
func launchOnce(t *testing.T, kernels []string, call func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error) launch {
	t.Helper()
	d := newRecDriver(t)
	e := engineWith(t, d, kernels...)
	p := allocBufs(t, d, 8)
	require.NoError(t, call(e, backend.DriverContext{Driver: d}, p))
	ls := d.recorded()
	require.Len(t, ls, 1)
	return ls[0]
}

func itoa(n int) string { return strconv.Itoa(n) }

// vec4Spec describes an in/out op over 4000 elements processed four per thread.
func vec4Spec(kernel string, call func(e *MathEngineBase, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error) opSpec {
	return opSpec{
		kernel: kernel,
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return call(e, ctx, p[0], p[1], 4000)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 3,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(4000), l.args[2]) })
		},
	}
}

// scalarSpec describes an in/out op over 4000 elements launched one thread per element.
func scalarSpec(kernel string, call func(e *MathEngineBase, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error) opSpec {
	s := vec4Spec(kernel, call)
	s.grid = [3]int{16, 1, 1}
	return s
}

// vec1Spec describes an in/out op over 1000 elements, one per thread.
func vec1Spec(kernel string, nargs int, call func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error) opSpec {
	return opSpec{
		kernel: kernel, call: call,
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: nargs,
	}
}

// engineWithLabel is engineWith on a vendor reporting the given label.
func engineWithLabel(t *testing.T, d backend.GPUDriver, label string, names ...string) *MathEngineBase {
	t.Helper()
	e := engineWith(t, d, names...)
	v := mocks.NewMockBLASVendor(t)
	v.EXPECT().Label().Return(label).Maybe()
	e.Vendor = v
	return e
}

// halfVendor is a BLASVendor that also offers fp16 GemmEx.
type halfVendor struct {
	*mocks.MockBLASVendor
	res     int
	calls   int
	out32   bool
	m, n, k int
}

func (h *halfVendor) GemmEx16(handle uintptr, a, w, c uintptr, m, n, k int, out32 bool) int {
	h.calls++
	h.m, h.n, h.k, h.out32 = m, n, k, out32
	return h.res
}

// engineWithHalfVendor builds an engine whose vendor supports GemmEx16 and whose BLAS handle is set.
func engineWithHalfVendor(t *testing.T, d backend.GPUDriver, res, setStreamRes int, names ...string) (*MathEngineBase, *halfVendor) {
	t.Helper()
	e := engineWith(t, d, names...)
	v := mocks.NewMockBLASVendor(t)
	v.EXPECT().Label().Return("Fake").Maybe()
	v.EXPECT().SetStream(mock.Anything, mock.Anything).Return(setStreamRes).Maybe()
	hv := &halfVendor{MockBLASVendor: v, res: res}
	e.Vendor = hv
	e.BlasHandle = 0xB1A5
	return e, hv
}

// packedLayout builds a PackedLayout over p[6], p[7] (and p[0] as tile table when tiled).
func packedLayout(p []backend.DevicePtr, t, nTiles, maxLen int, tiled bool) *backend.PackedLayout {
	l := &backend.PackedLayout{TokStart: p[6], TokLen: p[7], T: t, NTiles: nTiles, MaxLen: maxLen}
	if tiled {
		l.Tiles = p[0]
	}
	return l
}
