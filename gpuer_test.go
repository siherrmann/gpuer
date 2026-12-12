package gpuer

import (
	"errors"
	"os"
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/platform/cuda"
	"github.com/siherrmann/gpuer/platform/rocm"
)

func TestNew(t *testing.T) {
	t.Run("default QoS when no options given", func(t *testing.T) {
		gp, err := New(PLATFORM_CPU)
		require.NoError(t, err)
		require.NotNil(t, gp)
		defer gp.Close()
	})

	t.Run("WithQoS option still yields a cpu driver", func(t *testing.T) {
		gp, err := New(PLATFORM_CPU, WithQoS(backend.QO_S_HIGH))
		require.NoError(t, err)
		require.NotNil(t, gp)
		defer gp.Close()
		assert.Equal(t, "cpu", gp.Driver.Name())
	})

	t.Run("unsupported platform enum", func(t *testing.T) {
		gp, err := New(Platform(-1))
		assert.Error(t, err)
		assert.Nil(t, gp)
	})
	t.Run("cpu platform initialization", func(t *testing.T) {
		gp, err := New(PLATFORM_CPU)
		require.NoError(t, err)
		require.NotNil(t, gp)
		require.NotNil(t, gp.Driver)
		require.NotNil(t, gp.Engine)
		defer gp.Close()
	})

	t.Run("metal platform initialization", func(t *testing.T) {
		gp, err := New(PLATFORM_METAL)
		if runtime.GOOS != "darwin" {
			assert.Error(t, err, "the metal stub of other systems must refuse")
			assert.Nil(t, gp)
			return
		}
		require.NoError(t, err)
		require.NotNil(t, gp)
		require.NotNil(t, gp.Driver)
		require.NotNil(t, gp.Engine)
		assert.NoError(t, gp.Close())
	})

	t.Run("auto platform detection initialization", func(t *testing.T) {
		assert.Contains(t, []Platform{PLATFORM_CUDA, PLATFORM_RO_CM, PLATFORM_METAL, PLATFORM_CPU}, DetectPlatform())
		gp, err := New(PLATFORM_AUTO)
		require.NoError(t, err)
		require.NotNil(t, gp)
		require.NotNil(t, gp.Driver)
		require.NotNil(t, gp.Engine)
		defer gp.Close()
	})

	// Without the vendor library the constructor must report that it could not
	// initialise the backend; with it, it must hand back a working Gpuer.
	t.Run("cuda platform initialization follows the vendor library", func(t *testing.T) {
		gp, err := New(PLATFORM_CUDA)
		if cuda.LoadSymbols() != nil {
			assert.ErrorContains(t, err, "failed to initialize CUDA")
			assert.Nil(t, gp)
			return
		}
		require.NoError(t, err)
		require.NotNil(t, gp)
		assert.NoError(t, gp.Close())
	})

	t.Run("rocm platform initialization follows the vendor library", func(t *testing.T) {
		gp, err := New(PLATFORM_RO_CM)
		if rocm.LoadSymbols() != nil {
			assert.ErrorContains(t, err, "failed to initialize ROCm")
			assert.Nil(t, gp)
			return
		}
		require.NoError(t, err)
		require.NotNil(t, gp)
		assert.NoError(t, gp.Close())
	})

	t.Run("unsupported platform enum", func(t *testing.T) {
		gp, err := New(Platform(-1))
		assert.Error(t, err)
		assert.Nil(t, gp)
	})
	t.Run("cpu with each qos", func(t *testing.T) {
		for _, q := range []backend.GPUQoS{backend.QO_S_BACKGROUND, backend.QO_S_DEFAULT, backend.QO_S_HIGH} {
			gp, err := New(PLATFORM_CPU, WithQoS(q))
			require.NoError(t, err)
			require.NotNil(t, gp)
			assert.NotNil(t, gp.Memory())
			assert.NoError(t, gp.Close())
		}
	})

	t.Run("an unsupported platform with a qos", func(t *testing.T) {
		gp, err := New(Platform(42), WithQoS(backend.QO_S_DEFAULT))
		assert.ErrorContains(t, err, "unsupported platform")
		assert.Nil(t, gp)
	})

	t.Run("auto platform resolves", func(t *testing.T) {
		assert.Contains(t, []Platform{PLATFORM_CUDA, PLATFORM_RO_CM, PLATFORM_METAL, PLATFORM_CPU}, DetectPlatform())
		gp, err := New(PLATFORM_AUTO, WithQoS(backend.QO_S_DEFAULT))
		require.NoError(t, err)
		require.NotNil(t, gp)
		assert.NoError(t, gp.Close())
	})
}

func TestNewFromDriver(t *testing.T) {
	t.Run("wires an injected driver, engine, and memory manager directly", func(t *testing.T) {
		driver := mocks.NewMockGPUDriver(t)
		engine := mocks.NewMockMathEngine(t)
		mem := mocks.NewMockMemoryManager(t)

		gp := NewFromDriver(driver, engine, mem)

		require.NotNil(t, gp)
		assert.Same(t, driver, gp.Driver)
		assert.Same(t, engine, gp.Engine)
		assert.Same(t, mem, gp.Memory())
	})
}

func TestGpuer_Close(t *testing.T) {
	t.Run("close releases driver and engine", func(t *testing.T) {
		gp, err := New(PLATFORM_CPU)
		require.NoError(t, err)
		require.NotNil(t, gp)

		err = gp.Close()
		assert.NoError(t, err)
		assert.Nil(t, gp.Engine)
		assert.Nil(t, gp.Driver)

		err = gp.Close()
		assert.NoError(t, err)
	})

	t.Run("close with closer driver and engine", func(t *testing.T) {
		fakeD := &closerDriver{MockGPUDriver: mocks.NewMockGPUDriver(t)}
		fakeD.On("Close").Return(nil)
		fakeE := &closerEngine{MockMathEngine: mocks.NewMockMathEngine(t)}
		fakeE.On("Close").Return(nil)
		gp := &Gpuer{Driver: fakeD, Engine: fakeE}

		err := gp.Close()
		assert.NoError(t, err)
	})

	t.Run("close with driver error only", func(t *testing.T) {
		fakeD := &closerDriver{MockGPUDriver: mocks.NewMockGPUDriver(t)}
		fakeD.On("Close").Return(errors.New("driver close err"))
		fakeE := &closerEngine{MockMathEngine: mocks.NewMockMathEngine(t)}
		fakeE.On("Close").Return(nil)
		gp := &Gpuer{Driver: fakeD, Engine: fakeE}

		err := gp.Close()
		assert.Error(t, err)
		assert.Equal(t, "driver close err", err.Error())
	})

	t.Run("close with both driver and engine errors keeps the engine's", func(t *testing.T) {
		fakeD := &closerDriver{MockGPUDriver: mocks.NewMockGPUDriver(t)}
		fakeD.On("Close").Return(errors.New("driver close err"))
		fakeE := &closerEngine{MockMathEngine: mocks.NewMockMathEngine(t)}
		fakeE.On("Close").Return(errors.New("engine close err"))
		gp := &Gpuer{Driver: fakeD, Engine: fakeE}

		err := gp.Close()
		assert.Error(t, err)
		assert.Equal(t, "engine close err", err.Error())
	})

	t.Run("memory close error wins and memory is reset", func(t *testing.T) {
		mem := mocks.NewMockMemoryManager(t)
		mem.EXPECT().Close().Return(errors.New("mem close err"))
		fakeD := &closerDriver{MockGPUDriver: mocks.NewMockGPUDriver(t)}
		fakeD.On("Close").Return(errors.New("driver close err"))
		fakeE := &closerEngine{MockMathEngine: mocks.NewMockMathEngine(t)}
		fakeE.On("Close").Return(errors.New("engine close err"))
		gp := NewFromDriver(fakeD, fakeE, mem)

		err := gp.Close()
		assert.EqualError(t, err, "mem close err")
		assert.Nil(t, gp.Memory())
	})
}

// closerDriver/closerEngine bridge a real mockery mock (which implements
// exactly the interface it was generated for) to the optional io.Closer
// pattern Gpuer.Close checks for via type assertion. Close is deliberately
// not part of backend.GPUDriver/MathEngine (not every platform needs it),
// so this adds only that one extra method around an otherwise-genuine mock;
// every other method call still goes through the embedded mockery mock.
type closerDriver struct {
	*mocks.MockGPUDriver
}

func (d *closerDriver) Close() error {
	return d.Called().Error(0)
}

type closerEngine struct {
	*mocks.MockMathEngine
}

func (e *closerEngine) Close() error {
	return e.Called().Error(0)
}

func TestWithQoS(t *testing.T) {
	t.Run("sets qos on config", func(t *testing.T) {
		cfg := gpuerConfig{qos: backend.QO_S_BACKGROUND}
		WithQoS(backend.QO_S_HIGH)(&cfg)
		assert.Equal(t, backend.QO_S_HIGH, cfg.qos)
	})

	t.Run("last option wins", func(t *testing.T) {
		cfg := gpuerConfig{}
		WithQoS(backend.QO_S_HIGH)(&cfg)
		WithQoS(backend.QO_S_DEFAULT)(&cfg)
		assert.Equal(t, backend.QO_S_DEFAULT, cfg.qos)
	})
}

func TestGpuer_Memory(t *testing.T) {
	t.Run("nil when not set", func(t *testing.T) {
		assert.Nil(t, (&Gpuer{}).Memory())
	})

	t.Run("Tiered Memory Manager Operations", func(t *testing.T) {
		gpu, err := New(PLATFORM_CPU)
		require.NoError(t, err)
		defer gpu.Close()

		mem := gpu.Memory()
		require.NotNil(t, mem)

		pDisk, err := mem.Alloc(backend.TIER_DISK, 1024)
		require.NoError(t, err)
		defer mem.Free(pDisk)

		pRAM, err := mem.Alloc(backend.TIER_RAM, 2048)
		require.NoError(t, err)
		defer mem.Free(pRAM)

		pVRAM, err := mem.Alloc(backend.TIER_VRAM, 4096)
		require.NoError(t, err)
		defer mem.Free(pVRAM)

		stats := mem.Stats()
		assert.Equal(t, int64(1024), stats.DiskMappedBytes)
		assert.Equal(t, int64(2048), stats.RAMAllocBytes)
		assert.Equal(t, int64(4096), stats.VRAMAllocBytes)

		assert.NoError(t, mem.Prefetch(pVRAM, backend.TIER_VRAM, nil))
		assert.NoError(t, mem.Evict(pVRAM, backend.TIER_RAM))

		content := []byte("gguf-mock-payload")
		tmp, err := os.CreateTemp(t.TempDir(), "dummy-*.gguf")
		require.NoError(t, err)
		_, err = tmp.Write(content)
		require.NoError(t, err)
		require.NoError(t, tmp.Close())

		pMap, err := mem.MapFile(tmp.Name())
		require.NoError(t, err)
		assert.Equal(t, int64(len(content)), pMap.Size())
		assert.NoError(t, mem.Free(pMap))
	})
}
