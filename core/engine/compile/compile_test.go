package compile

import (
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
)

func TestBoolU32(t *testing.T) {
	t.Run("maps false to zero and true to one", func(t *testing.T) {
		assert.Equal(t, uint32(1), boolU32(true))
		assert.Equal(t, uint32(0), boolU32(false))
	})
}

func TestMinU32(t *testing.T) {
	t.Run("returns the smaller of the two", func(t *testing.T) {
		assert.Equal(t, uint32(3), minU32(3, 7))
		assert.Equal(t, uint32(3), minU32(7, 3))
		assert.Equal(t, uint32(5), minU32(5, 5))
	})
}

// auditPtr builds views directly rather than through Offset: a real driver's
// Offset refuses to produce an out-of-range view, and what needs testing here
// is the check that catches one that reached the binding anyway.
type auditPtr struct {
	addr uintptr
	size int64
}

func (p auditPtr) Uintptr() uintptr    { return p.addr }
func (p auditPtr) Size() int64         { return p.size }
func (p auditPtr) RawPointer() uintptr { return p.addr }
func (p auditPtr) Offset(off, size int64) backend.DevicePtr {
	return auditPtr{addr: p.addr + uintptr(off), size: size}
}

func TestAuditBinding(t *testing.T) {
	pool := auditPtr{addr: 0x10000, size: 4096}

	t.Run("a view inside the pool is fine", func(t *testing.T) {
		_, bad := auditBinding("k", 0, "Pool", pool, auditPtr{addr: 0x10100, size: 512})
		assert.False(t, bad)
	})
	t.Run("a view ending exactly at the end is fine", func(t *testing.T) {
		_, bad := auditBinding("k", 0, "Pool", pool, auditPtr{addr: 0x10000 + 3584, size: 512})
		assert.False(t, bad)
	})
	t.Run("a view running past the end is reported", func(t *testing.T) {
		a, bad := auditBinding("k", 2, "Pool", pool, auditPtr{addr: 0x10000 + 3968, size: 512})
		require.True(t, bad, "an over-long view must be caught")
		assert.Contains(t, a.String(), "exceeds pool size")
	})
	t.Run("a view starting before the pool is reported", func(t *testing.T) {
		_, bad := auditBinding("k", 1, "Pool", pool, auditPtr{addr: 0x0FF00, size: 16})
		assert.True(t, bad)
	})
	t.Run("nil operands are not violations", func(t *testing.T) {
		_, bad := auditBinding("k", 0, "Pool", pool, nil)
		assert.False(t, bad)
	})
}

func TestWeightChunksEqual(t *testing.T) {
	_, bufs := newCompileTestBufs(t)
	a, b := bufs.Weights, bufs.KV

	t.Run("both empty", func(t *testing.T) {
		assert.True(t, weightChunksEqual(kvcache.WeightChunks{}, kvcache.WeightChunks{}))
	})
	t.Run("same buffers and bases", func(t *testing.T) {
		x := kvcache.WeightChunks{Buffers: []backend.DevicePtr{a, b}, Bases: []uint64{0, 1000}}
		y := kvcache.WeightChunks{Buffers: []backend.DevicePtr{a, b}, Bases: []uint64{0, 1000}}
		assert.True(t, weightChunksEqual(x, y))
	})
	t.Run("different length", func(t *testing.T) {
		x := kvcache.WeightChunks{Buffers: []backend.DevicePtr{a}, Bases: []uint64{0}}
		y := kvcache.WeightChunks{Buffers: []backend.DevicePtr{a, b}, Bases: []uint64{0, 1000}}
		assert.False(t, weightChunksEqual(x, y))
	})
	t.Run("different buffer at same index", func(t *testing.T) {
		x := kvcache.WeightChunks{Buffers: []backend.DevicePtr{a}, Bases: []uint64{0}}
		y := kvcache.WeightChunks{Buffers: []backend.DevicePtr{b}, Bases: []uint64{0}}
		assert.False(t, weightChunksEqual(x, y))
	})
	t.Run("same buffer, different base", func(t *testing.T) {
		x := kvcache.WeightChunks{Buffers: []backend.DevicePtr{a}, Bases: []uint64{0}}
		y := kvcache.WeightChunks{Buffers: []backend.DevicePtr{a}, Bases: []uint64{4096}}
		assert.False(t, weightChunksEqual(x, y))
	})
}

func TestPlannedBuffers_SameBuffers(t *testing.T) {
	_, bufs := newCompileTestBufs(t)
	base := PlannedBuffers{ActPool: bufs.ActPool, Weights: bufs.Weights}

	t.Run("identical buffers match", func(t *testing.T) {
		assert.True(t, base.SameBuffers(base))
	})
	t.Run("a changed pool identity does not match", func(t *testing.T) {
		changed := base
		changed.ActPool = bufs.KV
		assert.False(t, base.SameBuffers(changed))
	})
	t.Run("a changed KVQuantFmt does not match", func(t *testing.T) {
		changed := base
		changed.KVQuantFmt = "q8_0"
		assert.False(t, base.SameBuffers(changed))
	})

	t.Run("changed group positions do not match", func(t *testing.T) {
		changed := base
		changed.MRoPEBlockPositions = bufs.MRoPEBlockPositions
		assert.False(t, base.SameBuffers(changed))
	})
}

func TestCompiledProgram_Release(t *testing.T) {
	t.Run("nil receiver is a no-op", func(t *testing.T) {
		var c *CompiledProgram
		assert.NotPanics(t, func() { c.Release() })
	})

	t.Run("frees the constants buffer and clears fields", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		module, err := driver.(*cpu.Driver).LoadModule(nil)
		require.NoError(t, err)

		prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
		require.NoError(t, err)
		compiled, err := CompileProgram(driver, module, prog, bufs)
		require.NoError(t, err)

		compiled.Release()
		assert.Nil(t, compiled.ICB)
		assert.Nil(t, compiled.ConstBuf)
		assert.Equal(t, 0, compiled.NumCommands)
	})

	t.Run("releases an ICB that implements Release", func(t *testing.T) {
		released := false
		c := &CompiledProgram{ICB: releasableICB{onRelease: func() { released = true }}}
		c.Release()
		assert.True(t, released)
	})
}

// releasableICB is a real, minimal backend.PlannedCommandBuffer implementing
// the optional Release() interface CompiledProgram.Release checks for --
// the cpu driver's own ICB type doesn't, so this stands in for one that does.
type releasableICB struct{ onRelease func() }

func (releasableICB) Handle() uintptr                                  { return 0 }
func (releasableICB) CommandAtIndex(int) backend.PlannedComputeCommand { return nil }
func (r releasableICB) Release()                                       { r.onRelease() }

func TestCompiledProgram_SetTokenPos(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)
	module, err := driver.(*cpu.Driver).LoadModule(nil)
	require.NoError(t, err)

	prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
	require.NoError(t, err)
	compiled, err := CompileProgram(driver, module, prog, bufs)
	require.NoError(t, err)

	t.Run("patches the state buffer", func(t *testing.T) {
		require.NoError(t, compiled.SetTokenPos(42, 4096))
		var got [64]uint32
		require.NoError(t, driver.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&got[0])), 256), bufs.State))
		assert.Equal(t, uint32(42), got[0])
		assert.Equal(t, uint32(4096), got[1])
	})
	t.Run("leaves every other state word alone", func(t *testing.T) {
		marks := [2]uint32{7, 9}
		require.NoError(t, driver.MemcpyH2D(bufs.State.Offset(8, 8), unsafe.Slice((*byte)(unsafe.Pointer(&marks[0])), 8)))
		require.NoError(t, compiled.SetTokenPos(3, 64))
		var got [4]uint32
		require.NoError(t, driver.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&got[0])), 16), bufs.State))
		assert.Equal(t, [4]uint32{3, 64, 7, 9}, got)
	})
	t.Run("a program without a state buffer is a no-op", func(t *testing.T) {
		stateless := *compiled
		stateless.state = nil
		assert.NoError(t, stateless.SetTokenPos(1, 2))
	})

	t.Run("a state buffer patch failure surfaces", func(t *testing.T) {
		patched := *compiled
		patched.state = auditPtr{addr: 1, size: 16}
		assert.Error(t, patched.SetTokenPos(1, 2))
	})
}

func TestAlignUp256i(t *testing.T) {
	t.Run("rounds up to a multiple of 256", func(t *testing.T) {
		assert.Equal(t, int64(0), alignUp256i(0))
		assert.Equal(t, int64(256), alignUp256i(1))
		assert.Equal(t, int64(256), alignUp256i(256))
		assert.Equal(t, int64(512), alignUp256i(257))
	})
}

func TestConstPool_add(t *testing.T) {
	t.Run("aligns each scalar group to 256 bytes", func(t *testing.T) {
		var p constPool
		off1 := p.add(uint32(1), uint32(2))
		off2 := p.add(float32(3.5))
		assert.Equal(t, int64(0), off1)
		assert.Equal(t, int64(256), off2)
	})

	t.Run("unsupported scalar type panics", func(t *testing.T) {
		var p constPool
		assert.Panics(t, func() { p.add("not a scalar") })
	})
}

func TestActF(t *testing.T) {
	t.Run("views the activation pool at the element offset", func(t *testing.T) {
		_, bufs := newCompileTestBufs(t)
		v := actF(bufs, 16, 4)
		assert.Equal(t, uintptr(16*4), v.RawPointer()-bufs.ActPool.RawPointer())
	})
}

func TestWByte(t *testing.T) {
	_, bufs := newCompileTestBufs(t)

	t.Run("plain weights pool", func(t *testing.T) {
		v := wByte(bufs, 128, 64)
		assert.Equal(t, uintptr(128), v.RawPointer()-bufs.Weights.RawPointer())
	})

	t.Run("chunked weights pool resolves through kvcache.WeightChunks", func(t *testing.T) {
		chunked := bufs
		chunked.WeightChunks = kvcache.WeightChunks{Bases: []uint64{0, 1000}, Buffers: []backend.DevicePtr{bufs.Weights, bufs.KV}}
		v := wByte(chunked, 1024, 64)
		assert.Equal(t, uintptr(24), v.RawPointer()-bufs.KV.RawPointer())
	})
}

func TestKvF(t *testing.T) {
	_, bufs := newCompileTestBufs(t)

	t.Run("resolves against the KV pool", func(t *testing.T) {
		v := kvF(bufs, 16, 4)
		assert.Equal(t, uintptr(16*4), v.RawPointer()-bufs.KV.RawPointer())
	})

	t.Run("nil KV pool returns nil, not a panic", func(t *testing.T) {
		noKV := bufs
		noKV.KV = nil
		assert.Nil(t, kvF(noKV, 16, 4))
	})
}

func TestCompileProgram(t *testing.T) {
	t.Run("errors", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		module, err := driver.(*cpu.Driver).LoadModule(nil)
		require.NoError(t, err)

		t.Run("nil module", func(t *testing.T) {
			prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
			require.NoError(t, err)
			_, err = CompileProgram(driver, nil, prog, bufs)
			assert.Error(t, err)
		})

		t.Run("zero dispatch dimension", func(t *testing.T) {
			prog, err := program.NewProgramBuilder().GeGLU(0, 1024, 2048, 0).Build()
			require.NoError(t, err)
			_, err = CompileProgram(driver, module, prog, bufs)
			assert.Error(t, err)
		})

		t.Run("GetFunction failure surfaces per command", func(t *testing.T) {
			prog, err := program.NewProgramBuilder().GeGLU(0, 1024, 2048, 512).Build()
			require.NoError(t, err)

			cpuDriver := driver.(*cpu.Driver)
			failing := mocks.NewMockGPUDriver(t)
			failing.EXPECT().Alloc(mock.Anything).RunAndReturn(cpuDriver.Alloc)
			failing.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).RunAndReturn(cpuDriver.MemcpyH2D).Maybe()
			failing.EXPECT().NewPlannedCommandBuffer(mock.Anything).RunAndReturn(cpuDriver.NewPlannedCommandBuffer)
			failing.EXPECT().GetFunction(mock.Anything, mock.Anything).Return(nil, errors.New("get function failed"))

			_, err = CompileProgram(failing, module, prog, bufs)
			assert.Error(t, err)
		})

		t.Run("out-of-range buffer binding", func(t *testing.T) {
			fake := bufs
			fake.ActPool = auditPtr{addr: 0x1000, size: 64}
			prog, err := program.NewProgramBuilder().GeGLU(0, 1024, 2048, 1000).Build()
			require.NoError(t, err)
			_, err = CompileProgram(driver, module, prog, fake)
			assert.Error(t, err)
		})

		t.Run("kvcache.WeightChunks buffers are tracked resources", func(t *testing.T) {
			chunked := bufs
			chunked.WeightChunks = kvcache.WeightChunks{Bases: []uint64{0}, Buffers: []backend.DevicePtr{bufs.Weights}}
			prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
			require.NoError(t, err)
			compiled, err := CompileProgram(driver, module, prog, chunked)
			require.NoError(t, err)
			assert.NotEmpty(t, compiled.ResourcesRO)
		})

		t.Run("allocating the constants buffer fails", func(t *testing.T) {
			prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
			require.NoError(t, err)
			_, err = CompileProgram(allocFailDriver{driver}, module, prog, bufs)
			assert.Error(t, err)
		})

		t.Run("uploading constants fails", func(t *testing.T) {
			prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
			require.NoError(t, err)
			_, err = CompileProgram(memcpyFailDriver{driver}, module, prog, bufs)
			assert.Error(t, err)
		})

		t.Run("allocating the ICB fails", func(t *testing.T) {
			prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
			require.NoError(t, err)
			_, err = CompileProgram(pcbFailDriver{driver}, module, prog, bufs)
			assert.Error(t, err)
		})

		t.Run("optimizing the ICB fails", func(t *testing.T) {
			prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
			require.NoError(t, err)

			cpuDriver := driver.(*cpu.Driver)
			fake := &optimizeFailDriver{MockGPUDriver: mocks.NewMockGPUDriver(t)}
			fake.EXPECT().Alloc(mock.Anything).RunAndReturn(cpuDriver.Alloc)
			fake.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).RunAndReturn(cpuDriver.MemcpyH2D).Maybe()
			fake.EXPECT().GetFunction(mock.Anything, mock.Anything).RunAndReturn(cpuDriver.GetFunction)
			fake.EXPECT().NewPlannedCommandBuffer(mock.Anything).RunAndReturn(cpuDriver.NewPlannedCommandBuffer)

			_, err = CompileProgram(fake, module, prog, bufs)
			assert.Error(t, err)
		})
	})
	t.Run("propagates per-opcode errors", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		module, err := driver.(*cpu.Driver).LoadModule(nil)
		require.NoError(t, err)

		noPLEState := bufs
		noPLEState.State = nil
		noPLEState.PLETokenEmbd = bufs.ActPool

		cases := []struct {
			name  string
			bufs  PlannedBuffers
			build func(*program.ProgramBuilder) *program.ProgramBuilder
		}{
			{"MRoPE missing positions", func() PlannedBuffers { b := bufs; b.MRoPEPositions = nil; return b }(),
				func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.MRoPE(0, 1024, 8, 4, 64, 4, [2]int{16, 24}, 10000, program.RO_PE_NEO_X)
				}},
			{"Conv2D degenerate geometry", bufs,
				func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.Conv2D(0, 0, 2048, 4096, 1, 4, 8, 8, 8, 3, 3, 0, 1, 1, 1, false)
				}},
			{"ConvTranspose2D degenerate geometry", bufs,
				func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.ConvTranspose2D(0, 0, 2048, 4096, 1, 4, 8, 8, 8, 3, 3, 0, 1, 1, 1, false)
				}},
			{"Pool2D degenerate geometry", bufs,
				func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.Pool2D(0, 4096, 1, 4, 8, 8, 2, 2, 0, 2, 0, 0, true)
				}},
			{"ComputeEulerSchedule zero steps", bufs,
				func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.ComputeEulerSchedule(0, 64, 128, 192, 256, 1000, 0, 0.0001, 0.02)
				}},
			{"ConcatDualEmb degenerate shape", bufs,
				func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.ConcatDualEmb(0, 1024, 4096, 8, 0, 0)
				}},
			{"QuickGELU gated form", bufs,
				func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.QuickGELU(0, 1024, 2048, 512) }},
			{"DenseGEMV unknown quant unsupported", bufs,
				func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.QuantizedGEMV(0, 0, 4096, 256, 512, program.VMQuantType(99))
				}},
			{"PLEUpdate missing state", noPLEState,
				func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.PLEUpdate(0, 1024, 2048, 4, 64, 256, program.QUANT_FP_32)
				}},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				prog, err := c.build(program.NewProgramBuilder()).Build()
				require.NoError(t, err)
				_, err = CompileProgram(driver, module, prog, c.bufs)
				assert.Error(t, err)
			})
		}
	})
	t.Run("each opcode compiles to its kernel family", func(t *testing.T) {
		driver, lastCommands := newIntrospectableDriver(t)
		module := mocks.NewMockModule(t)

		poolDriver := cpu.NewDriver()
		require.NoError(t, poolDriver.Init())
		t.Cleanup(func() { _ = poolDriver.Close() })

		const poolBytes = 4 << 20
		actPool, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		weights, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		kv, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		state, err := poolDriver.Alloc(256)
		require.NoError(t, err)
		deltaState, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		deltaHist, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		lmHead, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		pleTokenEmbd, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		pleModelProj, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		pleProjNorm, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		outputRing, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)
		readyCount, err := poolDriver.Alloc(256)
		require.NoError(t, err)
		seqPos, err := poolDriver.Alloc(poolBytes)
		require.NoError(t, err)

		bufs := PlannedBuffers{
			ActPool:             actPool,
			Weights:             weights,
			KV:                  kv,
			State:               state,
			DeltaNetState:       deltaState,
			DeltaNetConvHistory: deltaHist,
			PinnedRows:          lmHead,
			PLETokenEmbd:        pleTokenEmbd,
			PLEModelProj:        pleModelProj,
			PLEProjNorm:         pleProjNorm,
			OutputRing:          outputRing,
			ReadyCount:          readyCount,
			SeqPos:              seqPos,
		}

		tests := []struct {
			name        string
			build       func(*program.ProgramBuilder) *program.ProgramBuilder
			wantKernel  string
			minCommands int
		}{
			{"RMSNorm", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.RMSNorm(0, 0, 1024, 256, 1e-5, 0)
			}, "rmsnorm", 1},
			{"LayerNorm", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.LayerNorm(0, 256, 512, 1024, 4, 256, 1e-5)
			}, "layernorm", 1},
			{"QKNorm", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.QKNorm(0, 2048, 0, 1024, 8, 4, 256, 1e-5, 0)
			}, "qknorm", 1},
			{"RoPE", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.RoPE(0, 2048, 8, 4, 256, 10000.0)
			}, "rope", 1},
			{"KVStore", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.KVStore(2048, 4096, 0, 65536, 4, 256, 4096, false)
			}, "kv", 1},
			{"FlashAttention", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.FlashAttentionBatchedDecodeSplit(0, 0, 65536, 6144, 8192, 1, 8, 4, 256, 1.0, 0, 4096)
			}, "flash", 1},
			{"DenseGEMV", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.DenseGEMV(0, 0, 8192, 256, 512)
			}, "gemv", 1},
			{"Q4KGEMV", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.Q4KGEMV(0, 0, 8192, 256, 512)
			}, "q4_k", 1},
			{"Q6KGEMV", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.Q6KGEMV(0, 0, 8192, 256, 512)
			}, "q6_k", 1},
			{"Q4KGEMM", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.Q4KGEMM(0, 0, 8192, 4, 256, 512)
			}, "q4_k", 1},
			{"Q6KGEMM", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.Q6KGEMM(0, 0, 8192, 4, 256, 512)
			}, "q6_k", 1},
			{"DenseGEMMSmallM", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.DenseGEMM(0, 0, 8192, 4, 256, 512)
			}, "gemv", 1},
			{"Q4KGEMMSmallM", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.Q4KGEMM(0, 0, 8192, 4, 256, 512)
			}, "gemv_batched_q4_k", 1},
			{"DenseGEMM", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.DenseGEMM(0, 0, 8192, 32, 256, 512)
			}, "gemm", 1},
			{"GeGLU", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.GeGLU(0, 2048, 4096, 512)
			}, "geglu", 1},
			{"SwiGLU", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.SwiGLU(0, 2048, 4096, 512)
			}, "swiglu", 1},
			{"SiLU", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.SiLU(0, 2048, 256)
			}, "silu", 1},
			{"Sigmoid", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.Sigmoid(0, 2048, 256)
			}, "sigmoid", 1},
			{"GELU", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.GELU(0, 2048, 256)
			}, "gelu", 1},
			{"ElementwiseMul", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.ElementwiseMul(0, 2048, 4096, 256)
			}, "mul_kernel", 1},
			{"ResidualAdd", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.ResidualAdd(0, 2048, 4096, 256, 1.0)
			}, "add_scaled", 1},
			{"Scale", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.Scale(0, 2048, 256, 0.5)
			}, "scale", 1},
			{"AddBias", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.AddBias(0, 2048, 0, 1, 256)
			}, "bias_add", 1},
			{"AddBiasBatched", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.AddBias(0, 2048, 4096, 8, 256)
			}, "bias_add", 1},
			{"PLEUpdate", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.PLEUpdate(0, 4096, 12288, 4, 128, 256, program.QUANT_FP_32)
			}, "ple", 1},
			{"CausalConv1DSiLU", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.CausalConv1DSiLU(0, 0, 4096, 8192, 8, 256, 4, 32)
			}, "conv1d", 1},
			{"L2NormQK", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.L2NormQK(0, 32, 8, 256, 1e-6)
			}, "l2norm", 1},
			{"GatedDeltaRule", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.GatedDeltaRule(0, 0, 4096, 8192, 1, 32, 4, 4, 256, 1e-6, backend.DELTANET_GATE_SILU)
			}, "gated_delta", 1},
			{"DeinterleaveHalves", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.DeinterleaveHalves(0, 4096, 8192, 32, 8, 256)
			}, "deinterleave", 1},
			{"DeinterleaveQKV", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.DeinterleaveQKV(0, 4096, 32, 2048, 2048)
			}, "deinterleave", 1},
			{"Halt", func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.Halt()
			}, "", 0},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				prog, err := tc.build(program.NewProgramBuilder()).Build()
				require.NoError(t, err, "program.ProgramBuilder.Build")

				compiled, err := CompileProgram(driver, module, prog, bufs)
				require.NoError(t, err, "CompileProgram")
				require.NotNil(t, compiled)

				assert.GreaterOrEqual(t, compiled.NumCommands, tc.minCommands,
					"expected at least %d ICB command(s)", tc.minCommands)
				if tc.minCommands == 0 {
					return
				}

				cmds := lastCommands()
				require.Len(t, cmds, compiled.NumCommands)

				for i, cmd := range cmds {
					name := pipelineName(t, cmd)
					assert.NotEmpty(t, name, "command %d resolved to an empty kernel name", i)
					assert.Contains(t, strings.ToLower(name), tc.wantKernel,
						"command %d kernel %q does not look like the %s family", i, name, tc.name)

					assert.NotZero(t, boundBufferCount(cmd), "command %d bound zero buffers", i)
				}
			})
		}
	})
	t.Run("unsupported opcode is rejected", func(t *testing.T) {
		driver := mocks.NewMockGPUDriver(t)
		module := mocks.NewMockModule(t)

		poolDriver := cpu.NewDriver()
		require.NoError(t, poolDriver.Init())
		defer poolDriver.Close()
		actPool, err := poolDriver.Alloc(4096)
		require.NoError(t, err)
		bufs := PlannedBuffers{ActPool: actPool}

		for _, code := range []uint32{27, 999} {
			prog, berr := program.NewProgramBuilder().AppendRaw(program.VMMicroOp{OpCode: code}).Build()
			require.NoError(t, berr)
			_, cerr := CompileProgram(driver, module, prog, bufs)
			require.Errorf(t, cerr, "opcode %d must be rejected", code)
			assert.Containsf(t, cerr.Error(), "unsupported opcode", "opcode %d", code)
		}
	})
	t.Run("residual add then norm fuses", func(t *testing.T) {
		const rows, dim = 4, 256
		const hidden, delta, normOut, gamma = uint64(0), uint64(4096), uint64(8192), uint64(0)

		build := func() *program.KernelProgram {
			p, err := program.NewProgramBuilder().
				ResidualAdd(hidden, delta, hidden, rows*dim, 1.0).
				RMSNormBatched(hidden, gamma, normOut, dim, 1e-5, 1, rows).
				Build()
			require.NoError(t, err)
			return p
		}

		compile := func(t *testing.T) *CompiledProgram {
			t.Helper()
			d := cpu.NewDriver()
			require.NoError(t, d.Init())
			t.Cleanup(func() { _ = d.Close() })
			module, err := d.LoadModule(nil)
			require.NoError(t, err)
			actPool, err := d.Alloc(1 << 20)
			require.NoError(t, err)
			weights, err := d.Alloc(1 << 20)
			require.NoError(t, err)
			state, err := d.Alloc(16)
			require.NoError(t, err)
			c, err := CompileProgram(d, module, build(),
				PlannedBuffers{ActPool: actPool, Weights: weights, State: state})
			require.NoError(t, err)
			return c
		}

		t.Run("fused by default", func(t *testing.T) {
			require.Equal(t, 1, compile(t).NumCommands,
				"ResidualAdd+RMSNorm should compile to a single fused dispatch")
		})

		t.Run("not fused when norm reads elsewhere", func(t *testing.T) {
			d := cpu.NewDriver()
			require.NoError(t, d.Init())
			defer d.Close()
			module, err := d.LoadModule(nil)
			require.NoError(t, err)
			actPool, err := d.Alloc(1 << 20)
			require.NoError(t, err)
			weights, err := d.Alloc(1 << 20)
			require.NoError(t, err)
			state, err := d.Alloc(16)
			require.NoError(t, err)
			p, err := program.NewProgramBuilder().
				ResidualAdd(hidden, delta, hidden, rows*dim, 1.0).
				RMSNormBatched(delta, gamma, normOut, dim, 1e-5, 1, rows).
				Build()
			require.NoError(t, err)
			c, err := CompileProgram(d, module, p,
				PlannedBuffers{ActPool: actPool, Weights: weights, State: state})
			require.NoError(t, err)
			require.Equal(t, 2, c.NumCommands)
		})

		t.Run("not fused on mismatched extent", func(t *testing.T) {
			d := cpu.NewDriver()
			require.NoError(t, d.Init())
			defer d.Close()
			module, err := d.LoadModule(nil)
			require.NoError(t, err)
			actPool, err := d.Alloc(1 << 20)
			require.NoError(t, err)
			weights, err := d.Alloc(1 << 20)
			require.NoError(t, err)
			state, err := d.Alloc(16)
			require.NoError(t, err)
			p, err := program.NewProgramBuilder().
				ResidualAdd(hidden, delta, hidden, rows*dim, 1.0).
				RMSNormBatched(hidden, gamma, normOut, dim, 1e-5, 1, rows+1).
				Build()
			require.NoError(t, err)
			c, err := CompileProgram(d, module, p,
				PlannedBuffers{ActPool: actPool, Weights: weights, State: state})
			require.NoError(t, err)
			require.Equal(t, 2, c.NumCommands)
		})
	})
	t.Run("resources partition into read-only and read-write", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		module, err := driver.(*cpu.Driver).LoadModule(nil)
		require.NoError(t, err)
		prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
		require.NoError(t, err)
		c, err := CompileProgram(driver, module, prog, bufs)
		require.NoError(t, err)
		assert.Equal(t, 1, c.NumCommands)
		assert.NotNil(t, c.ConstBuf)
		assert.NotEmpty(t, c.ResourcesRO, "weights and constants are read-only")
		assert.NotEmpty(t, c.ResourcesRW, "activations are writable")
		assert.Len(t, c.Resources, len(c.ResourcesRO)+len(c.ResourcesRW))
	})
	t.Run("empty program compiles to zero commands", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		module, err := driver.(*cpu.Driver).LoadModule(nil)
		require.NoError(t, err)
		prog, err := program.NewProgramBuilder().Halt().Build()
		require.NoError(t, err)
		c, err := CompileProgram(driver, module, prog, bufs)
		require.NoError(t, err)
		assert.Equal(t, 0, c.NumCommands)
	})
}

func TestRangeAudit_String(t *testing.T) {
	t.Run("names the kernel, the argument and the range that overflows the pool", func(t *testing.T) {
		a := rangeAudit{kernel: "rope", argIndex: 3, pool: "ActPool", offset: 100, size: 50, poolSize: 120}
		assert.Equal(t, "rope arg 3: ActPool[100:150] exceeds pool size 120", a.String())
		assert.Equal(t, " arg 0: [0:0] exceeds pool size 0", rangeAudit{}.String(), "zero value")
	})
}

func TestPinnedByte(t *testing.T) {
	t.Run("views the LM head at the byte offset and size", func(t *testing.T) {
		_, bufs := newCompileTestBufs(t)
		v := pinnedByte(bufs, 128, 64)
		assert.Equal(t, uintptr(128), v.RawPointer()-bufs.PinnedRows.RawPointer())
		assert.Equal(t, int64(64), v.Size())
	})
}

// recordingDriver wraps a real driver and records the kernel names GetFunction
// is asked for; names listed in missing fail to resolve.
type recordingDriver struct {
	backend.GPUDriver
	asked   []string
	missing map[string]bool
}

func (d *recordingDriver) GetFunction(m backend.Module, name string) (backend.Function, error) {
	d.asked = append(d.asked, name)
	if d.missing[name] {
		return nil, errors.New("not found: " + name)
	}
	return namedFunction{name: name}, nil
}

// pointerArgRecordingDriver additionally reports the ROCm/CUDA pointer-arg ICB convention.
type pointerArgRecordingDriver struct{ *recordingDriver }

func (pointerArgRecordingDriver) NeedsPointerArgICBKernels() bool { return true }

func TestResolveICBKernel(t *testing.T) {
	t.Run("driver without pointer-arg convention gets the plain kernel", func(t *testing.T) {
		d := &recordingDriver{}
		fn, err := resolveICBKernel(d, nil, "rmsnorm_kernel")
		require.NoError(t, err)
		assert.Equal(t, "rmsnorm_kernel", fn.(namedFunction).name)
		assert.Equal(t, []string{"rmsnorm_kernel"}, d.asked)
	})
	t.Run("pointer-arg driver prefers the _icb_ twin", func(t *testing.T) {
		d := &recordingDriver{}
		fn, err := resolveICBKernel(pointerArgRecordingDriver{d}, nil, "rmsnorm_kernel")
		require.NoError(t, err)
		assert.Equal(t, "rmsnorm_icb_kernel", fn.(namedFunction).name)
	})
	t.Run("pointer-arg driver takes the kernel itself when it has no twin", func(t *testing.T) {
		d := &recordingDriver{missing: map[string]bool{"rmsnorm_icb_kernel": true}}
		fn, err := resolveICBKernel(pointerArgRecordingDriver{d}, nil, "rmsnorm_kernel")
		require.NoError(t, err)
		assert.Equal(t, "rmsnorm_kernel", fn.(namedFunction).name)
		assert.Equal(t, []string{"rmsnorm_icb_kernel", "rmsnorm_kernel"}, d.asked)
	})
	t.Run("kernel not found anywhere errors", func(t *testing.T) {
		d := &recordingDriver{missing: map[string]bool{"nope": true}}
		_, err := resolveICBKernel(d, nil, "nope")
		assert.Error(t, err)
	})
	t.Run("pointer-arg kernels match the Metal buffer counts", func(t *testing.T) {
		constRe := regexp.MustCompile(`backend\.(KERNEL_[A-Z0-9_]+)`)
		used := map[string]bool{}
		files, _ := filepath.Glob("*.go")
		for _, f := range files {
			if strings.HasSuffix(f, "_test.go") {
				continue
			}
			b, _ := os.ReadFile(f)
			for _, m := range constRe.FindAllStringSubmatch(string(b), -1) {
				used[m[1]] = true
			}
		}
		names := icbReadFile(t, "../../../backend/kernelNames.go")
		valRe := regexp.MustCompile(`(KERNEL_[A-Z0-9_]+)\s+KernelName = "([a-z0-9_A-Z]+)"`)
		var kernels []string
		for _, m := range valRe.FindAllStringSubmatch(names, -1) {
			if used[m[1]] {
				kernels = append(kernels, m[2])
			}
		}
		sort.Strings(kernels)
		require.GreaterOrEqual(t, len(kernels), 40, "too few compiler-reachable kernels; parsing broke")

		metal := icbGlob(t, "../../../platform/metal/math/shaders/*.metal")
		for _, backendDir := range []struct{ name, glob string }{
			{"rocm", "../../../platform/rocm/shaders/*.hip"},
			{"cuda", "../../../platform/cuda/shaders/*.cu"},
		} {
			src := icbGlob(t, backendDir.glob)
			for _, k := range kernels {
				entry := k
				twin := strings.TrimSuffix(k, "_kernel") + "_icb_kernel"
				if !strings.Contains(k, "_icb_") {
					if _, ok := icbParams(src, `__global__\s+void\s+`, twin); ok {
						entry = twin
					}
				}
				want, metalOK := icbMetalBufferCount(metal, k)
				got, hipOK := icbParams(src, `__global__\s+void\s+`, entry)
				if !hipOK {
					t.Logf("%s: %s not defined (not yet ported)", backendDir.name, k)
					continue
				}
				for i, p := range got {
					if !strings.Contains(p, "*") {
						assert.Contains(t, p, "*", "%s: %s non-pointer parameter %d: ICB binds every argument as a device pointer, needs a %s twin", backendDir.name, entry, i, twin)
					}
				}
				if extra, ok := icbExtraTrailingParams[k]; ok {
					want += extra
				}
				if metalOK && len(got) != want {
					assert.Equal(t, want, len(got), "%s: %s parameter count vs Metal %s buffers", backendDir.name, entry, k)
				}
			}
		}
	})
}

// The allocFail/memcpyFail/pcbFail wrappers each embed the real driver
// (backend.GPUDriver, satisfied by *cpu.Driver here) and override exactly one
// method, so every other call keeps its real behaviour -- these are thin
// fault-injection points, not a rebuilt mock of backend.GPUDriver.
type allocFailDriver struct{ backend.GPUDriver }

func (allocFailDriver) Alloc(int64) (backend.DevicePtr, error) {
	return nil, errors.New("alloc failed")
}

type memcpyFailDriver struct{ backend.GPUDriver }

func (memcpyFailDriver) MemcpyH2D(backend.DevicePtr, []byte) error {
	return errors.New("memcpy failed")
}

type pcbFailDriver struct{ backend.GPUDriver }

func (pcbFailDriver) NewPlannedCommandBuffer(int) (backend.PlannedCommandBuffer, error) {
	return nil, errors.New("pcb failed")
}

// optimizeFailDriver bridges a real mockery mock (see gpuer_test.go's
// closerDriver for the same pattern) to the optional
// OptimizePlannedCommandBuffer method CompileProgram probes for via a type
// assertion -- neither backend.GPUDriver nor the mock generated strictly from
// it has such a method, so nothing exercises that branch without this.
type optimizeFailDriver struct {
	*mocks.MockGPUDriver
}

func (d *optimizeFailDriver) OptimizePlannedCommandBuffer(backend.PlannedCommandBuffer, int) error {
	return errors.New("optimize failed")
}

func TestLoraF(t *testing.T) {
	_, bufs := newCompileTestBufs(t)

	t.Run("views the adapter pool at the float offset", func(t *testing.T) {
		v := loraF(bufs, 16, 4)
		assert.Equal(t, uintptr(16*4), v.RawPointer()-bufs.LoRA.RawPointer())
		assert.Equal(t, int64(4*4), v.Size())
	})

	t.Run("offset zero is the start of the pool", func(t *testing.T) {
		assert.Equal(t, bufs.LoRA.RawPointer(), loraF(bufs, 0, 1).RawPointer())
	})
}
