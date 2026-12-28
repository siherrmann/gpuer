package cpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// The GPU platforms run named kernels (backend.KERNEL_RMSNORM, ...) that the
// compile layer (core/engine/compile) binds to buffers and scalar constants. The CPU
// platform does the same: implementations register here by kernel name, a
// Function resolved from the kernel Module is one of them, and replaying a
// planned command buffer just calls them in order. Nothing above the driver
// needs to know it is not a GPU, and every op keeps a single definition (the
// compile layer's lowering) across platforms.
//
// A kernel here implements the WHOLE op, not one GPU thread: the grid and
// threadgroup shape are passed through only for kernels whose semantics depend
// on them (for example one threadgroup per output row).

// KernelCall is one dispatch. Args follow the GPU convention: buffers first
// (DevicePtr), then scalars. In a planned command buffer scalars arrive as
// 4-byte DevicePtrs into the constants buffer; through LaunchKernel they arrive
// as Go values. The accessors accept either.
type KernelCall struct {
	Name  string
	Grid  [3]uint32
	Block [3]uint32
	Args  []any
}

// KernelFunc runs one kernel dispatch to completion.
type KernelFunc func(kc *KernelCall) error

var (
	kernelMu       sync.RWMutex
	kernelRegistry = map[string]KernelFunc{}
)

// RegisterKernel adds fn to the registry under name, replacing any existing kernel with that name.
func RegisterKernel(name string, fn KernelFunc) {
	kernelMu.Lock()
	defer kernelMu.Unlock()
	kernelRegistry[name] = fn
}

// LookupKernel returns the kernel registered under name, if any.
func LookupKernel(name string) (KernelFunc, bool) {
	kernelMu.RLock()
	defer kernelMu.RUnlock()
	fn, ok := kernelRegistry[name]
	return fn, ok
}

// Buf returns the i'th argument as a CPU buffer, nil if that argument is a nil DevicePtr, or an
// error if the argument is missing or not a CPU buffer.
func (kc *KernelCall) Buf(i int) (*DevicePtr, error) {
	if i < 0 || i >= len(kc.Args) {
		return nil, fmt.Errorf("kernel %s: argument %d missing (have %d)", kc.Name, i, len(kc.Args))
	}
	p, ok := kc.Args[i].(*DevicePtr)
	if !ok {
		if kc.Args[i] == nil {
			return nil, nil
		}
		return nil, fmt.Errorf("kernel %s: argument %d is %T, want a cpu buffer", kc.Name, i, kc.Args[i])
	}
	return p, nil
}

// scalarWord returns the i'th argument reinterpreted as a 32-bit word, accepting either a 4-byte
// constants-buffer DevicePtr (the planned-command-buffer form) or a Go scalar (uint32/int32/int/
// float32/bool, the LaunchKernel form).
func (kc *KernelCall) scalarWord(i int) (uint32, error) {
	if i < 0 || i >= len(kc.Args) {
		return 0, fmt.Errorf("kernel %s: scalar argument %d missing (have %d)", kc.Name, i, len(kc.Args))
	}
	switch v := kc.Args[i].(type) {
	case *DevicePtr:
		b := v.Bytes()
		if len(b) < 4 {
			return 0, fmt.Errorf("kernel %s: scalar argument %d is a %d-byte buffer", kc.Name, i, len(b))
		}
		return binary.LittleEndian.Uint32(b), nil
	case uint32:
		return v, nil
	case int32:
		return intconv.Wrap[uint32](v), nil
	case int:
		return intconv.Wrap[uint32](v), nil
	case float32:
		return math.Float32bits(v), nil
	case bool:
		if v {
			return 1, nil
		}
		return 0, nil
	}
	return 0, fmt.Errorf("kernel %s: argument %d is %T, want a scalar", kc.Name, i, kc.Args[i])
}

// I32 returns the i'th argument as a signed 32-bit scalar.
func (kc *KernelCall) I32(i int) (int32, error) {
	w, err := kc.scalarWord(i)
	return intconv.Wrap[int32](w), err
}

// U32 returns the i'th argument as an unsigned 32-bit scalar.
func (kc *KernelCall) U32(i int) (uint32, error) { return kc.scalarWord(i) }

// F32 returns the i'th argument as a 32-bit float scalar.
func (kc *KernelCall) F32(i int) (float32, error) {
	w, err := kc.scalarWord(i)
	return math.Float32frombits(w), err
}

// Function is a resolved kernel. fn is nil for the placeholder functions the
// lenient stub module hands out.
type Function struct {
	name string
	fn   KernelFunc
}

func (f *Function) Handle() uintptr { return 0 }

// Name returns the kernel name this Function was resolved for.
func (f *Function) Name() string { return f.name }

// Module is a kernel module. A strict module (KernelModule) resolves only
// kernels that have a CPU implementation and reports the rest as
// backend.ErrBatchUnsupported, so callers fall back exactly as they do when a
// GPU module lacks a kernel. The lenient stub returned by LoadModule keeps the
// historical behavior tests rely on: every name resolves, nothing runs.
type Module struct {
	strict bool
}

func (m *Module) Handle() uintptr { return 0 }

var kernelModule = &Module{strict: true}

// KernelModule returns the shared strict kernel module, whose GetFunction only resolves kernels
// that have a CPU implementation.
func KernelModule() *Module { return kernelModule }

func (d *Driver) GetFunction(mod backend.Module, name string) (backend.Function, error) {
	m, _ := mod.(*Module)
	if fn, ok := LookupKernel(name); ok {
		return &Function{name: name, fn: fn}, nil
	}
	if m != nil && m.strict {
		return nil, fmt.Errorf("%w: cpu backend has no kernel %q", backend.ErrBatchUnsupported, name)
	}
	return &Function{name: name}, nil
}

func (d *Driver) LaunchKernel(fn backend.Function, gridX, gridY, gridZ int, blockX, blockY, blockZ int, sharedMemBytes int, stream backend.Stream, args ...any) error {
	f, ok := fn.(*Function)
	if !ok || f == nil || f.fn == nil {
		return nil
	}
	return f.fn(&KernelCall{
		Name:  f.name,
		Grid:  [3]uint32{intconv.To[uint32](gridX), intconv.To[uint32](gridY), intconv.To[uint32](gridZ)},
		Block: [3]uint32{intconv.To[uint32](blockX), intconv.To[uint32](blockY), intconv.To[uint32](blockZ)},
		Args:  args,
	})
}

// runPlanned replays the first n commands of a CPU planned command buffer in order, resolving each
// command's bound buffers (applying any recorded offset) into args and calling the bound kernel
// function.
func (d *Driver) runPlanned(icb backend.PlannedCommandBuffer, n int) error {
	cb, ok := icb.(*CPUIndirectCommandBuffer)
	if !ok {
		return fmt.Errorf("%w: not a cpu command buffer", backend.ErrBatchUnsupported)
	}
	if n > len(cb.commands) {
		n = len(cb.commands)
	}
	for i := 0; i < n; i++ {
		cmd, ok := cb.commands[i].(*CPUIndirectComputeCommand)
		if !ok {
			return fmt.Errorf("%w: command %d is not a cpu command", backend.ErrBatchUnsupported, i)
		}
		fn, ok := cmd.pipeline.(*Function)
		if !ok || fn == nil || fn.fn == nil {
			return fmt.Errorf("%w: cpu backend has no kernel bound to command %d", backend.ErrBatchUnsupported, i)
		}
		maxIdx := -1
		for idx := range cmd.buffers {
			if idx > maxIdx {
				maxIdx = idx
			}
		}
		args := make([]any, maxIdx+1)
		for idx, b := range cmd.buffers {
			if p, isCPU := b.(*DevicePtr); isCPU && cmd.offsets[idx] != 0 {
				b = p.Offset(cmd.offsets[idx], p.size-cmd.offsets[idx])
			}
			args[idx] = b
		}
		if err := fn.fn(&KernelCall{Name: fn.name, Grid: cmd.gridDim, Block: cmd.blockDim, Args: args}); err != nil {
			return fmt.Errorf("cpu kernel %s (command %d): %w", fn.name, i, err)
		}
	}
	return nil
}

// NeedsPointerArgICBKernels reports that CPU planned-command-buffer kernels take device pointers
// directly as arguments, not Metal-style bound-buffer indices.
func (d *Driver) NeedsPointerArgICBKernels() bool { return true }

// PadRowSkip reports that the recurrent (DeltaNet) kernels, the KV store and the
// attention kernels treat a row whose position is negative as padding: no state
// is advanced, nothing is stored, nothing is read (a padded row's attention output
// is zero). See the ROCm driver's PadRowSkip for why batched prefill and decode
// pad with it.
func (d *Driver) PadRowSkip() bool { return true }

// TreeAttention reports that the batched KV store and decode attention kernels
// implement tree verification (state[14] != 0: seqPos carries position, KV slot and
// an ancestor mask per row) and that the math engine has KVTreeCompact, so a draft
// tree can be verified in one pass. The CPU kernels mirror the ROCm ones
// (math/kernels_attention.go, kernels_kv.go, kernels_tree.go).
func (d *Driver) TreeAttention() bool { return true }

// MoECaps reports that the CPU has every routed-expert kernel (platform/cpu/math/kernels_moe.go).
func (d *Driver) MoECaps() backend.MoECaps { return backend.MoEAllCaps() }
