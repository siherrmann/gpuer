package graph

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

const (
	WEIGHT_ALIGN_BYTES = 256 // every packed weight starts on this byte boundary
)

// Weight packing for the ICB U-Net graph.
//
// The eager U-Net holds every weight as its own device allocation
// (unetPreResolvedWeights: ConvInW, TimeEmbed*, per-block structs, ...). A
// compiled graph cannot address those: compile.PlannedBuffers.Weights is ONE byte-addressed
// pool and every op indexes it by offset. So the weights have to be relocated
// into a single buffer before a program can reference them.
//
// Three things make that worth doing rather than merely necessary:
//
//  1. STREAM ORDER. Weights are packed in the order the graph reads them, so a
//     denoising step walks the buffer roughly front-to-back instead of jumping
//     between scattered allocations. On a memory-bound step that is the
//     difference between sequential and random DRAM access.
//
//  2. DEDUPLICATION. The same tensor pointer appearing twice (tied weights, a
//     block reused across resolutions) is packed once and both sites share the
//     offset.
//
//  3. ONE SHARED ZERO BLOCK. Conv2D/ConvTranspose2D/SpatialCrossAttn require a
//     bias/projection region because their kernels read it unconditionally (see
//     program.ProgramBuilder.Conv2D). Rather than materialising a zero tensor per
//     bias-free op, the packer keeps a single zero region sized to the largest
//     request; every such op points at its offset 0. A zero prefix is valid for
//     any shorter request, so one block serves all of them.

// LazyWeightSource is implemented by a weight that has no device memory of its own:
// Materialize asks it to upload straight into its slot of the pool instead of
// copying from a resident buffer, so a model that fills most of the device never
// exists twice (see core.LazyWeight).
type LazyWeightSource interface {
	UploadTo(drv backend.GPUDriver, dst backend.DevicePtr) error
}

// weightSlot is one packed tensor.
type weightSlot struct {
	src    backend.DevicePtr // nil for the shared zero block
	bytes  int64
	offset int64
}

// WeightPacker assigns byte offsets in a single weights pool and then
// materialises it. Add during the graph's measure pass; Materialize once.
type WeightPacker struct {
	slots []weightSlot
	// byPtr dedupes by raw device address.
	byPtr map[uintptr]int64
	// zeroBytes is the largest zero region any caller asked for; zeroOffset is
	// where it landed. Every Zeros() caller shares it.
	zeroBytes  int64
	zeroSlot   int
	cursor     int64
	finalized  bool
	poolBuffer backend.DevicePtr
}

// WeightAlignBytes keeps every tensor on a 256-byte boundary so the vector
// loads in the conv/GEMM kernels stay aligned.

func alignUpBytes(n int64) int64 {
	if r := n % WEIGHT_ALIGN_BYTES; r != 0 {
		n += WEIGHT_ALIGN_BYTES - r
	}
	return n
}

func NewWeightPacker() *WeightPacker {
	p := &WeightPacker{byPtr: map[uintptr]int64{}, zeroSlot: -1, cursor: WEIGHT_ALIGN_BYTES}
	return p
}

// Add reserves a slot for a weight buffer and returns its byte offset in the
// packed pool. The same pointer twice gets the same slot.
func (p *WeightPacker) Add(name string, ptr backend.DevicePtr) (int64, error) {
	if p.finalized {
		return 0, fmt.Errorf("WeightPacker: Add(%q) after Materialize", name)
	}
	if ptr == nil {
		return 0, fmt.Errorf("WeightPacker: weight %q is nil (use Zeros for a genuinely absent bias)", name)
	}
	if off, ok := p.byPtr[ptr.Uintptr()]; ok {
		return off, nil
	}
	off := p.cursor
	p.slots = append(p.slots, weightSlot{src: ptr, bytes: ptr.Size(), offset: off})
	p.byPtr[ptr.Uintptr()] = off
	p.cursor += alignUpBytes(ptr.Size())
	return off, nil
}

// Zeros reserves a slot of zeroed floats, for an op that needs a bias it does
// not have. One such slot serves every caller.
func (p *WeightPacker) Zeros(floats int) (int64, error) {
	if p.finalized {
		return 0, fmt.Errorf("WeightPacker: Zeros after Materialize")
	}
	need := int64(floats) * 4
	if p.zeroSlot < 0 {
		p.zeroSlot = len(p.slots)
		p.slots = append(p.slots, weightSlot{src: nil, bytes: need, offset: p.cursor})
		p.cursor += alignUpBytes(need)
		p.zeroBytes = need
		return p.slots[p.zeroSlot].offset, nil
	}
	if need > p.zeroBytes {
		if p.zeroSlot == len(p.slots)-1 {
			p.cursor = p.slots[p.zeroSlot].offset + alignUpBytes(need)
			p.slots[p.zeroSlot].bytes = need
			p.zeroBytes = need
			return p.slots[p.zeroSlot].offset, nil
		}
		p.zeroSlot = len(p.slots)
		p.slots = append(p.slots, weightSlot{src: nil, bytes: need, offset: p.cursor})
		p.cursor += alignUpBytes(need)
		p.zeroBytes = need
	}
	return p.slots[p.zeroSlot].offset, nil
}

// TotalBytes is the size of the packed weight pool, including the reserved
// prefix that keeps offset zero free.
func (p *WeightPacker) TotalBytes() int64 { return p.cursor }

// Materialize allocates the packed pool, zeroes it in bounded chunks and
// copies every reserved weight into its slot. After it the packer is closed.
func (p *WeightPacker) Materialize(drv backend.GPUDriver) (backend.DevicePtr, error) {
	if p.finalized {
		return p.poolBuffer, nil
	}
	if p.cursor == 0 {
		return nil, fmt.Errorf("WeightPacker: nothing to pack")
	}
	pool, err := drv.Alloc(p.cursor)
	if err != nil {
		return nil, fmt.Errorf("WeightPacker: alloc %d bytes: %w", p.cursor, err)
	}
	// Zero the pool in bounded chunks: a pool of several GiB must not need an equally
	// large host buffer.
	const zeroChunk = int64(64 << 20)
	zeros := make([]byte, min(p.cursor, zeroChunk))
	for off := int64(0); off < p.cursor; off += zeroChunk {
		n := min(zeroChunk, p.cursor-off)
		if err := drv.MemcpyH2D(pool.Offset(off, n), zeros[:n]); err != nil {
			_ = drv.Free(pool)
			return nil, fmt.Errorf("WeightPacker: zero pool: %w", err)
		}
	}
	for _, s := range p.slots {
		if s.src == nil {
			continue
		}
		if lz, ok := s.src.(LazyWeightSource); ok {
			if err := lz.UploadTo(drv, pool.Offset(s.offset, s.bytes)); err != nil {
				_ = drv.Free(pool)
				return nil, fmt.Errorf("WeightPacker: upload to +%d: %w", s.offset, err)
			}
			continue
		}
		if err := drv.MemcpyD2D(pool, s.offset, s.src, 0, s.bytes); err != nil {
			_ = drv.Free(pool)
			return nil, fmt.Errorf("WeightPacker: copy %d bytes to +%d: %w", s.bytes, s.offset, err)
		}
	}
	p.finalized = true
	p.poolBuffer = pool
	return pool, nil
}
