package shaders

// The kernels of shaders/streams.*: residual streams, the clamped square, the delta product, token selection and masked
// attention of the GPU backend against the Go implementations of the CPU backend (platform/cpu/math/kernels_streams.go),
// which its unit tests pin to float64 references. The cases cover several rows, padding rows and two sequences; the ones
// that read the KV pool run in every pool format.

import (
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

// streamPair is the GPU and CPU pair of a backend with stream kernels (driver Caps method StreamKernels), nil on one without.
func streamPair(t *testing.T) *inklingPair {
	t.Helper()
	p := newInklingPair(t)
	if s, ok := p.gpu.Driver.(interface{ StreamKernels() bool }); !ok || !s.StreamKernels() {
		t.Logf("%s has no stream kernels", p.gpu.Driver.Name())
		return nil
	}
	return p
}

// lastPositions is the seqPos of a tile of rows that ends at the last of slots positions.
func lastPositions(rows, slots int) []int32 {
	pos := make([]int32, rows)
	for i := range pos {
		pos[i] = int32(slots - rows + i)
	}
	return pos
}

// benchStreamKernel times a kernel over a cache of slots positions for one row and for a prefill tile of 64. build
// uploads the arguments, scalars included, and names the kernel and its grid of 256-thread blocks.
func benchStreamKernel(b *testing.B, slots int, build func(up func([]byte) backend.DevicePtr, rows, slots int) (backend.KernelName, [3]uint32, []backend.DevicePtr)) {
	h := harness.New(b)
	defer h.Close()
	if s, ok := h.Driver.(interface{ StreamKernels() bool }); !ok || !s.StreamKernels() {
		return
	}
	for _, rows := range []int{1, 64} {
		b.Run(fmt.Sprintf("%d rows of %d tokens", rows, slots), func(b *testing.B) {
			var held []backend.DevicePtr
			defer func() {
				for _, p := range held {
					_ = h.Driver.Free(p)
				}
			}()
			name, grid, bufs := build(func(raw []byte) backend.DevicePtr {
				held = append(held, h.AllocAndUploadBytes(b, raw))
				return held[len(held)-1]
			}, rows, slots)
			fn, err := harness.ResolveICBKernel(h.Driver, h.MathEng, string(name))
			require.NoError(b, err)
			args := make([]any, len(bufs))
			for i, p := range bufs {
				args[i] = p
			}
			for b.Loop() {
				require.NoError(b, h.Driver.LaunchKernel(fn, int(grid[0]), int(grid[1]), int(grid[2]), 256, 1, 1, 0, h.Ctx.Stream, args...))
				h.Synchronize(b)
			}
		})
	}
}

func TestClampedSquareReLU(t *testing.T) {
	p := streamPair(t)
	if p == nil {
		return
	}
	t.Run("in place, past the bound and below zero", func(t *testing.T) {
		x := harness.GenerateRandomFloats(61001, 1000, -40, 40)
		g, c := p.run(t, backend.KERNEL_CLAMPED_SQUARE_RELU, [3]uint32{4, 1, 1}, [3]uint32{256, 1, 1}, []buf{bf(x)}, []any{uint32(1000), float32(16)}, 0)
		requireClose(t, g, c, 1e-5)
	})
}

func TestStreamRead(t *testing.T) {
	p := streamPair(t)
	if p == nil {
		return
	}
	for _, H := range []int{96, 1536} {
		t.Run(fmt.Sprintf("%d values", H), func(t *testing.T) {
			const rows, S = 3, 4
			b := []buf{bf(harness.GenerateRandomFloats(61002, rows*S*H, -2, 2)), bf([]float32{0.5, -1, 0.25, 2}), bf(harness.GenerateRandomFloats(61003, H, 0, 2)), bo(rows * H)}
			g, c := p.run(t, backend.KERNEL_STREAM_READ, [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1}, b, []any{uint32(rows), uint32(S), uint32(H), float32(1e-6)}, 3)
			requireClose(t, g, c, 1e-5)
		})
	}
}

func TestStreamWrite(t *testing.T) {
	p := streamPair(t)
	if p == nil {
		return
	}
	for _, S := range []int{1, 2, 4} {
		t.Run(fmt.Sprintf("%d streams", S), func(t *testing.T) {
			const rows, H = 3, 200
			b := []buf{bf(harness.GenerateRandomFloats(61004, rows*S*H, -2, 2)), bf(harness.GenerateRandomFloats(61005, S*S, -1, 1)),
				bf(harness.GenerateRandomFloats(61006, S, -1, 1)), bf(harness.GenerateRandomFloats(61007, rows*H, -2, 2))}
			g, c := p.run(t, backend.KERNEL_STREAM_WRITE, [3]uint32{3, 1, 1}, [3]uint32{256, 1, 1}, b, []any{uint32(rows), uint32(S), uint32(H)}, 0)
			requireClose(t, g, c, 1e-5)
		})
	}
}

func TestDeltaProduct(t *testing.T) {
	p := streamPair(t)
	if p == nil {
		return
	}
	const heads, updates, key, value = 3, 2, 128, 64
	for _, tc := range []struct {
		name string
		seqs int
		pos  []int32
		min  float32
	}{
		{"one token", 1, []int32{5}, 0},
		{"two sequences with padding and a repeated position", 2, []int32{0, 1, 2, 2, -1, 9, 10, 11, 12, 13}, -0.05},
	} {
		rows := len(tc.pos)
		b := []buf{bf(harness.GenerateRandomFloats(61008, tc.seqs*heads*key*value, -1, 1)),
			bf(harness.GenerateRandomFloats(61009, rows*heads*(key+updates*(key+value)), -1, 1)), bf(harness.GenerateRandomFloats(61010, rows*heads*(1+updates+value), -2, 2)),
			bf(harness.GenerateRandomFloats(61011, heads, -1, 1)), bf([]float32{-0.1, -0.5, -0.02}), bf(harness.GenerateRandomFloats(61012, heads*value, 0, 2)),
			bo(rows * heads * value), bi(tc.pos)}
		a := []any{uint32(rows / tc.seqs), uint32(tc.seqs), uint32(heads), uint32(updates), tc.min, float32(1e-6)}
		for out, what := range map[int]string{0: "state", 6: "output"} {
			t.Run(tc.name+", "+what, func(t *testing.T) {
				g, c := p.run(t, backend.KERNEL_DELTA_PRODUCT, [3]uint32{uint32(tc.seqs * heads), 1, 1}, [3]uint32{64, 1, 1}, b, a, out)
				requireClose(t, g, c, 1e-4)
			})
		}
	}
}

func TestTokenSelect(t *testing.T) {
	p := streamPair(t)
	if p == nil {
		return
	}
	const heads, d, top, slots, perSeq = 4, 128, 200, 3000, 3
	pos := []int32{2999, 150, 1701, -1, 201, 2047} // two sequences of three rows
	rows, words := len(pos), (slots+31)/32
	q := harness.GenerateRandomFloats(61013, rows*heads*d, -1, 1)
	w := harness.GenerateRandomFloats(61014, rows*heads, -1, 1) // negative scores too
	keys := harness.GenerateRandomFloats(61015, 2*slots*d, -1, 1)
	copy(keys[700*d:701*d], keys[20*d:21*d]) // equal scores: the first one wins
	for _, f := range qsaFormats {
		for _, first := range []int{0, 2} { // a launch over all the rows, and one over a chunk of them
			t.Run(fmt.Sprintf("format_%s, from row %d", f, first), func(t *testing.T) {
				n := rows - first
				b := []buf{bf(q), bf(w), bf(qsaPack(f, keys)), bo(n * slots), bo(rows * words), bi(qsaState(slots, slots*d, perSeq)), bi(pos)}
				a := []any{uint32(first), uint32(n), uint32(heads), uint32(d), uint32(top), uint32(slots)}
				g, c := p.run(t, backend.TokenSelectKernel(f), [3]uint32{uint32(n), 1, 1}, [3]uint32{256, 1, 1}, b, a, 4)
				for i := range g {
					require.Equal(t, math.Float32bits(c[i]), math.Float32bits(g[i]), "row %d, word %d", i/words, i%words)
				}
			})
		}
	}
}

func TestFlashAttentionMasked(t *testing.T) {
	p := streamPair(t)
	if p == nil {
		return
	}
	const kv, d, slots, perSeq = 2, 64, 300, 2
	pos := []int32{299, 40, -1, 171} // two sequences of two rows
	rows, words := len(pos), (slots+31)/32
	stride := kv*slots*d + 320 // sequences further apart than one is long
	mask := make([]int32, rows*words)
	for i := range mask {
		mask[i] = int32(uint32(i+1) * 2654435761)
	}
	for i := range words {
		mask[words+i] = 0 // a row that keeps nothing
	}
	k, v := harness.GenerateRandomFloats(61016, 2*stride, -1, 1), harness.GenerateRandomFloats(61017, 2*stride, -1, 1)
	for _, f := range qsaFormats {
		for _, tc := range []struct {
			name         string
			heads, share int
		}{
			{"a block per head", 8, 1},
			{"four heads share a block", 8, 4},
			{"eight of sixteen heads share a block", 32, 8},
		} {
			t.Run(tc.name+", format_"+f, func(t *testing.T) {
				b := []buf{bf(harness.GenerateRandomFloats(61018, rows*tc.heads*d, -1, 1)), bf(qsaPack(f, k)), bf(qsaPack(f, v)), bi(mask), bo(rows * tc.heads * d),
					bi(qsaState(slots, stride, perSeq)), bi(pos)}
				a := []any{uint32(rows), uint32(tc.heads), uint32(kv), uint32(d), uint32(slots), float32(0.25)}
				g, c := p.run(t, backend.FlashAttentionMaskedKernel(f), [3]uint32{uint32(tc.heads / tc.share), uint32(rows), 1}, [3]uint32{256, 1, 1}, b, a, 4)
				requireClose(t, g, c, 1e-4)
			})
		}
	}
}

func BenchmarkTokenSelect(b *testing.B) {
	benchStreamKernel(b, 1<<18, func(up func([]byte) backend.DevicePtr, rows, slots int) (backend.KernelName, [3]uint32, []backend.DevicePtr) {
		const heads, d, top = 4, 128, 4096
		return backend.KERNEL_TOKEN_SELECT, [3]uint32{uint32(rows), 1, 1}, []backend.DevicePtr{
			up(harness.FloatBytes(harness.GenerateRandomFloats(1, rows*heads*d, -1, 1))), up(harness.FloatBytes(harness.GenerateRandomFloats(2, rows*heads, 0, 1))),
			up(harness.FloatBytes(harness.GenerateRandomFloats(3, slots*d, -1, 1))), up(make([]byte, rows*slots*4)), up(make([]byte, rows*(slots+31)/32*4)),
			up(int32SliceToBytes(qsaState(slots, 0, rows))), up(int32SliceToBytes(lastPositions(rows, slots))),
			up(int32SliceToBytes([]int32{int32(0)})), up(int32SliceToBytes([]int32{int32(rows)})), up(int32SliceToBytes([]int32{int32(heads)})), up(int32SliceToBytes([]int32{int32(d)})), up(int32SliceToBytes([]int32{int32(top)})), up(int32SliceToBytes([]int32{int32(slots)}))}
	})
}

func BenchmarkFlashAttentionMasked(b *testing.B) {
	benchStreamKernel(b, 1<<16, func(up func([]byte) backend.DevicePtr, rows, slots int) (backend.KernelName, [3]uint32, []backend.DevicePtr) {
		const heads, kv, d = 32, 4, 128
		mask := make([]int32, rows*(slots+31)/32)
		for i := range mask {
			mask[i] = 0x01010101 // every eighth token
		}
		groups := uint32(heads) // few rows: a block per head
		if rows > 8 {
			groups = kv
		}
		return backend.KERNEL_FLASH_ATTENTION_MASKED, [3]uint32{groups, uint32(rows), 1}, []backend.DevicePtr{
			up(harness.FloatBytes(harness.GenerateRandomFloats(1, rows*heads*d, -1, 1))), up(harness.FloatBytes(harness.GenerateRandomFloats(2, kv*slots*d, -1, 1))),
			up(harness.FloatBytes(harness.GenerateRandomFloats(3, kv*slots*d, -1, 1))), up(int32SliceToBytes(mask)), up(make([]byte, rows*heads*d*4)),
			up(int32SliceToBytes(qsaState(slots, 0, rows))), up(int32SliceToBytes(lastPositions(rows, slots))),
			up(int32SliceToBytes([]int32{int32(rows)})), up(int32SliceToBytes([]int32{int32(heads)})), up(int32SliceToBytes([]int32{int32(kv)})), up(int32SliceToBytes([]int32{int32(d)})), up(int32SliceToBytes([]int32{int32(slots)})), up(harness.FloatBytes([]float32{0.1}))}
	})
}
