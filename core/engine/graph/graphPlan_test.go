package graph

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAlignUpFloats(t *testing.T) {
	tests := []struct {
		name     string
		in, want int
	}{
		{"zero stays zero", 0, 0},
		{"one rounds up to a full line", 1, POOL_ALIGN_FLOATS},
		{"exact multiple is unchanged", POOL_ALIGN_FLOATS, POOL_ALIGN_FLOATS},
		{"one past a multiple rounds up", POOL_ALIGN_FLOATS + 1, 2 * POOL_ALIGN_FLOATS},
		{"large value", 1000, 1024},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, alignUpFloats(tc.in))
		})
	}
}

func TestNewTensorPlanner(t *testing.T) {
	t.Run("starts empty, unplanned and without emitting", func(t *testing.T) {
		p := NewTensorPlanner()
		require.NotNil(t, p)
		assert.Empty(t, p.tensors)
		assert.False(t, p.planned)
		assert.False(t, p.emit)
		assert.Equal(t, 0, p.TotalFloats())
	})
}

func TestTensorPlanner_Op(t *testing.T) {
	t.Run("advances the op index a later tensor is first seen at", func(t *testing.T) {
		p := NewTensorPlanner()
		a := p.Tensor("a", 10)
		p.Op()
		p.Op()
		b := p.Tensor("b", 10)
		assert.Equal(t, 2, p.opIdx)
		assert.Equal(t, 0, p.tensors[a].first, "a was declared before any Op")
		assert.Equal(t, 2, p.tensors[b].first, "b was declared after two Ops")
	})
}

func TestTensorPlanner_Tensor(t *testing.T) {
	t.Run("ids are sequential and sizes recorded", func(t *testing.T) {
		p := NewTensorPlanner()
		a := p.Tensor("a", 10)
		b := p.Tensor("b", 20)
		assert.Equal(t, TensorID(0), a)
		assert.Equal(t, TensorID(1), b)
		assert.Equal(t, 20, p.tensors[b].floats)
		assert.False(t, p.tensors[a].pinned)
		assert.Equal(t, INVALID_TENSOR, p.tensors[a].parent)
	})
	t.Run("non-positive size panics", func(t *testing.T) {
		assert.Panics(t, func() { NewTensorPlanner().Tensor("zero", 0) })
		assert.Panics(t, func() { NewTensorPlanner().Tensor("neg", -4) })
	})
	t.Run("a linear chain reuses storage", func(t *testing.T) {
		p := NewTensorPlanner()
		const n = 1000
		prev := p.Tensor("t0", n)
		for i := 1; i < 40; i++ {
			cur := p.Tensor("t", n)
			p.Touch(prev)
			p.Touch(cur)
			p.Op()
			prev = cur
		}
		require.NoError(t, p.Plan())
		assertNoAliasing(t, p)
		assert.Equal(t, 2*alignUpFloats(n), p.TotalFloats(),
			"a linear chain should need exactly two slabs")
	})
}

func TestTensorPlanner_Pinned(t *testing.T) {
	t.Run("marks the tensor pinned", func(t *testing.T) {
		p := NewTensorPlanner()
		id := p.Pinned("k", 8)
		assert.True(t, p.tensors[id].pinned)
	})
	t.Run("pinned storage is never recycled", func(t *testing.T) {
		p := NewTensorPlanner()
		scratch := p.Tensor("scratch", 512)
		kept := p.Pinned("kept", 512)
		p.Touch(scratch)
		p.Touch(kept)
		p.Op()
		var later []TensorID
		for i := 0; i < 10; i++ {
			x := p.Tensor("later", 512)
			p.Touch(x)
			p.Op()
			later = append(later, x)
		}
		require.NoError(t, p.Plan())
		assertNoAliasing(t, p)
		keptOff := p.Offset(kept)
		reused := false
		for _, l := range later {
			assert.NotEqualf(t, keptOff, p.Offset(l), "pinned storage was recycled by %q", p.tensors[l].name)
			if p.Offset(l) == p.Offset(scratch) {
				reused = true
			}
		}
		assert.True(t, reused, "unpinned storage was not recycled -- the test cannot detect pinning")
	})
}

func TestTensorPlanner_SubView(t *testing.T) {
	t.Run("records parent and offset", func(t *testing.T) {
		p := NewTensorPlanner()
		parent := p.Tensor("p", 100)
		v := p.SubView("v", parent, 30, 40)
		assert.Equal(t, parent, p.tensors[v].parent)
		assert.Equal(t, 30, p.tensors[v].parentOff)
	})
	t.Run("concat is free: halves sit at the channel boundary", func(t *testing.T) {
		p := NewTensorPlanner()
		const hw, cUp, cSkip = 64 * 64, 320, 320
		concat := p.Tensor("up_in", (cUp+cSkip)*hw)
		upHalf := p.SubView("up_half", concat, 0, cUp*hw)
		skipHalf := p.SubView("skip_half", concat, cUp*hw, cSkip*hw)
		p.Touch(skipHalf)
		p.Op()
		for i := 0; i < 20; i++ {
			tmp := p.Tensor("trunk", 4096)
			p.Touch(tmp)
			p.Op()
		}
		p.Touch(upHalf)
		p.Op()
		p.Touch(concat)
		p.Op()

		require.NoError(t, p.Plan())
		assertNoAliasing(t, p)
		assert.Equal(t, p.Offset(concat), p.Offset(upHalf), "upsampled half must start the concat")
		assert.Equal(t, p.Offset(concat)+uint64(cUp*hw), p.Offset(skipHalf),
			"skip must sit exactly at the channel boundary of the concat")
	})
	t.Run("view running past the pool fails Plan", func(t *testing.T) {
		p := NewTensorPlanner()
		parent := p.Tensor("p", 64)
		p.SubView("v", parent, 32, 64)
		assert.ErrorContains(t, p.Plan(), "runs past the pool")
	})
	t.Run("cyclic views fail Plan", func(t *testing.T) {
		p := NewTensorPlanner()
		a := p.Tensor("a", 64)
		b := p.Tensor("b", 64)
		p.tensors[a].parent = b
		p.tensors[b].parent = a
		assert.ErrorContains(t, p.Plan(), "cyclic")
	})
	t.Run("nested view resolves relative to its parent view", func(t *testing.T) {
		p := NewTensorPlanner()
		root := p.Tensor("root", 256)
		mid := p.SubView("mid", root, 0, 200)
		leaf := p.SubView("leaf", mid, 50, 20)
		p.Touch(leaf)
		require.NoError(t, p.Plan())
		assert.Equal(t, p.Offset(root)+50, p.Offset(leaf))
	})
}

func TestTensorPlanner_declare(t *testing.T) {
	t.Run("measure pass records live range starting at the current op", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Op()
		id := p.declare("x", 5, true, INVALID_TENSOR, 0)
		assert.Equal(t, 1, p.tensors[id].first)
		assert.Equal(t, 1, p.tensors[id].last)
		assert.True(t, p.tensors[id].pinned)
		assert.Equal(t, 1, p.nextID)
	})
	t.Run("emit pass hands back the measured ids in order", func(t *testing.T) {
		p := NewTensorPlanner()
		a := p.Tensor("a", 100)
		b := p.Tensor("b", 200)
		p.Op()
		require.NoError(t, p.Plan())
		p.BeginEmit()
		assert.Equal(t, a, p.Tensor("a", 100))
		assert.Equal(t, b, p.Tensor("b", 200))
	})
	t.Run("emit divergence panics", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("a", 100)
		p.Tensor("b", 200)
		p.Op()
		require.NoError(t, p.Plan())
		p.BeginEmit()
		p.Tensor("a", 100)
		assert.Panics(t, func() { p.Tensor("b", 999) }, "size divergence must panic")
	})
	t.Run("emit name divergence panics", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("a", 100)
		require.NoError(t, p.Plan())
		p.BeginEmit()
		assert.Panics(t, func() { p.Tensor("other", 100) })
	})
	t.Run("emit pass declaring extra tensors panics", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("a", 100)
		require.NoError(t, p.Plan())
		p.BeginEmit()
		p.Tensor("a", 100)
		assert.Panics(t, func() { p.Tensor("extra", 100) })
	})
}

func TestTensorPlanner_Touch(t *testing.T) {
	t.Run("extends the live range", func(t *testing.T) {
		p := NewTensorPlanner()
		id := p.Tensor("a", 10)
		p.Op()
		p.Op()
		p.Touch(id)
		assert.Equal(t, 0, p.tensors[id].first)
		assert.Equal(t, 2, p.tensors[id].last)
	})
	t.Run("touching an earlier op lowers first", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Op()
		p.Op()
		id := p.Tensor("a", 10)
		p.opIdx = 0
		p.Touch(id)
		assert.Equal(t, 0, p.tensors[id].first)
		assert.Equal(t, 2, p.tensors[id].last)
	})
	t.Run("touching a view touches its parent", func(t *testing.T) {
		p := NewTensorPlanner()
		parent := p.Tensor("p", 100)
		v := p.SubView("v", parent, 0, 50)
		p.Op()
		p.Op()
		p.Touch(v)
		assert.Equal(t, 2, p.tensors[parent].last)
	})
	t.Run("invalid tensor is ignored", func(t *testing.T) {
		p := NewTensorPlanner()
		assert.NotPanics(t, func() { p.Touch(INVALID_TENSOR) })
	})
	t.Run("emit mode never changes ranges", func(t *testing.T) {
		p := NewTensorPlanner()
		id := p.Tensor("a", 10)
		require.NoError(t, p.Plan())
		p.BeginEmit()
		p.opIdx = 5
		p.Touch(id)
		assert.Equal(t, 0, p.tensors[id].last)
	})
}

func TestTensorPlanner_Offset(t *testing.T) {
	t.Run("before Plan panics", func(t *testing.T) {
		p := NewTensorPlanner()
		id := p.Tensor("a", 10)
		assert.Panics(t, func() { p.Offset(id) })
	})
	t.Run("offsets are aligned and disjoint for live tensors", func(t *testing.T) {
		p := NewTensorPlanner()
		a := p.Tensor("a", 1)
		b := p.Tensor("b", 1)
		require.NoError(t, p.Plan())
		assert.NotEqual(t, p.Offset(a), p.Offset(b))
		assert.Zero(t, p.Offset(a)%POOL_ALIGN_FLOATS)
		assert.Zero(t, p.Offset(b)%POOL_ALIGN_FLOATS)
	})
}

func TestTensorPlanner_TotalFloats(t *testing.T) {
	t.Run("zero before planning", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("a", 10)
		assert.Equal(t, 0, p.TotalFloats())
	})
	t.Run("two simultaneously live tensors take two aligned slabs", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("a", 1)
		p.Tensor("b", 65)
		require.NoError(t, p.Plan())
		assert.Equal(t, POOL_ALIGN_FLOATS+2*POOL_ALIGN_FLOATS, p.TotalFloats())
	})
	t.Run("disjoint tensors share one slab", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("a", 100)
		p.Op()
		p.Tensor("b", 100)
		require.NoError(t, p.Plan())
		assert.Equal(t, alignUpFloats(100), p.TotalFloats())
	})
}

func TestTensorPlanner_BeginEmit(t *testing.T) {
	t.Run("before Plan panics", func(t *testing.T) {
		assert.Panics(t, func() { NewTensorPlanner().BeginEmit() })
	})
	t.Run("resets the counters and enters emit mode", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("a", 10)
		p.Op()
		require.NoError(t, p.Plan())
		p.BeginEmit()
		assert.True(t, p.emit)
		assert.Equal(t, 0, p.nextID)
		assert.Equal(t, 0, p.opIdx)
	})
}

func TestTensorPlanner_Plan(t *testing.T) {
	t.Run("empty planner plans to zero", func(t *testing.T) {
		p := NewTensorPlanner()
		require.NoError(t, p.Plan())
		assert.Equal(t, 0, p.TotalFloats())
	})
	t.Run("is idempotent", func(t *testing.T) {
		p := NewTensorPlanner()
		a := p.Tensor("a", 100)
		p.Tensor("b", 100)
		require.NoError(t, p.Plan())
		total, off := p.TotalFloats(), p.Offset(a)
		require.NoError(t, p.Plan())
		assert.Equal(t, total, p.TotalFloats())
		assert.Equal(t, off, p.Offset(a))
	})
	t.Run("freed space is split and reused without aliasing", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("big", 200)
		p.Op()
		p.Tensor("c", 128)
		p.Tensor("b", 64)
		require.NoError(t, p.Plan())
		assertNoAliasing(t, p)
		assert.Equal(t, alignUpFloats(200), p.TotalFloats(), "both later tensors fit in the freed big slab")
	})
	t.Run("random graphs never alias and stay near the live peak", func(t *testing.T) {
		for seed := int64(0); seed < 60; seed++ {
			rng := rand.New(rand.NewSource(seed))
			p := NewTensorPlanner()
			var live []TensorID
			for op := 0; op < 60; op++ {
				sz := 64 + rng.Intn(4000)
				var id TensorID
				if rng.Intn(8) == 0 {
					id = p.Pinned("pin", sz)
				} else {
					id = p.Tensor("t", sz)
				}
				live = append(live, id)
				for k := 0; k < rng.Intn(3); k++ {
					p.Touch(live[rng.Intn(len(live))])
				}
				p.Op()
			}
			require.NoErrorf(t, p.Plan(), "seed %d", seed)
			assertNoAliasing(t, p)
			peak := p.PeakLiveFloats()
			require.LessOrEqualf(t, peak, p.TotalFloats(), "seed %d: pool smaller than peak live set", seed)
			require.Lessf(t, p.TotalFloats(), 3*peak+8*POOL_ALIGN_FLOATS,
				"seed %d: fragmentation over 3x peak (%d vs %d)", seed, p.TotalFloats(), peak)
		}
	})
}

func TestTensorPlanner_PeakLiveFloats(t *testing.T) {
	t.Run("empty planner is zero", func(t *testing.T) {
		assert.Equal(t, 0, NewTensorPlanner().PeakLiveFloats())
	})
	t.Run("sums aligned sizes of overlapping tensors", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("a", 1)
		p.Tensor("b", 65)
		assert.Equal(t, POOL_ALIGN_FLOATS+2*POOL_ALIGN_FLOATS, p.PeakLiveFloats())
	})
	t.Run("disjoint tensors do not add up", func(t *testing.T) {
		p := NewTensorPlanner()
		p.Tensor("a", 100)
		p.Op()
		p.Tensor("b", 100)
		assert.Equal(t, alignUpFloats(100), p.PeakLiveFloats())
	})
	t.Run("views are not counted", func(t *testing.T) {
		p := NewTensorPlanner()
		parent := p.Tensor("p", 128)
		p.SubView("v", parent, 0, 64)
		assert.Equal(t, 128, p.PeakLiveFloats())
	})
}
