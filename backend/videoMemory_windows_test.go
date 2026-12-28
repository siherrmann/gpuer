//go:build windows

package backend

import (
	"syscall"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestVideoMemoryOfOthers(t *testing.T) {
	t.Run("nothing for a card that is not there", func(t *testing.T) {
		assert.Zero(t, VideoMemoryOfOthers(1))
	})
}

func TestVideoMemoryBudget(t *testing.T) {
	t.Run("no answer for a card that is not there", func(t *testing.T) {
		_, ok := videoMemoryBudget(1)
		assert.False(t, ok)
	})
}

// fakeCOM builds a COM object whose method table holds Go callbacks.
func fakeCOM(methods map[int]any) *comObject {
	table := &[32]uintptr{}
	for i, f := range methods {
		table[i] = syscall.NewCallback(f)
	}
	return &comObject{methods: table}
}

const eFail = uintptr(0x80004005)

func TestComObject_call(t *testing.T) {
	var self *comObject
	var arg uintptr
	o := fakeCOM(map[int]any{
		3: func(this *comObject, a uintptr) uintptr { self, arg = this, a; return 0 },
		4: func(*comObject) uintptr { return eFail },
	})
	t.Run("passes the object and arguments", func(t *testing.T) {
		assert.True(t, o.call(3, 42))
		assert.Same(t, o, self)
		assert.Equal(t, uintptr(42), arg)
	})
	t.Run("a failure code is not ok", func(t *testing.T) {
		assert.False(t, o.call(4))
	})
}

func TestAdapterBudget(t *testing.T) {
	const total = 16 << 30
	released := 0
	adapter3 := fakeCOM(map[int]any{
		comRelease: func(*comObject) uintptr { released++; return 0 },
		adapterQueryVideoMemory: func(_ *comObject, node, group uintptr, info *dxgiVideoMemoryInfo) uintptr {
			info.budget = 12 << 30
			return 0
		},
	})
	adapter := func(dedicated uintptr, query uintptr) *comObject {
		return fakeCOM(map[int]any{
			adapterGetDesc1: func(_ *comObject, d *dxgiAdapterDesc1) uintptr { d.dedicatedVideo = dedicated; return 0 },
			comQueryInterface: func(_ *comObject, iid *syscall.GUID, out **comObject) uintptr {
				*out = adapter3
				return query
			},
		})
	}
	t.Run("budget of the card with about that much memory", func(t *testing.T) {
		budget, ok := adapterBudget(adapter(total-1<<20, 0), total)
		assert.True(t, ok)
		assert.Equal(t, int64(12<<30), budget)
		assert.Equal(t, 1, released)
	})
	t.Run("another card or a missing interface has no answer", func(t *testing.T) {
		for _, a := range []*comObject{adapter(total/2, 0), adapter(total*2, 0), adapter(total, eFail), fakeCOM(map[int]any{adapterGetDesc1: func(*comObject, uintptr) uintptr { return eFail }})} {
			_, ok := adapterBudget(a, total)
			assert.False(t, ok)
		}
	})
}
