//go:build metal || darwin

package metal

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// cstr returns a NUL-terminated copy of s and its address for message sends.
func cstr(s string) ([]byte, uintptr) {
	b := append([]byte(s), 0)
	return b, uintptr(unsafe.Pointer(&b[0]))
}

func TestLoadMetalSymbols(t *testing.T) {
	t.Run("load metal symbols on darwin", func(t *testing.T) {
		requireDarwin(t)
		err := LoadMetalSymbols()
		require.NoError(t, err)
		assert.NotZero(t, libobjc)
		assert.NotZero(t, libMetal)
		assert.NotNil(t, objc_getClass)
		assert.NotNil(t, sel_registerName)
	})

	t.Run("non-darwin hosts report an error", func(t *testing.T) {
		requireNonDarwin(t)
		assert.Error(t, LoadMetalSymbols())
	})
}

func TestSend0(t *testing.T) {
	t.Run("sends a zero-argument message", func(t *testing.T) {
		requireSymbols(t)
		obj := send0(GetClass("NSObject"), GetSel("new"))
		require.NotZero(t, obj)
		assert.NotZero(t, send0(obj, GetSel("hash")))
		send0(obj, GetSel("release"))
	})
}

func TestSend1(t *testing.T) {
	t.Run("sends a one-argument message", func(t *testing.T) {
		requireSymbols(t)
		pool := AutoreleasePoolPush()
		defer AutoreleasePoolPop(pool)
		b, p := cstr("hello")
		s := send1(GetClass("NSString"), GetSel("stringWithUTF8String:"), p)
		require.NotZero(t, s)
		assert.Equal(t, uintptr(5), send0(s, GetSel("length")))
		_ = b[0]
	})
}

func TestSend2(t *testing.T) {
	t.Run("sends a two-argument message", func(t *testing.T) {
		requireSymbols(t)
		pool := AutoreleasePoolPush()
		defer AutoreleasePoolPop(pool)
		b, p := cstr("hello world")
		s := send2(GetClass("NSString"), GetSel("stringWithCString:encoding:"), p, 4)
		require.NotZero(t, s)
		assert.Equal(t, uintptr(11), send0(s, GetSel("length")))
		_ = b[0]
	})
}

func TestSend3(t *testing.T) {
	t.Run("sends a three-argument message", func(t *testing.T) {
		requireSymbols(t)
		pool := AutoreleasePoolPush()
		defer AutoreleasePoolPop(pool)
		b, p := cstr("gpuer.test")
		domain := send1(GetClass("NSString"), GetSel("stringWithUTF8String:"), p)
		require.NotZero(t, domain)
		errObj := send3(GetClass("NSError"), GetSel("errorWithDomain:code:userInfo:"), domain, 7, 0)
		require.NotZero(t, errObj)
		assert.Equal(t, uintptr(7), send0(errObj, GetSel("code")))
		_ = b[0]
	})
}

func TestAutoreleasePoolPush(t *testing.T) {
	t.Run("returns a pool token once symbols are loaded", func(t *testing.T) {
		requireSymbols(t)
		pool := AutoreleasePoolPush()
		assert.NotZero(t, pool)
		AutoreleasePoolPop(pool)
	})

	t.Run("returns zero while the runtime is not loaded", func(t *testing.T) {
		swapForTest(t, &objc_autoreleasePoolPush, nil)
		assert.Zero(t, AutoreleasePoolPush())
	})
}

func TestAutoreleasePoolPop(t *testing.T) {
	t.Run("pop zero pool is safe", func(t *testing.T) {
		assert.NotPanics(t, func() { AutoreleasePoolPop(0) })
	})

	t.Run("push and pop autorelease pool", func(t *testing.T) {
		requireSymbols(t)
		pool := AutoreleasePoolPush()
		require.NotZero(t, pool)
		assert.NotPanics(t, func() { AutoreleasePoolPop(pool) })
	})
}

func TestGetSel(t *testing.T) {
	t.Run("get selector cached and uncached", func(t *testing.T) {
		requireSymbols(t)
		sel1 := GetSel("newBufferWithLength:options:")
		assert.NotZero(t, sel1)
		sel2 := GetSel("newBufferWithLength:options:")
		assert.Equal(t, sel1, sel2)
	})

	t.Run("result is stored in the selector cache", func(t *testing.T) {
		requireSymbols(t)
		sel := GetSel("gpuerTestSelector:")
		selsMapMu.RLock()
		cached, ok := selsMap["gpuerTestSelector:"]
		selsMapMu.RUnlock()
		assert.True(t, ok)
		assert.Equal(t, sel, cached)
	})
}

func TestGetClass(t *testing.T) {
	t.Run("get class cached and uncached", func(t *testing.T) {
		requireSymbols(t)
		cls1 := GetClass("NSObject")
		assert.NotZero(t, cls1)
		cls2 := GetClass("NSObject")
		assert.Equal(t, cls1, cls2)
	})

	t.Run("unknown class resolves to zero and is cached", func(t *testing.T) {
		requireSymbols(t)
		assert.Zero(t, GetClass("GpuerNoSuchClass"))
		classesMapMu.RLock()
		_, ok := classesMap["GpuerNoSuchClass"]
		classesMapMu.RUnlock()
		assert.True(t, ok)
	})
}
