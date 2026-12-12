//go:build !amd64 || purego

package math

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func mustPanicUnreachable(t *testing.T, f func()) {
	t.Helper()
	assert.PanicsWithValue(t, "unreachable", f)
}

func Test_dotF32AVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { dotF32AVX2(nil, nil, 0) })
	})

}

func Test_axpyF32AVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { axpyF32AVX2(1, nil, nil, 0) })
	})

}

func Test_smtWidth(t *testing.T) {
	t.Run("reports one thread per core", func(t *testing.T) {
		assert.Equal(t, 1, smtWidth())
	})

}

func Test_dequantQ8_0AVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { dequantQ8_0AVX2(nil, nil, 0) })
	})

}

func Test_dequantQ4_0AVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { dequantQ4_0AVX2(nil, nil, 0) })
	})

}

func Test_dequantPQ2_0AVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { dequantPQ2_0AVX2(nil, nil, 0) })
	})

}

func Test_dequantQ4_KAVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { dequantQ4_KAVX2(nil, nil, 0) })
	})

}

func Test_dequantQ5_KAVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { dequantQ5_KAVX2(nil, nil, 0) })
	})

}

func Test_dequantQ6_KAVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { dequantQ6_KAVX2(nil, nil, 0) })
	})

}

func Test_dotF32x2x4AVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { dotF32x2x4AVX2(nil, nil, nil, 0, 0, nil) })
	})

}

func Test_dequantQ4_1AVX2(t *testing.T) {
	t.Run("is a stub that panics", func(t *testing.T) {
		mustPanicUnreachable(t, func() { dequantQ4_1AVX2(nil, nil, 0) })
	})
}
