package cuda

import (
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestTryRegister(t *testing.T) {
	t.Run("a registration that panics becomes an error naming the symbol", func(t *testing.T) {
		err := tryRegister(nil, "cuMissing")
		assert.ErrorContains(t, err, "cuda: symbol cuMissing missing")
	})
}

func TestLoadExtraSymbols(t *testing.T) {
	t.Run("without the CUDA library the entry points stay nil and the error says why", func(t *testing.T) {
		extraOnce, extraErr = sync.Once{}, nil
		defer func() { extraOnce, extraErr = sync.Once{}, nil }()
		oCL := CudaLoaded
		defer func() { CudaLoaded = oCL }()
		CudaLoaded = false
		assert.ErrorContains(t, loadExtraSymbols(), "not loaded")
	})
}
