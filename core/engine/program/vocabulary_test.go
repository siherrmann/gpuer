package program

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/gpuer/backend"
)

// The state block of the generic recorder (backend.StateBlock) and the LLM runtime state are ONE layout: the words the "Dev" ops
// read are the words the ICB kernels read as state[i].
func TestStateBlockLayout(t *testing.T) {
	var s VMRuntimeState
	assert.Equal(t, uintptr(backend.StateWords*4), unsafe.Sizeof(s))
	assert.Equal(t, uintptr(backend.StateTokenPos*4), unsafe.Offsetof(s.TokenPos))
	assert.Equal(t, uintptr(backend.StateMaxSeqLen*4), unsafe.Offsetof(s.MaxSeqLen))
	assert.Equal(t, uintptr(backend.StateActiveBatch*4), unsafe.Offsetof(s.ActiveBatchSize))
}
