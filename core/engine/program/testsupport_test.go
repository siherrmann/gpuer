package program

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// only returns the single op emitted by b and fails if b holds any other count.
func only(t *testing.T, b *ProgramBuilder) VMMicroOp {
	t.Helper()
	require.NotNil(t, b)
	require.Equal(t, 1, b.Len(), "exactly one op expected")
	return b.Bytecode()[0]
}
