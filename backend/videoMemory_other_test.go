//go:build !windows

package backend

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestVideoMemoryOfOthers(t *testing.T) {
	t.Run("the runtime counts them", func(t *testing.T) { assert.Zero(t, VideoMemoryOfOthers(1<<30)) })
}
