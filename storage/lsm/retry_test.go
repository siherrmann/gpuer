package lsm

import (
	"fmt"
	"io/fs"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRetryPolicy_fill(t *testing.T) {
	t.Run("the zero policy is the Windows-rename default", func(t *testing.T) {
		p := RetryPolicy{}.fill()
		assert.Equal(t, 12, p.Attempts)
		assert.Equal(t, time.Millisecond, p.Initial)
		assert.Equal(t, 100*time.Millisecond, p.Max)
	})

	t.Run("keeps what the caller set", func(t *testing.T) {
		p := RetryPolicy{Attempts: 3, Initial: time.Second, Max: 2 * time.Second}.fill()
		assert.Equal(t, 3, p.Attempts)
		assert.Equal(t, time.Second, p.Initial)
		assert.Equal(t, 2*time.Second, p.Max)
	})
}

func TestIsTransient(t *testing.T) {
	t.Run("the package's own marker is transient", func(t *testing.T) {
		assert.True(t, isTransient(ErrTransient))
		assert.True(t, isTransient(fmt.Errorf("wrapped: %w", ErrTransient)))
	})

	t.Run("a permission error is: Windows maps ACCESS_DENIED to it", func(t *testing.T) {
		assert.True(t, isTransient(fs.ErrPermission))
	})

	t.Run("a busy device is", func(t *testing.T) {
		assert.True(t, isTransient(syscall.EBUSY))
		assert.True(t, isTransient(syscall.EAGAIN))
	})

	t.Run("a missing file is not", func(t *testing.T) {
		assert.False(t, isTransient(fs.ErrNotExist))
		assert.False(t, isTransient(ErrCorrupt))
	})

	t.Run("no error is not", func(t *testing.T) {
		assert.False(t, isTransient(nil))
	})
}

func TestRetry(t *testing.T) {
	t.Run("a call that succeeds is made once", func(t *testing.T) {
		n := 0
		require.NoError(t, retry(RetryPolicy{}, func(time.Duration) {}, func() error { n++; return nil }))
		assert.Equal(t, 1, n)
	})

	t.Run("gives up after the attempts and reports the last error", func(t *testing.T) {
		n := 0
		err := retry(RetryPolicy{Attempts: 4}, func(time.Duration) {}, func() error {
			n++
			return fmt.Errorf("attempt %d: %w", n, ErrTransient)
		})
		assert.Equal(t, 4, n)
		assert.ErrorContains(t, err, "attempt 4")
	})

	t.Run("retries until the fault clears", func(t *testing.T) {
		n := 0
		err := retry(RetryPolicy{Attempts: 10}, func(time.Duration) {}, func() error {
			n++
			if n < 3 {
				return ErrTransient
			}
			return nil
		})
		require.NoError(t, err)
		assert.Equal(t, 3, n)
	})

	t.Run("an error that is not transient is not retried", func(t *testing.T) {
		n := 0
		err := retry(RetryPolicy{}, func(time.Duration) {}, func() error { n++; return ErrCorrupt })
		assert.ErrorIs(t, err, ErrCorrupt)
		assert.Equal(t, 1, n)
	})

	t.Run("the wait doubles up to the cap", func(t *testing.T) {
		var waits []time.Duration
		retry(RetryPolicy{Attempts: 6, Initial: time.Millisecond, Max: 4 * time.Millisecond},
			func(d time.Duration) { waits = append(waits, d) },
			func() error { return ErrTransient })
		assert.Equal(t, []time.Duration{
			time.Millisecond, 2 * time.Millisecond, 4 * time.Millisecond, 4 * time.Millisecond, 4 * time.Millisecond,
		}, waits, "one wait fewer than the attempts: the last failure is not followed by one")
	})

	t.Run("a single attempt does not wait", func(t *testing.T) {
		waited := false
		retry(RetryPolicy{Attempts: 1}, func(time.Duration) { waited = true }, func() error { return ErrTransient })
		assert.False(t, waited)
	})
}

func TestRenameRetry(t *testing.T) {
	t.Run("renames the file", func(t *testing.T) {
		fsys := NewMemFS()
		require.NoError(t, WriteFileSync(fsys, "/a", []byte("x")))
		require.NoError(t, RenameRetry(fsys, "/a", "/b", RetryPolicy{}))
		b, err := ReadFile(fsys, "/b")
		require.NoError(t, err)
		assert.Equal(t, []byte("x"), b)
	})

	t.Run("survives a transient failure", func(t *testing.T) {
		fsys := NewMemFS()
		require.NoError(t, WriteFileSync(fsys, "/a", []byte("x")))
		ff := NewFaultFS(fsys)
		ff.FailAt(1, 1, ErrTransient, "rename")
		require.NoError(t, RenameRetry(ff, "/a", "/b", RetryPolicy{Attempts: 4, Initial: time.Microsecond}))
		assert.True(t, exists(fsys, "/b"))
	})

	t.Run("reports a failure that is not transient", func(t *testing.T) {
		fsys := NewMemFS()
		err := RenameRetry(fsys, "/missing", "/b", RetryPolicy{Attempts: 2, Initial: time.Microsecond})
		assert.Error(t, err)
	})
}
