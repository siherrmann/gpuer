package seglog

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
)

// newLog opens a log in a temporary directory of the test and closes it at the end.
func newLog(t *testing.T, opts Options) *Log {
	t.Helper()
	l, err := Open(t.TempDir(), opts)
	require.NoError(t, err)
	t.Cleanup(func() { _ = l.Close() })
	return l
}

// fill appends n records named "rec-<i>" and returns their locations.
func fill(t *testing.T, l *Log, n int) []Loc {
	t.Helper()
	locs := make([]Loc, n)
	for i := range locs {
		loc, err := l.Append(1, recPayload(i))
		require.NoErrorf(t, err, "record %d", i)
		locs[i] = loc
	}
	return locs
}

// recPayload is the payload fill writes for record i.
func recPayload(i int) []byte { return []byte(fmt.Sprintf("rec-%03d", i)) }

// scanAll returns the payloads of every record of the log, in scan order.
func scanAll(t *testing.T, l *Log) []string {
	t.Helper()
	var out []string
	require.NoError(t, l.Scan(func(r Record) bool { out = append(out, string(r.Payload)); return true }))
	return out
}
