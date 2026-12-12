package lsm

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io/fs"
	"path/filepath"
	"sort"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// u64 is a key or value as the run tests encode it: big-endian, so the byte
// order of a key is its numeric order.
func u64(x uint64) []byte { return binary.BigEndian.AppendUint64(nil, x) }

// crc32Checksum is the package's checksum, for a test that rewrites a footer.
func crc32Checksum(b []byte) uint32 { return crc32.Checksum(b, crcTable) }

// memRun writes a run of the given entries and opens it.
func memRun(t *testing.T, fsys FS, name string, kvs map[uint64]uint64, head []byte, blk int) *RunReader {
	t.Helper()
	f, err := fsys.Create(name)
	require.NoError(t, err)
	keys := make([]uint64, 0, len(kvs))
	for k := range kvs {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	w := NewRunWriter(f, blk)
	for _, k := range keys {
		require.NoError(t, w.Add(u64(k), u64(kvs[k])))
	}
	_, err = w.Finish(head)
	require.NoError(t, err)
	return memOpen(t, fsys, name)
}

// rawRun writes a run of n entries at key i*3 and returns its bytes, for a test
// that damages one of them.
func rawRun(t *testing.T, fsys FS, n int, blk int) []byte {
	t.Helper()
	kvs := make(map[uint64]uint64, n)
	for i := uint64(0); i < uint64(n); i++ {
		kvs[i*3] = i
	}
	memRun(t, fsys, "/raw", kvs, []byte{1, 2, 3}, blk)
	b, err := ReadFile(fsys, "/raw")
	require.NoError(t, err)
	return b
}

// mustOpen opens a file for reading.
func mustOpen(t *testing.T, fsys FS, p string) File {
	t.Helper()
	f, err := fsys.Open(p)
	require.NoError(t, err)
	return f
}

// memOpen opens a run file.
func memOpen(t *testing.T, fsys FS, p string) *RunReader {
	t.Helper()
	r, err := OpenRun(mustOpen(t, fsys, p))
	require.NoError(t, err)
	return r
}

// checkRun compares the whole content of a run against a map.
func checkRun(t *testing.T, r *RunReader, want map[uint64]uint64) {
	t.Helper()
	got := map[uint64]uint64{}
	it := r.Iter(nil)
	for {
		k, v, ok := it.Next()
		if !ok {
			break
		}
		got[binary.BigEndian.Uint64(k)] = binary.BigEndian.Uint64(v)
	}
	require.NoError(t, it.Err())
	require.Equal(t, want, got)
}

// buildRun writes a one-file run (data.run) plus an unsynced aux.bin into a new
// Builder and seals it.
func buildRun(t testing.TB, st *Store, lo, hi uint64, kvs map[uint64]uint64) Run {
	t.Helper()
	r, err := buildRunE(st, lo, hi, kvs)
	require.NoError(t, err)
	return r
}

func buildRunE(st *Store, lo, hi uint64, kvs map[uint64]uint64) (Run, error) {
	b, err := st.NewRun()
	if err != nil {
		return Run{}, err
	}
	f, err := b.Create("data.run")
	if err != nil {
		return Run{}, err
	}
	w := NewRunWriter(f, 128)
	for _, k := range sortedKeys(kvs) {
		if err := w.Add(u64(k), u64(kvs[k])); err != nil {
			return Run{}, err
		}
	}
	if _, err := w.Finish(nil); err != nil {
		return Run{}, err
	}
	if err := f.Close(); err != nil {
		return Run{}, err
	}
	// a second file written WITHOUT fsync: Seal must make it durable
	aux, err := b.Create("aux.bin")
	if err != nil {
		return Run{}, err
	}
	if _, err := aux.Write([]byte("AUXAUX")); err != nil {
		return Run{}, err
	}
	aux.Close()
	return b.Seal(Run{Lo: lo, Hi: hi, Count: int64(len(kvs))})
}

// sortedKeys is the keys of a map in ascending order.
func sortedKeys(m map[uint64]uint64) []uint64 {
	ks := make([]uint64, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Slice(ks, func(i, j int) bool { return ks[i] < ks[j] })
	return ks
}

// mergeInto merges the runs ins (oldest first, ids of the current manifest) into
// one new sealed run with summed values.
func mergeInto(t testing.TB, st *Store, ins []uint64) Run {
	t.Helper()
	r, err := mergeIntoE(st, ins)
	require.NoError(t, err)
	return r
}

func mergeIntoE(st *Store, ins []uint64) (Run, error) {
	var rs []*RunReader
	lo, hi := ^uint64(0), uint64(0)
	m := st.Current()
	for _, id := range ins {
		run, ok := m.Run(id)
		if !ok {
			return Run{}, fmt.Errorf("run %d not current", id)
		}
		lo, hi = min(lo, run.Lo), max(hi, run.Hi)
		f, err := st.fs.Open(join(st.RunDir(id), "data.run"))
		if err != nil {
			return Run{}, err
		}
		defer f.Close()
		r, err := OpenRun(f)
		if err != nil {
			return Run{}, err
		}
		rs = append(rs, r)
	}
	b, err := st.NewRun()
	if err != nil {
		return Run{}, err
	}
	f, err := b.Create("data.run")
	if err != nil {
		return Run{}, err
	}
	info, err := MergeRuns(f, rs, MergeOptions{Value: func(k, a, b []byte) ([]byte, bool, error) {
		return u64(binary.BigEndian.Uint64(a) + binary.BigEndian.Uint64(b)), true, nil
	}, BlockBytes: 128})
	if err != nil {
		return Run{}, err
	}
	f.Close()
	aux, err := b.Create("aux.bin")
	if err != nil {
		return Run{}, err
	}
	if _, err := aux.Write([]byte("AUXAUX")); err != nil {
		return Run{}, err
	}
	aux.Close()
	return b.Seal(Run{Level: 1, Lo: lo, Hi: hi, Count: info.Count})
}

// readAll folds the data.run of every run of a manifest (sum of values per key)
// and checks that Seal made the aux file durable.
func readAll(st *Store, m *Manifest) (map[uint64]uint64, error) {
	out := map[uint64]uint64{}
	for _, run := range m.Runs {
		if ab, err := ReadFile(st.fs, join(st.RunDir(run.ID), "aux.bin")); err != nil || string(ab) != "AUXAUX" {
			return nil, fmt.Errorf("run %d: aux.bin = %q (%v)", run.ID, ab, err)
		}
		f, err := st.fs.Open(join(st.RunDir(run.ID), "data.run"))
		if err != nil {
			return nil, err
		}
		r, err := OpenRun(f)
		if err != nil {
			f.Close()
			return nil, err
		}
		it := r.Iter(nil)
		for {
			k, v, ok := it.Next()
			if !ok {
				break
			}
			out[binary.BigEndian.Uint64(k)] += binary.BigEndian.Uint64(v)
		}
		err = it.Err()
		f.Close()
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// openMem opens a store on fsys at /s, with a sleep that does not wait.
func openMem(t testing.TB, fsys FS, mod func(*Options)) *Store {
	t.Helper()
	o := Options{FS: fsys, Dir: "/s", Sleep: func(time.Duration) {}}
	if mod != nil {
		mod(&o)
	}
	st, err := Open(o)
	require.NoError(t, err)
	return st
}

// addRuns commits an edit that appends the runs.
func addRuns(t testing.TB, st *Store, rs ...Run) *Manifest {
	t.Helper()
	m, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, rs...); return nil })
	require.NoError(t, err)
	return m
}

// ids is the run ids of a manifest.
func ids(m *Manifest) []uint64 {
	var out []uint64
	for _, r := range m.Runs {
		out = append(out, r.ID)
	}
	return out
}

// The crash workload of the commit protocol: add a and b, merge them, add c and
// compact everything. crashData is its content, crashOracle the sum of it.
var crashData = map[string]map[uint64]uint64{
	"a": {1: 1, 2: 2, 5: 5},
	"b": {2: 20, 3: 30},
	"c": {5: 50, 9: 90},
}

func crashOracle() map[uint64]uint64 {
	out := map[uint64]uint64{}
	for _, kvs := range crashData {
		for k, v := range kvs {
			out[k] += v
		}
	}
	return out
}

// crashWant is the content a recovered generation must hold.
func crashWant(progress int) map[uint64]uint64 {
	want := map[uint64]uint64{}
	switch {
	case progress == 0:
	case progress <= 2:
		for _, n := range []string{"a", "b"} {
			for k, v := range crashData[n] {
				want[k] += v
			}
		}
	default:
		want = crashOracle()
	}
	return want
}

// crashWorkload runs the workload, stopping at the first error (a crash).
// acked counts the manifest edits that returned nil: each must be durable.
func crashWorkload(fsys FS, acked *int) {
	st, err := Open(Options{FS: fsys, Dir: "/s", Sleep: func(time.Duration) {}, KeepManifests: 1})
	if err != nil {
		return
	}
	a, err := buildRunE(st, 1, 1, crashData["a"])
	if err != nil {
		return
	}
	b, err := buildRunE(st, 2, 2, crashData["b"])
	if err != nil {
		return
	}
	if _, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, a, b); m.Epoch = 2; return nil }); err != nil {
		return
	}
	*acked = 1
	ab, err := mergeIntoE(st, []uint64{a.ID, b.ID})
	if err != nil {
		return
	}
	if _, err := st.Replace([]uint64{a.ID, b.ID}, []Run{ab}, nil); err != nil {
		return
	}
	*acked = 2
	c, err := buildRunE(st, 3, 3, crashData["c"])
	if err != nil {
		return
	}
	if _, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, c); m.Epoch = 3; return nil }); err != nil {
		return
	}
	*acked = 3
	abc, err := mergeIntoE(st, []uint64{ab.ID, c.ID})
	if err != nil {
		return
	}
	if _, err := st.Replace([]uint64{ab.ID, c.ID}, []Run{abc}, nil); err != nil {
		return
	}
	*acked = 4
	st.GC()
}

// classifyManifest names the generation a recovered manifest is:
// 0 empty, 1 {a,b}, 2 {ab}, 3 {ab,c}, 4 {abc}; -1 is none of them.
func classifyManifest(m *Manifest) int {
	switch len(m.Runs) {
	case 0:
		return 0
	case 1:
		if m.Runs[0].Level == 0 {
			return -1
		}
		if m.Epoch == 3 || m.Runs[0].Hi == 3 {
			return 4
		}
		return 2
	case 2:
		if m.Epoch == 3 {
			return 3
		}
		return 1
	}
	return -1
}

// opName is the operation a crash point fell on, for a failure message.
func opName(ff *FaultFS, k int) string {
	if k-1 < len(ff.Log) {
		return ff.Log[k-1]
	}
	return "-"
}

// exists reports whether path is there on fsys, a file or a folder.
func exists(fsys FS, path string) bool {
	f, err := fsys.Open(path)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return false
		}
		// a directory cannot be opened as a File on every FS: fall back to the parent's listing
		es, lerr := fsys.ReadDir(filepath.Dir(path))
		if lerr != nil {
			return false
		}
		base := filepath.Base(path)
		i := sort.Search(len(es), func(i int) bool { return es[i].Name >= base })
		return i < len(es) && es[i].Name == base
	}
	f.Close()
	return true
}
