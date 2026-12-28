package lsm

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOptions_fill(t *testing.T) {
	t.Run("the zero options are the real file system and a ten-minute lease", func(t *testing.T) {
		var o Options
		o.fill()
		assert.Equal(t, OSFS{}, o.FS)
		assert.Equal(t, 10*time.Minute, o.LeaseTimeout)
		assert.Equal(t, 1, o.KeepManifests)
		assert.NotNil(t, o.Now)
		assert.NotNil(t, o.Sleep)
	})

	t.Run("keeps what the caller set", func(t *testing.T) {
		mem := NewMemFS()
		o := Options{FS: mem, LeaseTimeout: time.Second, KeepManifests: 5}
		o.fill()
		assert.Equal(t, mem, o.FS)
		assert.Equal(t, time.Second, o.LeaseTimeout)
		assert.Equal(t, 5, o.KeepManifests)
	})

	t.Run("a negative lease means a snapshot never expires", func(t *testing.T) {
		o := Options{LeaseTimeout: -1}
		o.fill()
		assert.Equal(t, time.Duration(-1), o.LeaseTimeout)
	})
}

func TestStore_Stats(t *testing.T) {
	t.Run("counts the commits", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		before := st.Stats().Commits
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		assert.Equal(t, before+1, st.Stats().Commits)
	})

	t.Run("counts the conflicts", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		c1 := mergeInto(t, st, []uint64{a.ID})
		c2 := mergeInto(t, st, []uint64{a.ID})
		_, err := st.Replace([]uint64{a.ID}, []Run{c1}, nil)
		require.NoError(t, err)
		_, err = st.Replace([]uint64{a.ID}, []Run{c2}, nil)
		require.ErrorIs(t, err, ErrConflict)
		assert.Equal(t, 1, st.Stats().Conflicts)
	})

	t.Run("counts the rename retries", func(t *testing.T) {
		mem := NewMemFS()
		ff := NewFaultFS(mem)
		st := openMem(t, ff, func(o *Options) { o.Retry = RetryPolicy{Attempts: 6} })
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		ff.FailAt(1, 2, fmt.Errorf("rename: %w", ErrTransient), "rename")
		addRuns(t, st, a)
		assert.Equal(t, 2, st.Stats().Retries)
	})
}

func TestStore_path(t *testing.T) {
	t.Run("is a path inside the store directory", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		assert.Equal(t, join("/s", "runs", "x"), st.path("runs", "x"))
		assert.Equal(t, join("/s"), st.path())
	})
}

func TestStore_RunDir(t *testing.T) {
	t.Run("is runs/<id> inside the store", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		assert.Equal(t, join("/s", "runs", "00000007"), st.RunDir(7))
	})
}

func TestRunDirName(t *testing.T) {
	t.Run("is the zero-padded id", func(t *testing.T) {
		assert.Equal(t, "00000000", runDirName(0))
		assert.Equal(t, "00000042", runDirName(42))
	})

	t.Run("sorts in id order as a string", func(t *testing.T) {
		assert.Less(t, runDirName(9), runDirName(10))
	})
}

func TestParseRunDir(t *testing.T) {
	t.Run("reads back what runDirName wrote", func(t *testing.T) {
		for _, id := range []uint64{0, 7, 12345678} {
			got, ok := parseRunDir(runDirName(id))
			require.Truef(t, ok, "id %d", id)
			require.Equalf(t, id, got, "id %d", id)
		}
	})

	t.Run("rejects a name that is not a run directory", func(t *testing.T) {
		for _, n := range []string{"", "7", "0000007", "000000077x", "tmp", "-1"} {
			_, ok := parseRunDir(n)
			require.Falsef(t, ok, "name %q", n)
		}
	})
}

func TestOpen(t *testing.T) {
	t.Run("an empty directory becomes a store with generation one", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		m := st.Current()
		assert.Equal(t, uint64(1), m.Gen)
		assert.Empty(t, m.Runs)
	})

	t.Run("needs a directory", func(t *testing.T) {
		_, err := Open(Options{FS: NewMemFS()})
		assert.ErrorContains(t, err, "Dir is empty")
	})

	t.Run("reopening sees the same state", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		m := addRuns(t, st, a)
		again := openMem(t, fsys, nil)
		assert.Equal(t, m.Gen, again.Current().Gen)
		assert.True(t, again.Current().has(a.ID))
	})

	t.Run("run ids never repeat across a reopen", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		again := openMem(t, fsys, nil)
		b := buildRun(t, again, 2, 2, map[uint64]uint64{2: 2})
		assert.Greater(t, b.ID, a.ID)
	})

	t.Run("refuses runs without a readable manifest, keeping the data", func(t *testing.T) {
		fsys := NewMemFS()
		require.NoError(t, fsys.MkdirAll("/s/runs/00000001"))
		require.NoError(t, WriteFileSync(fsys, "/s/runs/00000001/data.run", []byte("precious")))
		_, err := Open(Options{FS: fsys, Dir: "/s"})
		assert.ErrorIs(t, err, ErrNoManifest)
		assert.True(t, exists(fsys, "/s/runs/00000001/data.run"))
	})

	t.Run("reports a directory it cannot create", func(t *testing.T) {
		fsys := NewMemFS()
		require.NoError(t, WriteFileSync(fsys, "/file", nil))
		_, err := Open(Options{FS: fsys, Dir: "/file/s"})
		assert.Error(t, err)
	})
}

func TestStore_recover(t *testing.T) {
	t.Run("deletes whatever a crash left behind", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		// debris of crashed processes
		require.NoError(t, fsys.MkdirAll("/s/runs/00000077"))
		require.NoError(t, WriteFileSync(fsys, "/s/runs/00000077/data.run", []byte("x")))
		require.NoError(t, fsys.MkdirAll("/s/tmp/00000078"))
		require.NoError(t, WriteFileSync(fsys, "/s/tmp/00000078/data.run", []byte("x")))
		require.NoError(t, WriteFileSync(fsys, "/s/CURRENT.tmp", []byte("manifest-00000099.json\n")))
		require.NoError(t, WriteFileSync(fsys, "/s/manifest-00000099.json", []byte("torn")))
		require.NoError(t, WriteFileSync(fsys, "/s/runs/stray-file", []byte("x")))

		again := openMem(t, fsys, nil)
		tree := strings.Join(fsys.Tree("/s"), " ")
		for _, bad := range []string{"00000077", "00000078", "CURRENT.tmp", "manifest-00000099", "stray-file"} {
			require.NotContainsf(t, tree, bad, "orphan %s survived Open", bad)
		}
		assert.True(t, again.Current().has(a.ID), "the live run is kept")
		assert.True(t, exists(fsys, again.RunDir(a.ID)))
	})

	t.Run("the next run id skips the debris", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		addRuns(t, st, buildRun(t, st, 1, 1, map[uint64]uint64{1: 1}))
		require.NoError(t, fsys.MkdirAll("/s/tmp/00000078"))
		again := openMem(t, fsys, nil)
		b, err := again.NewRun()
		require.NoError(t, err)
		assert.Greater(t, b.ID(), uint64(78))
	})

	t.Run("a damaged CURRENT falls back to the newest valid manifest", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		m := addRuns(t, st, a)
		require.NoError(t, WriteFileSync(fsys, "/s/CURRENT", []byte("garbage")))
		again := openMem(t, fsys, nil)
		assert.Equal(t, m.Gen, again.Current().Gen)
		assert.True(t, again.Current().has(a.ID))
	})

	t.Run("a CURRENT naming a damaged manifest falls back too", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		m := addRuns(t, st, buildRun(t, st, 1, 1, map[uint64]uint64{1: 1}))
		require.NoError(t, WriteFileSync(fsys, "/s/"+manifestName(m.Gen+5),
			[]byte("gpuer-lsm manifest 1 crc=00000000 len=3\nabc")))
		require.NoError(t, WriteFileSync(fsys, "/s/CURRENT", []byte(manifestName(m.Gen+5)+"\n")))
		again := openMem(t, fsys, nil)
		assert.Equal(t, m.Gen, again.Current().Gen)
	})

	t.Run("an empty store whose manifest is damaged never reuses its generation", func(t *testing.T) {
		fsys := NewMemFS()
		require.NoError(t, fsys.MkdirAll("/s"))
		require.NoError(t, WriteFileSync(fsys, "/s/manifest-00000009.json", []byte("torn")))
		st := openMem(t, fsys, nil)
		assert.Equal(t, uint64(10), st.Current().Gen)
	})
}

func TestStore_gcManifests(t *testing.T) {
	t.Run("keeps the current and the KeepManifests newest older ones", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, func(o *Options) { o.KeepManifests = 2 })
		for i := 0; i < 6; i++ {
			addRuns(t, st, buildRun(t, st, uint64(i), uint64(i), map[uint64]uint64{uint64(i): 1}))
		}
		n := 0
		for _, e := range fsys.Tree("/s") {
			if _, ok := parseManifestName(e); ok {
				n++
			}
		}
		assert.Equal(t, 3, n, "the current generation plus two older ones")
	})

	t.Run("one older generation is kept by default", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		for i := 0; i < 4; i++ {
			addRuns(t, st, buildRun(t, st, uint64(i), uint64(i), map[uint64]uint64{uint64(i): 1}))
		}
		n := 0
		for _, e := range fsys.Tree("/s") {
			if _, ok := parseManifestName(e); ok {
				n++
			}
		}
		assert.Equal(t, 2, n)
	})
}

func TestStore_Close(t *testing.T) {
	t.Run("later work is refused", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		require.NoError(t, st.Close())
		_, err := st.NewRun()
		assert.ErrorIs(t, err, ErrClosed)
		_, err = st.Edit(func(*Manifest) error { return nil })
		assert.ErrorIs(t, err, ErrClosed)
		_, err = st.Acquire()
		assert.ErrorIs(t, err, ErrClosed)
	})

	t.Run("closing twice is harmless", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		require.NoError(t, st.Close())
		assert.NoError(t, st.Close())
	})

	t.Run("the runs stay on disk", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		require.NoError(t, st.Close())
		assert.True(t, exists(fsys, st.RunDir(a.ID)))
	})
}

func TestStore_Current(t *testing.T) {
	t.Run("is a copy, so a caller cannot change the store's state", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		m := st.Current()
		m.Runs = nil
		m.Epoch = 99
		assert.Len(t, st.Current().Runs, 1)
		assert.Zero(t, st.Current().Epoch)
	})
}

func TestStore_NewRun(t *testing.T) {
	t.Run("allocates an id and a temporary directory", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		b, err := st.NewRun()
		require.NoError(t, err)
		assert.Positive(t, b.ID())
		assert.True(t, exists(fsys, b.Dir()))
	})

	t.Run("ids rise", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a, err := st.NewRun()
		require.NoError(t, err)
		b, err := st.NewRun()
		require.NoError(t, err)
		assert.Greater(t, b.ID(), a.ID())
	})

	t.Run("a closed store allocates nothing", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		require.NoError(t, st.Close())
		_, err := st.NewRun()
		assert.ErrorIs(t, err, ErrClosed)
	})
}

func TestBuilder_ID(t *testing.T) {
	t.Run("is the id the run keeps through Seal", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		b, err := st.NewRun()
		require.NoError(t, err)
		f, err := b.Create("data")
		require.NoError(t, err)
		require.NoError(t, f.Close())
		r, err := b.Seal(Run{})
		require.NoError(t, err)
		assert.Equal(t, b.ID(), r.ID)
	})
}

func TestBuilder_Dir(t *testing.T) {
	t.Run("is the temporary directory of the run", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		b, err := st.NewRun()
		require.NoError(t, err)
		assert.Equal(t, join("/s", "tmp", runDirName(b.ID())), b.Dir())
	})
}

func TestBuilder_Create(t *testing.T) {
	t.Run("creates a file inside the run directory", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		b, err := st.NewRun()
		require.NoError(t, err)
		f, err := b.Create("data.run")
		require.NoError(t, err)
		_, err = f.Write([]byte("x"))
		require.NoError(t, err)
		require.NoError(t, f.Close())
		assert.True(t, exists(fsys, join(b.Dir(), "data.run")))
	})
}

func TestBuilder_Abandon(t *testing.T) {
	t.Run("deletes the unfinished run", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		b, err := st.NewRun()
		require.NoError(t, err)
		f, err := b.Create("data")
		require.NoError(t, err)
		require.NoError(t, f.Close())
		b.Abandon()
		assert.False(t, exists(fsys, b.Dir()))
	})

	t.Run("abandoning twice is harmless", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		b, err := st.NewRun()
		require.NoError(t, err)
		b.Abandon()
		assert.NotPanics(t, b.Abandon)
	})

	t.Run("a sealed run is not abandoned", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		r := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		assert.True(t, exists(fsys, st.RunDir(r.ID)))
	})
}

func TestBuilder_Seal(t *testing.T) {
	t.Run("moves the run into place and fills in its files and size", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		r := buildRun(t, st, 1, 2, map[uint64]uint64{1: 1})
		assert.Equal(t, []string{"aux.bin", "data.run"}, r.Files)
		assert.Positive(t, r.Bytes)
		assert.Equal(t, uint64(1), r.Lo)
		assert.Equal(t, uint64(2), r.Hi)
		assert.True(t, exists(fsys, st.RunDir(r.ID)))
		assert.False(t, exists(fsys, join("/s", "tmp", runDirName(r.ID))))
	})

	t.Run("makes every file durable, also one the caller never synced", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		r := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, r)
		fsys.Crash()
		b, err := ReadFile(fsys, join(st.RunDir(r.ID), "aux.bin"))
		require.NoError(t, err)
		assert.Equal(t, []byte("AUXAUX"), b, "Seal synced the file the caller only wrote")
	})

	t.Run("sealing twice is an error", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		b, err := st.NewRun()
		require.NoError(t, err)
		f, err := b.Create("data")
		require.NoError(t, err)
		require.NoError(t, f.Close())
		_, err = b.Seal(Run{})
		require.NoError(t, err)
		_, err = b.Seal(Run{})
		assert.ErrorContains(t, err, "already sealed")
	})

	t.Run("an abandoned run cannot be sealed", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		b, err := st.NewRun()
		require.NoError(t, err)
		b.Abandon()
		_, err = b.Seal(Run{})
		assert.ErrorContains(t, err, "already sealed or abandoned")
	})

	t.Run("refuses a subdirectory inside a run", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		b, err := st.NewRun()
		require.NoError(t, err)
		require.NoError(t, st.fs.MkdirAll(join(b.Dir(), "sub")))
		_, err = b.Seal(Run{})
		assert.ErrorContains(t, err, "not supported")
	})

	t.Run("a sealed run is protected from garbage collection until an edit adds it", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		r := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		assert.Zero(t, st.GC())
		assert.True(t, exists(fsys, st.RunDir(r.ID)))
	})
}

func TestStore_Discard(t *testing.T) {
	t.Run("deletes a prepared run that never entered a manifest", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		r := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		st.Discard(r.ID)
		assert.False(t, exists(fsys, st.RunDir(r.ID)))
	})

	t.Run("a run of the current manifest is kept", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		r := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, r)
		st.Discard(r.ID)
		assert.True(t, exists(fsys, st.RunDir(r.ID)))
		assert.True(t, st.Current().has(r.ID))
	})

	t.Run("an id the store never knew is no error", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		assert.NotPanics(t, func() { st.Discard(999) })
	})
}

func TestStore_rename(t *testing.T) {
	t.Run("survives transient failures with a growing backoff", func(t *testing.T) {
		mem := NewMemFS()
		ff := NewFaultFS(mem)
		var slept []time.Duration
		st := openMem(t, ff, func(o *Options) {
			o.Sleep = func(d time.Duration) { slept = append(slept, d) }
			o.Retry = RetryPolicy{Attempts: 6}
		})
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		ff.FailAt(1, 3, fmt.Errorf("rename x: %w", ErrTransient), "rename")
		m, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, a); return nil })
		require.NoError(t, err, "the edit must survive three transient rename failures")
		require.Len(t, slept, 3)
		assert.Less(t, slept[0], slept[1])
		assert.Less(t, slept[1], slept[2])
		assert.True(t, m.has(a.ID))
	})

	t.Run("an exhausted retry fails the edit and changes nothing", func(t *testing.T) {
		mem := NewMemFS()
		ff := NewFaultFS(mem)
		st := openMem(t, ff, func(o *Options) { o.Retry = RetryPolicy{Attempts: 3} })
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		gen := st.Current().Gen
		ff.FailAt(1, 100, fmt.Errorf("rename: %w", ErrTransient), "rename")
		_, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, b); return nil })
		assert.ErrorIs(t, err, ErrTransient)
		assert.Equal(t, gen, st.Current().Gen)
	})

	t.Run("the store works again once the fault clears", func(t *testing.T) {
		mem := NewMemFS()
		ff := NewFaultFS(mem)
		st := openMem(t, ff, func(o *Options) { o.Retry = RetryPolicy{Attempts: 3} })
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		ff.FailAt(1, 100, fmt.Errorf("rename: %w", ErrTransient), "rename")
		_, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, b); return nil })
		require.Error(t, err)
		ff.FailAt(0, 0, nil, "")
		_, err = st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, b); return nil })
		require.NoError(t, err)
		again := openMem(t, mem, nil)
		assert.Len(t, again.Current().Runs, 1)
	})

	// On Windows an open handle without FILE_SHARE_DELETE makes the rename of
	// CURRENT fail with "Access is denied" until it is closed: the finding the
	// retry exists for. The real file system is used here.
	t.Run("a CURRENT another handle holds open is renamed once it is released", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "s")
		st, err := Open(Options{Dir: dir, Retry: RetryPolicy{Attempts: 60, Initial: time.Millisecond, Max: 10 * time.Millisecond}})
		require.NoError(t, err)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		held, err := os.Open(filepath.Join(dir, "CURRENT"))
		require.NoError(t, err)
		go func() {
			time.Sleep(40 * time.Millisecond)
			held.Close()
		}()
		_, err = st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, a); return nil })
		require.NoError(t, err)
		again, err := Open(Options{Dir: dir})
		require.NoError(t, err)
		assert.True(t, again.Current().has(a.ID))
	})
}

func TestStore_Edit(t *testing.T) {
	t.Run("commits the next generation", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1, 2: 2})
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 20, 3: 30})
		m := addRuns(t, st, a, b)
		assert.Equal(t, uint64(2), m.Gen)
		assert.Len(t, m.Runs, 2)
	})

	t.Run("an edit that changes nothing writes no generation", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		g := st.Current().Gen
		_, err := st.Edit(func(*Manifest) error { return nil })
		require.NoError(t, err)
		assert.Equal(t, g, st.Current().Gen)
	})

	t.Run("an edit that fails leaks nothing", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		g := st.Current().Gen
		boom := errors.New("boom")
		_, err := st.Edit(func(m *Manifest) error { m.Epoch = 5; return boom })
		assert.ErrorIs(t, err, boom)
		assert.Zero(t, st.Current().Epoch)
		assert.Equal(t, g, st.Current().Gen)
	})

	t.Run("a run that was never sealed cannot enter the manifest", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		_, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, Run{ID: 99}); return nil })
		assert.ErrorContains(t, err, "was not sealed")
	})

	t.Run("a run twice in one manifest is refused", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		_, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, a, a); return nil })
		assert.ErrorContains(t, err, "twice in the new manifest")
	})

	t.Run("the next id passes every run of the manifest", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		m := addRuns(t, st, a)
		assert.Greater(t, m.NextID, a.ID)
	})

	t.Run("the caller's own state travels with the run set", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		m, err := st.Edit(func(m *Manifest) error {
			m.Epoch = 2
			return m.SetExtra(map[string]int{"walSeg": 7})
		})
		require.NoError(t, err)
		assert.Equal(t, uint64(2), m.Epoch)
		var ex map[string]int
		require.NoError(t, m.GetExtra(&ex))
		assert.Equal(t, 7, ex["walSeg"])
	})

	t.Run("a closed store refuses the edit", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		require.NoError(t, st.Close())
		_, err := st.Edit(func(*Manifest) error { return nil })
		assert.ErrorIs(t, err, ErrClosed)
	})
}

func TestStore_Replace(t *testing.T) {
	t.Run("swaps the runs in one generation", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1, 2: 2})
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 20, 3: 30})
		addRuns(t, st, a, b)
		c := mergeInto(t, st, []uint64{a.ID, b.ID})
		m, err := st.Replace([]uint64{a.ID, b.ID}, []Run{c}, func(m *Manifest) {
			m.Epoch = 2
			_ = m.SetExtra(map[string]int{"walSeg": 7})
		})
		require.NoError(t, err)
		assert.Equal(t, uint64(3), m.Gen)
		assert.Equal(t, uint64(2), m.Epoch)
		require.Len(t, m.Runs, 1)
		assert.Equal(t, c.ID, m.Runs[0].ID)

		got, err := readAll(st, m)
		require.NoError(t, err)
		assert.Equal(t, map[uint64]uint64{1: 1, 2: 22, 3: 30}, got)
		for _, id := range []uint64{a.ID, b.ID} {
			require.Falsef(t, exists(fsys, st.RunDir(id)), "run %d still on disk", id)
		}
		assert.True(t, exists(fsys, st.RunDir(c.ID)))
	})

	t.Run("a run that is no longer current conflicts and nothing is applied", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		addRuns(t, st, a, b)
		c1 := mergeInto(t, st, []uint64{a.ID, b.ID})
		c2 := mergeInto(t, st, []uint64{a.ID, b.ID})
		_, err := st.Replace([]uint64{a.ID, b.ID}, []Run{c1}, nil)
		require.NoError(t, err)
		gen := st.Current().Gen

		_, err = st.Replace([]uint64{a.ID, b.ID}, []Run{c2}, nil)
		assert.ErrorIs(t, err, ErrConflict)
		assert.Equal(t, gen, st.Current().Gen)
		assert.Len(t, st.Current().Runs, 1)
		assert.False(t, exists(fsys, st.RunDir(c2.ID)), "the losing worker's run is discarded")
	})

	t.Run("a partial overlap conflicts and keeps the survivor", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		d := buildRun(t, st, 3, 3, map[uint64]uint64{3: 3})
		addRuns(t, st, d)
		e := buildRun(t, st, 4, 4, map[uint64]uint64{4: 4})
		_, err := st.Replace([]uint64{a.ID, 999}, []Run{e}, nil)
		assert.ErrorIs(t, err, ErrConflict)
		assert.True(t, st.Current().has(a.ID))
		assert.True(t, st.Current().has(d.ID))
	})

	t.Run("removing nothing and adding nothing changes nothing", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		gen := st.Current().Gen
		_, err := st.Replace(nil, nil, nil)
		require.NoError(t, err)
		assert.Equal(t, gen, st.Current().Gen)
	})

	t.Run("the real file system behaves the same", func(t *testing.T) {
		dir := t.TempDir()
		st, err := Open(Options{Dir: dir})
		require.NoError(t, err)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1, 2: 2})
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2, 3: 3})
		addRuns(t, st, a, b)
		c := mergeInto(t, st, []uint64{a.ID, b.ID})
		_, err = st.Replace([]uint64{a.ID, b.ID}, []Run{c}, nil)
		require.NoError(t, err)

		ents, err := os.ReadDir(filepath.Join(dir, "runs"))
		require.NoError(t, err)
		assert.Len(t, ents, 1)

		again, err := Open(Options{Dir: dir})
		require.NoError(t, err)
		got, err := readAll(again, again.Current())
		require.NoError(t, err)
		assert.Equal(t, map[uint64]uint64{1: 1, 2: 4, 3: 3}, got)
	})
}

func TestStore_commitLocked(t *testing.T) {
	t.Run("the generation rises by one per commit", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		g := st.Current().Gen
		addRuns(t, st, buildRun(t, st, 1, 1, map[uint64]uint64{1: 1}))
		assert.Equal(t, g+1, st.Current().Gen)
	})

	t.Run("a crash before the switch leaves the old generation", func(t *testing.T) {
		mem := NewMemFS()
		ff := NewFaultFS(mem)
		st := openMem(t, ff, nil)
		gen := st.Current().Gen
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		ff.FailAt(1, 100, fmt.Errorf("switch: %w", ErrTransient), "rename")
		_, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, a); return nil })
		require.Error(t, err)
		mem.Crash()
		again := openMem(t, mem, nil)
		assert.Equal(t, gen, again.Current().Gen)
	})

	t.Run("a failed final sync still installs the generation in memory", func(t *testing.T) {
		mem := NewMemFS()
		ff := NewFaultFS(mem)
		st := openMem(t, ff, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		// The directory syncs of a commit: the one before the switch and the one
		// after it. Only the second may fail here.
		ff.FailAt(2, 1, ErrInjected, "syncdir")
		m, err := st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, a); return nil })
		require.ErrorIs(t, err, ErrDurability)
		require.NotNil(t, m)
		assert.True(t, m.has(a.ID))
		assert.True(t, st.Current().has(a.ID), "the new generation is the truth in memory")
	})

	// The commit protocol under a crash before EVERY mutating file-system
	// operation (and again with a torn write at the kill point): after the kill
	// MemFS drops whatever was not made durable, the store is reopened on the
	// clean file system, and the manifest has to be exactly one of the
	// workload's generations, never a mixture.
	t.Run("a crash before any operation recovers one whole generation", func(t *testing.T) {
		dry := NewFaultFS(NewMemFS())
		var acked int
		crashWorkload(dry, &acked)
		total := dry.Ops()
		require.Equal(t, 4, acked, "the workload must complete on a clean file system")
		t.Logf("%d mutating operations; crashing before each", total)

		seen := map[int]int{}
		for _, torn := range []bool{false, true} {
			for k := 1; k <= total+1; k++ {
				mem := NewMemFS()
				ff := NewFaultFS(mem)
				ff.CrashAt(k, torn)
				var ack int
				crashWorkload(ff, &ack)
				if k <= total {
					require.Truef(t, ff.Dead(), "torn=%v k=%d: the crash was not reached", torn, k)
				}
				mem.Crash()
				where := fmt.Sprintf("torn=%v k=%d (op %q)", torn, k, opName(ff, k))

				st, err := Open(Options{FS: mem, Dir: "/s", Sleep: func(time.Duration) {}})
				require.NoErrorf(t, err, "%s: reopen", where)
				m := st.Current()
				p := classifyManifest(m)
				require.GreaterOrEqualf(t, p, 0, "%s: unexpected manifest %+v", where, m)
				seen[p]++
				require.GreaterOrEqualf(t, p, ack, "%s: edit %d was acknowledged but state %d recovered", where, ack, p)
				require.LessOrEqualf(t, p, ack+1, "%s: state %d is more than one step ahead of ack %d", where, p, ack)

				got, err := readAll(st, m)
				require.NoErrorf(t, err, "%s: read", where)
				require.Equalf(t, crashWant(p), got, "%s: content", where)

				dirs := 0
				for _, e := range mem.Tree("/s/runs") {
					if strings.Count(e, "/") == 1 && strings.HasSuffix(e, "/") {
						dirs++
					}
				}
				require.Equalf(t, len(m.Runs), dirs, "%s: run directories on disk: %v", where, mem.Tree("/s"))
				require.Emptyf(t, mem.Tree("/s/tmp"), "%s: tmp not empty", where)
				require.NotContainsf(t, mem.Tree("/s"), "CURRENT.tmp", "%s: CURRENT.tmp left", where)

				x, err := buildRunE(st, 99, 99, map[uint64]uint64{100: 1})
				require.NoErrorf(t, err, "%s: build after recovery", where)
				_, err = st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, x); return nil })
				require.NoErrorf(t, err, "%s: edit after recovery", where)
			}
		}
		for p := 0; p <= 4; p++ {
			assert.NotZerof(t, seen[p], "state %d never observed: the kill points miss a generation (%v)", p, seen)
		}
		t.Logf("recovered generations over all kill points: %v", seen)
	})

	t.Run("a single failed operation leaves memory and disk agreeing", func(t *testing.T) {
		dry := NewFaultFS(NewMemFS())
		var acked int
		crashWorkload(dry, &acked)
		total := dry.Ops()
		for k := 1; k <= total; k++ {
			mem := NewMemFS()
			ff := NewFaultFS(mem)
			ff.FailAt(k, 1, ErrInjected, "")
			st, err := Open(Options{FS: ff, Dir: "/s", Sleep: func(time.Duration) {}})
			if err != nil {
				// the failure fell inside the first Open (the initial
				// generation): a retry on a clean file system must work
				_, err = Open(Options{FS: mem, Dir: "/s"})
				require.NoErrorf(t, err, "k=%d: open after a failed open", k)
				continue
			}
			a, _ := buildRunE(st, 1, 1, crashData["a"])
			b, _ := buildRunE(st, 2, 2, crashData["b"])
			_, _ = st.Edit(func(m *Manifest) error {
				for _, r := range []Run{a, b} {
					if r.ID != 0 {
						m.Runs = append(m.Runs, r)
					}
				}
				return nil
			})
			if len(st.Current().Runs) == 2 {
				if ab, err := mergeIntoE(st, []uint64{a.ID, b.ID}); err == nil {
					_, _ = st.Replace([]uint64{a.ID, b.ID}, []Run{ab}, nil)
				}
			}
			st.GC()

			fresh, err := Open(Options{FS: mem, Dir: "/s", Sleep: func(time.Duration) {}})
			require.NoErrorf(t, err, "k=%d (%s): reopen", k, opName(ff, k))
			require.Truef(t, st.Current().equalState(fresh.Current()),
				"k=%d (%s): memory %+v differs from disk %+v", k, opName(ff, k), st.Current(), fresh.Current())
			_, err = readAll(fresh, fresh.Current())
			require.NoErrorf(t, err, "k=%d (%s): unreadable", k, opName(ff, k))
		}
	})

	t.Run("a run that left the manifest becomes obsolete", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		sn, err := st.Acquire()
		require.NoError(t, err)
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		_, err = st.Replace([]uint64{a.ID}, []Run{b}, nil)
		require.NoError(t, err)
		assert.Equal(t, 1, st.Obsolete())
		sn.Release()
		assert.Zero(t, st.Obsolete())
	})
}

func TestStore_Acquire(t *testing.T) {
	t.Run("pins the current generation", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		sn, err := st.Acquire()
		require.NoError(t, err)
		defer sn.Release()
		assert.Equal(t, st.Current().Gen, sn.M.Gen)
		assert.Equal(t, 1, st.Pinned())
	})

	t.Run("the pinned runs stay readable after they left the manifest", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		addRuns(t, st, a, b)
		sn, err := st.Acquire()
		require.NoError(t, err)
		c := mergeInto(t, st, []uint64{a.ID, b.ID})
		_, err = st.Replace([]uint64{a.ID, b.ID}, []Run{c}, nil)
		require.NoError(t, err)

		require.Len(t, sn.M.Runs, 2)
		assert.True(t, exists(fsys, sn.RunDir(a.ID)))
		got, err := readAll(st, sn.M)
		require.NoError(t, err)
		assert.Len(t, got, 2)
		assert.Equal(t, 2, st.Obsolete())
		assert.Zero(t, st.GC(), "a pinned run is not collected")
	})

	t.Run("a closed store pins nothing", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		require.NoError(t, st.Close())
		_, err := st.Acquire()
		assert.ErrorIs(t, err, ErrClosed)
	})

	t.Run("a pinned snapshot stays readable while runs are replaced", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		var wg sync.WaitGroup
		stop := make(chan struct{})
		errc := make(chan error, 16)
		for r := 0; r < 4; r++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					select {
					case <-stop:
						return
					default:
					}
					sn, err := st.Acquire()
					if err != nil {
						errc <- err
						return
					}
					if _, err := readAll(st, sn.M); err != nil {
						errc <- fmt.Errorf("gen %d: %w", sn.M.Gen, err)
						sn.Release()
						return
					}
					sn.Release()
				}
			}()
		}
		for i := 0; i < 40; i++ {
			a, err := buildRunE(st, uint64(i), uint64(i), map[uint64]uint64{uint64(i): 1})
			require.NoError(t, err)
			_, err = st.Edit(func(m *Manifest) error { m.Runs = append(m.Runs, a); return nil })
			require.NoError(t, err)
			if i%4 == 3 {
				cur := st.Current()
				c, err := mergeIntoE(st, ids(cur))
				require.NoError(t, err)
				_, err = st.Replace(ids(cur), []Run{c}, nil)
				require.NoError(t, err)
			}
		}
		close(stop)
		wg.Wait()
		close(errc)
		require.NoError(t, <-errc)

		got, err := readAll(st, st.Current())
		require.NoError(t, err)
		assert.Len(t, got, 40, "no entry was lost")
		assert.Zero(t, st.Pinned())
		assert.Zero(t, st.Obsolete())
		assert.Len(t, fsys.Tree("/s/runs"), len(st.Current().Runs)*3,
			"a directory, a data file and an aux file per run, nothing else")
	})
}

func TestSnapshot_RunDir(t *testing.T) {
	t.Run("is the store's run directory", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		sn, err := st.Acquire()
		require.NoError(t, err)
		defer sn.Release()
		assert.Equal(t, st.RunDir(7), sn.RunDir(7))
	})
}

func TestSnapshot_Err(t *testing.T) {
	t.Run("is nil while the lease holds", func(t *testing.T) {
		st, _ := leaseStore(t)
		sn, err := st.Acquire()
		require.NoError(t, err)
		defer sn.Release()
		assert.NoError(t, sn.Err())
	})

	t.Run("is ErrLeaseExpired once the lease ran out", func(t *testing.T) {
		st, tick := leaseStore(t)
		sn, err := st.Acquire()
		require.NoError(t, err)
		tick(2 * time.Minute)
		assert.ErrorIs(t, sn.Err(), ErrLeaseExpired)
	})

	t.Run("a store without a lease never expires a snapshot", func(t *testing.T) {
		st := openMem(t, NewMemFS(), func(o *Options) { o.LeaseTimeout = -1 })
		sn, err := st.Acquire()
		require.NoError(t, err)
		defer sn.Release()
		assert.NoError(t, sn.Err())
	})
}

// leaseStore is a store with a one-minute lease and a clock a test moves.
func leaseStore(t *testing.T) (*Store, func(time.Duration)) {
	t.Helper()
	now := time.Unix(1000, 0)
	st := openMem(t, NewMemFS(), func(o *Options) {
		o.LeaseTimeout = time.Minute
		o.Now = func() time.Time { return now }
	})
	return st, func(d time.Duration) { now = now.Add(d) }
}

func TestSnapshot_Renew(t *testing.T) {
	t.Run("extends the lease past the first deadline", func(t *testing.T) {
		st, tick := leaseStore(t)
		sn, err := st.Acquire()
		require.NoError(t, err)
		defer sn.Release()
		tick(50 * time.Second)
		require.NoError(t, sn.Renew())
		tick(50 * time.Second)
		assert.NoError(t, sn.Err())
	})

	t.Run("an expired snapshot cannot be renewed", func(t *testing.T) {
		st, tick := leaseStore(t)
		sn, err := st.Acquire()
		require.NoError(t, err)
		tick(2 * time.Minute)
		assert.ErrorIs(t, sn.Renew(), ErrLeaseExpired)
	})
}

func TestSnapshot_Release(t *testing.T) {
	t.Run("unpins and collects at once", func(t *testing.T) {
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		sn, err := st.Acquire()
		require.NoError(t, err)
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		_, err = st.Replace([]uint64{a.ID}, []Run{b}, nil)
		require.NoError(t, err)
		require.True(t, exists(fsys, st.RunDir(a.ID)))
		sn.Release()
		assert.False(t, exists(fsys, st.RunDir(a.ID)))
		assert.Zero(t, st.Pinned())
	})

	t.Run("releasing twice is harmless", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		sn, err := st.Acquire()
		require.NoError(t, err)
		sn.Release()
		assert.NotPanics(t, sn.Release)
		assert.Zero(t, st.Pinned())
	})

	t.Run("releasing an expired snapshot is harmless", func(t *testing.T) {
		st, tick := leaseStore(t)
		sn, err := st.Acquire()
		require.NoError(t, err)
		tick(2 * time.Minute)
		require.Error(t, sn.Err())
		assert.NotPanics(t, sn.Release)
	})
}

func TestStore_unpinLocked(t *testing.T) {
	t.Run("the pin count of a run drops with its last snapshot", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		s1, err := st.Acquire()
		require.NoError(t, err)
		s2, err := st.Acquire()
		require.NoError(t, err)
		assert.Equal(t, 2, st.Pinned())
		s1.Release()
		assert.Equal(t, 1, st.Pinned())
		s2.Release()
		assert.Zero(t, st.Pinned())
		st.mu.Lock()
		pins := len(st.pins)
		st.mu.Unlock()
		assert.Zero(t, pins)
	})
}

func TestStore_expireLocked(t *testing.T) {
	t.Run("a snapshot past its deadline is unpinned", func(t *testing.T) {
		st, tick := leaseStore(t)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		sn, err := st.Acquire()
		require.NoError(t, err)
		tick(2 * time.Minute)
		require.ErrorIs(t, sn.Err(), ErrLeaseExpired)
		assert.Zero(t, st.Pinned())
	})

	t.Run("a snapshot that was released is not expired again", func(t *testing.T) {
		st, tick := leaseStore(t)
		sn, err := st.Acquire()
		require.NoError(t, err)
		sn.Release()
		tick(2 * time.Minute)
		assert.NoError(t, sn.Err(), "a released snapshot is done, not expired")
	})
}

func TestStore_Pinned(t *testing.T) {
	t.Run("is the number of live snapshots", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		assert.Zero(t, st.Pinned())
		sn, err := st.Acquire()
		require.NoError(t, err)
		assert.Equal(t, 1, st.Pinned())
		sn.Release()
		assert.Zero(t, st.Pinned())
	})
}

func TestStore_Obsolete(t *testing.T) {
	t.Run("counts the runs waiting for collection", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		sn, err := st.Acquire()
		require.NoError(t, err)
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		_, err = st.Replace([]uint64{a.ID}, []Run{b}, nil)
		require.NoError(t, err)
		assert.Equal(t, 1, st.Obsolete())
		sn.Release()
		assert.Zero(t, st.Obsolete())
	})
}

func TestStore_GC(t *testing.T) {
	t.Run("collects nothing while a snapshot pins the runs", func(t *testing.T) {
		st := openMem(t, NewMemFS(), nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		sn, err := st.Acquire()
		require.NoError(t, err)
		defer sn.Release()
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		_, err = st.Replace([]uint64{a.ID}, []Run{b}, nil)
		require.NoError(t, err)
		assert.Zero(t, st.GC())
	})

	t.Run("expires a snapshot past its lease and reclaims its runs", func(t *testing.T) {
		st, tick := leaseStore(t)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		addRuns(t, st, a, b)
		sn, err := st.Acquire()
		require.NoError(t, err)
		c := buildRun(t, st, 3, 3, map[uint64]uint64{3: 3})
		_, err = st.Replace([]uint64{a.ID, b.ID}, []Run{c}, nil)
		require.NoError(t, err)
		require.Zero(t, st.GC())
		tick(2 * time.Minute)
		assert.Equal(t, 2, st.GC())
		assert.ErrorIs(t, sn.Err(), ErrLeaseExpired)
	})

	t.Run("an empty store collects nothing", func(t *testing.T) {
		assert.Zero(t, openMem(t, NewMemFS(), nil).GC())
	})
}

func TestStore_gcLocked(t *testing.T) {
	t.Run("a run of the current manifest is never collected", func(t *testing.T) {
		// The last guard before a deletion: whatever the obsolete bookkeeping
		// says, a run the manifest still names stays on disk.
		fsys := NewMemFS()
		st := openMem(t, fsys, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		st.mu.Lock()
		st.obsolete[a.ID] = true
		st.mu.Unlock()
		assert.Zero(t, st.GC())
		assert.True(t, exists(fsys, st.RunDir(a.ID)))
	})

	t.Run("a deletion that fails is retried by the next collection", func(t *testing.T) {
		mem := NewMemFS()
		ff := NewFaultFS(mem)
		st := openMem(t, ff, nil)
		a := buildRun(t, st, 1, 1, map[uint64]uint64{1: 1})
		addRuns(t, st, a)
		b := buildRun(t, st, 2, 2, map[uint64]uint64{2: 2})
		ff.FailAt(1, 1, ErrInjected, "remove")
		_, err := st.Replace([]uint64{a.ID}, []Run{b}, nil)
		require.NoError(t, err)
		require.Equal(t, 1, st.Obsolete(), "the deletion did not go through")
		assert.Equal(t, 1, st.GC())
		assert.False(t, exists(mem, st.RunDir(a.ID)))
	})
}

func TestManifest_SetExtra(t *testing.T) {
	t.Run("marshals the caller's state", func(t *testing.T) {
		var m Manifest
		require.NoError(t, m.SetExtra(map[string]int{"walSeg": 7}))
		assert.JSONEq(t, `{"walSeg":7}`, string(m.Extra))
	})

	t.Run("reports a value that does not marshal", func(t *testing.T) {
		var m Manifest
		assert.Error(t, m.SetExtra(func() {}))
	})
}

func TestManifest_GetExtra(t *testing.T) {
	t.Run("unmarshals what SetExtra wrote", func(t *testing.T) {
		var m Manifest
		require.NoError(t, m.SetExtra(map[string]int{"walSeg": 7}))
		var got map[string]int
		require.NoError(t, m.GetExtra(&got))
		assert.Equal(t, 7, got["walSeg"])
	})

	t.Run("an empty state leaves the target alone", func(t *testing.T) {
		got := map[string]int{"keep": 1}
		require.NoError(t, (&Manifest{}).GetExtra(&got))
		assert.Equal(t, map[string]int{"keep": 1}, got)
	})

	t.Run("reports state of another shape", func(t *testing.T) {
		var m Manifest
		require.NoError(t, m.SetExtra(map[string]int{"walSeg": 7}))
		var got []int
		assert.Error(t, m.GetExtra(&got))
	})
}
