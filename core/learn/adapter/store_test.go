package adapter

import (
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpen(t *testing.T) {
	t.Run("creates the directory and starts empty", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "new", "store")
		st, err := Open(dir)
		require.NoError(t, err)
		assert.DirExists(t, dir)
		list, err := st.List(ListOptions{})
		require.NoError(t, err)
		assert.Empty(t, list)
		_, ok := st.Active()
		assert.False(t, ok)
	})

	t.Run("reopening finds every checkpoint and the active pointer again", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g", Note: "kept"})
		require.NoError(t, st.Install(m, a.ID, "x"))

		again, err := Open(st.Dir())
		require.NoError(t, err)
		got, err := again.Get(a.ID)
		require.NoError(t, err)
		assert.Equal(t, "kept", got.Note)
		act, ok := again.Active()
		require.True(t, ok)
		assert.Equal(t, a.ID, act.ID)
	})

	t.Run("reports a directory it cannot create", func(t *testing.T) {
		f := filepath.Join(t.TempDir(), "file")
		require.NoError(t, os.WriteFile(f, nil, 0o644))
		_, err := Open(filepath.Join(f, "store"))
		assert.Error(t, err)
	})
}

func TestStore_Dir(t *testing.T) {
	t.Run("is the directory it was opened on", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "store")
		st, err := Open(dir)
		require.NoError(t, err)
		assert.Equal(t, dir, st.Dir())
	})
}

func TestStore_indexPath(t *testing.T) {
	t.Run("is index.jsonl in the store", func(t *testing.T) {
		st, _, _ := newStore(t)
		assert.Equal(t, filepath.Join(st.Dir(), "index.jsonl"), st.indexPath())
	})
}

func TestStore_appendJSONL(t *testing.T) {
	t.Run("appends one line per record", func(t *testing.T) {
		st, _, _ := newStore(t)
		require.NoError(t, st.appendJSONL("x.jsonl", map[string]int{"a": 1}))
		require.NoError(t, st.appendJSONL("x.jsonl", map[string]int{"a": 2}))
		b, err := os.ReadFile(filepath.Join(st.Dir(), "x.jsonl"))
		require.NoError(t, err)
		assert.Equal(t, "{\"a\":1}\n{\"a\":2}\n", string(b))
	})

	t.Run("reports a value that does not marshal", func(t *testing.T) {
		st, _, _ := newStore(t)
		assert.Error(t, st.appendJSONL("x.jsonl", func() {}))
	})

	for name, tt := range map[string]struct{ before, want string }{
		"cuts an unfinished line off":               {"{\"a\":1}\n{\"a\":", "{\"a\":1}\n{\"a\":2}\n"},
		"ends a line that only lacks its break":     {"{\"a\":1}", "{\"a\":1}\n{\"a\":2}\n"},
		"cuts an unfinished first line off as well": {"{\"a", "{\"a\":2}\n"},
	} {
		t.Run(name, func(t *testing.T) {
			st, _, _ := newStore(t)
			path := filepath.Join(st.Dir(), "x.jsonl")
			require.NoError(t, os.WriteFile(path, []byte(tt.before), 0o644))
			require.NoError(t, st.appendJSONL("x.jsonl", map[string]int{"a": 2}))
			b, err := os.ReadFile(path)
			require.NoError(t, err)
			assert.Equal(t, tt.want, string(b))
		})
	}
}

func TestNewID(t *testing.T) {
	ts := time.Date(2026, 10, 1, 9, 30, 15, 0, time.UTC)

	t.Run("starts with the UTC timestamp", func(t *testing.T) {
		assert.Regexp(t, `^20261001T093015Z-[0-9a-f]{6}$`, newID(ts))
	})

	t.Run("two ids of the same instant differ", func(t *testing.T) {
		assert.NotEqual(t, newID(ts), newID(ts))
	})

	t.Run("ids sort in creation order", func(t *testing.T) {
		assert.Less(t, newID(ts), newID(ts.Add(time.Second)))
	})
}

func TestFileSHA(t *testing.T) {
	t.Run("is the digest and the size of the file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "f")
		require.NoError(t, os.WriteFile(p, []byte("abc"), 0o644))
		sum, n, err := fileSHA(p)
		require.NoError(t, err)
		assert.Equal(t, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", sum)
		assert.Equal(t, int64(3), n)
	})

	t.Run("reports a file that is not there", func(t *testing.T) {
		_, _, err := fileSHA(filepath.Join(t.TempDir(), "missing"))
		assert.Error(t, err)
	})
}

func TestStore_load(t *testing.T) {
	t.Run("a store without an index holds nothing", func(t *testing.T) {
		st, _, _ := newStore(t)
		m, err := st.load()
		require.NoError(t, err)
		assert.Empty(t, m)
	})

	t.Run("replays the commits", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		m, err := st.load()
		require.NoError(t, err)
		require.Contains(t, m, a.ID)
		assert.Equal(t, a.SHA256, m[a.ID].SHA256)
	})

	t.Run("a delete record removes the checkpoint", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.appendJSONL("index.jsonl", record{Op: "delete", ID: a.ID, At: time.Now()}))
		m, err := st.load()
		require.NoError(t, err)
		assert.NotContains(t, m, a.ID)
	})

	t.Run("a torn last line is skipped, as a crash mid-append leaves one", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		f, err := os.OpenFile(st.indexPath(), os.O_APPEND|os.O_WRONLY, 0o644)
		require.NoError(t, err)
		_, err = f.WriteString(`{"op":"commit","checkpoint":{"id":"half`)
		require.NoError(t, err)
		require.NoError(t, f.Close())

		list, err := st.List(ListOptions{})
		require.NoError(t, err)
		require.Len(t, list, 1)
		assert.Equal(t, a.ID, list[0].ID)
	})

	t.Run("a bad line anywhere else is corruption, not something to paper over", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		b, err := os.ReadFile(st.indexPath())
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(st.indexPath(), append([]byte("garbage\n"), b...), 0o644))
		_, err = st.List(ListOptions{})
		assert.ErrorContains(t, err, "is corrupt")
	})

	t.Run("blank lines are ignored", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		b, err := os.ReadFile(st.indexPath())
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(st.indexPath(), append([]byte("\n  \n"), b...), 0o644))
		m, err := st.load()
		require.NoError(t, err)
		assert.Contains(t, m, a.ID)
	})
}

func TestStore_Commit(t *testing.T) {
	t.Run("fills in what the store knows and keeps what the caller gave", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{
			Base: "gemma4", Source: "online", Note: "first",
			Metrics: map[string]float64{"holdout_after": 1.5},
		})
		assert.NotEmpty(t, a.ID)
		assert.False(t, a.Created.IsZero())
		assert.Equal(t, a.ID+".safetensors", a.File)
		assert.NotEmpty(t, a.SHA256)
		assert.Positive(t, a.Bytes)
		assert.Equal(t, 2, a.Rank, "read from the adapter file")
		assert.Equal(t, 4.0, a.Alpha)
		assert.Equal(t, "online", a.Source)
		assert.Equal(t, "first", a.Note)
		assert.Equal(t, 1.5, a.Metrics["holdout_after"])
	})

	t.Run("copies the file instead of moving it", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		src := writeAdapter(t, tmp, "a", 1)
		a := mustCommitFile(t, st, src, Checkpoint{Base: "g"})
		assert.FileExists(t, src)
		assert.FileExists(t, st.Path(a))
	})

	t.Run("the parent is the active checkpoint when the caller names none", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		assert.Empty(t, a.Parent, "the first checkpoint has none")
		require.NoError(t, st.Install(m, a.ID, "initial"))
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		assert.Equal(t, a.ID, b.Parent)
	})

	t.Run("a parent the caller names is kept", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "initial"))
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g", Parent: "elsewhere"})
		assert.Equal(t, "elsewhere", b.Parent)
	})

	t.Run("needs the base model the adapter belongs to", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		_, err := st.Commit(writeAdapter(t, tmp, "c", 3), Checkpoint{})
		assert.ErrorContains(t, err, "needs the Base model")
	})

	t.Run("refuses a file that is not an adapter", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		bad := filepath.Join(tmp, "bad")
		require.NoError(t, os.WriteFile(bad, []byte("not an adapter"), 0o644))
		_, err := st.Commit(bad, Checkpoint{Base: "gemma4"})
		assert.Error(t, err)
	})

	t.Run("refuses an adapter whose pairs do not hold up", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		f := sample()
		delete(f.Tensors, "blk.0.attn_q.lora_B")
		src := filepath.Join(tmp, "half")
		require.NoError(t, Write(src, f))
		_, err := st.Commit(src, Checkpoint{Base: "g"})
		assert.ErrorContains(t, err, "no matching lora_B")
	})

	t.Run("leaves no temporary file behind", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		assert.NoFileExists(t, st.Path(a)+".tmp")
	})

	t.Run("concurrent commits all land", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		var wg sync.WaitGroup
		for i := 0; i < 8; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				_, err := st.Commit(writeAdapter(t, tmp, string(rune('a'+i)), float32(i)), Checkpoint{Base: "g"})
				assert.NoError(t, err)
			}(i)
		}
		wg.Wait()
		list, err := st.List(ListOptions{})
		require.NoError(t, err)
		assert.Len(t, list, 8)
	})
}

func TestCopyFile(t *testing.T) {
	t.Run("copies the bytes", func(t *testing.T) {
		dir := t.TempDir()
		src, dst := filepath.Join(dir, "a"), filepath.Join(dir, "b")
		require.NoError(t, os.WriteFile(src, []byte("hello"), 0o644))
		require.NoError(t, copyFile(src, dst))
		got, err := os.ReadFile(dst)
		require.NoError(t, err)
		assert.Equal(t, []byte("hello"), got)
	})

	t.Run("overwrites what is there", func(t *testing.T) {
		dir := t.TempDir()
		src, dst := filepath.Join(dir, "a"), filepath.Join(dir, "b")
		require.NoError(t, os.WriteFile(src, []byte("new"), 0o644))
		require.NoError(t, os.WriteFile(dst, []byte("much older"), 0o644))
		require.NoError(t, copyFile(src, dst))
		got, err := os.ReadFile(dst)
		require.NoError(t, err)
		assert.Equal(t, []byte("new"), got)
	})

	t.Run("reports a source that is not there", func(t *testing.T) {
		dir := t.TempDir()
		assert.Error(t, copyFile(filepath.Join(dir, "missing"), filepath.Join(dir, "b")))
	})

	t.Run("reports a destination it cannot create", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "a")
		require.NoError(t, os.WriteFile(src, nil, 0o644))
		assert.Error(t, copyFile(src, filepath.Join(dir, "no", "such", "b")))
	})
}

func TestStore_List(t *testing.T) {
	t.Run("returns the checkpoints, newest first", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "gemma4"})
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "gemma4"})
		list, err := st.List(ListOptions{})
		require.NoError(t, err)
		require.Len(t, list, 2)
		assert.Equal(t, b.ID, list[0].ID)
	})

	t.Run("filters by creation time", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		list, err := st.List(ListOptions{Since: b.Created})
		require.NoError(t, err)
		require.Len(t, list, 1)
		assert.Equal(t, b.ID, list[0].ID)
	})

	t.Run("filters by base model", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "gemma4"})
		list, err := st.List(ListOptions{Base: "llama"})
		require.NoError(t, err)
		assert.Empty(t, list)
	})

	t.Run("obeys the limit", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		list, err := st.List(ListOptions{Limit: 1})
		require.NoError(t, err)
		assert.Len(t, list, 1)
	})

	t.Run("an empty store lists nothing", func(t *testing.T) {
		st, _, _ := newStore(t)
		list, err := st.List(ListOptions{})
		require.NoError(t, err)
		assert.Empty(t, list)
	})

	t.Run("reports a corrupt index", func(t *testing.T) {
		st, _, _ := newStore(t)
		require.NoError(t, os.WriteFile(st.indexPath(), []byte("garbage\ngarbage\n"), 0o644))
		_, err := st.List(ListOptions{})
		assert.Error(t, err)
	})
}

func TestStore_Get(t *testing.T) {
	t.Run("returns the checkpoint", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g", Note: "first",
			Metrics: map[string]float64{"holdout_after": 1.5}})
		got, err := st.Get(a.ID)
		require.NoError(t, err)
		assert.Equal(t, "first", got.Note)
		assert.Equal(t, 1.5, got.Metrics["holdout_after"])
	})

	t.Run("reports an id the store does not hold", func(t *testing.T) {
		st, _, _ := newStore(t)
		_, err := st.Get("nope")
		assert.ErrorContains(t, err, `no checkpoint "nope"`)
	})
}

func TestStore_Path(t *testing.T) {
	t.Run("is the adapter file inside the store", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		assert.Equal(t, filepath.Join(st.Dir(), a.File), st.Path(a))
		assert.FileExists(t, st.Path(a))
	})
}

func TestStore_Verify(t *testing.T) {
	t.Run("accepts a file that is as it was stored", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		assert.NoError(t, st.Verify(a))
	})

	t.Run("refuses a file that was changed afterwards", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, os.WriteFile(st.Path(a), []byte("tampered"), 0o644))
		assert.ErrorContains(t, st.Verify(a), "was modified after it was stored")
	})

	t.Run("reports a file that is gone", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, os.Remove(st.Path(a)))
		assert.Error(t, st.Verify(a))
	})
}

func TestStore_Open(t *testing.T) {
	t.Run("reads the adapter of a checkpoint", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		f, c, err := st.Open(a.ID)
		require.NoError(t, err)
		assert.Equal(t, a.ID, c.ID)
		assert.Equal(t, 2, f.Rank())
		assert.Contains(t, f.Tensors, "blk.0.attn_q.lora_A")
	})

	t.Run("reports an id the store does not hold", func(t *testing.T) {
		st, _, _ := newStore(t)
		_, _, err := st.Open("nope")
		assert.Error(t, err)
	})

	t.Run("refuses a checkpoint whose file was changed", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, os.WriteFile(st.Path(a), []byte("tampered"), 0o644))
		_, c, err := st.Open(a.ID)
		assert.ErrorContains(t, err, "was modified")
		assert.Equal(t, a.ID, c.ID, "the checkpoint is still named, so a caller can report it")
	})
}

func TestStore_activeLocked(t *testing.T) {
	t.Run("is the id the ACTIVE file holds", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Activate(a.ID, "x"))
		id, ok := st.activeLocked()
		assert.True(t, ok)
		assert.Equal(t, a.ID, id)
	})

	t.Run("is nothing without an ACTIVE file", func(t *testing.T) {
		st, _, _ := newStore(t)
		_, ok := st.activeLocked()
		assert.False(t, ok)
	})

	t.Run("an empty ACTIVE file names nothing", func(t *testing.T) {
		st, _, _ := newStore(t)
		require.NoError(t, os.WriteFile(filepath.Join(st.Dir(), "ACTIVE"), []byte("\n"), 0o644))
		_, ok := st.activeLocked()
		assert.False(t, ok)
	})
}

func TestStore_Active(t *testing.T) {
	t.Run("is the active checkpoint", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g", Note: "the one"})
		require.NoError(t, st.Activate(a.ID, "x"))
		got, ok := st.Active()
		require.True(t, ok)
		assert.Equal(t, "the one", got.Note)
	})

	t.Run("is nothing while nothing is active", func(t *testing.T) {
		st, _, _ := newStore(t)
		_, ok := st.Active()
		assert.False(t, ok)
	})

	t.Run("is nothing when the active id was pruned away", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Activate(a.ID, "x"))
		require.NoError(t, st.appendJSONL("index.jsonl", record{Op: "delete", ID: a.ID, At: time.Now()}))
		_, ok := st.Active()
		assert.False(t, ok)
	})
}

func TestStore_Activate(t *testing.T) {
	t.Run("marks the checkpoint active and records why", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Activate(a.ID, "because"))
		act, ok := st.Active()
		require.True(t, ok)
		assert.Equal(t, a.ID, act.ID)
		log, err := st.Activations()
		require.NoError(t, err)
		require.Len(t, log, 1)
		assert.Equal(t, "because", log[0].Reason)
		assert.Equal(t, a.ID, log[0].ID)
	})

	t.Run("refuses an id the store does not hold", func(t *testing.T) {
		st, _, _ := newStore(t)
		assert.ErrorContains(t, st.Activate("nope", "x"), `no checkpoint "nope"`)
	})

	t.Run("leaves no temporary file behind", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Activate(a.ID, "x"))
		assert.NoFileExists(t, filepath.Join(st.Dir(), "ACTIVE.tmp"))
	})
}

func TestStore_Deactivate(t *testing.T) {
	t.Run("nothing is active afterwards", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Activate(a.ID, "x"))
		require.NoError(t, st.Deactivate("back to the base model"))
		_, ok := st.Active()
		assert.False(t, ok)
	})

	t.Run("records the reason with an empty id", func(t *testing.T) {
		st, _, _ := newStore(t)
		require.NoError(t, st.Deactivate("why"))
		log, err := st.Activations()
		require.NoError(t, err)
		require.Len(t, log, 1)
		assert.Empty(t, log[0].ID)
		assert.Equal(t, "why", log[0].Reason)
	})

	t.Run("deactivating twice is harmless", func(t *testing.T) {
		st, _, _ := newStore(t)
		require.NoError(t, st.Deactivate("a"))
		assert.NoError(t, st.Deactivate("b"))
	})
}

func TestStore_Activations(t *testing.T) {
	t.Run("is the log, oldest first", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		require.NoError(t, st.Activate(a.ID, "first"))
		require.NoError(t, st.Activate(b.ID, "second"))
		log, err := st.Activations()
		require.NoError(t, err)
		require.Len(t, log, 2)
		assert.Equal(t, "first", log[0].Reason)
		assert.Equal(t, "second", log[1].Reason)
		assert.False(t, log[0].At.IsZero())
	})

	t.Run("a store that never activated anything has no log", func(t *testing.T) {
		st, _, _ := newStore(t)
		log, err := st.Activations()
		require.NoError(t, err)
		assert.Empty(t, log)
	})

	t.Run("skips a line that is not an entry", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Activate(a.ID, "first"))
		f, err := os.OpenFile(filepath.Join(st.Dir(), "activations.jsonl"), os.O_APPEND|os.O_WRONLY, 0o644)
		require.NoError(t, err)
		_, err = f.WriteString("{\"at\":\"half\n")
		require.NoError(t, err)
		require.NoError(t, f.Close())
		log, err := st.Activations()
		require.NoError(t, err)
		assert.Len(t, log, 1)
	})
}

func TestStore_Install(t *testing.T) {
	t.Run("installs the adapter and then records the activation", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "first"))
		assert.Equal(t, a.ID, m.id)
		act, ok := st.Active()
		require.True(t, ok)
		assert.Equal(t, a.ID, act.ID)
	})

	t.Run("an empty id clears the adapter", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "first"))
		require.NoError(t, st.Install(m, "", "base model"))
		assert.Empty(t, m.id)
		assert.Equal(t, []string{"set:" + a.ID, "clear"}, m.calls)
		_, ok := st.Active()
		assert.False(t, ok)
	})

	t.Run("a corrupted adapter never reaches the model", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "ok"))
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		require.NoError(t, os.WriteFile(st.Path(b), []byte("tampered"), 0o644))

		before := len(m.calls)
		assert.Error(t, st.Install(m, b.ID, "should fail"))
		assert.Len(t, m.calls, before, "the model must not be told to install it")
		act, _ := st.Active()
		assert.Equal(t, a.ID, act.ID, "the active pointer stays on the last good checkpoint")
	})

	t.Run("an install the model refuses does not move the active pointer", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "ok"))
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		m.setErr = assert.AnError
		assert.ErrorIs(t, st.Install(m, b.ID, "fails"), assert.AnError)
		act, _ := st.Active()
		assert.Equal(t, a.ID, act.ID)
	})

	t.Run("a clear the model refuses leaves the pointer alone", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "ok"))
		m.clearErr = assert.AnError
		assert.ErrorIs(t, st.Install(m, "", "fails"), assert.AnError)
		act, ok := st.Active()
		require.True(t, ok)
		assert.Equal(t, a.ID, act.ID)
	})
}

func TestStore_Rollback(t *testing.T) {
	t.Run("activates the parent of the active checkpoint", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "first"))
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, b.ID, "second"))

		back, err := st.Rollback(m, "user went back")
		require.NoError(t, err)
		assert.Equal(t, a.ID, back.ID)
		assert.Equal(t, a.ID, m.id, "the running model was switched")
	})

	t.Run("rolling back from the first checkpoint clears the adapter", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "first"))
		got, err := st.Rollback(m, "to the base model")
		require.NoError(t, err)
		assert.Equal(t, Checkpoint{}, got)
		assert.Empty(t, m.id)
		_, ok := st.Active()
		assert.False(t, ok)
	})

	t.Run("refuses when nothing is active", func(t *testing.T) {
		st, _, _ := newStore(t)
		_, err := st.Rollback(&fakeModel{}, "x")
		assert.ErrorContains(t, err, "no active checkpoint")
	})

	t.Run("every step is in the activation log", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "first"))
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, b.ID, "second"))
		_, err := st.Rollback(m, "user went back")
		require.NoError(t, err)
		_, err = st.Rollback(m, "back to the base model")
		require.NoError(t, err)

		log, err := st.Activations()
		require.NoError(t, err)
		require.Len(t, log, 4)
		assert.Equal(t, "user went back", log[2].Reason)
		assert.Empty(t, log[3].ID)
	})
}

func TestStore_Ancestors(t *testing.T) {
	t.Run("is the chain from the parent back to the first checkpoint", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "initial"))
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, b.ID, "learned"))
		c := mustCommit(t, st, tmp, "c", 3, Checkpoint{Base: "g"})
		assert.Equal(t, b.ID, c.Parent)

		anc, err := st.Ancestors(c.ID)
		require.NoError(t, err)
		require.Len(t, anc, 2)
		assert.Equal(t, b.ID, anc[0].ID)
		assert.Equal(t, a.ID, anc[1].ID)
	})

	t.Run("the first checkpoint has none", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		anc, err := st.Ancestors(a.ID)
		require.NoError(t, err)
		assert.Empty(t, anc)
	})

	t.Run("an id the store does not hold has none", func(t *testing.T) {
		st, _, _ := newStore(t)
		anc, err := st.Ancestors("nope")
		require.NoError(t, err)
		assert.Empty(t, anc)
	})

	t.Run("a parent that is gone ends the chain", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		require.NoError(t, st.Install(m, a.ID, "x"))
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		require.NoError(t, st.appendJSONL("index.jsonl", record{Op: "delete", ID: a.ID, At: time.Now()}))
		anc, err := st.Ancestors(b.ID)
		require.NoError(t, err)
		assert.Empty(t, anc)
	})
}

func TestStore_Prune(t *testing.T) {
	t.Run("never removes the active checkpoint or its ancestors", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		for i := 0; i < 6; i++ {
			c := mustCommit(t, st, tmp, string(rune('a'+i)), float32(i), Checkpoint{Base: "g"})
			require.NoError(t, st.Install(m, c.ID, "step"))
		}
		removed, err := st.Prune(PruneOptions{KeepLast: 1})
		require.NoError(t, err)
		assert.Empty(t, removed, "the active checkpoint's ancestors are the rollback path")
	})

	t.Run("removes an old branch the rollback path does not need", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		m := &fakeModel{}
		var ids []string
		for i := 0; i < 6; i++ {
			c := mustCommit(t, st, tmp, string(rune('a'+i)), float32(i), Checkpoint{Base: "g"})
			ids = append(ids, c.ID)
			require.NoError(t, st.Install(m, c.ID, "step"))
		}
		require.NoError(t, st.Activate(ids[0], "branch off"))
		side := mustCommit(t, st, tmp, "side", 9, Checkpoint{Base: "g"})
		require.Equal(t, ids[0], side.Parent)
		require.NoError(t, st.Activate(side.ID, "use side"))

		removed, err := st.Prune(PruneOptions{KeepLast: 1})
		require.NoError(t, err)
		require.NotEmpty(t, removed)
		for _, id := range removed {
			require.NotEqual(t, side.ID, id)
			require.NotEqual(t, ids[0], id, "an ancestor of the active checkpoint")
			_, err := st.Get(id)
			require.Error(t, err)
		}
		_, err = st.Get(side.ID)
		assert.NoError(t, err)
	})

	t.Run("deletes the file of what it removed", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		a := mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		removed, err := st.Prune(PruneOptions{})
		require.NoError(t, err)
		require.Equal(t, []string{a.ID}, removed)
		assert.NoFileExists(t, st.Path(a))
	})

	t.Run("keeps the newest N", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		for i := 0; i < 4; i++ {
			mustCommit(t, st, tmp, string(rune('a'+i)), float32(i), Checkpoint{Base: "g"})
		}
		removed, err := st.Prune(PruneOptions{KeepLast: 2})
		require.NoError(t, err)
		assert.Len(t, removed, 2)
		list, err := st.List(ListOptions{})
		require.NoError(t, err)
		assert.Len(t, list, 2)
	})

	t.Run("keeps everything since a time", func(t *testing.T) {
		st, tmp, _ := newStore(t)
		mustCommit(t, st, tmp, "a", 1, Checkpoint{Base: "g"})
		b := mustCommit(t, st, tmp, "b", 2, Checkpoint{Base: "g"})
		removed, err := st.Prune(PruneOptions{Since: b.Created})
		require.NoError(t, err)
		assert.Len(t, removed, 1)
		_, err = st.Get(b.ID)
		assert.NoError(t, err)
	})

	t.Run("an empty store has nothing to prune", func(t *testing.T) {
		st, _, _ := newStore(t)
		removed, err := st.Prune(PruneOptions{KeepLast: 3})
		require.NoError(t, err)
		assert.Empty(t, removed)
	})
}
