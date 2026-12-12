package draftindex

import (
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// combined asks the index's tiers the way propose does and returns the longest
// match, its occurrence count and the continuations.
func combined(ix *Index, tenantName string, q []uint32) (int, int, []string) {
	ss := &session{hot: NewHot(16)}
	res := ix.lookup(ss, tenantName, q)
	best := 0
	for _, r := range res {
		best = max(best, min(r.MatchLen, sampleKey))
	}
	var conts [][]uint32
	count := 0
	for _, r := range res {
		if best > 0 && min(r.MatchLen, sampleKey) == best {
			count += r.Count
			conts = append(conts, r.Conts...)
		}
	}
	return best, count, sortedConts(conts)
}

// checkAgainst compares the index's combined answer against the brute-force
// oracle over the concatenated corpus.
func checkAgainst(t *testing.T, ix *Index, tenantName string, docs [][]uint32, r *rand.Rand, n int) {
	t.Helper()
	var stream []uint32
	for _, d := range docs {
		stream = append(stream, d...)
		stream = append(stream, Sep)
	}
	for q := 0; q < n; q++ {
		cl := 2 + r.Intn(18)
		d := docs[r.Intn(len(docs))]
		if len(d) <= cl {
			continue
		}
		s := r.Intn(len(d) - cl)
		ctx := append([]uint32(nil), d[s:s+cl]...)
		if r.Intn(4) == 0 {
			ctx[len(ctx)-1] = uint32(r.Intn(40))
		}
		wb, wc, wconts := bruteSeg(stream, ctx, 2, 16)
		gb, gc, gconts := combined(ix, tenantName, ctx)
		require.Equalf(t, wb, gb, "context %v", ctx)
		require.Equalf(t, wc, gc, "context %v", ctx)
		require.Equalf(t, wconts, gconts, "context %v", ctx)
	}
}

// openT opens a disk-backed index with small, test-sized limits.
func openT(t *testing.T, dir string, mut func(*Options)) *Index {
	t.Helper()
	o := Options{Dir: dir, RAMSegmentTokens: -1, Fanout: 3, HotCap: 2000, PageCachePages: 64}
	if mut != nil {
		mut(&o)
	}
	ix, err := Open(o)
	require.NoError(t, err)
	return ix
}

// openMem opens a RAM-only, synchronous index that closes with the test.
func openMem(t *testing.T, mut func(*Options)) *Index {
	t.Helper()
	o := Options{Synchronous: true}
	if mut != nil {
		mut(&o)
	}
	ix, err := Open(o)
	require.NoError(t, err)
	t.Cleanup(func() { _ = ix.Close() })
	return ix
}

func TestOpen(t *testing.T) {
	t.Run("a RAM-only index has no cold tier", func(t *testing.T) {
		ix := openMem(t, nil)
		assert.False(t, ix.hasCold())
		assert.Empty(t, ix.Tenants())
	})

	t.Run("creates the directory of a persistent index", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "new", "index")
		ix := openT(t, dir, nil)
		defer ix.Close()
		assert.DirExists(t, filepath.Join(dir, "data"))
		assert.DirExists(t, filepath.Join(dir, "meta"))
	})

	t.Run("fills in the defaults", func(t *testing.T) {
		ix := openMem(t, nil)
		assert.Equal(t, 64, ix.opts.DefaultBudget)
		assert.Equal(t, 2, ix.opts.MinMatch)
	})

	t.Run("reopens what an earlier run persisted", func(t *testing.T) {
		dir := t.TempDir()
		r := rand.New(rand.NewSource(5))
		docs := corpus(r, 40, 300)
		ix := openT(t, dir, func(o *Options) { o.HotCap = 1 << 20 })
		for i, d := range docs {
			ix.Ingest("acme", i32(d))
			if i%3 == 2 {
				require.NoError(t, ix.Flush())
			}
		}
		require.NoError(t, ix.Flush())
		st := ix.Stats()
		require.Positive(t, st.Merges, "the corpus must exercise the LSM")
		require.Positive(t, st.Segments)
		checkAgainst(t, ix, "acme", docs, r, 300)
		require.NoError(t, ix.Close())

		again := openT(t, dir, func(o *Options) { o.HotCap = 1 << 20 })
		defer again.Close()
		s := again.Stats()
		assert.Zero(t, s.HotTokens, "a reopened index starts cold")
		assert.GreaterOrEqual(t, s.ColdTokens, 40*300)
		assert.Zero(t, s.CorruptSegments)
		checkAgainst(t, again, "acme", docs, r, 300)
		assert.Positive(t, again.Stats().ColdReads, "disk segments read through seglog")
	})

	t.Run("skips a segment whose data is damaged and rewrites the manifest", func(t *testing.T) {
		dir := t.TempDir()
		r := rand.New(rand.NewSource(8))
		docsA, docsB := corpus(r, 6, 300), corpus(r, 6, 300)
		mut := func(o *Options) { o.Fanout = 100; o.RAMSegmentTokens = 1 << 20 }
		ix := openT(t, dir, mut)
		for _, d := range docsA {
			ix.Ingest("a", i32(d))
		}
		require.NoError(t, ix.Flush())
		ix.data().Seal() // the next tenant's segment lands in another data file
		for _, d := range docsB {
			ix.Ingest("b", i32(d))
		}
		require.NoError(t, ix.Flush())
		require.NoError(t, ix.Close())

		files, err := filepath.Glob(filepath.Join(dir, "data", "*.seg"))
		require.NoError(t, err)
		require.GreaterOrEqual(t, len(files), 2)
		damageFile(t, files[0])

		broken := openT(t, dir, mut)
		assert.Positive(t, broken.Stats().CorruptSegments)
		checkAgainst(t, broken, "b", docsB, r, 100) // the undamaged tenant answers exactly
		require.NoError(t, broken.Close())

		healed := openT(t, dir, mut)
		defer healed.Close()
		assert.Zero(t, healed.Stats().CorruptSegments, "the manifest no longer names it")
	})

	t.Run("ignores a torn manifest tail", func(t *testing.T) {
		dir := t.TempDir()
		r := rand.New(rand.NewSource(10))
		docs := corpus(r, 5, 200)
		ix := openT(t, dir, nil)
		for _, d := range docs {
			ix.Ingest("x", i32(d))
		}
		require.NoError(t, ix.Close())

		files, err := filepath.Glob(filepath.Join(dir, "meta", "*.seg"))
		require.NoError(t, err)
		f, err := os.OpenFile(files[len(files)-1], os.O_RDWR|os.O_APPEND, 0)
		require.NoError(t, err)
		_, err = f.Write([]byte("garbage-tail-from-a-crash"))
		require.NoError(t, err)
		require.NoError(t, f.Close())

		again := openT(t, dir, nil)
		defer again.Close()
		checkAgainst(t, again, "x", docs, r, 80)
	})
}

// damageFile flips a byte a third of the way into the file.
func damageFile(t *testing.T, path string) {
	t.Helper()
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	require.NoError(t, err)
	defer f.Close()
	st, err := f.Stat()
	require.NoError(t, err)
	b := make([]byte, 1)
	_, err = f.ReadAt(b, st.Size()/3)
	require.NoError(t, err)
	b[0] ^= 0xff
	_, err = f.WriteAt(b, st.Size()/3)
	require.NoError(t, err)
}

func TestIndex_hasCold(t *testing.T) {
	t.Run("a directory gives a cold tier", func(t *testing.T) {
		ix := openT(t, t.TempDir(), nil)
		defer ix.Close()
		assert.True(t, ix.hasCold())
	})

	t.Run("so does MemoryCold without one", func(t *testing.T) {
		assert.True(t, openMem(t, func(o *Options) { o.MemoryCold = true }).hasCold())
	})

	t.Run("neither means no cold tier", func(t *testing.T) {
		assert.False(t, openMem(t, nil).hasCold())
	})
}

func TestIndex_bgLoop(t *testing.T) {
	t.Run("runs the queued jobs", func(t *testing.T) {
		ix := openT(t, t.TempDir(), nil)
		defer ix.Close()
		done := make(chan struct{}, 3)
		for i := 0; i < 3; i++ {
			ix.submit(func() { done <- struct{}{} })
		}
		ix.Wait()
		assert.Len(t, done, 3)
	})

	t.Run("a synchronous index runs no loop", func(t *testing.T) {
		ix := openMem(t, nil)
		select {
		case <-ix.bgDone:
		default:
			t.Fatal("the background loop should already be done")
		}
	})
}

func TestIndex_submit(t *testing.T) {
	t.Run("a synchronous index runs the job inline", func(t *testing.T) {
		ix := openMem(t, nil)
		ran := false
		ix.submit(func() { ran = true })
		assert.True(t, ran)
	})

	t.Run("an asynchronous index queues it", func(t *testing.T) {
		ix := openT(t, t.TempDir(), nil)
		defer ix.Close()
		done := make(chan struct{})
		ix.submit(func() { close(done) })
		ix.Wait()
		<-done
	})
}

func TestIndex_Wait(t *testing.T) {
	t.Run("returns once the queue has drained", func(t *testing.T) {
		ix := openT(t, t.TempDir(), nil)
		defer ix.Close()
		var n int
		ch := make(chan int, 10)
		for i := 0; i < 10; i++ {
			ix.submit(func() { ch <- 1 })
		}
		ix.Wait()
		close(ch)
		for range ch {
			n++
		}
		assert.Equal(t, 10, n)
	})

	t.Run("a synchronous index has nothing to wait for", func(t *testing.T) {
		assert.NotPanics(t, openMem(t, nil).Wait)
	})
}

func TestIndex_tenant(t *testing.T) {
	t.Run("creates the tenant on first use", func(t *testing.T) {
		ix := openMem(t, nil)
		tn := ix.tenant("a")
		require.NotNil(t, tn)
		assert.Equal(t, "a", tn.name)
		assert.Equal(t, []string{"a"}, ix.Tenants())
	})

	t.Run("gives the same tenant back", func(t *testing.T) {
		ix := openMem(t, nil)
		assert.Same(t, ix.tenant("a"), ix.tenant("a"))
	})
}

func TestIndex_tenantLocked(t *testing.T) {
	t.Run("sizes the hot tier from the options", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.HotCap = 128 })
		assert.Equal(t, 128, ix.tenant("a").hot.cap)
	})

	t.Run("an index with a cold tier spills its evictions", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.MemoryCold = true })
		assert.NotNil(t, ix.tenant("a").hot.onEvict)
	})

	t.Run("without a cold tier the evictions are dropped", func(t *testing.T) {
		assert.Nil(t, openMem(t, nil).tenant("a").hot.onEvict)
	})
}

func TestIndex_spill(t *testing.T) {
	t.Run("turns the tokens into a cold segment", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.MemoryCold = true })
		ix.spill("a", randText(rand.New(rand.NewSource(1)), 300, 20, false))
		ix.Wait()
		assert.Equal(t, 1, ix.Stats().Segments)
	})

	t.Run("merges once a level is full", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.MemoryCold = true; o.Fanout = 2 })
		r := rand.New(rand.NewSource(1))
		for i := 0; i < 4; i++ {
			ix.spill("a", randText(r, 300, 20, false))
		}
		ix.Wait()
		assert.Positive(t, ix.Stats().Merges)
	})

	t.Run("an eviction of the hot tier reaches the cold tier", func(t *testing.T) {
		r := rand.New(rand.NewSource(12))
		ix := openT(t, t.TempDir(), func(o *Options) { o.HotCap = 500; o.RAMSegmentTokens = 1 << 20 })
		defer ix.Close()
		docs := corpus(r, 30, 100)
		for _, d := range docs {
			ix.Ingest("e", i32(d))
		}
		ix.Wait()
		s := ix.Stats()
		require.Positive(t, s.Flushes)
		require.LessOrEqual(t, s.HotTokens, 500)
		for _, d := range docs { // hot and cold together still cover everything
			for k := 0; k < 5; k++ {
				st := r.Intn(len(d) - 8)
				b, _, _ := combined(ix, "e", d[st:st+8])
				require.GreaterOrEqualf(t, b, 6, "tokens lost: matched only %d", b)
			}
		}
	})
}

func TestIndex_session(t *testing.T) {
	ix := openMem(t, func(o *Options) { o.SessionCap = 64; o.DefaultBudget = 32 })
	s := SessionID{"t", "s"}

	t.Run("creates the session with its budget", func(t *testing.T) {
		ss := ix.session(s)
		require.NotNil(t, ss)
		assert.Equal(t, 64, ss.hot.cap)
		assert.Equal(t, 32, ss.ad.budget)
	})

	t.Run("gives the same session back", func(t *testing.T) {
		assert.Same(t, ix.session(s), ix.session(s))
	})

	t.Run("creates the tenant along with it", func(t *testing.T) {
		ix.session(SessionID{"other", "s"})
		assert.Contains(t, ix.Tenants(), "other")
	})
}

func TestIndex_SetLogging(t *testing.T) {
	t.Run("an opted-out tenant keeps nothing of a finished session", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.MemoryCold = true })
		ix.SetLogging("private", false)
		text := []int32{5, 6, 7, 8, 9, 10, 11, 12, 13, 5, 6, 7}
		for _, ten := range []string{"private", "open"} {
			s := SessionID{ten, "s1"}
			ix.Observe(s, text[:9])
			ix.EndSession(s)
		}
		for ten, want := range map[string]bool{"private": false, "open": true} {
			tr, err := ix.Propose(testCtx(), SessionID{ten, "s2"}, text[9:], 8)
			require.NoErrorf(t, err, "tenant %s", ten)
			require.Equalf(t, want, tr.Len() > 0, "tenant %s", ten)
		}
	})

	t.Run("the session itself is usable for an opted-out tenant", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.MemoryCold = true })
		ix.SetLogging("private", false)
		text := []int32{5, 6, 7, 8, 9, 10, 11, 12, 13, 5, 6, 7}
		s := SessionID{"private", "s3"}
		ix.Observe(s, text)
		tr, err := ix.Propose(testCtx(), s, text[9:], 8)
		require.NoError(t, err)
		got := tr.Linear(8)
		require.NotEmpty(t, got)
		assert.Equal(t, int32(8), got[0])
	})

	t.Run("switching logging back on keeps the next session", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.SetLogging("t", false)
		ix.SetLogging("t", true)
		s := SessionID{"t", "s"}
		ix.Observe(s, []int32{1, 2, 3, 4})
		ix.EndSession(s)
		assert.Positive(t, ix.tenant("t").hot.Len())
	})
}

func TestToU32(t *testing.T) {
	t.Run("reinterprets the tokens", func(t *testing.T) {
		assert.Equal(t, []uint32{1, 2, 3}, toU32([]int32{1, 2, 3}))
	})

	t.Run("of nothing is empty", func(t *testing.T) {
		assert.Empty(t, toU32(nil))
	})

	t.Run("a negative token wraps, as the index's token space is unsigned", func(t *testing.T) {
		assert.Equal(t, []uint32{0xffffffff}, toU32([]int32{-1}))
	})
}

func TestIndex_Observe(t *testing.T) {
	t.Run("appends to the session's hot tier", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, []int32{1, 2, 3})
		assert.Equal(t, 3, ix.session(s).hot.Len())
		assert.Equal(t, int64(3), ix.Stats().ObservedTokens)
	})

	t.Run("observing nothing changes nothing", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.Observe(SessionID{"t", "s"}, nil)
		assert.Empty(t, ix.Tenants(), "no session is created either")
	})

	t.Run("does not touch the tenant's tier", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.Observe(SessionID{"t", "s"}, []int32{1, 2, 3})
		assert.Zero(t, ix.tenant("t").hot.Len())
	})
}

func TestIndex_EndSession(t *testing.T) {
	t.Run("folds the session into its tenant and forgets it", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, []int32{1, 2, 3})
		ix.EndSession(s)
		assert.Equal(t, []uint32{1, 2, 3, Sep}, ix.tenant("t").hot.Text())
		assert.Zero(t, ix.Stats().SessionTokens)
	})

	t.Run("a session that was never there is nothing to end", func(t *testing.T) {
		ix := openMem(t, nil)
		assert.NotPanics(t, func() { ix.EndSession(SessionID{"t", "nope"}) })
	})

	t.Run("an empty session adds no separator", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.session(SessionID{"t", "s"})
		ix.EndSession(SessionID{"t", "s"})
		assert.Zero(t, ix.tenant("t").hot.Len())
	})
}

func TestIndex_Ingest(t *testing.T) {
	t.Run("adds the document to the tenant, closed by a separator", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.Ingest("c", []int32{1, 2, 3})
		assert.Equal(t, []uint32{1, 2, 3, Sep}, ix.tenant("c").hot.Text())
		assert.Equal(t, int64(3), ix.Stats().IngestedTokens)
	})

	t.Run("ingesting nothing changes nothing", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.Ingest("c", nil)
		assert.Empty(t, ix.Tenants())
	})

	t.Run("an opted-out tenant still takes a static corpus", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.SetLogging("c", false)
		ix.Ingest("c", []int32{1, 2, 3})
		assert.Positive(t, ix.tenant("c").hot.Len())
	})
}

func TestIndex_IngestFiles(t *testing.T) {
	// A toy tokenizer: one token per word.
	tok := func(s string) ([]int32, error) {
		var out []int32
		w := ""
		for _, c := range s + " " {
			if c == ' ' {
				if w != "" {
					out = append(out, int32(len(w)*1000)+int32(w[0]))
				}
				w = ""
			} else {
				w += string(c)
			}
		}
		return out, nil
	}

	t.Run("ingests every file as one document", func(t *testing.T) {
		dir := t.TempDir()
		f := filepath.Join(dir, "a.txt")
		require.NoError(t, os.WriteFile(f, []byte("alpha beta gamma delta epsilon zeta alpha beta"), 0o644))
		ix := openMem(t, nil)
		n, err := ix.IngestFiles("corp", []string{f}, tok)
		require.NoError(t, err)
		assert.Equal(t, 8, n)

		ctx, err := tok("alpha beta")
		require.NoError(t, err)
		tr, err := ix.Propose(testCtx(), SessionID{"corp", "q"}, ctx, 16)
		require.NoError(t, err)
		got := tr.Linear(8)
		require.NotEmpty(t, got)
		assert.Equal(t, int32(5000+'g'), got[0])
	})

	t.Run("reports a file it cannot read", func(t *testing.T) {
		ix := openMem(t, nil)
		n, err := ix.IngestFiles("corp", []string{filepath.Join(t.TempDir(), "missing")}, tok)
		assert.Error(t, err)
		assert.Zero(t, n)
	})

	t.Run("reports a tokenizer error, naming the file", func(t *testing.T) {
		dir := t.TempDir()
		f := filepath.Join(dir, "a.txt")
		require.NoError(t, os.WriteFile(f, []byte("x"), 0o644))
		ix := openMem(t, nil)
		_, err := ix.IngestFiles("corp", []string{f}, func(string) ([]int32, error) {
			return nil, assert.AnError
		})
		assert.ErrorIs(t, err, assert.AnError)
		assert.ErrorContains(t, err, "a.txt")
	})

	t.Run("no file is nothing to ingest", func(t *testing.T) {
		n, err := openMem(t, nil).IngestFiles("corp", nil, tok)
		require.NoError(t, err)
		assert.Zero(t, n)
	})
}

func TestIndex_Flush(t *testing.T) {
	t.Run("empties the tenant tiers into the cold tier", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.MemoryCold = true })
		ix.Ingest("a", i32(randText(rand.New(rand.NewSource(1)), 300, 20, false)))
		require.NoError(t, ix.Flush())
		s := ix.Stats()
		assert.Zero(t, s.HotTokens)
		assert.Positive(t, s.ColdTokens)
	})

	t.Run("without a cold tier it only waits", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.Ingest("a", []int32{1, 2, 3})
		require.NoError(t, ix.Flush())
		assert.Positive(t, ix.Stats().HotTokens, "the hot tier is all there is")
	})

	t.Run("reports the background errors", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.m.errs.Add(1)
		assert.ErrorContains(t, ix.Flush(), "background errors")
	})
}

func TestIndex_Compact(t *testing.T) {
	t.Run("reclaims the dead space of merged segments", func(t *testing.T) {
		ix := openT(t, t.TempDir(), func(o *Options) {
			o.Fanout = 2
			o.HotCap = 1 << 20
			o.SegmentBytes = 1 << 20
		})
		defer ix.Close()
		r := rand.New(rand.NewSource(3))
		for i := 0; i < 8; i++ {
			ix.Ingest("a", i32(corpus(r, 1, 4000)[0]))
			require.NoError(t, ix.Flush())
		}
		require.Positive(t, ix.Stats().Merges, "a merge must leave dead records behind")
		n, err := ix.Compact()
		require.NoError(t, err)
		assert.Equal(t, int64(n), ix.Stats().Compactions)
	})

	t.Run("a RAM-only index has nothing to compact", func(t *testing.T) {
		n, err := openMem(t, func(o *Options) { o.MemoryCold = true }).Compact()
		require.NoError(t, err)
		assert.Zero(t, n)
	})
}

func TestIndex_Tenants(t *testing.T) {
	t.Run("lists the tenants in order", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.Ingest("b", []int32{1, 2})
		ix.Ingest("a", []int32{1, 2})
		assert.Equal(t, []string{"a", "b"}, ix.Tenants())
	})

	t.Run("names a tenant that only exists in the cold tier", func(t *testing.T) {
		dir := t.TempDir()
		ix := openT(t, dir, func(o *Options) { o.HotCap = 1 << 20 })
		ix.Ingest("acme", i32(randText(rand.New(rand.NewSource(1)), 300, 20, false)))
		require.NoError(t, ix.Flush())
		require.NoError(t, ix.Close())
		again := openT(t, dir, nil)
		defer again.Close()
		assert.Equal(t, []string{"acme"}, again.Tenants())
	})

	t.Run("a fresh index has none", func(t *testing.T) {
		assert.Empty(t, openMem(t, nil).Tenants())
	})
}

func TestIndex_Close(t *testing.T) {
	t.Run("flushes and closes", func(t *testing.T) {
		dir := t.TempDir()
		ix := openT(t, dir, func(o *Options) { o.HotCap = 1 << 20 })
		ix.Ingest("a", i32(randText(rand.New(rand.NewSource(1)), 300, 20, false)))
		require.NoError(t, ix.Close())
		again := openT(t, dir, nil)
		defer again.Close()
		assert.Positive(t, again.Stats().ColdTokens, "Close persisted the hot tier")
	})

	t.Run("closing twice is harmless", func(t *testing.T) {
		ix := openT(t, t.TempDir(), nil)
		require.NoError(t, ix.Close())
		assert.NoError(t, ix.Close())
	})
}

func BenchmarkIndex_Ingest(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	stream := codeLike(r, 1<<20)
	b.SetBytes(int64(len(stream)) * 4)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		ix, err := Open(Options{Dir: b.TempDir(), Synchronous: true, HotCap: 1 << 20})
		if err != nil {
			b.Fatal(err)
		}
		b.StartTimer()
		ix.Ingest("t", i32(stream))
		if err := ix.Flush(); err != nil {
			b.Fatal(err)
		}
		b.StopTimer()
		ix.Close()
		b.StartTimer()
	}
}

// data exposes the data log (tests seal it to force a segment boundary).
func (ix *Index) data() interface{ Seal() } { return ix.st.data }
