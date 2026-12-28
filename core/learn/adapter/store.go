// store.go: keeps the history of low-rank adapters: every accepted training result is
// a checkpoint with a parent, a timestamp, the scores it earned and a human-readable note, and
// one checkpoint at a time is active. A caller can list the last days of checkpoints, show them
// to the user, and make any of them active again, which is how "go back to how it behaved on
// Tuesday" works.
//
// The store is a directory:
//
//	<id>.safetensors     one adapter file per checkpoint (format: lorafile.go)
//	index.jsonl          append-only log of commits and deletions (the source of truth)
//	ACTIVE               the id of the active checkpoint (written atomically)
//	activations.jsonl    append-only log of every activation: when, which, why
//
// Everything is append-only or replace-by-rename, so a crash leaves the store readable and a
// checkpoint file that is half-written is never visible. Files carry a SHA-256 which is checked
// before an adapter is installed, so a corrupted or hand-edited file cannot silently become the
// model's behaviour.

package adapter

import (
	"bufio"
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// Checkpoint describes one stored adapter.
type Checkpoint struct {
	ID      string    `json:"id"`
	Parent  string    `json:"parent,omitempty"` // the checkpoint this was trained on top of ("" for the first)
	Created time.Time `json:"created"`
	Base    string    `json:"base"` // the model the adapter belongs to; an adapter is only valid for it
	Rank    int       `json:"rank"`
	Alpha   float64   `json:"alpha"`
	Source  string    `json:"source,omitempty"` // "online", "manual", "import", ...
	// Note is what a person reads in a list: what this checkpoint was trained from
	// ("approved edit to core/agent/run.go", "imported from a colleague").
	Note    string             `json:"note,omitempty"`
	Metrics map[string]float64 `json:"metrics,omitempty"` // e.g. holdout_before, holdout_after, fresh_before, fresh_after, steps
	File    string             `json:"file"`
	SHA256  string             `json:"sha256"`
	Bytes   int64              `json:"bytes"`
}

// Activation is one entry of the activation log.
type Activation struct {
	At     time.Time `json:"at"`
	ID     string    `json:"id"`
	Reason string    `json:"reason,omitempty"`
}

type record struct {
	Op         string      `json:"op"` // "commit" | "delete"
	Checkpoint *Checkpoint `json:"checkpoint,omitempty"`
	ID         string      `json:"id,omitempty"`
	At         time.Time   `json:"at"`
}

// Store is a directory of checkpoints. It is safe for concurrent use within one process.
type Store struct {
	dir string
	mu  sync.Mutex
	now func() time.Time
}

// Open opens (creating if needed) the store in dir.
func Open(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return nil, err
	}
	return &Store{dir: dir, now: time.Now}, nil
}

// Dir is the store directory.
func (s *Store) Dir() string { return s.dir }

func (s *Store) indexPath() string { return filepath.Join(s.dir, "index.jsonl") }

// appendJSONL adds v as a line of the file. What a crash left of an unfinished line is cut off first, or the new line would
// become part of it.
func (s *Store) appendJSONL(name string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(filepath.Join(s.dir, name), os.O_APPEND|os.O_CREATE|os.O_RDWR, 0o600) // #nosec G304 -- a file of the store or one the caller names
	if err != nil {
		return err
	}
	defer f.Close()
	old, err := io.ReadAll(f)
	if err != nil {
		return err
	}
	end := bytes.LastIndexByte(old, '\n') + 1
	if json.Valid(old[end:]) { // only its line break is missing
		b = append([]byte{'\n'}, b...)
	} else if end < len(old) {
		if err := os.Truncate(f.Name(), int64(end)); err != nil {
			return err
		}
	}
	if _, err := f.Write(append(b, '\n')); err != nil {
		return err
	}
	return f.Sync()
}

func newID(t time.Time) string {
	var r [3]byte
	_, _ = rand.Read(r[:])
	return t.UTC().Format("20060102T150405Z") + "-" + hex.EncodeToString(r[:])
}

func fileSHA(path string) (string, int64, error) {
	f, err := os.Open(path) // #nosec G304 -- a file of the store or one the caller names
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	return hex.EncodeToString(h.Sum(nil)), n, err
}

// load replays the index. Caller holds s.mu. A torn FINAL line (a crash during an append) is
// skipped; a bad line anywhere else is real corruption and an error.
func (s *Store) load() (map[string]Checkpoint, error) {
	f, err := os.Open(s.indexPath())
	if errors.Is(err, os.ErrNotExist) {
		return map[string]Checkpoint{}, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var lines []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		if t := strings.TrimSpace(sc.Text()); t != "" {
			lines = append(lines, t)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	out := map[string]Checkpoint{}
	for i, l := range lines {
		var r record
		if err := json.Unmarshal([]byte(l), &r); err != nil {
			if i == len(lines)-1 {
				break
			}
			return nil, fmt.Errorf("adapters: index.jsonl entry %d is corrupt: %w", i+1, err)
		}
		switch r.Op {
		case "commit":
			if r.Checkpoint != nil {
				out[r.Checkpoint.ID] = *r.Checkpoint
			}
		case "delete":
			delete(out, r.ID)
		}
	}
	return out, nil
}

// Commit stores the adapter file src as a new checkpoint. c supplies Base (required), Source,
// Note and Metrics; ID, Created, File, SHA256 and Bytes are filled in. If c.Parent is empty it
// becomes the currently active checkpoint, so a chain of online updates forms a history.
// Rank and Alpha are read from the file. The file is copied, never moved.
func (s *Store) Commit(src string, c Checkpoint) (Checkpoint, error) {
	if c.Base == "" {
		return Checkpoint{}, fmt.Errorf("adapters: a checkpoint needs the Base model it belongs to")
	}
	af, err := Read(src)
	if err != nil {
		return Checkpoint{}, fmt.Errorf("adapters: %w", err)
	}
	if _, err := af.Pairs(); err != nil {
		return Checkpoint{}, fmt.Errorf("adapters: %w", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	c.ID, c.Created = newID(now), now.UTC()
	c.Rank, c.Alpha = af.Rank(), af.Alpha()
	if c.Parent == "" {
		if act, ok := s.activeLocked(); ok {
			c.Parent = act
		}
	}
	c.File = c.ID + ".safetensors"
	dst := filepath.Join(s.dir, c.File)
	tmp := dst + ".tmp"
	if err := copyFile(src, tmp); err != nil {
		return Checkpoint{}, err
	}
	if err := os.Rename(tmp, dst); err != nil {
		return Checkpoint{}, err
	}
	if c.SHA256, c.Bytes, err = fileSHA(dst); err != nil {
		return Checkpoint{}, err
	}
	if err := s.appendJSONL("index.jsonl", record{Op: "commit", Checkpoint: &c, At: now.UTC()}); err != nil {
		_ = os.Remove(dst)
		return Checkpoint{}, err
	}
	return c, nil
}

func copyFile(src, dst string) error {
	in, err := os.Open(src) // #nosec G304 -- a file of the store or one the caller names
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst) // #nosec G304 -- a file of the store or one the caller names
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		return err
	}
	if err := out.Sync(); err != nil {
		_ = out.Close()
		return err
	}
	return out.Close()
}

// ListOptions filters List.
type ListOptions struct {
	Since time.Time // only checkpoints created at or after this time
	Base  string    // only checkpoints for this model
	Limit int       // at most this many (0 = all)
}

// List returns checkpoints, newest first.
func (s *Store) List(o ListOptions) ([]Checkpoint, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.load()
	if err != nil {
		return nil, err
	}
	var out []Checkpoint
	for _, c := range m {
		if !o.Since.IsZero() && c.Created.Before(o.Since) {
			continue
		}
		if o.Base != "" && c.Base != o.Base {
			continue
		}
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].Created.Equal(out[j].Created) {
			return out[i].Created.After(out[j].Created)
		}
		return out[i].ID > out[j].ID
	})
	if o.Limit > 0 && len(out) > o.Limit {
		out = out[:o.Limit]
	}
	return out, nil
}

// Get returns one checkpoint.
func (s *Store) Get(id string) (Checkpoint, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.load()
	if err != nil {
		return Checkpoint{}, err
	}
	c, ok := m[id]
	if !ok {
		return Checkpoint{}, fmt.Errorf("adapters: no checkpoint %q", id)
	}
	return c, nil
}

// Path is the adapter file of a checkpoint.
func (s *Store) Path(c Checkpoint) string { return filepath.Join(s.dir, c.File) }

// Verify checks that a checkpoint's file still has the recorded SHA-256.
func (s *Store) Verify(c Checkpoint) error {
	sum, _, err := fileSHA(s.Path(c))
	if err != nil {
		return fmt.Errorf("adapters: checkpoint %s: %w", c.ID, err)
	}
	if sum != c.SHA256 {
		return fmt.Errorf("adapters: checkpoint %s was modified after it was stored (sha256 %s, recorded %s)", c.ID, sum[:12], c.SHA256[:12])
	}
	return nil
}

// Open reads and verifies the adapter file of a checkpoint.
func (s *Store) Open(id string) (*File, Checkpoint, error) {
	c, err := s.Get(id)
	if err != nil {
		return nil, Checkpoint{}, err
	}
	if err := s.Verify(c); err != nil {
		return nil, c, err
	}
	f, err := Read(s.Path(c))
	return f, c, err
}

func (s *Store) activeLocked() (string, bool) {
	b, err := os.ReadFile(filepath.Join(s.dir, "ACTIVE"))
	if err != nil {
		return "", false
	}
	id := strings.TrimSpace(string(b))
	return id, id != ""
}

// Active is the active checkpoint, if any.
func (s *Store) Active() (Checkpoint, bool) {
	s.mu.Lock()
	id, ok := s.activeLocked()
	s.mu.Unlock()
	if !ok {
		return Checkpoint{}, false
	}
	c, err := s.Get(id)
	return c, err == nil
}

// Activate marks id as the active checkpoint and records why. It does not touch any running
// model: a caller installs the adapter (see Install) and then calls Activate, or uses Install.
func (s *Store) Activate(id, reason string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.load()
	if err != nil {
		return err
	}
	if _, ok := m[id]; !ok {
		return fmt.Errorf("adapters: no checkpoint %q", id)
	}
	tmp := filepath.Join(s.dir, "ACTIVE.tmp")
	if err := os.WriteFile(tmp, []byte(id+"\n"), 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmp, filepath.Join(s.dir, "ACTIVE")); err != nil {
		return err
	}
	return s.appendJSONL("activations.jsonl", Activation{At: s.now().UTC(), ID: id, Reason: reason})
}

// Deactivate records that no adapter is active (the base model's own behaviour).
func (s *Store) Deactivate(reason string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = os.Remove(filepath.Join(s.dir, "ACTIVE"))
	return s.appendJSONL("activations.jsonl", Activation{At: s.now().UTC(), ID: "", Reason: reason})
}

// Activations returns the activation log, oldest first.
func (s *Store) Activations() ([]Activation, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := os.Open(filepath.Join(s.dir, "activations.jsonl"))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []Activation
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var a Activation
		if json.Unmarshal(sc.Bytes(), &a) == nil {
			out = append(out, a)
		}
	}
	return out, sc.Err()
}

// Installer is what a running model offers: install an adapter or clear it. It is satisfied by
// *llm.ModelRunner, so this package does not depend on the runner.
type Installer interface {
	SetAdapter(f *File, id string) error
	ClearAdapter() error
}

// Install makes checkpoint id the model's behaviour: it verifies the file, installs it, and only
// then records the activation, so a failed install never leaves the store claiming an adapter
// the model is not running. An empty id clears the adapter.
func (s *Store) Install(m Installer, id, reason string) error {
	if id == "" {
		if err := m.ClearAdapter(); err != nil {
			return err
		}
		return s.Deactivate(reason)
	}
	f, _, err := s.Open(id)
	if err != nil {
		return err
	}
	if err := m.SetAdapter(f, id); err != nil {
		return err
	}
	return s.Activate(id, reason)
}

// Rollback activates the parent of the active checkpoint ("one step back"). With no parent the
// adapter is cleared. It returns the checkpoint now active (zero value when cleared).
func (s *Store) Rollback(m Installer, reason string) (Checkpoint, error) {
	cur, ok := s.Active()
	if !ok {
		return Checkpoint{}, fmt.Errorf("adapters: no active checkpoint to roll back from")
	}
	if cur.Parent == "" {
		return Checkpoint{}, s.Install(m, "", reason)
	}
	if err := s.Install(m, cur.Parent, reason); err != nil {
		return Checkpoint{}, err
	}
	return s.Get(cur.Parent)
}

// Ancestors returns the chain from id's parent back to the first checkpoint.
func (s *Store) Ancestors(id string) ([]Checkpoint, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	m, err := s.load()
	if err != nil {
		return nil, err
	}
	var out []Checkpoint
	seen := map[string]bool{id: true}
	for c, ok := m[id]; ok && c.Parent != ""; c, ok = m[c.Parent] {
		if seen[c.Parent] {
			break
		}
		seen[c.Parent] = true
		if p, ok := m[c.Parent]; ok {
			out = append(out, p)
		}
	}
	return out, nil
}

// PruneOptions says what to keep. A checkpoint is kept if ANY rule keeps it.
type PruneOptions struct {
	KeepLast int       // the newest N
	Since    time.Time // everything created at or after this
}

// Prune deletes old checkpoint files. It never deletes the active checkpoint or any of its
// ancestors, because a rollback walks that chain. It returns the ids it removed.
func (s *Store) Prune(o PruneOptions) ([]string, error) {
	all, err := s.List(ListOptions{})
	if err != nil {
		return nil, err
	}
	protected := map[string]bool{}
	if act, ok := s.Active(); ok {
		protected[act.ID] = true
		anc, _ := s.Ancestors(act.ID)
		for _, a := range anc {
			protected[a.ID] = true
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	var removed []string
	for i, c := range all {
		keep := protected[c.ID] || (o.KeepLast > 0 && i < o.KeepLast) || (!o.Since.IsZero() && !c.Created.Before(o.Since))
		if keep {
			continue
		}
		if err := s.appendJSONL("index.jsonl", record{Op: "delete", ID: c.ID, At: s.now().UTC()}); err != nil {
			return removed, err
		}
		_ = os.Remove(filepath.Join(s.dir, c.File))
		removed = append(removed, c.ID)
	}
	return removed, nil
}
