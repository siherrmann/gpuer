package lsm

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"path"
	"sort"
	"strings"
	"sync"
)

// MemFS is an in-memory FS with a crash model: it keeps, next to the live state, the DURABLE state (what a process kill plus
// power loss would leave behind) and Crash() reverts the live state to it. Durability rules, the usual POSIX ones:
//   - file content is durable after File.Sync / SyncFile (the content at that moment);
//   - a directory entry (creation, removal, rename) is durable after SyncDir of the directory that contains it; a rename
//     between two directories needs both synced;
//   - a file created and synced but whose entry was not synced vanishes; a file whose entry is durable but whose content was
//     never synced keeps its name with empty content.
//
// It is the substrate of the crash tests; it is deliberately strict (a lenient FS would hide missing fsyncs).
type MemFS struct {
	mu   sync.Mutex
	root *memNode
}

type memNode struct {
	dir     bool
	live    map[string]*memNode // dir: live entries
	dur     map[string]*memNode // dir: durable entries
	data    []byte              // file: live content
	durData []byte              // file: durable content
}

// NewMemFS returns an empty MemFS (the root directory exists and is durable).
func NewMemFS() *MemFS {
	return &MemFS{root: &memNode{dir: true, live: map[string]*memNode{}, dur: map[string]*memNode{}}}
}

func split(p string) []string {
	p = strings.ReplaceAll(p, "\\", "/")
	p = path.Clean("/" + p)
	if p == "/" {
		return nil
	}
	return strings.Split(p[1:], "/")
}

func (m *MemFS) walk(parts []string) (*memNode, error) {
	n := m.root
	for _, s := range parts {
		if !n.dir {
			return nil, fs.ErrInvalid
		}
		c, ok := n.live[s]
		if !ok {
			return nil, fs.ErrNotExist
		}
		n = c
	}
	return n, nil
}

func (m *MemFS) parent(p string) (*memNode, string, error) {
	parts := split(p)
	if len(parts) == 0 {
		return nil, "", &fs.PathError{Op: "parent", Path: p, Err: fs.ErrInvalid}
	}
	d, err := m.walk(parts[:len(parts)-1])
	if err != nil {
		return nil, "", &fs.PathError{Op: "parent", Path: p, Err: err}
	}
	if !d.dir {
		return nil, "", &fs.PathError{Op: "parent", Path: p, Err: fs.ErrInvalid}
	}
	return d, parts[len(parts)-1], nil
}

func (m *MemFS) MkdirAll(dir string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	n := m.root
	for _, s := range split(dir) {
		c, ok := n.live[s]
		if !ok {
			c = &memNode{dir: true, live: map[string]*memNode{}, dur: map[string]*memNode{}}
			n.live[s] = c
		} else if !c.dir {
			return &fs.PathError{Op: "mkdir", Path: dir, Err: fs.ErrExist}
		}
		n = c
	}
	return nil
}

type memFile struct {
	m        *MemFS
	n        *memNode
	off      int64
	writable bool
	closed   bool
}

func (m *MemFS) create(p string, excl bool) (File, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	d, name, err := m.parent(p)
	if err != nil {
		return nil, err
	}
	if c, ok := d.live[name]; ok {
		if excl || c.dir {
			return nil, &fs.PathError{Op: "create", Path: p, Err: fs.ErrExist}
		}
		c.data = c.data[:0]
		return &memFile{m: m, n: c, writable: true}, nil
	}
	c := &memNode{}
	d.live[name] = c
	return &memFile{m: m, n: c, writable: true}, nil
}

func (m *MemFS) Create(p string) (File, error)     { return m.create(p, false) }
func (m *MemFS) CreateExcl(p string) (File, error) { return m.create(p, true) }

func (m *MemFS) Open(p string) (File, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, err := m.walk(split(p))
	if err != nil {
		return nil, &fs.PathError{Op: "open", Path: p, Err: err}
	}
	if n.dir {
		return nil, &fs.PathError{Op: "open", Path: p, Err: errors.New("is a directory")}
	}
	return &memFile{m: m, n: n}, nil
}

func (f *memFile) Read(b []byte) (int, error) {
	f.m.mu.Lock()
	defer f.m.mu.Unlock()
	if f.off >= int64(len(f.n.data)) {
		return 0, io.EOF
	}
	n := copy(b, f.n.data[f.off:])
	f.off += int64(n)
	return n, nil
}

func (f *memFile) ReadAt(b []byte, off int64) (int, error) {
	f.m.mu.Lock()
	defer f.m.mu.Unlock()
	if off >= int64(len(f.n.data)) {
		return 0, io.EOF
	}
	n := copy(b, f.n.data[off:])
	if n < len(b) {
		return n, io.EOF
	}
	return n, nil
}

func (f *memFile) Write(b []byte) (int, error) {
	f.m.mu.Lock()
	defer f.m.mu.Unlock()
	if !f.writable {
		return 0, fs.ErrPermission
	}
	end := f.off + int64(len(b))
	for int64(len(f.n.data)) < end {
		f.n.data = append(f.n.data, 0)
	}
	copy(f.n.data[f.off:], b)
	f.off = end
	return len(b), nil
}

func (f *memFile) Sync() error {
	f.m.mu.Lock()
	defer f.m.mu.Unlock()
	f.n.durData = append(f.n.durData[:0], f.n.data...)
	return nil
}

func (f *memFile) Size() (int64, error) {
	f.m.mu.Lock()
	defer f.m.mu.Unlock()
	return int64(len(f.n.data)), nil
}

func (f *memFile) Close() error { f.closed = true; return nil }

func (m *MemFS) Rename(oldp, newp string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	od, on, err := m.parent(oldp)
	if err != nil {
		return err
	}
	n, ok := od.live[on]
	if !ok {
		return &fs.PathError{Op: "rename", Path: oldp, Err: fs.ErrNotExist}
	}
	nd, nn, err := m.parent(newp)
	if err != nil {
		return err
	}
	if t, ok := nd.live[nn]; ok {
		if t.dir && len(t.live) > 0 || t.dir != n.dir {
			return &fs.PathError{Op: "rename", Path: newp, Err: fs.ErrExist}
		}
	}
	delete(od.live, on)
	nd.live[nn] = n
	return nil
}

func (m *MemFS) Remove(p string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	d, name, err := m.parent(p)
	if err != nil {
		return err
	}
	n, ok := d.live[name]
	if !ok {
		return &fs.PathError{Op: "remove", Path: p, Err: fs.ErrNotExist}
	}
	if n.dir && len(n.live) > 0 {
		return &fs.PathError{Op: "remove", Path: p, Err: errors.New("directory not empty")}
	}
	delete(d.live, name)
	return nil
}

func (m *MemFS) RemoveAll(p string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	d, name, err := m.parent(p)
	if err != nil {
		return nil
	}
	delete(d.live, name)
	return nil
}

func (m *MemFS) ReadDir(dir string) ([]DirEntry, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, err := m.walk(split(dir))
	if err != nil {
		return nil, &fs.PathError{Op: "readdir", Path: dir, Err: err}
	}
	if !n.dir {
		return nil, &fs.PathError{Op: "readdir", Path: dir, Err: fs.ErrInvalid}
	}
	out := make([]DirEntry, 0, len(n.live))
	for k, c := range n.live {
		out = append(out, DirEntry{k, c.dir})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

func (m *MemFS) SyncFile(p string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, err := m.walk(split(p))
	if err != nil {
		return &fs.PathError{Op: "sync", Path: p, Err: err}
	}
	if !n.dir {
		n.durData = append(n.durData[:0], n.data...)
	}
	return nil
}

func (m *MemFS) SyncDir(dir string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, err := m.walk(split(dir))
	if err != nil {
		return &fs.PathError{Op: "syncdir", Path: dir, Err: err}
	}
	if !n.dir {
		return &fs.PathError{Op: "syncdir", Path: dir, Err: fs.ErrInvalid}
	}
	n.dur = make(map[string]*memNode, len(n.live))
	for k, c := range n.live {
		n.dur[k] = c
	}
	return nil
}

// Crash reverts the live state to the durable state: unsynced content and unsynced directory entries are lost. Open
// handles of the "dead process" are void.
func (m *MemFS) Crash() {
	m.mu.Lock()
	defer m.mu.Unlock()
	var rec func(n *memNode)
	seen := map[*memNode]bool{}
	rec = func(n *memNode) {
		if seen[n] {
			return
		}
		seen[n] = true
		if !n.dir {
			n.data = append([]byte(nil), n.durData...)
			return
		}
		n.live = make(map[string]*memNode, len(n.dur))
		for k, c := range n.dur {
			n.live[k] = c
		}
		for _, c := range n.live {
			rec(c)
		}
	}
	rec(m.root)
}

// Tree returns every file and directory below dir as sorted "path" (directories end in "/"), for assertions.
func (m *MemFS) Tree(dir string) []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	n, err := m.walk(split(dir))
	if err != nil {
		return nil
	}
	var out []string
	var rec func(prefix string, n *memNode)
	rec = func(prefix string, n *memNode) {
		keys := make([]string, 0, len(n.live))
		for k := range n.live {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			c := n.live[k]
			if c.dir {
				out = append(out, prefix+k+"/")
				rec(prefix+k+"/", c)
			} else {
				out = append(out, prefix+k)
			}
		}
	}
	rec("", n)
	return out
}

// ---------------- fault injection ----------------

// ErrCrash is returned by every operation of a FaultFS after (and including) the injected crash point: the process is
// considered dead. ErrInjected is a single failed operation after which the process carries on.
var (
	ErrCrash    = errors.New("lsm/fault: crash")
	ErrInjected = errors.New("lsm/fault: injected error")
)

// FaultFS wraps an FS, counts its mutating operations (MkdirAll, Create, CreateExcl, Write, File.Sync, Rename, Remove,
// RemoveAll, SyncFile, SyncDir) and injects faults.
type FaultFS struct {
	FS
	mu      sync.Mutex
	n       int
	crashAt int // 1-based index of the operation at which the process "dies" (0 = never)
	torn    bool
	failAt  int   // 1-based index of the operation that fails once with failErr
	failErr error // returned at failAt
	failN   int   // fail this many consecutive operations starting at failAt (>=1)
	only    string
	dead    bool
	kinds   map[string]int
	base    int      // counter value when FailAt was armed (n is relative to it)
	Log     []string // description of every counted op (for debugging a failing crash point)
}

// NewFaultFS wraps fsys.
func NewFaultFS(fsys FS) *FaultFS { return &FaultFS{FS: fsys, kinds: map[string]int{}} }

// CrashAt arms a crash at the n-th counted operation (it and all later operations fail with ErrCrash and are NOT applied).
// With torn, a crash on a Write first writes the first half of the buffer (a torn write).
func (f *FaultFS) CrashAt(n int, torn bool) {
	f.mu.Lock()
	f.crashAt, f.torn = n, torn
	f.mu.Unlock()
}

// FailAt makes `count` consecutive counted operations starting with the n-th (1-based, counted from now) fail with err (they are not applied), then
// the file system works again. If only is non-empty, only operations whose kind equals only ("rename", "write", ...) are
// counted for this purpose.
func (f *FaultFS) FailAt(n, count int, err error, only string) {
	f.mu.Lock()
	f.failAt, f.failN, f.failErr, f.only = n, count, err, only
	f.base = f.n
	if only != "" {
		f.base = f.kinds[only]
	}
	f.mu.Unlock()
}

// Ops is the number of counted operations so far.
func (f *FaultFS) Ops() int { f.mu.Lock(); defer f.mu.Unlock(); return f.n }

// Dead reports whether the crash point was reached.
func (f *FaultFS) Dead() bool { f.mu.Lock(); defer f.mu.Unlock(); return f.dead }

// op counts one mutating operation and returns the fault to inject, if any (and whether to tear a write).
func (f *FaultFS) op(kind, p string) (err error, torn bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.dead {
		return ErrCrash, false
	}
	f.n++
	f.Log = append(f.Log, fmt.Sprintf("%d %s %s", f.n, kind, p))
	if f.crashAt > 0 && f.n >= f.crashAt {
		f.dead = true
		return ErrCrash, f.torn && kind == "write"
	}
	f.kinds[kind]++
	if f.failAt > 0 && (f.only == "" || f.only == kind) {
		idx := f.n
		if f.only != "" {
			idx = f.kinds[kind]
		}
		if idx-f.base >= f.failAt && idx-f.base < f.failAt+f.failN {
			return f.failErr, false
		}
	}
	return nil, false
}

func (f *FaultFS) read() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.dead {
		return ErrCrash
	}
	return nil
}

func (f *FaultFS) MkdirAll(d string) error {
	if err, _ := f.op("mkdir", d); err != nil {
		return err
	}
	return f.FS.MkdirAll(d)
}
func (f *FaultFS) Create(p string) (File, error) {
	if err, _ := f.op("create", p); err != nil {
		return nil, err
	}
	g, err := f.FS.Create(p)
	if err != nil {
		return nil, err
	}
	return &faultFile{File: g, f: f, p: p}, nil
}
func (f *FaultFS) CreateExcl(p string) (File, error) {
	if err, _ := f.op("create", p); err != nil {
		return nil, err
	}
	g, err := f.FS.CreateExcl(p)
	if err != nil {
		return nil, err
	}
	return &faultFile{File: g, f: f, p: p}, nil
}
func (f *FaultFS) Open(p string) (File, error) {
	if err := f.read(); err != nil {
		return nil, err
	}
	g, err := f.FS.Open(p)
	if err != nil {
		return nil, err
	}
	return &faultFile{File: g, f: f, p: p}, nil
}
func (f *FaultFS) Rename(a, b string) error {
	if err, _ := f.op("rename", a+" -> "+b); err != nil {
		return err
	}
	return f.FS.Rename(a, b)
}
func (f *FaultFS) Remove(p string) error {
	if err, _ := f.op("remove", p); err != nil {
		return err
	}
	return f.FS.Remove(p)
}
func (f *FaultFS) RemoveAll(p string) error {
	if err, _ := f.op("remove", p); err != nil {
		return err
	}
	return f.FS.RemoveAll(p)
}
func (f *FaultFS) ReadDir(d string) ([]DirEntry, error) {
	if err := f.read(); err != nil {
		return nil, err
	}
	return f.FS.ReadDir(d)
}
func (f *FaultFS) SyncFile(p string) error {
	if err, _ := f.op("sync", p); err != nil {
		return err
	}
	return f.FS.SyncFile(p)
}
func (f *FaultFS) SyncDir(d string) error {
	if err, _ := f.op("syncdir", d); err != nil {
		return err
	}
	return f.FS.SyncDir(d)
}

type faultFile struct {
	File
	f *FaultFS
	p string
}

func (g *faultFile) Write(b []byte) (int, error) {
	err, torn := g.f.op("write", g.p)
	if err != nil {
		if torn && len(b) > 1 {
			_, _ = g.File.Write(b[:len(b)/2])
		}
		return 0, err
	}
	return g.File.Write(b)
}

func (g *faultFile) Sync() error {
	if err, _ := g.f.op("sync", g.p); err != nil {
		return err
	}
	return g.File.Sync()
}

func (g *faultFile) ReadAt(b []byte, off int64) (int, error) {
	if err := g.f.read(); err != nil {
		return 0, err
	}
	return g.File.ReadAt(b, off)
}
