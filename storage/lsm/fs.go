package lsm

import (
	"errors"
	"io"
	"os"
	"path/filepath"
)

// File is the subset of *os.File the package needs. Write appends at the current offset.
type File interface {
	io.Reader
	io.Writer
	io.ReaderAt
	io.Closer
	// Sync makes the content written so far durable.
	Sync() error
	// Size is the current length in bytes.
	Size() (int64, error)
}

// DirEntry is one entry of ReadDir.
type DirEntry struct {
	Name  string
	IsDir bool
}

// FS is the file-system abstraction of the package. Production code uses OSFS; tests use MemFS (with a crash model that drops
// whatever was not made durable) wrapped in a FaultFS (error injection). Paths are slash- or OS-separated strings; MemFS
// normalises them. Every mutating method is a fault-injection point.
type FS interface {
	MkdirAll(dir string) error
	// Create creates or truncates path for writing (and reading).
	Create(path string) (File, error)
	// CreateExcl creates path for writing and fails with an error satisfying errors.Is(err, fs.ErrExist) if it exists.
	CreateExcl(path string) (File, error)
	// Open opens path read-only.
	Open(path string) (File, error)
	// Rename moves oldp to newp, replacing a file at newp atomically.
	Rename(oldp, newp string) error
	// Remove deletes a file or an empty directory.
	Remove(path string) error
	// RemoveAll deletes path and everything below it (no error if it does not exist).
	RemoveAll(path string) error
	// ReadDir lists a directory, sorted by name.
	ReadDir(dir string) ([]DirEntry, error)
	// SyncFile fsyncs an existing file by name (it may be closed already).
	SyncFile(path string) error
	// SyncDir makes the directory entries of dir (creations, renames, removals) durable. A no-op where the platform has no
	// directory fsync (Windows).
	SyncDir(dir string) error
}

// OSFS is the real file system.
type OSFS struct{}

type osFile struct{ *os.File }

func (f osFile) Size() (int64, error) {
	st, err := f.File.Stat()
	if err != nil {
		return 0, err
	}
	return st.Size(), nil
}

func (OSFS) MkdirAll(dir string) error { return os.MkdirAll(dir, 0o750) }
func (OSFS) Create(path string) (File, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_TRUNC|os.O_RDWR, 0o600) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, err
	}
	return osFile{f}, nil
}
func (OSFS) CreateExcl(path string) (File, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_RDWR, 0o600) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, err
	}
	return osFile{f}, nil
}
func (OSFS) Open(path string) (File, error) {
	f, err := os.Open(path) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, err
	}
	return osFile{f}, nil
}
func (OSFS) Rename(oldp, newp string) error { return os.Rename(oldp, newp) }
func (OSFS) Remove(path string) error       { return os.Remove(path) }
func (OSFS) RemoveAll(path string) error    { return os.RemoveAll(path) }
func (OSFS) ReadDir(dir string) ([]DirEntry, error) {
	es, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	out := make([]DirEntry, len(es))
	for i, e := range es {
		out[i] = DirEntry{e.Name(), e.IsDir()}
	}
	return out, nil // os.ReadDir sorts
}
func (OSFS) SyncFile(path string) error {
	f, err := os.OpenFile(path, os.O_RDWR, 0) // #nosec G304 -- the caller names the file
	if err != nil {
		return err
	}
	err = f.Sync()
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}
func (OSFS) SyncDir(dir string) error { return syncDirOS(dir) }

// ---- helpers ----

func join(elem ...string) string { return filepath.Join(elem...) }

// ReadFile reads a whole file through fsys.
func ReadFile(fsys FS, path string) ([]byte, error) {
	f, err := fsys.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	n, err := f.Size()
	if err != nil {
		return nil, err
	}
	b := make([]byte, n)
	if m, err := f.ReadAt(b, 0); err != nil && !(errors.Is(err, io.EOF) && int64(m) == n) {
		return nil, err
	}
	return b, nil
}

// WriteFileSync writes data to path (truncating), fsyncs and closes it. It does NOT sync the directory entry.
func WriteFileSync(fsys FS, path string, data []byte) error {
	f, err := fsys.Create(path)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}
