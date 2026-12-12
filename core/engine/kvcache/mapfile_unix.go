//go:build !windows

package kvcache

import (
	"os"
	"syscall"
)

const mapAlign = 16 << 10

type fileMapping struct{ f *os.File }

func newFileMapping(f *os.File) (*fileMapping, error) { return &fileMapping{f: f}, nil }

func (m *fileMapping) view(off, size int64) ([]byte, func(), error) {
	b, err := syscall.Mmap(int(m.f.Fd()), off, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, nil, err
	}
	return b, func() { _ = syscall.Munmap(b) }, nil
}

func (m *fileMapping) close() {}
