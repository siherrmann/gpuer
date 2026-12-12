//go:build darwin || linux

package kvcache

import "syscall"

// availableBytes is the free space of the file system holding dir.
func availableBytes(dir string) (int64, error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return 0, err
	}
	return int64(st.Bavail) * int64(st.Bsize), nil
}
