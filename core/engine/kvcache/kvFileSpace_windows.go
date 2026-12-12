//go:build windows

package kvcache

import "golang.org/x/sys/windows"

// availableBytes is the free space of the volume holding dir available to
// this user (quotas included).
func availableBytes(dir string) (int64, error) {
	p, err := windows.UTF16PtrFromString(dir)
	if err != nil {
		return 0, err
	}
	var free uint64
	if err := windows.GetDiskFreeSpaceEx(p, &free, nil, nil); err != nil {
		return 0, err
	}
	return int64(free), nil
}
