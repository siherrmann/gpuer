//go:build !windows

package lsm

import "os"

func syncDirOS(dir string) error {
	f, err := os.Open(dir) // #nosec G304 -- the caller names the file
	if err != nil {
		return err
	}
	err = f.Sync()
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}
