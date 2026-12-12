//go:build !windows

package draftindex

import "time"

func now() int64 { return time.Now().UnixNano() }

func since(t0 int64) time.Duration { return time.Duration(time.Now().UnixNano() - t0) }
