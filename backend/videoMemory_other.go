//go:build !windows

package backend

// VideoMemoryOfOthers is only needed on Windows: elsewhere the runtimes report the free memory of the card.
func VideoMemoryOfOthers(total int64) int64 { return 0 }
