package chunkstore

import "github.com/siherrmann/gpuer/core/intconv"

// Content-defined chunking over token IDs.
//
// Free chunks follow natural units the caller supplies (document, file, tool
// spec). Where it gives none, a rolling hash finds the boundaries from the
// content, so an edit invalidates only the chunks around it (as in rsync or
// restic): boundaries depend on the last cdcWindow tokens only, so after an edit
// they re-synchronise within a window and every later chunk keeps its key.

// CDCParams are the chunk size limits in tokens.
type CDCParams struct {
	Target, Min, Max int
}

// DefaultCDC is the spec's 512 / 128 / 2048.
var DefaultCDC = CDCParams{Target: 512, Min: 128, Max: 2048}

// cdcWindow is the number of trailing tokens a boundary decision depends on.
const cdcWindow = 64

func splitmix(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// gear maps a token ID to a 64-bit pseudo-random value.
func gear(t int32) uint64 { return splitmix(uint64(intconv.Wrap[uint32](t)) | 1<<40) }

// ChunkBoundaries splits toks and returns the END offset of every chunk (the
// last one is len(toks)). forced are caller supplied boundaries (offsets into
// toks, e.g. the end of each document); a chunk never spans one. Between forced
// boundaries a chunk is at least p.Min and at most p.Max tokens, except that a
// forced boundary may leave a shorter one, and ends where the rolling hash fires
// (about every p.Target tokens on average) in between.
func ChunkBoundaries(toks []int32, p CDCParams, forced []int) []int {
	if p.Min <= 0 {
		p = DefaultCDC
	}
	if p.Target < p.Min+1 {
		p.Target = p.Min + 1
	}
	if p.Max < p.Target {
		p.Max = p.Target
	}
	n := len(toks)
	if n == 0 {
		return nil
	}
	fi := 0
	nextForced := func(from int) int {
		for fi < len(forced) && forced[fi] <= from {
			fi++
		}
		if fi < len(forced) && forced[fi] < n {
			return forced[fi]
		}
		return n
	}
	// The hash fires with probability 1/mod per position once Min tokens are in.
	mod := intconv.To[uint64](p.Target - p.Min)
	var out []int
	start := 0
	for start < n {
		limit := nextForced(start)
		end := limit
		if limit-start > p.Min {
			// Rolling gear hash over the last cdcWindow tokens, seeded from the
			// window before the minimum length so the decision at position i
			// depends only on toks[i-cdcWindow+1 .. i], never on where the chunk began.
			var h uint64
			lo := start + p.Min - cdcWindow
			if lo < 0 {
				lo = 0
			}
			for i := lo; i < start+p.Min && i < limit; i++ {
				h = h<<1 + gear(toks[i])
			}
			end = limit
			maxEnd := start + p.Max
			if maxEnd < limit {
				end = maxEnd
			}
			for i := start + p.Min; i < end; i++ {
				h = h<<1 + gear(toks[i])
				if (h>>32)%mod == 0 {
					end = i + 1
					break
				}
			}
		}
		out = append(out, end)
		start = end
	}
	return out
}

// Split is ChunkBoundaries as [start,end) spans.
func Split(toks []int32, p CDCParams, forced []int) [][2]int {
	ends := ChunkBoundaries(toks, p, forced)
	spans := make([][2]int, len(ends))
	s := 0
	for i, e := range ends {
		spans[i] = [2]int{s, e}
		s = e
	}
	return spans
}
