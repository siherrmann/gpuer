package draftindex

import (
	"context"

	"github.com/siherrmann/gpuer/core/spec/tree"
)

// DraftTree is a count-weighted draft tree (see core/spec/tree).
type DraftTree = tree.Tree

// SessionID names one decoding session of one tenant.
type SessionID struct {
	Tenant string
	ID     string
}

// DraftIndex is the interface decoders use.
type DraftIndex interface {
	// Propose returns a draft tree within budget, or nil if nothing matches.
	Propose(ctx context.Context, s SessionID, context []int32, budget int) (*DraftTree, error)
	// Observe appends prompt and generated tokens (hot tier now, cold tier on flush).
	Observe(s SessionID, toks []int32)
	// Feedback reports how many drafted tokens the model accepted; it drives the
	// per-request budget.
	Feedback(s SessionID, proposed, accepted int)
}

// Options configure an Index. The zero value is a RAM-only hot-tier index.
type Options struct {
	// Dir is the persistent index directory. Empty: no persistence; evicted hot
	// tokens are dropped unless MemoryCold is set.
	Dir string
	// MemoryCold keeps cold segments in RAM when Dir is empty (tests, benchmarks).
	MemoryCold bool

	SegmentBytes   int64 // seglog segment size (default 1 GiB)
	Direct         bool  // unbuffered reads for disk segments
	PageCachePages int   // pages of 4 KiB cached for disk segments (default 16384)
	// RAMSegmentTokens: segments up to this many tokens are fully RAM resident
	// (default 8M tokens = 64 MB); a negative value forces every segment to disk.
	RAMSegmentTokens int
	Fanout           int // segments per level before a merge (default 4)

	HotCap     int // tokens kept in a tenant hot tier (default 1<<20)
	SessionCap int // tokens kept in a session hot tier (default 1<<18)

	MinMatch       int     // shortest context suffix worth matching (default 2)
	MaxOccurrences int     // continuations read per query (default 64)
	ContLen        int     // tokens read after an occurrence (default 16)
	DefaultBudget  int     // tree tokens when the caller passes none (default 64)
	ScanLimit      int     // hot-tier chain steps per query (default 512)
	SessionBoost   float32 // weight multiplier of session-hot continuations (default 2)
	Synchronous    bool    // run flushes and merges inline instead of in the background
	// MinChainProb is the estimated acceptance chance below which ProposeChain stops
	// extending a draft (default 0.55).
	MinChainProb float64
}

func (o *Options) fill() {
	if o.SegmentBytes <= 0 {
		o.SegmentBytes = 1 << 30
	}
	if o.PageCachePages <= 0 {
		o.PageCachePages = 16384
	}
	if o.RAMSegmentTokens == 0 {
		o.RAMSegmentTokens = 8 << 20
	}
	if o.Fanout < 2 {
		o.Fanout = 4
	}
	if o.HotCap <= 0 {
		o.HotCap = 1 << 20
	}
	if o.SessionCap <= 0 {
		o.SessionCap = 1 << 18
	}
	if o.MinMatch < 2 {
		o.MinMatch = 2
	}
	if o.MaxOccurrences <= 0 {
		o.MaxOccurrences = 64
	}
	if o.ContLen <= 0 {
		o.ContLen = 16
	}
	if o.DefaultBudget <= 0 {
		o.DefaultBudget = 64
	}
	if o.ScanLimit <= 0 {
		o.ScanLimit = 512
	}
	if o.MinChainProb <= 0 {
		o.MinChainProb = 0.55
	}
	if o.SessionBoost <= 0 {
		o.SessionBoost = 2
	}
}
