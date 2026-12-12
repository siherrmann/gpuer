package chunkstore

// Tier is where a chunk currently lives. A hit promotes it one tier up.
type Tier uint8

const (
	TierNone Tier = iota
	TierGPU       // paged blocks in the device pool (owned by the runner's prefix cache)
	TierHost      // host RAM (pinned when the driver can)
	TierDisk      // NVMe, the seglog
)

func (t Tier) String() string {
	return [...]string{"none", "gpu", "host", "disk"}[t]
}

// ReuseMode selects which kind of chunk Lookup considers.
type ReuseMode uint8

const (
	ModeExact ReuseMode = 1 << iota // exact prefix chunks (bit-exact reuse)
	ModeFree                        // position-independent chunks with seam repair
	ModeBoth  = ModeExact | ModeFree
)

// ChunkKind is KindPrefix or KindFree.
type ChunkKind = uint8

// RopeParams is the rotary embedding of one layer, needed only to shift K of free
// chunks between positions. Style is RopeNeoX (rotate halves) or RopeInterleaved
// (rotate adjacent pairs).
type RopeParams struct {
	Theta     float64
	RotaryDim int // number of leading dims rotated (0 = the whole head)
	Style     RopeStyle
}

// RopeStyle is the pairing convention of the rotation.
type RopeStyle uint8

const (
	RopeNeoX RopeStyle = iota
	RopeInterleaved
	RopeNone
)

// ModelID is everything the store needs to know about the model whose KV it
// handles. FP is part of every key.
type ModelID struct {
	FP   Fingerprint
	Geom *Geometry
	Cost CostModel
	// RopeFor returns layer l's rotary parameters; nil disables free-chunk reuse
	// (exact chunks never need it).
	RopeFor func(layer int) RopeParams
	// Hybrid marks a model with recurrent layers: an exact prefix is only
	// resumable at a chunk that carries a state checkpoint.
	Hybrid bool
}

// Span is a token range [Start, End).
type Span struct{ Start, End int }

// ChunkHit is one stored chunk matched by Lookup.
type ChunkHit struct {
	Key    ChunkKey
	Kind   ChunkKind
	Start  int // first token of the chunk in the QUERY (exact: its position in the sequence)
	Tokens int
	// StoredStart is the position the KV was computed at (exact: Start; free: 0).
	StoredStart int
	Tier        Tier
	Bytes       int64
	HasState    bool
	// Admit is the load-vs-recompute decision for this chunk.
	Admit bool
	entry *Entry
}

// LoadHandle is a layer-pipelined load in flight.
type LoadHandle interface {
	// WaitLayer blocks until layer l's KV has been read and installed into the
	// destination, so the forward pass can start layer l. Call in ascending
	// layer order. It returns the read/verification error, if any.
	WaitLayer(l int) error
	// RepairSet lists the token indices (relative to the loaded span's start)
	// to recompute at layer l: empty for exact chunks and before the selection
	// layer of a free-chunk load.
	RepairSet(l int) []int
	// Wait installs every remaining layer.
	Wait() error
	// Stats of the load so far.
	Result() LoadResult
	// Cancel stops the background reads.
	Cancel()
}

// LoadResult describes a finished (or running) load.
type LoadResult struct {
	Chunks       int
	Tokens       int
	BytesRead    int64 // bytes read from disk
	BytesHost    int64 // bytes served from the host tier
	BytesWritten int64 // bytes installed into the destination
	ReadTime     int64 // nanoseconds of wall time from start to the last read
	WaitTime     int64 // nanoseconds WaitLayer spent blocked on reads
	InstallTime  int64 // nanoseconds spent installing layers into the destination
}

// LoadOpts tune Load.
type LoadOpts struct {
	// FromPos skips installing positions below it for full-attention layers: the
	// destination already holds them (the in-memory prefix cache matched them).
	FromPos int
	// Window is how many layers may be read ahead of the one being installed
	// (0 = 8). Memory in flight is Window x one layer of the span.
	Window int
	// ResumeAt is the position prefill resumes at, which ends the sliding-window
	// ring layers needed window (0 = the end of the last loaded chunk).
	ResumeAt int
}
