package backend

// RoundSampler is the device-side sampler: it consumes the per-row top-K candidates
// the two-stage top-k left on the device (GPUTopKBatch) and produces the tokens of a
// decode round -- the sampled token, or for speculative verification the accepted
// draft-tree path plus the bonus token -- so the host reads back a few int32 per
// sequence and does no sampling math (penalties, temperature, top-k/top-p/min-p,
// softmax, exact speculative acceptance and residual resampling all run in the
// kernel). Implemented by every platform's MathEngine (sampler_round_kernel in
// platform/{rocm,cuda}/shaders/sampler.*, shaders/sampler.metal, and the Go twin in
// platform/cpu/math/kernels_sampler.go); a platform without it cannot decode.
//
// Randomness is counter based: a uniform is a pure function of (Seed, row key,
// position, draw index), so results are reproducible for a given seed and
// independent of launch order and of how sequences are batched.
type RoundSampler interface {
	SampleRound(ctx DriverContext, a SampleRoundArgs) error
}

// SamplerMaxCandidates is the largest K the sampler kernel handles (one thread per
// candidate), SamplerMaxTile the widest verification tile (1 + draft nodes).
const (
	SamplerMaxCandidates = 256
	SamplerMaxTile       = 64
)

// Layout of one sequence's int32 parameter record (Meta) and of its result record.
const (
	SamplerMetaInts = 16

	SamplerFlagSkip    = 1 // the row is finished or capped: nothing is produced
	SamplerFlagGrammar = 2 // pick the best gathered grammar score (GramScores / GramIdx)

	SamplerMetaFlags   = 0  // flags
	SamplerMetaTopK    = 1  // top-k cut (<= 0: off)
	SamplerMetaHistLen = 2  // valid entries of the sequence's history
	SamplerMetaNodes   = 3  // draft nodes of this round (0 for a plain step)
	SamplerMetaPos     = 4  // position of the round's first token (RNG counter)
	SamplerMetaKey     = 5  // RNG stream key of the sequence (stable across row swaps)
	SamplerMetaTemp    = 8  // float32 bits: temperature (<= 0 means greedy)
	SamplerMetaTopP    = 9  // float32 bits: top-p (<= 0 or >= 1 off)
	SamplerMetaMinP    = 10 // float32 bits: min-p (<= 0 off)
	SamplerMetaRep     = 11 // float32 bits: repetition penalty (<= 1 off)
	SamplerMetaFreq    = 12 // float32 bits: frequency penalty
	SamplerMetaPres    = 13 // float32 bits: presence penalty
)

// SamplerOutStride is the int32 count of one sequence's result record for a tile of
// T slots: [0] accepted draft nodes, [1] emitted token count (0 for a skipped row),
// then T emitted tokens, T accepted node indices (path order) and T per-slot choices
// (greedy: the arg max of each slot; sampling: the emitted tokens, padded).
func SamplerOutStride(T int) int { return 2 + 3*T }

// SampleRoundArgs describes one SampleRound launch.
//
//	Rows      sequences; Tile T slots per sequence; K candidates per slot
//	TopV/TopI [Rows*T x K] float32 / int32, descending (the GPUTopKBatch output)
//	Meta      [Rows x SamplerMetaInts] int32
//	Tree      [Rows x 2*Tile] int32: node tokens, then node parent slots (0 = root; node i is slot i+1)
//	Hist      [Rows x HistCap] int32 generated-token history for the penalties
//	GramScores/GramIdx [Rows x GramWidth] gathered grammar scores / legal ids (any non-nil dummy when unused)
//	Out       [Rows x SamplerOutStride(Tile)] int32 results
//	Seed      stream seed
type SampleRoundArgs struct {
	Rows, Tile, K, HistCap, GramWidth int
	TopV, TopI, Meta, Tree, Hist      DevicePtr
	GramScores, GramIdx, Out          DevicePtr
	Seed                              uint64
}
