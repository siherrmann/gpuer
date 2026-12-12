// Package kvcache owns the device memory of a run: the arena a compiled
// program addresses (activation scratch, KV region, output ring, runtime
// state), the residence plan that decides how many weight layers stay on the
// device, and the stores behind the ones that do not — a cold store mapped
// from a file and a chunked KV pool for a context too long for one buffer.
//
// PlanResidence keeps the first layers resident and streams the rest from the
// ColdStore, the next layer's transfer overlapping the current layer's
// compute. PinnedRows keeps the leading FFN rows of the streamed layers on the
// device as well, so less of each has to move. Both decide only where a
// weight lives: every weight is still multiplied, there is no activation
// sparsity.
//
// PlanWeightChunks and PlanKVChunks split the weight and KV pools into chunks
// below WEIGHT_CHUNK_SAFETY_BYTES, the size above which a device wraps a
// bound buffer's kernel argument offset (2^32 bytes on Apple Silicon).
package kvcache
