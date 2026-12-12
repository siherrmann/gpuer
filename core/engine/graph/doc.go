// Package graph builds and runs regions of micro-ops: a region is assembled
// through the fluent Graph API, compiled into one command buffer once and
// replayed from a cache keyed by the op sequence, so the same shape never
// compiles twice.
//
// It also plans where the intermediates live — TensorPlanner places them in
// the activation pool and reuses the range of a tensor that is dead,
// WeightPacker packs the weight buffers into one pool — and carries the
// executor seam the platforms implement.
package graph
