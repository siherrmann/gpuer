// Package engine runs micro-op programs on a GPU: VMRunner compiles a program
// of core/engine/program into one command buffer through core/engine/compile, replays it
// through core/engine/graph, and owns the device arena of core/engine/kvcache.
//
// It also holds the eager ops — single dispatches for the paths that are not
// worth compiling — the diffusion schedulers, and the watcher that reads the
// tokens the GPU writes into its output ring while a program is still running.
package engine
