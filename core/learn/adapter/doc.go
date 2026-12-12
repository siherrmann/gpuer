// Package adapter is the model-free home of low-rank adapter bookkeeping: the adapter file format (safetensors container with lora_A /
// lora_B tensors, lorafile.go), composition of several adapters into one file (compose.go), the checkpoint history with one active
// checkpoint and its append-only logs (store.go), and the manifest sidecar describing what an adapter is for, what it was trained on and
// how it was gated (manifest.go). The trainer produces the files, the model runner applies them, coder and the CLI manage them.
// Installing an adapter into a model goes through the Installer interface, which the model runner implements.
package adapter
