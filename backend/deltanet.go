package backend

// DeltaNetGate selects the activation of the output gate that gated_delta_rule_kernel fuses into its RMSNormGated:
// out = rmsnorm(o) * normWeight * act(z). It reaches the kernel as this value on every platform.
type DeltaNetGate uint32

const (
	// DELTANET_GATE_SILU gates with silu(z), as Qwen3.5 does.
	DELTANET_GATE_SILU DeltaNetGate = 0
	// DELTANET_GATE_SIGMOID gates with sigmoid(z), as Qwen4 does (output_gate_type "sigmoid").
	DELTANET_GATE_SIGMOID DeltaNetGate = 1
)
