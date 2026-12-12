package backend

// activationOps covers pointwise and gated nonlinearities.
type activationOps interface {
	// SwiGLU computes the elementwise gated linear activation: out = Swish(gate) * up.
	SwiGLU(ctx DriverContext, gate, up, out DevicePtr, numElements int) error

	// GeGLU computes the elementwise gated linear activation with GELU: out = GELU(gate) * up.
	GeGLU(ctx DriverContext, gate, up, out DevicePtr, numElements int) error

	// SoftCap applies elementwise soft-capping: out = capVal * tanh(in / capVal).
	SoftCap(ctx DriverContext, in, out DevicePtr, capVal float32, n int) error

	// QuickGELU computes approximation of GELU.
	QuickGELU(ctx DriverContext, in, out DevicePtr, numElements int) error

	// ReLU computes standard Rectified Linear Unit activation: out[i] = max(0, in[i])
	ReLU(ctx DriverContext, in, out DevicePtr, numElements int) error

	// ELU computes the Exponential Linear Unit: out[i] = in[i] for
	// in[i] > 0, alpha*(exp(in[i])-1) otherwise (PyTorch nn.ELU).
	// Mimi's SEANet codec puts one before every decoder convolution.
	ELU(ctx DriverContext, in, out DevicePtr, numElements int, alpha float32) error

	// SiLU computes Sigmoid Linear Unit activation: out[i] = in[i] * sigmoid(in[i])
	SiLU(ctx DriverContext, in, out DevicePtr, numElements int) error

	// GELU computes Gaussian Error Linear Unit activation: out[i] = 0.5 * in[i] * (1 + erf(in[i] / sqrt(2)))
	GELU(ctx DriverContext, in, out DevicePtr, numElements int) error

	// GELUTanh computes Gaussian Error Linear Unit activation with fast Tanh approximation:
	// out[i] = 0.5 * in[i] * (1 + tanh(sqrt(2/pi) * (in[i] + 0.044715 * in[i]^3)))
	GELUTanh(ctx DriverContext, in, out DevicePtr, numElements int) error

	// Sigmoid computes standard sigmoid activation: out[i] = 1 / (1 + exp(-in[i]))
	Sigmoid(ctx DriverContext, in, out DevicePtr, numElements int) error
}
