// Package memhead is the production memory head of the W13 work: TwoScale implements backend.MemoryHead.
//
// One operator, two scales over ONE set of stored places (key = unit, centred head input at a position; value = the token that followed):
//
//	exact scale   sharp kernel exp(kbE (cos - 1)) by brute force over the stored keys (GPU), values = token histogram of the kernel-weighted neighbours (kNN-LM)
//	coarse scale  diffuse kernel exp(kbC (cos - 1)) by positive random features: S[token] = sum phi(k_i) over the places followed by that token, S[0] = sum phi(k_i);
//	              a commutative monoid (sums), retractable, mergeable, constant size per token of the dictionary
//
// and ONE formula (memhead_mix_kernel) combines the model's distribution p with both:
//
//	p'(t) = (c0 p(t) + gE R(t) + gC/n N(t)) / (c0 + gE Ze + gC N0/n),   c0 = kappa / (1 - max p + eps)
//
// R(t), Ze are the exact-scale numerator and mass, N(t), N0 the coarse ones, n the live places. Evidence enters as pseudocounts next to the model's pseudocount c0,
// which grows with the model's certainty: Ze = N0 = 0 leaves the row untouched (bit for bit), max p -> 1 leaves the model (almost) alone. The numbers kbE, kbC, gE, gC,
// kappa, eps are the only parameters (Params); they are learnt online from the result log by the existing gate, never by a mode switch.
//
// Every tensor operation runs on the platform MathEngine (MatMul, Exp, RMSNorm, ... and the three memhead kernels); the host holds only index data (token -> dictionary id,
// tags, key ranges) and the drawn random feature matrix. Package imports: backend only (gpuer/depguard).
package memhead
