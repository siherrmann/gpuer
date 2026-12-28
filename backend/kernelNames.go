package backend

// Every kernel of every platform, one constant each. A name is <op>[_<variant>...][_<format>]_kernel: the op
// first, variants (batched, grouped, wmma, wave, sink, relb, h<N>, d<N>, training passes fwd/bwd/dw/dx) after it,
// the weight, KV or activation format (f32, f16, bf16, q4_0, q4_1, q8_0, q4_K, q5_K, q6_K, pq2_0, t3_2, p5_1) last. CUDA and
// ROCm add an _icb twin of a kernel whose scalars core/engine/compile binds as device pointers; that twin is an
// entry point of those two platforms, never a name here.
const (
	// KERNEL_ACTIVATION_BWD activation backward: dx = dy * act'(x).
	KERNEL_ACTIVATION_BWD KernelName = "activation_bwd_kernel"
	// KERNEL_ACTIVATION_FWD activation forward: y = act(x).
	KERNEL_ACTIVATION_FWD KernelName = "activation_fwd_kernel"
	// KERNEL_ADAMW_STEP decoupled-weight-decay Adam step: w -= lr * (mhat / (sqrt(vhat) + eps) + wd * w), moments
	// kept in fp32.
	KERNEL_ADAMW_STEP KernelName = "adamw_step_kernel"
	// KERNEL_ADD_AND_SCALE C = (A + B) * scale (eager launch); see mg_add_and_scale_op.
	KERNEL_ADD_AND_SCALE KernelName = "add_and_scale_kernel"
	// KERNEL_ADD element-wise sum C = A + B (any 1D grid, grid-stride).
	KERNEL_ADD KernelName = "add_kernel"
	// KERNEL_ADD_RMSNORM fused add-then-norm per row (eager launch): hidden = addA + addScale * addB (persisted),
	// out = normed(hidden) * gamma. Unlike rmsnorm_add_kernel the norm sees the post-add values.
	KERNEL_ADD_RMSNORM KernelName = "add_rmsnorm_kernel"
	// KERNEL_ADD_SCALED scaled add out = inA + inB * scaleB (any 1D grid, grid-stride); out may alias inA, which
	// makes it the in-place accumulation dst += alpha * src.
	KERNEL_ADD_SCALED KernelName = "add_scaled_kernel"
	// KERNEL_ATTN_BLOCK_MASS fp32 K cache. Arguments and launch as mg_attn_block_mass.
	KERNEL_ATTN_BLOCK_MASS KernelName = "attn_block_mass_kernel"
	// KERNEL_ATTN_BLOCK_MASS_Q4_1 Q4_1 K cache (24-byte blocks: fp32 d, fp32 min, 16 bytes of nibbles). Arguments
	// and launch as mg_attn_block_mass.
	KERNEL_ATTN_BLOCK_MASS_Q4_1 KernelName = "attn_block_mass_q4_1_kernel"
	// KERNEL_ATTN_BLOCK_MASS_Q8_0 Q8_0 K cache (36-byte blocks: fp32 scale + 32 int8). Arguments and launch as
	// mg_attn_block_mass.
	KERNEL_ATTN_BLOCK_MASS_Q8_0 KernelName = "attn_block_mass_q8_0_kernel"
	// KERNEL_ATTN_BWD_DELTA attention backward row term Di = sum_c dO[i,h,c] * O[i,h,c] per (row, head); the
	// backward recomputes probabilities as exp(score - lse) and needs Di.
	KERNEL_ATTN_BWD_DELTA KernelName = "attn_bwd_delta_kernel"
	// KERNEL_ATTN_CHUNK_DS softmax backward of one chunk, in place on dP: dS = P * (dP - Di) * (cap ? 1 -
	// (score/cap)^2 : 1) * scale.
	KERNEL_ATTN_CHUNK_DS KernelName = "attn_chunk_ds_kernel"
	// KERNEL_ATTN_CHUNK_SOFTMAX softmax of one chunk of score rows: P = softmax(score) over the visible keys (mode
	// 0, also writes lse) or P = exp(score - lse) from a saved lse (mode 1, backward recomputation).
	KERNEL_ATTN_CHUNK_SOFTMAX KernelName = "attn_chunk_softmax_kernel"
	// KERNEL_ATTN_SINK_FIX learned attention sink (one logit per head in the softmax denominator, no value): run
	// after attn_chunk_softmax_kernel mode 0 to fold it in, lse' = logaddexp(lse, sink[h]) and P *= exp(lse - lse').
	KERNEL_ATTN_SINK_FIX KernelName = "attn_sink_fix_kernel"
	// KERNEL_BATCHNORM1D inference BatchNorm1d (eager launch).
	KERNEL_BATCHNORM1D KernelName = "batchnorm1d_kernel"
	// KERNEL_BIAS_ADD adds a per-column bias to a row-major matrix (eager launch).
	KERNEL_BIAS_ADD KernelName = "bias_add_kernel"
	// KERNEL_BIAS_ADD_NCHW adds a per-channel bias to an NCHW tensor (eager launch).
	KERNEL_BIAS_ADD_NCHW KernelName = "bias_add_nchw_kernel"
	// KERNEL_BIAS_ADD_ROWS broadcast bias add in place: y[r, c] += b[c].
	KERNEL_BIAS_ADD_ROWS KernelName = "bias_add_rows_kernel"
	// KERNEL_CACHED_SELF_ATTENTION_BATCHED_DEV state-block variant of cached_self_attention_batched_kernel: the
	// first query position is state[0], so a compiled program serves every step.
	KERNEL_CACHED_SELF_ATTENTION_BATCHED_DEV KernelName = "cached_self_attention_batched_dev_kernel"
	// KERNEL_CACHED_SELF_ATTENTION_BATCHED cached_self_attention for several query rows at once: row r sits at
	// absolute position queryStart + r and attends keys [windowStart(r), queryStart + r] (causal with an offset, as
	// a prefill after a prefilled cache needs).
	KERNEL_CACHED_SELF_ATTENTION_BATCHED KernelName = "cached_self_attention_batched_kernel"
	// KERNEL_CACHED_SELF_ATTENTION_DEV state-block variant of cached_self_attention_kernel (backend/mathState.go):
	// the position comes from state[0], so a compiled program serves every decode step.
	KERNEL_CACHED_SELF_ATTENTION_DEV KernelName = "cached_self_attention_dev_kernel"
	// KERNEL_CACHED_SELF_ATTENTION single-query attention against a capacity-strided position-major KV cache (eager
	// launch); see mg_cached_self_attention.
	KERNEL_CACHED_SELF_ATTENTION KernelName = "cached_self_attention_kernel"
	// KERNEL_CAST_F32_BF16_2D 2-D f32 to bf16 conversion into a compact buffer, used instead of the flat pass when
	// source rows are much longer than the used columns: dst[z*sD + r*ldd + c] = bf16(src[z*sS + r*ld + c]) for r <
	// rows, c < cols.
	KERNEL_CAST_F32_BF16_2D KernelName = "cast_f32_bf16_2d_kernel"
	// KERNEL_CAST_F32_BF16 converts f32 to bf16 once so the second-generation GEMM multiplies operands that are
	// already bf16 in global memory: dst[i] = bf16(src[i]) (flat, same indexing). Each thread converts 4 elements.
	KERNEL_CAST_F32_BF16 KernelName = "cast_f32_bf16_kernel"
	// KERNEL_CAST_F32_BF16_MUL scaled f32 to bf16 conversion: dst[i] = bf16(mul * src[i]).
	KERNEL_CAST_F32_BF16_MUL KernelName = "cast_f32_bf16_mul_kernel"
	// KERNEL_CAST_F32_BF16_P3 precise operand packing: x.w with ~16 mantissa bits is xh.wh + xl.wh + xh.wl (h =
	// bf16(x), l = bf16(x - h)), one GEMM over a K three times longer, [Xh | Xl | Xh] .
	KERNEL_CAST_F32_BF16_P3 KernelName = "cast_f32_bf16_p3_kernel"
	// KERNEL_CAST_F32_F16_DEVICE_SCALE casts f32 to f16 with saturation, scaled by a multiplier read from device
	// memory (null: 1), for the trainer's flash attention, whose scale the GPU computes.
	KERNEL_CAST_F32_F16_DEVICE_SCALE KernelName = "cast_f32_f16_device_scale_kernel"
	// KERNEL_CAST_F32_F16 casts f32 to f16 with saturation and a scale, out[i] = f16(in[i] * scale) (any 1D grid,
	// grid-stride); CastToAct and, with scale 1, ConvertF32ToF16.
	KERNEL_CAST_F32_F16 KernelName = "cast_f32_f16_kernel"
	// KERNEL_CAUSAL_CONV1D_BWD_DW depthwise causal conv weight gradient: dw[c,k] += sum_t dpre[t,c] * x[t-(K-1)+k,
	// c] (accumulates into dw).
	KERNEL_CAUSAL_CONV1D_BWD_DW KernelName = "causal_conv1d_bwd_dw_kernel"
	// KERNEL_CAUSAL_CONV1D_BWD_DX depthwise causal conv backward w.r.t. x: dx[t',c] = sum_k w[c,k] *
	// dpre[t'+(K-1)-k, c], dpre = dy * act'(pre).
	KERNEL_CAUSAL_CONV1D_BWD_DX KernelName = "causal_conv1d_bwd_dx_kernel"
	// KERNEL_CAUSAL_CONV1D_FWD depthwise causal conv forward (training starts from an empty conv history): y =
	// act(pre), act = MGT_ACT_* kind or -1 for none.
	KERNEL_CAUSAL_CONV1D_FWD KernelName = "causal_conv1d_fwd_kernel"
	// KERNEL_CAUSAL_CONV1D_SILU causal depthwise conv1d + SiLU (eager launch); history is read only here,
	// causal_conv1d_update_history_kernel updates it in a separate pass.
	KERNEL_CAUSAL_CONV1D_SILU KernelName = "causal_conv1d_silu_kernel"
	// KERNEL_CAUSAL_CONV1D_UPDATE_HISTORY conv history update (eager launch).
	KERNEL_CAUSAL_CONV1D_UPDATE_HISTORY KernelName = "causal_conv1d_update_history_kernel"
	// KERNEL_CE_ROWS fused LM-head loss: optional softcap, log-softmax cross-entropy against a target id and the
	// gradient w.r.t.
	KERNEL_CE_ROWS KernelName = "ce_rows_kernel"
	// KERNEL_CFG_GUIDANCE classifier-free guidance mix (eager launch).
	KERNEL_CFG_GUIDANCE KernelName = "cfg_guidance_kernel"
	// KERNEL_CFG_RESCALE guidance rescale (eager launch).
	KERNEL_CFG_RESCALE KernelName = "cfg_rescale_kernel"
	// KERNEL_CLAMPED_SQUARE_RELU squared positive part of every value behind a soft bound: x = max(cap * tanh(x / cap),
	// 0)^2, in place.
	KERNEL_CLAMPED_SQUARE_RELU KernelName = "clamped_square_relu_kernel"
	// KERNEL_CLAMP clamps each element to [minVal, maxVal] (eager launch).
	KERNEL_CLAMP KernelName = "clamp_kernel"
	// KERNEL_COLSUM_ACC bias gradient: g[c] += sum_r dy[r, c] (accumulates into g).
	KERNEL_COLSUM_ACC KernelName = "colsum_acc_kernel"
	// KERNEL_CONCAT_DUAL_EMB dual-embedding concatenation (eager launch).
	KERNEL_CONCAT_DUAL_EMB KernelName = "concat_dual_emb_kernel"
	// KERNEL_CONCAT concatenation along the inner dimension (eager launch).
	KERNEL_CONCAT KernelName = "concat_kernel"
	// KERNEL_CONV1D 1D convolution (eager launch).
	KERNEL_CONV1D KernelName = "conv1d_kernel"
	// KERNEL_CONV2D 2D convolution (eager launch).
	KERNEL_CONV2D KernelName = "conv2d_kernel"
	// KERNEL_CONV2D_WMMA ICB twin of mg_conv2d_wmma. core/engine/compile binds every argument as a device pointer,
	// so scalars are const T* p<Name>; a no-op on non-gfx12 targets.
	KERNEL_CONV2D_WMMA KernelName = "conv2d_wmma_kernel"
	// KERNEL_CONV_TRANSPOSE1D 1D transposed convolution (eager launch).
	KERNEL_CONV_TRANSPOSE1D KernelName = "conv_transpose1d_kernel"
	// KERNEL_CONV_TRANSPOSE2D 2D transposed convolution (eager launch).
	KERNEL_CONV_TRANSPOSE2D KernelName = "conv_transpose2d_kernel"
	// KERNEL_COPY_COLS places a column block into a wider matrix: dst[r, dstOff + c] = src[r, c].
	KERNEL_COPY_COLS KernelName = "copy_cols_kernel"
	// KERNEL_CROSS_ATTENTION cross attention over head-major tensors (eager launch); see mg_cross_attention.
	KERNEL_CROSS_ATTENTION KernelName = "cross_attention_kernel"
	// KERNEL_DEINTERLEAVE_HALVES splits a doubled-width per-head projection into two buffers (eager launch).
	KERNEL_DEINTERLEAVE_HALVES KernelName = "deinterleave_halves_kernel"
	// KERNEL_DEINTERLEAVE_QKV interleaved-QKV to planar-QKV reshape (eager launch).
	KERNEL_DEINTERLEAVE_QKV KernelName = "deinterleave_qkv_kernel"
	// KERNEL_DELTA_PRODUCT gated delta product: a recurrent state [128 keys, 64 values] per head that decays once and
	// takes several delta-rule updates per token before the query reads it.
	KERNEL_DELTA_PRODUCT KernelName = "delta_product_kernel"
	// KERNEL_DELTA_RULE_BWD_D128 delta-rule recurrence backward from the checkpoints for head dim 128 (training).
	KERNEL_DELTA_RULE_BWD_D128 KernelName = "delta_rule_bwd_d128_kernel"
	// KERNEL_DELTA_RULE_BWD_D64 delta-rule recurrence backward from the checkpoints for head dim 64 (training).
	KERNEL_DELTA_RULE_BWD_D64 KernelName = "delta_rule_bwd_d64_kernel"
	// KERNEL_DELTA_RULE_BWD_WAVE_D128 delta-rule recurrence backward from the checkpoints for head dim 128
	// (training); one wave per column pair, ROCm only.
	KERNEL_DELTA_RULE_BWD_WAVE_D128 KernelName = "delta_rule_bwd_wave_d128_kernel"
	// KERNEL_DELTA_RULE_FWD_D128 delta-rule recurrence forward, checkpointing the state for head dim 128 (training).
	KERNEL_DELTA_RULE_FWD_D128 KernelName = "delta_rule_fwd_d128_kernel"
	// KERNEL_DELTA_RULE_FWD_D64 delta-rule recurrence forward, checkpointing the state for head dim 64 (training).
	KERNEL_DELTA_RULE_FWD_D64 KernelName = "delta_rule_fwd_d64_kernel"
	// KERNEL_DELTA_RULE_FWD_WAVE_D128 delta-rule recurrence forward, checkpointing the state for head dim 128
	// (training); one wave per column pair, ROCm only.
	KERNEL_DELTA_RULE_FWD_WAVE_D128 KernelName = "delta_rule_fwd_wave_d128_kernel"
	// KERNEL_DELTA_RULE_REDUCE_HEADS sums the per-value-head dq/dk onto the shared key heads, in value-head order:
	// dq[t,kh,c] = sum over vh = kh, kh + NK, ... of dqh[vh,t,c] (same for dk).
	KERNEL_DELTA_RULE_REDUCE_HEADS KernelName = "delta_rule_reduce_heads_kernel"
	// KERNEL_DEPTHWISE_CONV2D depthwise 2D convolution (eager launch).
	KERNEL_DEPTHWISE_CONV2D KernelName = "depthwise_conv2d_kernel"
	// KERNEL_DEQUANTIZE dequantises a tensor to f32 (eager launch); quantType is the backend.QuantType value on
	// every platform, K-quants included.
	KERNEL_DEQUANTIZE KernelName = "dequantize_kernel"
	// KERNEL_DEQUANTIZE_TO_BF16 one-pass dequantisation straight to bf16 (no f32 intermediate): element e of the
	// row-major [n / cols, cols] weight goes to out[(e / cols) * ldd + e % cols] (ldd >= cols leaves room for
	// padding or appended columns).
	KERNEL_DEQUANTIZE_TO_BF16 KernelName = "dequantize_to_bf16_kernel"
	// KERNEL_DFT_BASIS windowed DFT basis: cosB[k][n] = win[n] cos(2 pi ((k n) mod fft) / fft), sinB likewise with
	// sin.
	KERNEL_DFT_BASIS KernelName = "dft_basis_kernel"
	// KERNEL_ELU ELU over n floats (eager launch).
	KERNEL_ELU KernelName = "elu_kernel"
	// KERNEL_EMBEDDING_LOOKUP_BATCHED batched embedding lookup (eager launch); see mg_batch_embedding_lookup_op.
	KERNEL_EMBEDDING_LOOKUP_BATCHED KernelName = "embedding_lookup_batched_kernel"
	// KERNEL_EMBEDDING_LOOKUP embedding lookup of a host-supplied token id (eager launch); see
	// mg_quantized_embedding_lookup_op.
	KERNEL_EMBEDDING_LOOKUP KernelName = "embedding_lookup_kernel"
	// KERNEL_EMBEDDING_LOOKUP_SCALED (the portable attention is defined by the ROCm library only: see
	// ActVarlenAttnPortableROCm).
	KERNEL_EMBEDDING_LOOKUP_SCALED KernelName = "embedding_lookup_scaled_kernel"
	// KERNEL_EULER_SCHEDULE euler schedule tables (eager launch).
	KERNEL_EULER_SCHEDULE KernelName = "euler_schedule_kernel"
	// KERNEL_EULER_STEP euler scheduler step (eager launch).
	KERNEL_EULER_STEP KernelName = "euler_step_kernel"
	// KERNEL_EXP element-wise exponential (eager launch).
	KERNEL_EXP KernelName = "exp_kernel"
	// KERNEL_FILL fills a buffer with a constant: x[i] = value.
	KERNEL_FILL KernelName = "fill_kernel"
	// KERNEL_FIRST_IN_SET grammar selection: per row, the best-ranked candidate that is a member of the row's sorted
	// token set, else -1.
	KERNEL_FIRST_IN_SET KernelName = "first_in_set_kernel"
	// KERNEL_FLASH_ABSMAX maximum of |x| into stats[0] as f32 bits (non-negative floats order like their bit
	// patterns, so an integer atomic max is exact and order independent); stats[0] must be zeroed beforehand.
	KERNEL_FLASH_ABSMAX KernelName = "flash_absmax_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DK_H256 flash attention backward, the DK pass, for head width 256 (training).
	KERNEL_FLASH_ATTENTION_BWD_DK_H256 KernelName = "flash_attention_bwd_dk_h256_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DK_H512 flash attention backward, the DK pass, for head width 512 (training).
	KERNEL_FLASH_ATTENTION_BWD_DK_H512 KernelName = "flash_attention_bwd_dk_h512_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DKV_H128 flash attention backward, the DKV pass, for head width 128 (training).
	KERNEL_FLASH_ATTENTION_BWD_DKV_H128 KernelName = "flash_attention_bwd_dkv_h128_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DKV_H64 flash attention backward, the DKV pass, for head width 64 (training).
	KERNEL_FLASH_ATTENTION_BWD_DKV_H64 KernelName = "flash_attention_bwd_dkv_h64_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DQ_H128 flash attention backward, the DQ pass, for head width 128 (training).
	KERNEL_FLASH_ATTENTION_BWD_DQ_H128 KernelName = "flash_attention_bwd_dq_h128_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DQ_H256 flash attention backward, the DQ pass, for head width 256 (training).
	KERNEL_FLASH_ATTENTION_BWD_DQ_H256 KernelName = "flash_attention_bwd_dq_h256_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DQ_H512 flash attention backward, the DQ pass, for head width 512 (training).
	KERNEL_FLASH_ATTENTION_BWD_DQ_H512 KernelName = "flash_attention_bwd_dq_h512_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DQ_H64 flash attention backward, the DQ pass, for head width 64 (training).
	KERNEL_FLASH_ATTENTION_BWD_DQ_H64 KernelName = "flash_attention_bwd_dq_h64_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DV_H256 flash attention backward, the DV pass, for head width 256 (training).
	KERNEL_FLASH_ATTENTION_BWD_DV_H256 KernelName = "flash_attention_bwd_dv_h256_kernel"
	// KERNEL_FLASH_ATTENTION_BWD_DV_H512 flash attention backward, the DV pass, for head width 512 (training).
	KERNEL_FLASH_ATTENTION_BWD_DV_H512 KernelName = "flash_attention_bwd_dv_h512_kernel"
	// KERNEL_FLASH_ATTENTION_FWD_H128 flash attention forward for head width 128 (training), fp16 operands, fp32
	// accumulate.
	KERNEL_FLASH_ATTENTION_FWD_H128 KernelName = "flash_attention_fwd_h128_kernel"
	// KERNEL_FLASH_ATTENTION_FWD_H256 flash attention forward for head width 256 (training), fp16 operands, fp32
	// accumulate.
	KERNEL_FLASH_ATTENTION_FWD_H256 KernelName = "flash_attention_fwd_h256_kernel"
	// KERNEL_FLASH_ATTENTION_FWD_H512 flash attention forward for head width 512 (training), fp16 operands, fp32
	// accumulate.
	KERNEL_FLASH_ATTENTION_FWD_H512 KernelName = "flash_attention_fwd_h512_kernel"
	// KERNEL_FLASH_ATTENTION_FWD_H64 flash attention forward for head width 64 (training), fp16 operands, fp32
	// accumulate.
	KERNEL_FLASH_ATTENTION_FWD_H64 KernelName = "flash_attention_fwd_h64_kernel"
	// KERNEL_FLASH_ATTENTION_MASKED attention of every row over the positions its bit mask marks (token_select_kernel),
	// one pass with a running softmax.
	KERNEL_FLASH_ATTENTION_MASKED KernelName = "flash_attention_masked_kernel"
	// KERNEL_FLASH_ATTENTION_MASKED_Q4_1 Q4_1 twin of flash_attention_masked_kernel: K/V read from quantized blocks.
	KERNEL_FLASH_ATTENTION_MASKED_Q4_1 KernelName = "flash_attention_masked_q4_1_kernel"
	// KERNEL_FLASH_ATTENTION_MASKED_Q8_0 Q8_0 twin of flash_attention_masked_kernel: K/V read from quantized blocks.
	KERNEL_FLASH_ATTENTION_MASKED_Q8_0 KernelName = "flash_attention_masked_q8_0_kernel"
	// KERNEL_FLASH_DECODE_MERGE merges the split records of flash_decode_partial_kernel with a log-sum-exp combine
	// per (row, head).
	KERNEL_FLASH_DECODE_MERGE KernelName = "flash_decode_merge_kernel"
	// KERNEL_FLASH_DECODE_MERGE_RSINK flash_decode_merge_sink_kernel with one sink logit per (row, head) ([rows,
	// nHeads]) instead of one per head.
	KERNEL_FLASH_DECODE_MERGE_RSINK KernelName = "flash_decode_merge_rsink_kernel"
	// KERNEL_FLASH_DECODE_MERGE_SINK flash_decode_merge_kernel with a `sinks` buffer after state.
	KERNEL_FLASH_DECODE_MERGE_SINK KernelName = "flash_decode_merge_sink_kernel"
	// KERNEL_FLASH_DECODE_PARTIAL batched split-KV decode attention, partial pass: one online-softmax record per
	// (row, head, split), written as [m, l, sum_s exp(score - m) * V[d]] (headDim + 2 floats, headDim <= 512).
	KERNEL_FLASH_DECODE_PARTIAL KernelName = "flash_decode_partial_kernel"
	// KERNEL_FLASH_DECODE_PARTIAL_Q4_1 Q4_1 twin of flash_decode_partial_q8_0_kernel. Arguments and launch as
	// flash_decode_partial_q8_0_kernel, with q4_1 blocks.
	KERNEL_FLASH_DECODE_PARTIAL_Q4_1 KernelName = "flash_decode_partial_q4_1_kernel"
	// KERNEL_FLASH_DECODE_PARTIAL_Q8_0 quantized-KV flash_decode_partial_kernel for q8_0 (a q4_1 twin follows): K/V
	// read from quantized blocks via mg_fd_partial_q.
	KERNEL_FLASH_DECODE_PARTIAL_Q8_0 KernelName = "flash_decode_partial_q8_0_kernel"
	// KERNEL_FLASH_DECODE_PARTIAL_QSA flash_decode_partial_kernel restricted to the keys Qwen4's QSA indexer selects:
	// a key in a complete group g attends only when g passes the row's selection (qsa_select_kernel), the tail after
	// the last complete group always. `scores` [rows, groupStride] and `sel` [rows, 2] after state, groupStride and
	// groupSize after the scalars.
	KERNEL_FLASH_DECODE_PARTIAL_QSA KernelName = "flash_decode_partial_qsa_kernel"
	// KERNEL_FLASH_DECODE_PARTIAL_QSA_Q4_1 Q4_1 twin of flash_decode_partial_qsa_kernel: K/V read from quantized
	// blocks. Arguments as flash_decode_partial_qsa_kernel with q4_1 block caches.
	KERNEL_FLASH_DECODE_PARTIAL_QSA_Q4_1 KernelName = "flash_decode_partial_qsa_q4_1_kernel"
	// KERNEL_FLASH_DECODE_PARTIAL_QSA_Q8_0 Q8_0 twin of flash_decode_partial_qsa_kernel: K/V read from quantized
	// blocks. Arguments as flash_decode_partial_qsa_kernel with q8_0 block caches.
	KERNEL_FLASH_DECODE_PARTIAL_QSA_Q8_0 KernelName = "flash_decode_partial_qsa_q8_0_kernel"
	// KERNEL_FLASH_DECODE_PARTIAL_RELB flash_decode_partial_kernel with the relative-position bias: `rel` [rows,
	// nHeads, nRel] and `relTable` [extent, nRel] after state, nRel and extent after the scalars.
	KERNEL_FLASH_DECODE_PARTIAL_RELB KernelName = "flash_decode_partial_relb_kernel"
	// KERNEL_FLASH_DECODE_PARTIAL_RELB_Q4_1 Q4_1 twin of flash_decode_partial_relb_kernel: K/V read from quantized
	// blocks. Arguments as flash_decode_partial_relb_kernel with q4_1 block caches.
	KERNEL_FLASH_DECODE_PARTIAL_RELB_Q4_1 KernelName = "flash_decode_partial_relb_q4_1_kernel"
	// KERNEL_FLASH_DECODE_PARTIAL_RELB_Q8_0 Q8_0 twin of flash_decode_partial_relb_kernel: K/V read from quantized
	// blocks. Arguments as flash_decode_partial_relb_kernel with q8_0 block caches.
	KERNEL_FLASH_DECODE_PARTIAL_RELB_Q8_0 KernelName = "flash_decode_partial_relb_q8_0_kernel"
	// KERNEL_FLASH_DSC chooses the gradient scale dsc, the power of two that maps max|dO| to about 64 (1 for an all-
	// zero gradient): stats[1] = dsc, stats[2] = 1 / dsc.
	KERNEL_FLASH_DSC KernelName = "flash_dsc_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H128 tiled prefill attention on the matrix units for head-width class h128.
	KERNEL_FLASH_PREFILL_WMMA_H128 KernelName = "flash_prefill_wmma_h128_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H128_Q4_1 tiled prefill attention on the matrix units for head-width class h128,
	// reading a q4_1 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H128_Q4_1 KernelName = "flash_prefill_wmma_h128_q4_1_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H128_Q8_0 tiled prefill attention on the matrix units for head-width class h128,
	// reading a q8_0 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H128_Q8_0 KernelName = "flash_prefill_wmma_h128_q8_0_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H128_SINK tiled prefill attention on the matrix units for head-width class h128,
	// with a learned per-head sink logit after state.
	KERNEL_FLASH_PREFILL_WMMA_H128_SINK KernelName = "flash_prefill_wmma_h128_sink_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H128_SINK_Q4_1 tiled prefill attention on the matrix units for head-width class
	// h128, with a learned per-head sink logit after state, reading a q4_1 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H128_SINK_Q4_1 KernelName = "flash_prefill_wmma_h128_sink_q4_1_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H128_SINK_Q8_0 tiled prefill attention on the matrix units for head-width class
	// h128, with a learned per-head sink logit after state, reading a q8_0 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H128_SINK_Q8_0 KernelName = "flash_prefill_wmma_h128_sink_q8_0_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H256 tiled prefill attention on the matrix units for head-width class h256.
	KERNEL_FLASH_PREFILL_WMMA_H256 KernelName = "flash_prefill_wmma_h256_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H256_Q4_1 tiled prefill attention on the matrix units for head-width class h256,
	// reading a q4_1 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H256_Q4_1 KernelName = "flash_prefill_wmma_h256_q4_1_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H256_Q8_0 tiled prefill attention on the matrix units for head-width class h256,
	// reading a q8_0 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H256_Q8_0 KernelName = "flash_prefill_wmma_h256_q8_0_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H48 tiled prefill attention on the matrix units for head-width class h48.
	KERNEL_FLASH_PREFILL_WMMA_H48 KernelName = "flash_prefill_wmma_h48_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H48_Q4_1 tiled prefill attention on the matrix units for head-width class h48,
	// reading a q4_1 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H48_Q4_1 KernelName = "flash_prefill_wmma_h48_q4_1_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H48_Q8_0 tiled prefill attention on the matrix units for head-width class h48,
	// reading a q8_0 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H48_Q8_0 KernelName = "flash_prefill_wmma_h48_q8_0_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H512 tiled prefill attention on the matrix units for head-width class h512.
	KERNEL_FLASH_PREFILL_WMMA_H512 KernelName = "flash_prefill_wmma_h512_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H512_Q4_1 tiled prefill attention on the matrix units for head-width class h512,
	// reading a q4_1 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H512_Q4_1 KernelName = "flash_prefill_wmma_h512_q4_1_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H512_Q8_0 tiled prefill attention on the matrix units for head-width class h512,
	// reading a q8_0 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H512_Q8_0 KernelName = "flash_prefill_wmma_h512_q8_0_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H80 tiled prefill attention on the matrix units for head-width class h80.
	KERNEL_FLASH_PREFILL_WMMA_H80 KernelName = "flash_prefill_wmma_h80_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H80_Q4_1 tiled prefill attention on the matrix units for head-width class h80,
	// reading a q4_1 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H80_Q4_1 KernelName = "flash_prefill_wmma_h80_q4_1_kernel"
	// KERNEL_FLASH_PREFILL_WMMA_H80_Q8_0 tiled prefill attention on the matrix units for head-width class h80,
	// reading a q8_0 KV pool.
	KERNEL_FLASH_PREFILL_WMMA_H80_Q8_0 KernelName = "flash_prefill_wmma_h80_q8_0_kernel"
	// KERNEL_FLASH_PREP_T transposes V per kv head into the layout the P.V product reads: vt[h][d][t] = fp16(mul *
	// v[t][h*hd + d]) for t < T, zero for T <= t < TP, through a 64x64 shared tile so reads (along c) and writes
	// (along t) are coalesced.
	KERNEL_FLASH_PREP_T KernelName = "flash_prep_t_kernel"
	// KERNEL_FLASH_ROWSTATS transposes the per-row statistics so they are contiguous along the row index: lseT[h][q]
	// = lse[q*nH + h], dT[h][q] = dsc * delta[q*nH + h]; zero for T <= q < TP.
	KERNEL_FLASH_ROWSTATS KernelName = "flash_rowstats_kernel"
	// KERNEL_GATED_DELTA_RULE gated delta rule recurrent scan plus fused RMSNormGated output: beta =
	// sigmoid(betaRaw), decay = exp(softplus(alphaRaw + dtBias) * ssmA).
	KERNEL_GATED_DELTA_RULE KernelName = "gated_delta_rule_kernel"
	// KERNEL_GATED_RMSNORM_BWD gated RMSNorm backward w.r.t. o and z.
	KERNEL_GATED_RMSNORM_BWD KernelName = "gated_rmsnorm_bwd_kernel"
	// KERNEL_GATED_RMSNORM_DW gated RMSNorm weight gradient: dw[j] += sum_g dy[g,j] * (o[g,j] * inv[g]) *
	// silu(z[g,j]) (accumulates into dw).
	KERNEL_GATED_RMSNORM_DW KernelName = "gated_rmsnorm_dw_kernel"
	// KERNEL_GATED_RMSNORM_FWD gated RMSNorm forward: y = rmsnorm(o) * w * silu(z) per group; w is shared by every
	// group.
	KERNEL_GATED_RMSNORM_FWD KernelName = "gated_rmsnorm_fwd_kernel"
	// KERNEL_GATHER_LOGITS gathers selected logits per token (eager launch).
	KERNEL_GATHER_LOGITS KernelName = "gather_logits_kernel"
	// KERNEL_GATHER_ROWS row gather: dst[i, :] = src[idx[i], :].
	KERNEL_GATHER_ROWS KernelName = "gather_rows_kernel"
	// KERNEL_GEGLU_CAT_F16 geGLU on a concatenated gate|up projection: out[t, i] = gelu_tanh(in[t, i]) * in[t, inter
	// + i], 8 elements per thread.
	KERNEL_GEGLU_CAT_F16 KernelName = "geglu_cat_f16_kernel"
	// KERNEL_GEGLU_F16 geGLU of separate gate and up tensors: out = gelu_tanh(a) * b (may alias a).
	KERNEL_GEGLU_F16 KernelName = "geglu_f16_kernel"
	// KERNEL_GEGLU geGLU over n floats (eager launch): out = up * gelu_tanh(gate).
	KERNEL_GEGLU KernelName = "geglu_kernel"
	// KERNEL_GELU exact (erf) GELU over n floats (eager launch).
	KERNEL_GELU KernelName = "gelu_kernel"
	// KERNEL_GELU_TANH tanh-approximation GELU over n floats (eager launch).
	KERNEL_GELU_TANH KernelName = "gelu_tanh_kernel"
	// KERNEL_GEMM_AXPBY alpha/beta epilogue of the Gemm fallback: C = alpha*tmp + beta*C, C unread when beta is 0.
	KERNEL_GEMM_AXPBY KernelName = "gemm_axpby_kernel"
	// KERNEL_GEMM_BF16_NN bf16 GEMM with fp32 accumulate (training), A as stored, B as stored.
	KERNEL_GEMM_BF16_NN KernelName = "gemm_bf16_nn_kernel"
	// KERNEL_GEMM_BF16_NT bf16 GEMM with fp32 accumulate (training), A as stored, B transposed.
	KERNEL_GEMM_BF16_NT KernelName = "gemm_bf16_nt_kernel"
	// KERNEL_GEMM_BF16_TN bf16 GEMM with fp32 accumulate (training), A transposed, B as stored.
	KERNEL_GEMM_BF16_TN KernelName = "gemm_bf16_tn_kernel"
	// KERNEL_GEMM_BF16_TT bf16 GEMM with fp32 accumulate (training), A transposed, B transposed.
	KERNEL_GEMM_BF16_TT KernelName = "gemm_bf16_tt_kernel"
	// KERNEL_GEMM_F16 the portable variants (no matrix-unit builtins, any wave size): every ROCm architecture
	// without the gfx12 WMMA kernels above (CDNA, RDNA2, RDNA3, wave64 builds), CUDA without cuBLAS, Metal for
	// shapes the simdgroup GEMM cannot take.
	KERNEL_GEMM_F16 KernelName = "gemm_f16_kernel"
	// KERNEL_GEMM_F32 tiled fp32 GEMM out = op(A) * op(B) with transpose flags and row strides lda, ldb, ldc (eager
	// launch); the custom GEMM of every platform without a vendor BLAS.
	KERNEL_GEMM_F32 KernelName = "gemm_f32_kernel"
	// KERNEL_GEMM_MMA simdgroup/matrix-unit GEMM for the quantised and dense GEMM ops; quantType is a runtime
	// constant.
	KERNEL_GEMM_MMA KernelName = "gemm_mma_kernel"
	// KERNEL_GEMM_SEGMENT fp32 projection of pooled rows (the 512 -> 768 embedding projection): out[s, n] = sum_k
	// a[s, k] * w[n, k]; rows with seqLen[s] == 0 (padding rows of a graph-bucketed batch) are skipped.
	KERNEL_GEMM_SEGMENT KernelName = "gemm_segment_kernel"
	// KERNEL_GEMM_SPLITK_REDUCE sums the split-K partials of gemm2: the partials are compact, ws[p*sSplit + z*sCw +
	// m*ldw + n]; the result goes to C[z*sC + m*ldc + n] (+= when accumulate).
	KERNEL_GEMM_SPLITK_REDUCE KernelName = "gemm_splitk_reduce_kernel"
	// KERNEL_GEMM_WMMA_F16 fp16 GEMM C[m, n] = A[m, k] .
	KERNEL_GEMM_WMMA_F16 KernelName = "gemm_wmma_f16_kernel"
	// KERNEL_GEMMA4_VISION_ROPE gemma-4 vision axial 2D RoPE (eager launch); see mg_gemma4_vision_rope_op.
	KERNEL_GEMMA4_VISION_ROPE KernelName = "gemma4_vision_rope_kernel"
	// KERNEL_GEMV_BATCHED_BF16 small-M batched BF16-weight GEMV (eager launch); see mg_bf16_gemv_batched.
	KERNEL_GEMV_BATCHED_BF16 KernelName = "gemv_batched_bf16_kernel"
	// KERNEL_GEMV_BATCHED_F16 fp16-weight small-batch GEMV, fp32 accumulate.
	KERNEL_GEMV_BATCHED_F16 KernelName = "gemv_batched_f16_kernel"
	// KERNEL_GEMV_BATCHED_F32 small-M batched fp32-weight GEMV (eager launch); see mg_dense_gemv_batched.
	KERNEL_GEMV_BATCHED_F32 KernelName = "gemv_batched_f32_kernel"
	// KERNEL_GEMV_BATCHED_PQ2_0 product-quantised pq2_0 2..16 row GEMV.
	KERNEL_GEMV_BATCHED_PQ2_0 KernelName = "gemv_batched_pq2_0_kernel"
	// KERNEL_GEMV_BATCHED_Q4_0 block_q4_0 2..16 row GEMV.
	KERNEL_GEMV_BATCHED_Q4_0 KernelName = "gemv_batched_q4_0_kernel"
	// KERNEL_GEMV_BATCHED_Q4_1 block_q4_1 2..16 row GEMV.
	KERNEL_GEMV_BATCHED_Q4_1 KernelName = "gemv_batched_q4_1_kernel"
	// KERNEL_GEMV_BATCHED_Q4_K block_q4_K 2..16 row GEMV.
	KERNEL_GEMV_BATCHED_Q4_K KernelName = "gemv_batched_q4_K_kernel"
	// KERNEL_GEMV_BATCHED_Q5_K block_q5_K 2..16 row GEMV.
	KERNEL_GEMV_BATCHED_Q5_K KernelName = "gemv_batched_q5_K_kernel"
	// KERNEL_GEMV_BATCHED_Q6_K block_q6_K 2..16 row GEMV.
	KERNEL_GEMV_BATCHED_Q6_K KernelName = "gemv_batched_q6_K_kernel"
	// KERNEL_GEMV_BATCHED_Q8_0 block_q8_0 2..16 row GEMV.
	KERNEL_GEMV_BATCHED_Q8_0 KernelName = "gemv_batched_q8_0_kernel"
	// KERNEL_GEMV_BF16 BF16-weight GEMV (eager launch); see mg_bf16_gemv.
	KERNEL_GEMV_BF16 KernelName = "gemv_bf16_kernel"
	// KERNEL_GEMV_F16 fp16-weight M=1 GEMV, fp32 accumulate.
	KERNEL_GEMV_F16 KernelName = "gemv_f16_kernel"
	// KERNEL_GEMV_F32 dense fp32 GEMV (eager launch).
	KERNEL_GEMV_F32 KernelName = "gemv_f32_kernel"
	// KERNEL_GEMV_GATE_UP_Q4_1 M=1 q4_1 gate and up projections and the SwiGLU activation in one launch.
	KERNEL_GEMV_GATE_UP_Q4_1 KernelName = "gemv_gate_up_q4_1_kernel"
	// KERNEL_GEMV_PQ2_0 product-quantised pq2_0 M=1 GEMV.
	KERNEL_GEMV_PQ2_0 KernelName = "gemv_pq2_0_kernel"
	// KERNEL_GEMV_Q4_0 block_q4_0 M=1 GEMV.
	KERNEL_GEMV_Q4_0 KernelName = "gemv_q4_0_kernel"
	// KERNEL_GEMV_Q4_1 block_q4_1 M=1 GEMV.
	KERNEL_GEMV_Q4_1 KernelName = "gemv_q4_1_kernel"
	// KERNEL_GEMV_Q4_K block_q4_K M=1 GEMV.
	KERNEL_GEMV_Q4_K KernelName = "gemv_q4_K_kernel"
	// KERNEL_GEMV_Q5_K block_q5_K M=1 GEMV.
	KERNEL_GEMV_Q5_K KernelName = "gemv_q5_K_kernel"
	// KERNEL_GEMV_Q6_K block_q6_K M=1 GEMV.
	KERNEL_GEMV_Q6_K KernelName = "gemv_q6_K_kernel"
	// KERNEL_GEMV_Q8_0 block_q8_0 M=1 GEMV.
	KERNEL_GEMV_Q8_0 KernelName = "gemv_q8_0_kernel"
	// KERNEL_GEMV_RESIDUAL_Q4_K Q4_K GEMV with the residual add fused: out[row] = dot(W[row], inA) + residual[row]
	// (out may alias residual).
	KERNEL_GEMV_RESIDUAL_Q4_K KernelName = "gemv_residual_q4_K_kernel"
	// KERNEL_GEMV_X3_Q4_1 three M=1 q4_1 GEMVs sharing one input in one launch (Q, K and V).
	KERNEL_GEMV_X3_Q4_1 KernelName = "gemv_x3_q4_1_kernel"
	// KERNEL_GLU_BWD gated linear unit backward: dgate = dy * up * act'(gate), dup = dy * act(gate).
	KERNEL_GLU_BWD KernelName = "glu_bwd_kernel"
	// KERNEL_GLU_FWD gated linear unit forward: y = act(gate) * up.
	KERNEL_GLU_FWD KernelName = "glu_fwd_kernel"
	// KERNEL_GROUPNORM groupNorm over [batch, channels, height, width] (eager launch); gamma/beta are skipped when
	// hasGamma/hasBeta is 0.
	KERNEL_GROUPNORM KernelName = "groupnorm_kernel"
	// KERNEL_HADAMARD_TRAIN normalised Walsh-Hadamard rotation of block-sized column groups (Hadamard-folded
	// checkpoints) and its exact transpose.
	KERNEL_HADAMARD_TRAIN KernelName = "hadamard_train_kernel"
	// KERNEL_HADAMARD_TRAIN_WAVE hadamard_train_kernel with one wave per segment (ROCm only).
	KERNEL_HADAMARD_TRAIN_WAVE KernelName = "hadamard_train_wave_kernel"
	// KERNEL_HADAMARD_TRANSFORM blockwise normalized Walsh-Hadamard transform of activation rows, with optional sign
	// flips and value-head permutation (eager launch).
	KERNEL_HADAMARD_TRANSFORM KernelName = "hadamard_transform_kernel"
	// KERNEL_HANN_WINDOW hann window: out[i] = 0.5 - 0.5 cos(2 pi i / denom).
	KERNEL_HANN_WINDOW KernelName = "hann_window_kernel"
	// KERNEL_HASHGRID_BWD multiresolution hash encoding backward: dTable[corner row, c] += w * dFeat[i, l*feats + c]
	// for the 8 corners of every level.
	KERNEL_HASHGRID_BWD KernelName = "hashgrid_bwd_kernel"
	// KERNEL_HASHGRID_FWD multiresolution hash encoding forward: feat[i, l*feats + c] = trilinear blend of the 8
	// corner rows of level l.
	KERNEL_HASHGRID_FWD KernelName = "hashgrid_fwd_kernel"
	// KERNEL_HC_MIX mixes the residual streams of a hyper-connection into a block input: out = (1/streams) *
	// sum_s sigmoid(mixLogit[s]) * normed[s].
	KERNEL_HC_MIX KernelName = "hc_mix_kernel"
	// KERNEL_HEAD_SLICE_BWD per-head slice backward: dx[r, h*stride + c] = dy[r, h*len + c - offset] inside the
	// window, else 0 (writes every element).
	KERNEL_HEAD_SLICE_BWD KernelName = "head_slice_bwd_kernel"
	// KERNEL_HEAD_SLICE_FWD per-head slice forward: y[r, h*len + j] = x[r, h*stride + offset + j].
	KERNEL_HEAD_SLICE_FWD KernelName = "head_slice_fwd_kernel"
	// KERNEL_IDEFICS3_MERGE idefics3 pixel-shuffle merge (eager launch).
	KERNEL_IDEFICS3_MERGE KernelName = "idefics3_merge_kernel"
	// KERNEL_INKLING_CONV_HISTORY KERNEL_INKLING_CONV_HISTORY advances the histories of inkling_short_conv_kernel;
	// unlike causal_conv1d_update_history_kernel it always reads the row positions, so padding rows never enter a
	// history.
	KERNEL_INKLING_CONV_HISTORY KernelName = "inkling_conv_history_kernel"
	// KERNEL_INKLING_DEPTH_MIX depth mix (eager launch); see mg_inkling_depth_mix_op.
	KERNEL_INKLING_DEPTH_MIX KernelName = "inkling_depth_mix_kernel"
	// KERNEL_INKLING_LOOP_MIX loop-controller mix (eager launch).
	KERNEL_INKLING_LOOP_MIX KernelName = "inkling_loop_mix_kernel"
	// KERNEL_INKLING_LOOP_PREP loop-controller input (eager launch); see mg_inkling_loop_prep_op.
	KERNEL_INKLING_LOOP_PREP KernelName = "inkling_loop_prep_kernel"
	// KERNEL_INKLING_ROW_CLIP row clip (eager launch); see mg_inkling_row_clip_op.
	KERNEL_INKLING_ROW_CLIP KernelName = "inkling_row_clip_kernel"
	// KERNEL_INKLING_SHORT_CONV short convolution (eager launch); the history is advanced by
	// inkling_conv_history_kernel in a separate pass.
	KERNEL_INKLING_SHORT_CONV KernelName = "inkling_short_conv_kernel"
	// KERNEL_KV_SHIFT_K roPE shift of a K-plane slot range in place (fp32 / q8_0), backend.KShiftOps.
	KERNEL_KV_SHIFT_K KernelName = "kv_shift_k_kernel"
	// KERNEL_KV_STORE stores the current token's K/V rows into the KV cache (eager launch).
	KERNEL_KV_STORE KernelName = "kv_store_kernel"
	// KERNEL_KV_STORE_Q4_1 Q4_1 twin of kv_store_q8_0_kernel. Arguments and launch as kv_store_q8_0_kernel, with
	// q4_1 blocks.
	KERNEL_KV_STORE_Q4_1 KernelName = "kv_store_q4_1_kernel"
	// KERNEL_KV_STORE_Q8_0 quantizing K/V store for q8_0 caches (a q4_1 twin follows): kv_store_kernel with 32-float
	// quantized blocks. Scalars are device pointers (compiled-plan binding).
	KERNEL_KV_STORE_Q8_0 KernelName = "kv_store_q8_0_kernel"
	// KERNEL_KV_TREE_COMPACT tree-verification KV compaction: moves the K/V rows of each row's accepted path from
	// their scratch slots to the contiguous slots the next step expects.
	KERNEL_KV_TREE_COMPACT KernelName = "kv_tree_compact_kernel"
	// KERNEL_KV_TREE_COMPACT_QUANT quantized-pool variant of kv_tree_compact_kernel: the table still holds FLOAT
	// offsets and slot geometry (float offset f maps to word offset f / 32 * blockBytes / 4, every row of a head is
	// hd / 32 blocks).
	KERNEL_KV_TREE_COMPACT_QUANT KernelName = "kv_tree_compact_quant_kernel"
	// KERNEL_L2NORM_BWD L2 normalisation backward: dx = r * (dy - xhat * sum(dy * xhat)), with xhat = x * r.
	KERNEL_L2NORM_BWD KernelName = "l2norm_bwd_kernel"
	// KERNEL_L2NORM_FWD L2 normalisation forward: y = x * rsqrt(sum(x^2) + eps).
	KERNEL_L2NORM_FWD KernelName = "l2norm_fwd_kernel"
	// KERNEL_L2NORM_QK per-head L2 normalisation of Q or K (eager launch).
	KERNEL_L2NORM_QK KernelName = "l2norm_qk_kernel"
	// KERNEL_L2NORM_ROWS in-place L2 normalisation of every row (zero rows stay zero).
	KERNEL_L2NORM_ROWS KernelName = "l2norm_rows_kernel"
	// KERNEL_LAYERNORM layerNorm of each row (eager launch).
	KERNEL_LAYERNORM KernelName = "layernorm_kernel"
	// KERNEL_LOG_EPSILON out[i] = log(in[i] + floor); audio log-mel.
	KERNEL_LOG_EPSILON KernelName = "log_epsilon_kernel"
	// KERNEL_LORA_BT transposes the adapter B to bf16 for the backward product: Bt[j][o] = bf16(B[o][j]), so K = out
	// is contiguous.
	KERNEL_LORA_BT KernelName = "lora_bt_kernel"
	// KERNEL_LORA_DT_N1 loRA backward through the up projection dt = dy B^T with 1 rank columns per thread
	// (training).
	KERNEL_LORA_DT_N1 KernelName = "lora_dt_n1_kernel"
	// KERNEL_LORA_DT_N2 loRA backward through the up projection dt = dy B^T with 2 rank columns per thread
	// (training).
	KERNEL_LORA_DT_N2 KernelName = "lora_dt_n2_kernel"
	// KERNEL_LORA_DT_N4 loRA backward through the up projection dt = dy B^T with 4 rank columns per thread
	// (training).
	KERNEL_LORA_DT_N4 KernelName = "lora_dt_n4_kernel"
	// KERNEL_LORA_T_N1 loRA down projection t = x A with 1 rank columns per thread (training).
	KERNEL_LORA_T_N1 KernelName = "lora_t_n1_kernel"
	// KERNEL_LORA_T_N2 loRA down projection t = x A with 2 rank columns per thread (training).
	KERNEL_LORA_T_N2 KernelName = "lora_t_n2_kernel"
	// KERNEL_LORA_T_N4 loRA down projection t = x A with 4 rank columns per thread (training).
	KERNEL_LORA_T_N4 KernelName = "lora_t_n4_kernel"
	// KERNEL_LORA_TAIL appends the scaled adapter B to the decoded weight rows: wbf[o*ldw + in + j] = bf16(scale *
	// B[o*r + j]).
	KERNEL_LORA_TAIL KernelName = "lora_tail_kernel"
	// KERNEL_LSTM_STEP one LSTM step with state in device buffers: gate pre-activations = gx + W_hh^T . hIn, then
	// cell and hidden update.
	KERNEL_LSTM_STEP KernelName = "lstm_step_kernel"
	// KERNEL_MEL_FILTER_BANK HTK mel filter bank: out[m][b] = max(0, min(down, up)) for triangle m at bin b.
	KERNEL_MEL_FILTER_BANK KernelName = "mel_filter_bank_kernel"
	// KERNEL_MEMHEAD_DICT_ADD coarse scale write: S[dict(tok_i)] += signVal * phi_i and S[0] += signVal * phi_i.
	KERNEL_MEMHEAD_DICT_ADD KernelName = "memhead_dict_add_kernel"
	// KERNEL_MEMHEAD_MIX combines model and memory per row, p' = (c0 p + gE R + gC/n N(dict)) / (c0 + gE Ze + gC
	// N(0)/n) with c0 = kappa / (1 - max p + eps); writes log p' in place over the logits and clears R and Ze.
	KERNEL_MEMHEAD_MIX KernelName = "memhead_mix_kernel"
	// KERNEL_MEMHEAD_SCATTER exact scale of the memory head: scatters key weights w_i = wt_i * exp(kb * (scores -
	// 1)) into the dense numerators R and the mass Ze.
	KERNEL_MEMHEAD_SCATTER KernelName = "memhead_scatter_kernel"
	// KERNEL_MOE_BUCKET per-expert pair list: pairs[e*T + i] is the i-th (ascending) pair routed to expert e,
	// deterministic order.
	KERNEL_MOE_BUCKET KernelName = "moe_bucket_kernel"
	// KERNEL_MOE_COMBINE_FWD combines expert outputs: out[t] = (shared ? shared[t] : 0) + sum_k wts[t*K + k] * y[t*K
	// + k].
	KERNEL_MOE_COMBINE_FWD KernelName = "moe_combine_fwd_kernel"
	// KERNEL_MOE_COMBINE expert-output combine (eager launch); see mg_moe_combine_op.
	KERNEL_MOE_COMBINE KernelName = "moe_combine_kernel"
	// KERNEL_MOE_DLOGIT router logit gradient of the sigmoid gate: dlogit is zero except at the K selected experts
	// of each token.
	KERNEL_MOE_DLOGIT KernelName = "moe_dlogit_kernel"
	// KERNEL_MOE_DOWN_BWD down-projection backward: da = (w * dOut) . Wd (Wd is [H, I]), then dhg = da * hu *
	// silu'(hg), dhu = da * silu(hg).
	KERNEL_MOE_DOWN_BWD KernelName = "moe_down_bwd_kernel"
	// KERNEL_MOE_DOWN_FWD down projection of all experts: y[p] = act[p] . Wd^T (Wd is [H, I]).
	KERNEL_MOE_DOWN_FWD KernelName = "moe_down_fwd_kernel"
	// KERNEL_MOE_DOWN_GROUPED_Q4_1 routed-expert q4_1 down GEMV through the expert pointer table; expert-grouped
	// tiles for prefill rows.
	KERNEL_MOE_DOWN_GROUPED_Q4_1 KernelName = "moe_down_grouped_q4_1_kernel"
	// KERNEL_MOE_DOWN_GROUPED_P5_1 moe_down_p5_1_kernel in expert-grouped tiles for prefill rows.
	KERNEL_MOE_DOWN_GROUPED_P5_1 KernelName = "moe_down_grouped_p5_1_kernel"
	// KERNEL_MOE_DOWN_GROUPED_T3_2 moe_down_t3_2_kernel in expert-grouped tiles for prefill rows.
	KERNEL_MOE_DOWN_GROUPED_T3_2 KernelName = "moe_down_grouped_t3_2_kernel"
	// KERNEL_MOE_DOWN_P5_1 routed-expert down GEMV of the tiered units whose down matrix is p5_1 (MoETierUnit).
	KERNEL_MOE_DOWN_P5_1 KernelName = "moe_down_p5_1_kernel"
	// KERNEL_MOE_DOWN_Q4_1 routed-expert q4_1 down GEMV through the expert pointer table.
	KERNEL_MOE_DOWN_Q4_1 KernelName = "moe_down_q4_1_kernel"
	// KERNEL_MOE_DOWN_T3_2 routed-expert down GEMV of the tiered units whose down matrix is t3_2 (MoETierUnit).
	KERNEL_MOE_DOWN_T3_2 KernelName = "moe_down_t3_2_kernel"
	// KERNEL_MOE_DOWN_WMMA_Q4_1 prefill down expert GEMM on matrix units, down projection (ICB only); see
	// mg_moe_wmma_op.
	KERNEL_MOE_DOWN_WMMA_Q4_1 KernelName = "moe_down_wmma_q4_1_kernel"
	// KERNEL_MOE_DW gradient w.r.t. each combination weight: dw[p] = dot(dOut[t], y[p]).
	KERNEL_MOE_DW KernelName = "moe_dw_kernel"
	// KERNEL_MOE_DXSUM sums the per-pair input gradients per token: dx[t] (+)= sum_k dxp[t*K + k].
	KERNEL_MOE_DXSUM KernelName = "moe_dxsum_kernel"
	// KERNEL_MOE_GATE_UP_BWD gate/up backward w.r.t. the input: dxp[p] = dhg . Wg + dhu . Wu (Wg, Wu are [I, H]).
	KERNEL_MOE_GATE_UP_BWD KernelName = "moe_gate_up_bwd_kernel"
	// KERNEL_MOE_GATE_UP_FWD gate/up projection of all experts: hg = x Wg^T, hu = x Wu^T, act = silu(hg) * hu per
	// pair.
	KERNEL_MOE_GATE_UP_FWD KernelName = "moe_gate_up_fwd_kernel"
	// KERNEL_MOE_GATE_UP_GROUPED_Q4_1 routed-expert q4_1 gate and up GEMVs with SwiGLU through the expert pointer
	// table; expert-grouped tiles for prefill rows.
	KERNEL_MOE_GATE_UP_GROUPED_Q4_1 KernelName = "moe_gate_up_grouped_q4_1_kernel"
	// KERNEL_MOE_GATE_UP_GROUPED_P5_1 moe_gate_up_p5_1_kernel in expert-grouped tiles for prefill rows.
	KERNEL_MOE_GATE_UP_GROUPED_P5_1 KernelName = "moe_gate_up_grouped_p5_1_kernel"
	// KERNEL_MOE_GATE_UP_GROUPED_T3_2 moe_gate_up_t3_2_kernel in expert-grouped tiles for prefill rows.
	KERNEL_MOE_GATE_UP_GROUPED_T3_2 KernelName = "moe_gate_up_grouped_t3_2_kernel"
	// KERNEL_MOE_GATE_UP_P5_1 routed-expert gate and up GEMVs with SwiGLU of the tiered units whose gate and up are
	// p5_1 (MoETierUnit).
	KERNEL_MOE_GATE_UP_P5_1 KernelName = "moe_gate_up_p5_1_kernel"
	// KERNEL_MOE_GATE_UP_Q4_1 routed-expert q4_1 gate and up GEMVs with SwiGLU through the expert pointer table.
	KERNEL_MOE_GATE_UP_Q4_1 KernelName = "moe_gate_up_q4_1_kernel"
	// KERNEL_MOE_GATE_UP_SITU_GROUPED_Q4_1 routed-expert q4_1 gate and up GEMVs with the SiTU activation through the
	// expert pointer table; expert-grouped tiles for prefill rows.
	KERNEL_MOE_GATE_UP_SITU_GROUPED_Q4_1 KernelName = "moe_gate_up_situ_grouped_q4_1_kernel"
	// KERNEL_MOE_GATE_UP_SITU_Q4_1 moe_gate_up_q4_1_kernel with the SiTU activation (beta, linBeta after matBytes).
	KERNEL_MOE_GATE_UP_SITU_Q4_1 KernelName = "moe_gate_up_situ_q4_1_kernel"
	// KERNEL_MOE_GATE_UP_SITU_WMMA_Q4_1 prefill gate/up expert GEMM on matrix units with the SiTU activation (ICB
	// only); see mg_moe_wmma_op.
	KERNEL_MOE_GATE_UP_SITU_WMMA_Q4_1 KernelName = "moe_gate_up_situ_wmma_q4_1_kernel"
	// KERNEL_MOE_GATE_UP_T3_2 routed-expert gate and up GEMVs with SwiGLU of the tiered units whose gate and up are
	// t3_2 (MoETierUnit).
	KERNEL_MOE_GATE_UP_T3_2 KernelName = "moe_gate_up_t3_2_kernel"
	// KERNEL_MOE_GATE_UP_WMMA_Q4_1 prefill gate/up expert GEMM on matrix units, SwiGLU fused (ICB only); see
	// mg_moe_wmma_op.
	KERNEL_MOE_GATE_UP_WMMA_Q4_1 KernelName = "moe_gate_up_wmma_q4_1_kernel"
	// KERNEL_MOE_ROUTE_BIAS moe_route_kernel selecting by sigmoid(logit) + bias[e] with a `bias` [nExperts] buffer
	// after usage; the weights are the unbiased sigmoid scores.
	KERNEL_MOE_ROUTE_BIAS KernelName = "moe_route_bias_kernel"
	// KERNEL_MOE_ROUTE_BIAS_WIDE moe_route_bias_kernel for layers of 257 to 512 experts.
	KERNEL_MOE_ROUTE_BIAS_WIDE KernelName = "moe_route_bias_wide_kernel"
	// KERNEL_MOE_ROUTE_WIDE moe_route_kernel for layers of 257 to 512 experts.
	KERNEL_MOE_ROUTE_WIDE KernelName = "moe_route_wide_kernel"
	// KERNEL_MOE_ROUTE moE router (eager launch); see mg_moe_route_op.
	KERNEL_MOE_ROUTE KernelName = "moe_route_kernel"
	// KERNEL_MOE_ROUTER_LOGITS exact fp32 router logits (eager launch); see mg_moe_router_logits_op.
	KERNEL_MOE_ROUTER_LOGITS KernelName = "moe_router_logits_kernel"
	// KERNEL_MOE_TILES tile list for all experts: (expert, first row) of every 128-row tile, plus its length.
	KERNEL_MOE_TILES KernelName = "moe_tiles_kernel"
	// KERNEL_MOE_TOPK router top-K: one thread per token takes the K largest raw logits (lowest index wins ties),
	// applies sigmoid, optionally renormalises, and multiplies by scale.
	KERNEL_MOE_TOPK KernelName = "moe_topk_kernel"
	// KERNEL_MROPE_ROTATE qwen2-VL multimodal RoPE (eager launch); see mg_mrope_rotate_op.
	KERNEL_MROPE_ROTATE KernelName = "mrope_rotate_kernel"
	// KERNEL_MUL_BWD elementwise product backward: da = dy * b, db = dy * a.
	KERNEL_MUL_BWD KernelName = "mul_bwd_kernel"
	// KERNEL_MUL_FWD elementwise product: y = a * b.
	KERNEL_MUL_FWD KernelName = "mul_fwd_kernel"
	// KERNEL_MUL multiplies two float arrays element-wise (eager launch).
	KERNEL_MUL KernelName = "mul_kernel"
	// KERNEL_NEAREST_UPSAMPLE2D nearest-neighbour upsampling (eager launch).
	KERNEL_NEAREST_UPSAMPLE2D KernelName = "nearest_upsample2d_kernel"
	// KERNEL_PACKED_BILSTM bidirectional-LSTM recurrence for S sequences per block; each step reads W_hh^T once and
	// applies it to all S hidden states. Gate order i,f,g,o.
	KERNEL_PACKED_BILSTM KernelName = "packed_bilstm_kernel"
	// KERNEL_PACKED_DEB_ATTN_TILED disentangled self-attention, LDS-tiled: one block = 16 consecutive query tokens
	// of one sequence x one head.
	KERNEL_PACKED_DEB_ATTN_TILED KernelName = "packed_deb_attn_tiled_kernel"
	// KERNEL_PACKED_DEB_ATTN_WAVE disentangled (DeBERTa) self-attention, wave per query: a block holds four waves =
	// four consecutive query tokens of one head.
	KERNEL_PACKED_DEB_ATTN_WAVE KernelName = "packed_deb_attn_wave_kernel"
	// KERNEL_PACKED_GEMM_F16 portable GEMM (any K, any device): C[M,N] = act(A[M,K] . W[N,K]^T + bias[N]), fp32
	// accumulate.
	KERNEL_PACKED_GEMM_F16 KernelName = "packed_gemm_f16_kernel"
	// KERNEL_PACKED_GEMM_F16_WMMA dense GEMM on the matrix units: C[M,N] = act(A[M,K] .
	KERNEL_PACKED_GEMM_F16_WMMA KernelName = "packed_gemm_f16_wmma_kernel"
	// KERNEL_PACKED_RELBIAS_ATTN_WAVE T5-style self-attention with a learned relative-position bias, wave per query
	// like packed_deb_attn_wave_kernel: logit(i,j) = scale * q_i.k_j + Bias[(clamp(j - i, -D, D) + D) * heads + h].
	KERNEL_PACKED_RELBIAS_ATTN_WAVE KernelName = "packed_relbias_attn_wave_kernel"
	// KERNEL_PACKED_SPAN_HIDDEN GLiNER span representation, first out_project layer factored over the concat:
	// out[s,c] = relu(A[w,c] + Bm[e,c] + b1[c]) with s = w*MW + width and e = w + width if that word is in the same
	// sequence (e < wordEnd[w]) else w.
	KERNEL_PACKED_SPAN_HIDDEN KernelName = "packed_span_hidden_kernel"
	// KERNEL_PACKED_SPAN_NMS spanNMS: threshold + greedy non-maximum suppression of GLiNER span scores, computed in
	// rounds: per span only its best label can be kept, a live span that outranks every overlapping live span is
	// kept, then every live span overlapping a kept one dies.
	KERNEL_PACKED_SPAN_NMS KernelName = "packed_span_nms_kernel"
	// KERNEL_PACKED_THRESHOLD_COMPACT ordered stream compaction of vals[0..n) > thr (GLiREL relation scores).
	KERNEL_PACKED_THRESHOLD_COMPACT KernelName = "packed_threshold_compact_kernel"
	// KERNEL_PLE_FINISH finishes the PLE slice per (layer, position): RMS-normalises the projection, scales by
	// gamma, adds the sqrt(dimN)-scaled token embedding, multiplies by 1/sqrt(2).
	KERNEL_PLE_FINISH KernelName = "ple_finish_kernel"
	// KERNEL_PLE_NGRAM_GATE gates the n-gram value of each (row, stream) of Qwen4's per-layer embedding: d =
	// key . query / sqrt(dim), out = sigmoid(sign(d) * sqrt(max(|d|, 1e-6))) * value.
	KERNEL_PLE_NGRAM_GATE KernelName = "ple_ngram_gate_kernel"
	// KERNEL_PLE_PROJ_GEMV the fp32 small-batch form (decode and verification rows).
	KERNEL_PLE_PROJ_GEMV KernelName = "ple_proj_gemv_kernel"
	// KERNEL_PLE_PROJ_WMMA matrix-unit variant of ple_proj_gemv_kernel for prefill tiles: fp16 staged tiles, fp32
	// accumulate on simdgroup matrices.
	KERNEL_PLE_PROJ_WMMA KernelName = "ple_proj_wmma_kernel"
	// KERNEL_PLE_UPDATE_BATCHED gemma-4 per-layer-embedding update (eager launch): one threadgroup per (layer,
	// position) slice.
	KERNEL_PLE_UPDATE_BATCHED KernelName = "ple_update_batched_kernel"
	// KERNEL_POOL2D 2D max / average pooling (eager launch).
	KERNEL_POOL2D KernelName = "pool2d_kernel"
	// KERNEL_QKNORM per-head QK(V) RMSNorm (eager launch); numGroups is read from the grid so prefill can scale it
	// past 16.
	KERNEL_QKNORM KernelName = "qknorm_kernel"
	// KERNEL_QKNORM_KVSTORE per-head QK(V) RMSNorm that writes V's normalized value straight into the KV cache
	// (eager launch); state[0]/state[1] = tokenPos/maxSeqLen as in kv_store_kernel.
	KERNEL_QKNORM_KVSTORE KernelName = "qknorm_kvstore_kernel"
	// KERNEL_QKV_PREP_F16 per (token, head chunk) of the fused [T, (nh+2*nkv)*hd] fp16 q|k|v projection: RMSNorm (q:
	// qG, k: kG, v: unit gamma) and, for q and k, split-half (NeoX) RoPE, in place.
	KERNEL_QKV_PREP_F16 KernelName = "qkv_prep_f16_kernel"
	// KERNEL_QSA_GROUP_KEY writes the key of every compression group a row of the dispatch completes (Qwen4's QSA
	// indexer): the mean of the group's raw index keys, RMS-normalised with gain w and rotated (NeoX) at the
	// group's first position, stored in the index layer's V plane at the slot of the group's last position.
	KERNEL_QSA_GROUP_KEY KernelName = "qsa_group_key_kernel"
	// KERNEL_QSA_GROUP_KEY_Q4_1 Q4_1 twin of qsa_group_key_kernel: keys read from and written to quantized blocks.
	KERNEL_QSA_GROUP_KEY_Q4_1 KernelName = "qsa_group_key_q4_1_kernel"
	// KERNEL_QSA_GROUP_KEY_Q8_0 Q8_0 twin of qsa_group_key_kernel: keys read from and written to quantized blocks.
	KERNEL_QSA_GROUP_KEY_Q8_0 KernelName = "qsa_group_key_q8_0_kernel"
	// KERNEL_QSA_SCORE scores every complete compression group of each row (Qwen4's QSA indexer): score[g] =
	// scale * sum_h relu(<q_h, key_g>).
	KERNEL_QSA_SCORE KernelName = "qsa_score_kernel"
	// KERNEL_QSA_SCORE_Q4_1 Q4_1 twin of qsa_score_kernel: group keys read from quantized blocks.
	KERNEL_QSA_SCORE_Q4_1 KernelName = "qsa_score_q4_1_kernel"
	// KERNEL_QSA_SCORE_Q8_0 Q8_0 twin of qsa_score_kernel: group keys read from quantized blocks.
	KERNEL_QSA_SCORE_Q8_0 KernelName = "qsa_score_q8_0_kernel"
	// KERNEL_QSA_SELECT picks the budget highest-scoring complete groups of each row as a threshold: sel = [bits of
	// the budget-th largest score, the last group index that ties it and is still taken]; every group when the row
	// has no more than budget of them.
	KERNEL_QSA_SELECT KernelName = "qsa_select_kernel"
	// KERNEL_QUANTIZE_Q8_0 quantises a dense tensor (fp32 / fp16 / bf16) into block_q8_0 rows at load time, so a
	// safetensors table can live in device memory at 1.0625 B/value like the Q8_0 tensors of a GGUF (the weight-
	// format rule, modelrunner/core/weightFormat.go).
	KERNEL_QUANTIZE_Q8_0 KernelName = "quantize_q8_0_kernel"
	// KERNEL_QUICK_GELU quick-GELU over n floats (eager launch).
	KERNEL_QUICK_GELU KernelName = "quick_gelu_kernel"
	// KERNEL_RAY_MARCH marches every ray through the box [lo, lo + size]^3 in steps of size * sqrt(3) / steps and
	// keeps up to samples steps whose occupancy cell is set.
	KERNEL_RAY_MARCH KernelName = "ray_march_kernel"
	// KERNEL_RELU reLU over n floats (eager launch).
	KERNEL_RELU KernelName = "relu_kernel"
	// KERNEL_RMSNORM_ADD_F16 residual update resid = (resid + RMSNorm(in) * gamma) * outScale, optionally also
	// writing the fp16 copy of the new resid (out16 null = no copy).
	KERNEL_RMSNORM_ADD_F16 KernelName = "rmsnorm_add_f16_kernel"
	// KERNEL_RMSNORM_ADD wide RMSNorm of each row with a fused residual add (eager launch): out = residual +
	// normed(in).
	KERNEL_RMSNORM_ADD KernelName = "rmsnorm_add_kernel"
	// KERNEL_RMSNORM_BWD RMSNorm backward w.r.t. x: dx = r*g - r^3/N * x * sum(g*x), with g = dy * (w + offset) and
	// r = inv.
	KERNEL_RMSNORM_BWD KernelName = "rmsnorm_bwd_kernel"
	// KERNEL_RMSNORM_DW RMSNorm weight gradient: dw[j] += sum_g dy[g,j] * x[g,j] * inv[g] (accumulates into dw).
	KERNEL_RMSNORM_DW KernelName = "rmsnorm_dw_kernel"
	// KERNEL_RMSNORM_F16 RMSNorm (gamma scale, Gemma-4 "standard" form) of fp32 rows into fp16 rows.
	KERNEL_RMSNORM_F16 KernelName = "rmsnorm_f16_kernel"
	// KERNEL_RMSNORM_FWD RMSNorm forward (eager launch), see mgt_rmsnorm_fwd.
	KERNEL_RMSNORM_FWD KernelName = "rmsnorm_fwd_kernel"
	// KERNEL_RMSNORM wide RMSNorm of each row (eager launch).
	KERNEL_RMSNORM KernelName = "rmsnorm_kernel"
	// KERNEL_RMSNORM_GROUPED wide RMSNorm of each group of each row (eager launch): a row of groups*dimM floats is
	// normalised group by group, group g scaled by weight[g*dimM ...].
	KERNEL_RMSNORM_GROUPED KernelName = "rmsnorm_grouped_kernel"
	// KERNEL_ROPE2D3D adjacent-pair multi-axis RoPE (eager launch); see mg_rope2d3d_op.
	KERNEL_ROPE2D3D KernelName = "rope2d3d_kernel"
	// KERNEL_ROPE_AXIAL 2D RoPE of a token batch on neighbouring dims: the first half of a head turns with the token's
	// row, the second with its column, and the frequencies alternate between the two (KERNEL_VISION_ROPE2D gives both
	// the same ones and pairs dims half a head apart).
	KERNEL_ROPE_AXIAL KernelName = "rope_axial_kernel"
	// KERNEL_ROPE_INTERLEAVED_BATCHED_DEV rope_interleaved_batched_kernel with the start position read from state[0]
	// (backend/mathState.go).
	KERNEL_ROPE_INTERLEAVED_BATCHED_DEV KernelName = "rope_interleaved_batched_dev_kernel"
	// KERNEL_ROPE_INTERLEAVED_BATCHED rope_interleaved_kernel over several consecutive rows: row r takes position
	// startPos + r.
	KERNEL_ROPE_INTERLEAVED_BATCHED KernelName = "rope_interleaved_batched_kernel"
	// KERNEL_ROPE_INTERLEAVED_DEV rope_interleaved_kernel with the position read from state[0], so a compiled
	// program serves every decode step (backend/mathState.go).
	KERNEL_ROPE_INTERLEAVED_DEV KernelName = "rope_interleaved_dev_kernel"
	// KERNEL_ROPE_INTERLEAVED adjacent-pair RoPE with the position passed by value, for eager callers that know it
	// at dispatch time (e.g. the TTS flow LM); same rotation as rope_pairwise_kernel.
	KERNEL_ROPE_INTERLEAVED KernelName = "rope_interleaved_kernel"
	// KERNEL_ROPE_INVFREQ inverse RoPE frequencies inv_freq[t] = theta^(-2t/hd), computed once per layer type on the
	// GPU.
	KERNEL_ROPE_INVFREQ KernelName = "rope_invfreq_kernel"
	// KERNEL_ROPE_LEADING RoPE on the first rotDim dims of each head, dim i paired with dim i + rotDim/2, by one position
	// per row or by three-axis (T, H, W) positions whose axes take turns over the frequencies.
	KERNEL_ROPE_LEADING KernelName = "rope_leading_kernel"
	// KERNEL_ROPE_NEOX_KVSTORE neox RoPE for one decode token with the rotated k written straight into the KV cache
	// (eager launch).
	KERNEL_ROPE_NEOX_KVSTORE KernelName = "rope_neox_kvstore_kernel"
	// KERNEL_ROPE_PAIRWISE roPE (adjacent pairs or neox, selected by mode) for one decode token, a batched-decode
	// step or a prefill batch (eager launch).
	KERNEL_ROPE_PAIRWISE KernelName = "rope_pairwise_kernel"
	// KERNEL_ROPE_TRAIN rotary position embedding for training.
	KERNEL_ROPE_TRAIN KernelName = "rope_train_kernel"
	// KERNEL_ROW_SCALE scales each row of a matrix by its own factor (eager launch).
	KERNEL_ROW_SCALE KernelName = "row_scale_kernel"
	// KERNEL_ROWDOT row dot products: out[r] = sum_c a[r, c] * b[r, c].
	KERNEL_ROWDOT KernelName = "rowdot_kernel"
	// KERNEL_SAMPLER_ROUND device sampler: turns per-row top-K candidates into the tokens of one decode round
	// (penalties, greedy or sampling with top-k/min-p/top-p, draft-tree acceptance, grammar rows).
	KERNEL_SAMPLER_ROUND KernelName = "sampler_round_kernel"
	// KERNEL_SCALE scales an array by a constant, out = in * factor (any 1D grid, grid-stride); out may alias in.
	KERNEL_SCALE KernelName = "scale_kernel"
	// KERNEL_SCATTER_ADD_ROWS_SCALED weighted row scatter-add: dst[idx[i], :] += w[i] * src[i, :].
	KERNEL_SCATTER_ADD_ROWS_SCALED KernelName = "scatter_add_rows_scaled_kernel"
	// KERNEL_SCATTER_ROWS row scatter: dst[idx[i], :] = src[i, :].
	KERNEL_SCATTER_ROWS KernelName = "scatter_rows_kernel"
	// KERNEL_SEGMENT_MEAN_POOL mean over the tokens of each sequence (fp32 rows); a sequence of length 0 (padding of
	// a graph-bucketed batch) gives a zero row.
	KERNEL_SEGMENT_MEAN_POOL KernelName = "segment_mean_pool_kernel"
	// KERNEL_SH_ENCODE real spherical harmonics of degree 4 (16 coefficients, the instant-ngp constants) of a unit
	// direction.
	KERNEL_SH_ENCODE KernelName = "sh_encode_kernel"
	// KERNEL_SIGMOID sigmoid over n floats (eager launch). The stride must be the real grid width: callers run it in
	// place and sigmoid is not idempotent.
	KERNEL_SIGMOID KernelName = "sigmoid_kernel"
	// KERNEL_SIGMOID_GATED_ADD adds a row to every stream gated by a per-stream sigmoid: acc[r, s, c] += y[r, c] *
	// scale * sigmoid(logit[r, s]).
	KERNEL_SIGMOID_GATED_ADD KernelName = "sigmoid_gated_add_kernel"
	// KERNEL_SILU siLU over n floats (eager launch).
	KERNEL_SILU KernelName = "silu_kernel"
	// KERNEL_SINCOS_TABLE builds a sin/cos table with angles a_i = pos[r] * f_i; base > 0 gives f_i = exp(-ln(base)
	// * i / denom), else f_i = freqs[i].
	KERNEL_SINCOS_TABLE KernelName = "sincos_table_kernel"
	// KERNEL_SLICE_COLS_BWD column slice backward: dx[r, c] = dy[r, c - start] inside [start, start + len), else 0
	// (writes every element).
	KERNEL_SLICE_COLS_BWD KernelName = "slice_cols_bwd_kernel"
	// KERNEL_SLICE_COLS_FWD column slice forward: y[r, c] = x[r, start + c].
	KERNEL_SLICE_COLS_FWD KernelName = "slice_cols_fwd_kernel"
	// KERNEL_SLICE inner-dimension slice (eager launch).
	KERNEL_SLICE KernelName = "slice_kernel"
	// KERNEL_SOFTCAP_BWD soft-cap backward from the OUTPUT y: dx = dy * (1 - (y / cap)^2).
	KERNEL_SOFTCAP_BWD KernelName = "softcap_bwd_kernel"
	// KERNEL_SOFTCAP_FWD soft-cap forward: y = cap * tanh(x / cap).
	KERNEL_SOFTCAP_FWD KernelName = "softcap_fwd_kernel"
	// KERNEL_SOFTCAP soft-caps n floats (eager launch).
	KERNEL_SOFTCAP KernelName = "softcap_kernel"
	// KERNEL_SOFTMAX_CAUSAL causal row softmax: key c is visible to row r only when c <= rowOffset + r; masked
	// entries are written as 0.
	KERNEL_SOFTMAX_CAUSAL KernelName = "softmax_causal_kernel"
	// KERNEL_SOFTMAX row softmax (eager launch).
	KERNEL_SOFTMAX KernelName = "softmax_kernel"
	// KERNEL_SQRT element-wise square root (eager launch).
	KERNEL_SQRT KernelName = "sqrt_kernel"
	// KERNEL_STFT_CUSTOM_WINDOW custom-window complex STFT (eager launch).
	KERNEL_STFT_CUSTOM_WINDOW KernelName = "stft_custom_window_kernel"
	// KERNEL_STFT hann-window complex STFT (eager launch).
	KERNEL_STFT KernelName = "stft_kernel"
	// KERNEL_SUMSQ_PARTIAL per-block partial sums of squares for the gradient norm: partial[b] = sum of x[i]^2 over
	// elements [b*1024, (b+1)*1024) in fixed order; the host adds the partials in float64.
	KERNEL_SUMSQ_PARTIAL KernelName = "sumsq_partial_kernel"
	// KERNEL_STREAM_READ RMSNorm of the weighted sum of a row's residual streams.
	KERNEL_STREAM_READ KernelName = "stream_read_kernel"
	// KERNEL_STREAM_WRITE mixes a row's residual streams with each other and adds the weighted block output to each.
	KERNEL_STREAM_WRITE KernelName = "stream_write_kernel"
	// KERNEL_SWIGLU swiGLU over n floats (eager launch): out = up * silu(gate).
	KERNEL_SWIGLU KernelName = "swiglu_kernel"
	// KERNEL_TOKEN_SELECT marks the K visible tokens of each row whose index keys score highest, score = sum_h
	// relu(<q_h, key>) * w_h, as a bit mask over the KV slots.
	KERNEL_TOKEN_SELECT KernelName = "token_select_kernel" // #nosec G101 -- the name of a kernel
	// KERNEL_TOKEN_SELECT_Q4_1 Q4_1 twin of token_select_kernel: index keys read from quantized blocks.
	KERNEL_TOKEN_SELECT_Q4_1 KernelName = "token_select_q4_1_kernel"
	// KERNEL_TOKEN_SELECT_Q8_0 Q8_0 twin of token_select_kernel: index keys read from quantized blocks.
	KERNEL_TOKEN_SELECT_Q8_0 KernelName = "token_select_q8_0_kernel" // #nosec G101 -- the name of a kernel
	// KERNEL_TOPK_BATCH single-pass top-K per row by K rounds of block argmax, masking each winner in place.
	KERNEL_TOPK_BATCH KernelName = "topk_batch_kernel"
	// KERNEL_TOPK_STAGE1 two-stage top-K, stage 1: each (group, row) block extracts the top K of its vocab chunk by
	// K rounds of block argmax, masking winners in place.
	KERNEL_TOPK_STAGE1 KernelName = "topk_stage1_kernel"
	// KERNEL_TOPK_STAGE2 two-stage top-K, stage 2: merges the G*K stage-1 candidates of each row into the final top
	// K.
	KERNEL_TOPK_STAGE2 KernelName = "topk_stage2_kernel"
	// KERNEL_TRANSPOSE_PERMUTE permuted transpose of up to 4 dims (eager launch, strides and permutation passed by
	// value).
	KERNEL_TRANSPOSE_PERMUTE KernelName = "transpose_permute_kernel"
	// KERNEL_TRANSPOSE_PLE PLE layout transpose (eager launch); see mg_transpose_ple_op.
	KERNEL_TRANSPOSE_PLE KernelName = "transpose_ple_kernel"
	// KERNEL_VARIANCENORM variance norm of each row (eager launch); see mg_variance_norm_op.
	KERNEL_VARIANCENORM KernelName = "variancenorm_kernel"
	// KERNEL_VARLEN_ATTENTION_F16 bidirectional varlen attention, scale 1, optional symmetric window (only for
	// sequences longer than window+1); tiles with cnt == 0 (padding tiles of a graph-bucketed batch) do nothing.
	KERNEL_VARLEN_ATTENTION_F16 KernelName = "varlen_attention_f16_kernel"
	// KERNEL_VARLEN_ATTENTION_WMMA_F16 bidirectional varlen attention, scale 1, optional symmetric window (only for
	// sequences longer than window+1); tiles with cnt == 0 (padding tiles of a graph-bucketed batch) do nothing.
	KERNEL_VARLEN_ATTENTION_WMMA_F16 KernelName = "varlen_attention_wmma_f16_kernel"
	// KERNEL_VISION_ROPE2D qwen2-VL vision 2D RoPE (eager launch); see mg_vision_rope2d_op.
	KERNEL_VISION_ROPE2D KernelName = "vision_rope2d_kernel"
	// KERNEL_VOLUME_LOSS photometric loss against straight-alpha targets composited on bg: mean squared color error
	// over 3 * rays plus alphaWeight times the mean squared opacity error; writes the gradients and each ray's share
	// of the loss.
	KERNEL_VOLUME_LOSS KernelName = "volume_loss_kernel"
	// KERNEL_VOLUME_RENDER_BWD backward of volume_render_fwd_kernel through suffix sums: dC/dsigma_i = delta_i
	// (T_{i+1} c_i - (Ctot - Cpre_i)), dA/dsigma_i = delta_i (T_{i+1} - (Atot - Apre_i)).
	KERNEL_VOLUME_RENDER_BWD KernelName = "volume_render_bwd_kernel"
	// KERNEL_VOLUME_RENDER_FWD front-to-back volume rendering: w_i = T_i * (1 - exp(-sigma_i * delta_i)), color =
	// sum w_i c_i + bg * (1 - sum w_i).
	KERNEL_VOLUME_RENDER_FWD KernelName = "volume_render_fwd_kernel"
	// KERNEL_WINDOWED_ATTENTION windowed bidirectional attention over token-major tensors (eager launch); see
	// mg_windowed_attention.
	KERNEL_WINDOWED_ATTENTION KernelName = "windowed_attention_kernel"
	// KERNEL_WINDOWED_ATTENTION_WMMA_H128 windowed bidirectional attention on the matrix units for head-width class
	// h128.
	KERNEL_WINDOWED_ATTENTION_WMMA_H128 KernelName = "windowed_attention_wmma_h128_kernel"
	// KERNEL_WINDOWED_ATTENTION_WMMA_H256 windowed bidirectional attention on the matrix units for head-width class
	// h256.
	KERNEL_WINDOWED_ATTENTION_WMMA_H256 KernelName = "windowed_attention_wmma_h256_kernel"
	// KERNEL_WINDOWED_ATTENTION_WMMA_H48 windowed bidirectional attention on the matrix units for head-width class
	// h48.
	KERNEL_WINDOWED_ATTENTION_WMMA_H48 KernelName = "windowed_attention_wmma_h48_kernel"
	// KERNEL_WINDOWED_ATTENTION_WMMA_H512 windowed bidirectional attention on the matrix units for head-width class
	// h512.
	KERNEL_WINDOWED_ATTENTION_WMMA_H512 KernelName = "windowed_attention_wmma_h512_kernel"
	// KERNEL_WINDOWED_ATTENTION_WMMA_H80 windowed bidirectional attention on the matrix units for head-width class
	// h80.
	KERNEL_WINDOWED_ATTENTION_WMMA_H80 KernelName = "windowed_attention_wmma_h80_kernel"
	// KERNEL_WMMA_PEAK DEBUG: raw WMMA throughput probe (no memory traffic), the compute roofline of the WMMA pipe,
	// used by the kernel benchmark; empty without MGT_GEMM_WMMA.
	KERNEL_WMMA_PEAK KernelName = "wmma_peak_kernel"
	// KERNEL_WRITE_ROWS_DEV appends rows at the position held in the state block: dst[(state[0] + r) * rowElems + i]
	// = src[r * rowElems + i].
	KERNEL_WRITE_ROWS_DEV KernelName = "write_rows_dev_kernel"
)

// KernelNames lists every kernel, for module loading and the parity tests.
func KernelNames() []KernelName {
	return []KernelName{
		KERNEL_ACTIVATION_BWD,
		KERNEL_ACTIVATION_FWD,
		KERNEL_ADAMW_STEP,
		KERNEL_ADD_AND_SCALE,
		KERNEL_ADD,
		KERNEL_ADD_RMSNORM,
		KERNEL_ADD_SCALED,
		KERNEL_ATTN_BLOCK_MASS,
		KERNEL_ATTN_BLOCK_MASS_Q4_1,
		KERNEL_ATTN_BLOCK_MASS_Q8_0,
		KERNEL_ATTN_BWD_DELTA,
		KERNEL_ATTN_CHUNK_DS,
		KERNEL_ATTN_CHUNK_SOFTMAX,
		KERNEL_ATTN_SINK_FIX,
		KERNEL_BATCHNORM1D,
		KERNEL_BIAS_ADD,
		KERNEL_BIAS_ADD_NCHW,
		KERNEL_BIAS_ADD_ROWS,
		KERNEL_CACHED_SELF_ATTENTION_BATCHED_DEV,
		KERNEL_CACHED_SELF_ATTENTION_BATCHED,
		KERNEL_CACHED_SELF_ATTENTION_DEV,
		KERNEL_CACHED_SELF_ATTENTION,
		KERNEL_CAST_F32_BF16_2D,
		KERNEL_CAST_F32_BF16,
		KERNEL_CAST_F32_BF16_MUL,
		KERNEL_CAST_F32_BF16_P3,
		KERNEL_CAST_F32_F16_DEVICE_SCALE,
		KERNEL_CAST_F32_F16,
		KERNEL_CAUSAL_CONV1D_BWD_DW,
		KERNEL_CAUSAL_CONV1D_BWD_DX,
		KERNEL_CAUSAL_CONV1D_FWD,
		KERNEL_CAUSAL_CONV1D_SILU,
		KERNEL_CAUSAL_CONV1D_UPDATE_HISTORY,
		KERNEL_CE_ROWS,
		KERNEL_CFG_GUIDANCE,
		KERNEL_CFG_RESCALE,
		KERNEL_CLAMPED_SQUARE_RELU,
		KERNEL_CLAMP,
		KERNEL_COLSUM_ACC,
		KERNEL_CONCAT_DUAL_EMB,
		KERNEL_CONCAT,
		KERNEL_CONV1D,
		KERNEL_CONV2D,
		KERNEL_CONV2D_WMMA,
		KERNEL_CONV_TRANSPOSE1D,
		KERNEL_CONV_TRANSPOSE2D,
		KERNEL_COPY_COLS,
		KERNEL_CROSS_ATTENTION,
		KERNEL_DEINTERLEAVE_HALVES,
		KERNEL_DEINTERLEAVE_QKV,
		KERNEL_DELTA_PRODUCT,
		KERNEL_DELTA_RULE_BWD_D128,
		KERNEL_DELTA_RULE_BWD_D64,
		KERNEL_DELTA_RULE_BWD_WAVE_D128,
		KERNEL_DELTA_RULE_FWD_D128,
		KERNEL_DELTA_RULE_FWD_D64,
		KERNEL_DELTA_RULE_FWD_WAVE_D128,
		KERNEL_DELTA_RULE_REDUCE_HEADS,
		KERNEL_DEPTHWISE_CONV2D,
		KERNEL_DEQUANTIZE,
		KERNEL_DEQUANTIZE_TO_BF16,
		KERNEL_DFT_BASIS,
		KERNEL_ELU,
		KERNEL_EMBEDDING_LOOKUP_BATCHED,
		KERNEL_EMBEDDING_LOOKUP,
		KERNEL_EMBEDDING_LOOKUP_SCALED,
		KERNEL_EULER_SCHEDULE,
		KERNEL_EULER_STEP,
		KERNEL_EXP,
		KERNEL_FILL,
		KERNEL_FIRST_IN_SET,
		KERNEL_FLASH_ABSMAX,
		KERNEL_FLASH_ATTENTION_BWD_DK_H256,
		KERNEL_FLASH_ATTENTION_BWD_DK_H512,
		KERNEL_FLASH_ATTENTION_BWD_DKV_H128,
		KERNEL_FLASH_ATTENTION_BWD_DKV_H64,
		KERNEL_FLASH_ATTENTION_BWD_DQ_H128,
		KERNEL_FLASH_ATTENTION_BWD_DQ_H256,
		KERNEL_FLASH_ATTENTION_BWD_DQ_H512,
		KERNEL_FLASH_ATTENTION_BWD_DQ_H64,
		KERNEL_FLASH_ATTENTION_BWD_DV_H256,
		KERNEL_FLASH_ATTENTION_BWD_DV_H512,
		KERNEL_FLASH_ATTENTION_FWD_H128,
		KERNEL_FLASH_ATTENTION_FWD_H256,
		KERNEL_FLASH_ATTENTION_FWD_H512,
		KERNEL_FLASH_ATTENTION_FWD_H64,
		KERNEL_FLASH_ATTENTION_MASKED,
		KERNEL_FLASH_ATTENTION_MASKED_Q4_1,
		KERNEL_FLASH_ATTENTION_MASKED_Q8_0,
		KERNEL_FLASH_DECODE_MERGE,
		KERNEL_FLASH_DECODE_MERGE_RSINK,
		KERNEL_FLASH_DECODE_MERGE_SINK,
		KERNEL_FLASH_DECODE_PARTIAL,
		KERNEL_FLASH_DECODE_PARTIAL_Q4_1,
		KERNEL_FLASH_DECODE_PARTIAL_Q8_0,
		KERNEL_FLASH_DECODE_PARTIAL_QSA,
		KERNEL_FLASH_DECODE_PARTIAL_QSA_Q4_1,
		KERNEL_FLASH_DECODE_PARTIAL_QSA_Q8_0,
		KERNEL_FLASH_DECODE_PARTIAL_RELB,
		KERNEL_FLASH_DECODE_PARTIAL_RELB_Q4_1,
		KERNEL_FLASH_DECODE_PARTIAL_RELB_Q8_0,
		KERNEL_FLASH_DSC,
		KERNEL_FLASH_PREFILL_WMMA_H128,
		KERNEL_FLASH_PREFILL_WMMA_H128_Q4_1,
		KERNEL_FLASH_PREFILL_WMMA_H128_Q8_0,
		KERNEL_FLASH_PREFILL_WMMA_H128_SINK,
		KERNEL_FLASH_PREFILL_WMMA_H128_SINK_Q4_1,
		KERNEL_FLASH_PREFILL_WMMA_H128_SINK_Q8_0,
		KERNEL_FLASH_PREFILL_WMMA_H256,
		KERNEL_FLASH_PREFILL_WMMA_H256_Q4_1,
		KERNEL_FLASH_PREFILL_WMMA_H256_Q8_0,
		KERNEL_FLASH_PREFILL_WMMA_H48,
		KERNEL_FLASH_PREFILL_WMMA_H48_Q4_1,
		KERNEL_FLASH_PREFILL_WMMA_H48_Q8_0,
		KERNEL_FLASH_PREFILL_WMMA_H512,
		KERNEL_FLASH_PREFILL_WMMA_H512_Q4_1,
		KERNEL_FLASH_PREFILL_WMMA_H512_Q8_0,
		KERNEL_FLASH_PREFILL_WMMA_H80,
		KERNEL_FLASH_PREFILL_WMMA_H80_Q4_1,
		KERNEL_FLASH_PREFILL_WMMA_H80_Q8_0,
		KERNEL_FLASH_PREP_T,
		KERNEL_FLASH_ROWSTATS,
		KERNEL_GATED_DELTA_RULE,
		KERNEL_GATED_RMSNORM_BWD,
		KERNEL_GATED_RMSNORM_DW,
		KERNEL_GATED_RMSNORM_FWD,
		KERNEL_GATHER_LOGITS,
		KERNEL_GATHER_ROWS,
		KERNEL_GEGLU_CAT_F16,
		KERNEL_GEGLU_F16,
		KERNEL_GEGLU,
		KERNEL_GELU,
		KERNEL_GELU_TANH,
		KERNEL_GEMM_AXPBY,
		KERNEL_GEMM_BF16_NN,
		KERNEL_GEMM_BF16_NT,
		KERNEL_GEMM_BF16_TN,
		KERNEL_GEMM_BF16_TT,
		KERNEL_GEMM_F16,
		KERNEL_GEMM_F32,
		KERNEL_GEMM_MMA,
		KERNEL_GEMM_SEGMENT,
		KERNEL_GEMM_SPLITK_REDUCE,
		KERNEL_GEMM_WMMA_F16,
		KERNEL_GEMMA4_VISION_ROPE,
		KERNEL_GEMV_BATCHED_BF16,
		KERNEL_GEMV_BATCHED_F16,
		KERNEL_GEMV_BATCHED_F32,
		KERNEL_GEMV_BATCHED_PQ2_0,
		KERNEL_GEMV_BATCHED_Q4_0,
		KERNEL_GEMV_BATCHED_Q4_1,
		KERNEL_GEMV_BATCHED_Q4_K,
		KERNEL_GEMV_BATCHED_Q5_K,
		KERNEL_GEMV_BATCHED_Q6_K,
		KERNEL_GEMV_BATCHED_Q8_0,
		KERNEL_GEMV_BF16,
		KERNEL_GEMV_F16,
		KERNEL_GEMV_F32,
		KERNEL_GEMV_GATE_UP_Q4_1,
		KERNEL_GEMV_PQ2_0,
		KERNEL_GEMV_Q4_0,
		KERNEL_GEMV_Q4_1,
		KERNEL_GEMV_Q4_K,
		KERNEL_GEMV_Q5_K,
		KERNEL_GEMV_Q6_K,
		KERNEL_GEMV_Q8_0,
		KERNEL_GEMV_RESIDUAL_Q4_K,
		KERNEL_GEMV_X3_Q4_1,
		KERNEL_GLU_BWD,
		KERNEL_GLU_FWD,
		KERNEL_GROUPNORM,
		KERNEL_HADAMARD_TRAIN,
		KERNEL_HADAMARD_TRAIN_WAVE,
		KERNEL_HADAMARD_TRANSFORM,
		KERNEL_HANN_WINDOW,
		KERNEL_HASHGRID_BWD,
		KERNEL_HASHGRID_FWD,
		KERNEL_HC_MIX,
		KERNEL_HEAD_SLICE_BWD,
		KERNEL_HEAD_SLICE_FWD,
		KERNEL_IDEFICS3_MERGE,
		KERNEL_INKLING_CONV_HISTORY,
		KERNEL_INKLING_DEPTH_MIX,
		KERNEL_INKLING_LOOP_MIX,
		KERNEL_INKLING_LOOP_PREP,
		KERNEL_INKLING_ROW_CLIP,
		KERNEL_INKLING_SHORT_CONV,
		KERNEL_KV_SHIFT_K,
		KERNEL_KV_STORE,
		KERNEL_KV_STORE_Q4_1,
		KERNEL_KV_STORE_Q8_0,
		KERNEL_KV_TREE_COMPACT,
		KERNEL_KV_TREE_COMPACT_QUANT,
		KERNEL_L2NORM_BWD,
		KERNEL_L2NORM_FWD,
		KERNEL_L2NORM_QK,
		KERNEL_L2NORM_ROWS,
		KERNEL_LAYERNORM,
		KERNEL_LOG_EPSILON,
		KERNEL_LORA_BT,
		KERNEL_LORA_DT_N1,
		KERNEL_LORA_DT_N2,
		KERNEL_LORA_DT_N4,
		KERNEL_LORA_T_N1,
		KERNEL_LORA_T_N2,
		KERNEL_LORA_T_N4,
		KERNEL_LORA_TAIL,
		KERNEL_LSTM_STEP,
		KERNEL_MEL_FILTER_BANK,
		KERNEL_MEMHEAD_DICT_ADD,
		KERNEL_MEMHEAD_MIX,
		KERNEL_MEMHEAD_SCATTER,
		KERNEL_MOE_BUCKET,
		KERNEL_MOE_COMBINE_FWD,
		KERNEL_MOE_COMBINE,
		KERNEL_MOE_DLOGIT,
		KERNEL_MOE_DOWN_BWD,
		KERNEL_MOE_DOWN_FWD,
		KERNEL_MOE_DOWN_GROUPED_P5_1,
		KERNEL_MOE_DOWN_GROUPED_Q4_1,
		KERNEL_MOE_DOWN_GROUPED_T3_2,
		KERNEL_MOE_DOWN_P5_1,
		KERNEL_MOE_DOWN_Q4_1,
		KERNEL_MOE_DOWN_T3_2,
		KERNEL_MOE_DOWN_WMMA_Q4_1,
		KERNEL_MOE_DW,
		KERNEL_MOE_DXSUM,
		KERNEL_MOE_GATE_UP_BWD,
		KERNEL_MOE_GATE_UP_FWD,
		KERNEL_MOE_GATE_UP_GROUPED_P5_1,
		KERNEL_MOE_GATE_UP_GROUPED_Q4_1,
		KERNEL_MOE_GATE_UP_GROUPED_T3_2,
		KERNEL_MOE_GATE_UP_P5_1,
		KERNEL_MOE_GATE_UP_Q4_1,
		KERNEL_MOE_GATE_UP_SITU_GROUPED_Q4_1,
		KERNEL_MOE_GATE_UP_SITU_Q4_1,
		KERNEL_MOE_GATE_UP_SITU_WMMA_Q4_1,
		KERNEL_MOE_GATE_UP_T3_2,
		KERNEL_MOE_GATE_UP_WMMA_Q4_1,
		KERNEL_MOE_GATE_UP_Q4_0,
		KERNEL_MOE_GATE_UP_Q8_0,
		KERNEL_MOE_GATE_UP_Q4_K,
		KERNEL_MOE_GATE_UP_Q5_K,
		KERNEL_MOE_GATE_UP_Q6_K,
		KERNEL_MOE_GATE_UP_PQ2_0,
		KERNEL_MOE_GATE_UP_PLAIN_P5_1,
		KERNEL_MOE_GATE_UP_FP8B,
		KERNEL_MOE_GATE_UP_MXFP4,
		KERNEL_MOE_GATE_UP_F16,
		KERNEL_MOE_GATE_UP_BF16,
		KERNEL_MOE_GATE_UP_WMMA_Q4_0,
		KERNEL_MOE_GATE_UP_WMMA_Q8_0,
		KERNEL_MOE_GATE_UP_WMMA_Q4_K,
		KERNEL_MOE_GATE_UP_WMMA_Q5_K,
		KERNEL_MOE_GATE_UP_WMMA_Q6_K,
		KERNEL_MOE_GATE_UP_WMMA_PQ2_0,
		KERNEL_MOE_GATE_UP_WMMA_PLAIN_P5_1,
		KERNEL_MOE_GATE_UP_WMMA_FP8B,
		KERNEL_MOE_GATE_UP_WMMA_MXFP4,
		KERNEL_MOE_GATE_UP_WMMA_F16,
		KERNEL_MOE_GATE_UP_WMMA_BF16,
		KERNEL_MOE_GATE_UP_SITU_Q4_0,
		KERNEL_MOE_GATE_UP_SITU_Q8_0,
		KERNEL_MOE_GATE_UP_SITU_Q4_K,
		KERNEL_MOE_GATE_UP_SITU_Q5_K,
		KERNEL_MOE_GATE_UP_SITU_Q6_K,
		KERNEL_MOE_GATE_UP_SITU_PQ2_0,
		KERNEL_MOE_GATE_UP_SITU_PLAIN_P5_1,
		KERNEL_MOE_GATE_UP_SITU_FP8B,
		KERNEL_MOE_GATE_UP_SITU_MXFP4,
		KERNEL_MOE_GATE_UP_SITU_F16,
		KERNEL_MOE_GATE_UP_SITU_BF16,
		KERNEL_MOE_GATE_UP_SITU_WMMA_Q4_0,
		KERNEL_MOE_GATE_UP_SITU_WMMA_Q8_0,
		KERNEL_MOE_GATE_UP_SITU_WMMA_Q4_K,
		KERNEL_MOE_GATE_UP_SITU_WMMA_Q5_K,
		KERNEL_MOE_GATE_UP_SITU_WMMA_Q6_K,
		KERNEL_MOE_GATE_UP_SITU_WMMA_PQ2_0,
		KERNEL_MOE_GATE_UP_SITU_WMMA_PLAIN_P5_1,
		KERNEL_MOE_GATE_UP_SITU_WMMA_FP8B,
		KERNEL_MOE_GATE_UP_SITU_WMMA_MXFP4,
		KERNEL_MOE_GATE_UP_SITU_WMMA_F16,
		KERNEL_MOE_GATE_UP_SITU_WMMA_BF16,
		KERNEL_MOE_UP_Q4_0,
		KERNEL_MOE_UP_Q4_1,
		KERNEL_MOE_UP_Q8_0,
		KERNEL_MOE_UP_Q4_K,
		KERNEL_MOE_UP_Q5_K,
		KERNEL_MOE_UP_Q6_K,
		KERNEL_MOE_UP_PQ2_0,
		KERNEL_MOE_UP_PLAIN_P5_1,
		KERNEL_MOE_UP_FP8B,
		KERNEL_MOE_UP_MXFP4,
		KERNEL_MOE_UP_F16,
		KERNEL_MOE_UP_BF16,
		KERNEL_MOE_UP_WMMA_Q4_0,
		KERNEL_MOE_UP_WMMA_Q4_1,
		KERNEL_MOE_UP_WMMA_Q8_0,
		KERNEL_MOE_UP_WMMA_Q4_K,
		KERNEL_MOE_UP_WMMA_Q5_K,
		KERNEL_MOE_UP_WMMA_Q6_K,
		KERNEL_MOE_UP_WMMA_PQ2_0,
		KERNEL_MOE_UP_WMMA_PLAIN_P5_1,
		KERNEL_MOE_UP_WMMA_FP8B,
		KERNEL_MOE_UP_WMMA_MXFP4,
		KERNEL_MOE_UP_WMMA_F16,
		KERNEL_MOE_UP_WMMA_BF16,
		KERNEL_MOE_DOWN_Q4_0,
		KERNEL_MOE_DOWN_Q8_0,
		KERNEL_MOE_DOWN_Q4_K,
		KERNEL_MOE_DOWN_Q5_K,
		KERNEL_MOE_DOWN_Q6_K,
		KERNEL_MOE_DOWN_PQ2_0,
		KERNEL_MOE_DOWN_PLAIN_P5_1,
		KERNEL_MOE_DOWN_FP8B,
		KERNEL_MOE_DOWN_MXFP4,
		KERNEL_MOE_DOWN_F16,
		KERNEL_MOE_DOWN_BF16,
		KERNEL_MOE_DOWN_WMMA_Q4_0,
		KERNEL_MOE_DOWN_WMMA_Q8_0,
		KERNEL_MOE_DOWN_WMMA_Q4_K,
		KERNEL_MOE_DOWN_WMMA_Q5_K,
		KERNEL_MOE_DOWN_WMMA_Q6_K,
		KERNEL_MOE_DOWN_WMMA_PQ2_0,
		KERNEL_MOE_DOWN_WMMA_PLAIN_P5_1,
		KERNEL_MOE_DOWN_WMMA_FP8B,
		KERNEL_MOE_DOWN_WMMA_MXFP4,
		KERNEL_MOE_DOWN_WMMA_F16,
		KERNEL_MOE_DOWN_WMMA_BF16,
		KERNEL_MOE_ROUTE_BIAS,
		KERNEL_MOE_ROUTE_BIAS_WIDE,
		KERNEL_MOE_ROUTE_WIDE,
		KERNEL_MOE_ROUTE,
		KERNEL_MOE_ROUTER_LOGITS,
		KERNEL_MOE_TILES,
		KERNEL_MOE_TOPK,
		KERNEL_MROPE_ROTATE,
		KERNEL_MUL_BWD,
		KERNEL_MUL_FWD,
		KERNEL_MUL,
		KERNEL_NEAREST_UPSAMPLE2D,
		KERNEL_PACKED_BILSTM,
		KERNEL_PACKED_DEB_ATTN_TILED,
		KERNEL_PACKED_DEB_ATTN_WAVE,
		KERNEL_PACKED_GEMM_F16,
		KERNEL_PACKED_GEMM_F16_WMMA,
		KERNEL_PACKED_RELBIAS_ATTN_WAVE,
		KERNEL_PACKED_SPAN_HIDDEN,
		KERNEL_PACKED_SPAN_NMS,
		KERNEL_PACKED_THRESHOLD_COMPACT,
		KERNEL_PLE_FINISH,
		KERNEL_PLE_NGRAM_GATE,
		KERNEL_PLE_PROJ_GEMV,
		KERNEL_PLE_PROJ_WMMA,
		KERNEL_PLE_UPDATE_BATCHED,
		KERNEL_POOL2D,
		KERNEL_QKNORM,
		KERNEL_QKNORM_KVSTORE,
		KERNEL_QKV_PREP_F16,
		KERNEL_QSA_GROUP_KEY,
		KERNEL_QSA_GROUP_KEY_Q4_1,
		KERNEL_QSA_GROUP_KEY_Q8_0,
		KERNEL_QSA_SCORE,
		KERNEL_QSA_SCORE_Q4_1,
		KERNEL_QSA_SCORE_Q8_0,
		KERNEL_QSA_SELECT,
		KERNEL_QUANTIZE_Q8_0,
		KERNEL_QUICK_GELU,
		KERNEL_RAY_MARCH,
		KERNEL_RELU,
		KERNEL_RMSNORM_ADD_F16,
		KERNEL_RMSNORM_ADD,
		KERNEL_RMSNORM_BWD,
		KERNEL_RMSNORM_DW,
		KERNEL_RMSNORM_F16,
		KERNEL_RMSNORM_FWD,
		KERNEL_RMSNORM,
		KERNEL_RMSNORM_GROUPED,
		KERNEL_ROPE2D3D,
		KERNEL_ROPE_AXIAL,
		KERNEL_ROPE_INTERLEAVED_BATCHED_DEV,
		KERNEL_ROPE_INTERLEAVED_BATCHED,
		KERNEL_ROPE_INTERLEAVED_DEV,
		KERNEL_ROPE_INTERLEAVED,
		KERNEL_ROPE_INVFREQ,
		KERNEL_ROPE_LEADING,
		KERNEL_ROPE_NEOX_KVSTORE,
		KERNEL_ROPE_PAIRWISE,
		KERNEL_ROPE_TRAIN,
		KERNEL_ROW_SCALE,
		KERNEL_ROWDOT,
		KERNEL_SAMPLER_ROUND,
		KERNEL_SCALE,
		KERNEL_SCATTER_ADD_ROWS_SCALED,
		KERNEL_SCATTER_ROWS,
		KERNEL_SEGMENT_MEAN_POOL,
		KERNEL_SH_ENCODE,
		KERNEL_SIGMOID,
		KERNEL_SIGMOID_GATED_ADD,
		KERNEL_SILU,
		KERNEL_SINCOS_TABLE,
		KERNEL_SLICE_COLS_BWD,
		KERNEL_SLICE_COLS_FWD,
		KERNEL_SLICE,
		KERNEL_SOFTCAP_BWD,
		KERNEL_SOFTCAP_FWD,
		KERNEL_SOFTCAP,
		KERNEL_SOFTMAX_CAUSAL,
		KERNEL_SOFTMAX,
		KERNEL_SQRT,
		KERNEL_STFT_CUSTOM_WINDOW,
		KERNEL_STFT,
		KERNEL_SUMSQ_PARTIAL,
		KERNEL_STREAM_READ,
		KERNEL_STREAM_WRITE,
		KERNEL_SWIGLU,
		KERNEL_TOKEN_SELECT,
		KERNEL_TOKEN_SELECT_Q4_1,
		KERNEL_TOKEN_SELECT_Q8_0,
		KERNEL_TOPK_BATCH,
		KERNEL_TOPK_STAGE1,
		KERNEL_TOPK_STAGE2,
		KERNEL_TRANSPOSE_PERMUTE,
		KERNEL_TRANSPOSE_PLE,
		KERNEL_VARIANCENORM,
		KERNEL_VARLEN_ATTENTION_F16,
		KERNEL_VARLEN_ATTENTION_WMMA_F16,
		KERNEL_VISION_ROPE2D,
		KERNEL_VOLUME_LOSS,
		KERNEL_VOLUME_RENDER_BWD,
		KERNEL_VOLUME_RENDER_FWD,
		KERNEL_WINDOWED_ATTENTION,
		KERNEL_WINDOWED_ATTENTION_WMMA_H128,
		KERNEL_WINDOWED_ATTENTION_WMMA_H256,
		KERNEL_WINDOWED_ATTENTION_WMMA_H48,
		KERNEL_WINDOWED_ATTENTION_WMMA_H512,
		KERNEL_WINDOWED_ATTENTION_WMMA_H80,
		KERNEL_WMMA_PEAK,
		KERNEL_WRITE_ROWS_DEV,
	}
}

// KernelName is the canonical name of a Metal shader / ICB kernel entry
// point. Both core/engine/compile (which compiles a KernelProgram into an ICB)
// and platform/metal (which dispatches the same kernels eagerly through
// MathEngine) reference these constants instead of duplicating the literal
// string -- previously each side kept its own copy (65 in core/engine/compile,
// 91 in platform/metal, ~49 overlapping with no link between the two), so a
// rename on one side could silently diverge from the other. The string
// VALUE is the real kernel's exact entry-point name in the .metal source;
// nothing about the Go constant name itself is load-bearing.
//
// All four platforms dispatch by these names: metal (ICB), rocm (HIP graph; the
// names are the entry points of kernels.hsaco), cuda (same, ptx) and cpu (the
// kernel registry replays them as Go functions).
type KernelName = string

// wmmaAttnClasses are the head-width classes of the ROCm gfx12 tiled attention kernels: the
// largest padded head width each class serves and its dense-mode rows per wave. One kernel per
// class so each carries exactly the LDS it needs.
var wmmaAttnClasses = []struct {
	suffix      string
	maxHead     int
	denseRowsPW int
}{{"h48", 48, 32}, {"h80", 80, 32}, {"h128", 128, 16}, {"h256", 256, 16}, {"h512", 512, 16}}

func wmmaAttnClass(headDim int) int {
	pad := (headDim + 15) / 16 * 16
	for i, c := range wmmaAttnClasses {
		if pad <= c.maxHead {
			return i
		}
	}
	return len(wmmaAttnClasses) - 1
}

// FlashPrefillWMMAKernel is the matrix-unit prefill attention kernel for the
// head-dimension class headDim falls into.
func FlashPrefillWMMAKernel(headDim int) KernelName {
	return KernelName("flash_prefill_wmma_" + wmmaAttnClasses[wmmaAttnClass(headDim)].suffix + "_kernel")
}

// WindowedAttentionWMMAKernel is the matrix-unit windowed attention kernel for
// the head-dimension class headDim falls into, with the dense rows one
// threadgroup of it covers.
func WindowedAttentionWMMAKernel(headDim int) (KernelName, int) {
	c := wmmaAttnClasses[wmmaAttnClass(headDim)]
	return KernelName("windowed_attention_wmma_" + c.suffix + "_kernel"), c.denseRowsPW
}

// KV cache quantization formats the batched attention path supports. A format
// name is also the kernel-name infix: kv_store_<fmt>_kernel,
// flash_decode_partial_<fmt>_kernel, flash_prefill_wmma_<class>_<fmt>_kernel.
const (
	KV_QUANT_Q_8_0 = "q8_0" // 36 bytes per 32 values (fp32 scale + 32 int8)
	KV_QUANT_Q_4_1 = "q4_1" // 24 bytes per 32 values (fp32 d, fp32 min + 16 bytes of nibbles)
)

// KVQuantFormats lists every supported KV quantization format.
var KVQuantFormats = []string{KV_QUANT_Q_8_0, KV_QUANT_Q_4_1}

// KVStoreQuantKernel is the quantizing counterpart of kv_store_kernel:
// it stores a dispatch of rows (prefill tile or B decode tokens) into the
// quantized KV pool of format fmt.
func KVStoreQuantKernel(fmt string) KernelName {
	return KernelName("kv_store_" + fmt + "_kernel")
}

// FlashDecodePartialQuantKernel is flash_decode_partial_kernel
// reading K/V from the quantized pool of format fmt.
func FlashDecodePartialQuantKernel(fmt string) KernelName {
	return KernelName("flash_decode_partial_" + fmt + "_kernel")
}

// FlashDecodePartialRelBKernel names the relative-bias partial kernel for the KV pool format ("" = fp32).
func FlashDecodePartialRelBKernel(kvFmt string) KernelName {
	if kvFmt == "" {
		return KERNEL_FLASH_DECODE_PARTIAL_RELB
	}
	return KernelName("flash_decode_partial_relb_" + kvFmt + "_kernel")
}

// FlashDecodePartialQSAKernel names the QSA-restricted partial kernel for the KV pool format ("" = fp32).
func FlashDecodePartialQSAKernel(kvFmt string) KernelName {
	if kvFmt == "" {
		return KERNEL_FLASH_DECODE_PARTIAL_QSA
	}
	return KernelName("flash_decode_partial_qsa_" + kvFmt + "_kernel")
}

// FlashAttentionMaskedKernel names the masked attention kernel for the KV pool format ("" = fp32).
func FlashAttentionMaskedKernel(kvFmt string) KernelName {
	if kvFmt == "" {
		return KERNEL_FLASH_ATTENTION_MASKED
	}
	return KernelName("flash_attention_masked_" + kvFmt + "_kernel")
}

// TokenSelectKernel names the token selection kernel for the KV pool format ("" = fp32).
func TokenSelectKernel(kvFmt string) KernelName {
	if kvFmt == "" {
		return KERNEL_TOKEN_SELECT
	}
	return KernelName("token_select_" + kvFmt + "_kernel")
}

// QSAGroupKeyKernel names the QSA group-key kernel for the KV pool format ("" = fp32).
func QSAGroupKeyKernel(kvFmt string) KernelName {
	if kvFmt == "" {
		return KERNEL_QSA_GROUP_KEY
	}
	return KernelName("qsa_group_key_" + kvFmt + "_kernel")
}

// QSAScoreKernel names the QSA score kernel for the KV pool format ("" = fp32).
func QSAScoreKernel(kvFmt string) KernelName {
	if kvFmt == "" {
		return KERNEL_QSA_SCORE
	}
	return KernelName("qsa_score_" + kvFmt + "_kernel")
}

// FlashPrefillWMMAQuantKernel is FlashPrefillWMMAKernel reading K/V from the
// quantized pool of format fmt.
func FlashPrefillWMMAQuantKernel(headDim int, fmt string) KernelName {
	return KernelName("flash_prefill_wmma_" + wmmaAttnClasses[wmmaAttnClass(headDim)].suffix + "_" + fmt + "_kernel")
}

// KernelSupport is the optional capability a math engine exposes so callers
// can ask whether a named kernel is actually available (a module built before
// a kernel existed, or a GPU class that does not compile it, simply lacks it).
type KernelSupport interface {
	HasKernel(name string) bool
}

// SupportsKVQuant reports whether the engine can run the batched attention path
// against a quantized KV pool of format fmt: the batched quantizing store and
// the batched decode attention must both exist (the tiled prefill kernel is
// optional, the decode kernel covers prefill rows too).
func SupportsKVQuant(engine any, fmt string) bool {
	ks, ok := engine.(KernelSupport)
	if !ok {
		return false
	}
	return ks.HasKernel(KVStoreQuantKernel(fmt)) && ks.HasKernel(FlashDecodePartialQuantKernel(fmt))
}

// MoETierExpertKernel is the gate/up (gateUp) or down kernel of tiered expert units for the matrices of format qt
// (one of MoETierFormats); grouped picks its expert-grouped prefill form (MoEGroupedTierKernels).
func MoETierExpertKernel(gateUp, grouped bool, qt QuantType) KernelName {
	switch {
	case grouped && gateUp && qt == QUANT_T_3_2:
		return KERNEL_MOE_GATE_UP_GROUPED_T3_2
	case grouped && gateUp:
		return KERNEL_MOE_GATE_UP_GROUPED_P5_1
	case grouped && qt == QUANT_T_3_2:
		return KERNEL_MOE_DOWN_GROUPED_T3_2
	case grouped:
		return KERNEL_MOE_DOWN_GROUPED_P5_1
	case gateUp && qt == QUANT_T_3_2:
		return KERNEL_MOE_GATE_UP_T3_2
	case gateUp:
		return KERNEL_MOE_GATE_UP_P5_1
	case qt == QUANT_T_3_2:
		return KERNEL_MOE_DOWN_T3_2
	}
	return KERNEL_MOE_DOWN_P5_1
}
