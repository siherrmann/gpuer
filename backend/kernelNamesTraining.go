package backend

// TrainingKernelNames lists the eager forward/backward kernels the trainer
// (gpuer/trainer) dispatches by name through MathEngine.DispatchKernel.
//
// A kernel that is not listed here is NOT loaded from the module blob: the first
// dispatch fails with `kernel "x" not found`. Add the name here (and to the
// platform shader's include list) in the same change as the kernel.
//
// Sources: platform/rocm/shaders/training_*.hip (verified), the CUDA mirror
// platform/cuda/shaders/training_*.cu and the Metal mirror
// platform/metal/math/shaders/training_*.metal.
func TrainingKernelNames() []string {
	return []string{
		// elementwise (training_elementwise)
		KERNEL_ACTIVATION_FWD, KERNEL_ACTIVATION_BWD,
		// mixture of experts (row gather/scatter per expert)
		KERNEL_SCATTER_ADD_ROWS_SCALED, KERNEL_ROWDOT,
		KERNEL_GLU_FWD, KERNEL_GLU_BWD,
		KERNEL_SOFTCAP_FWD, KERNEL_SOFTCAP_BWD,
		KERNEL_MUL_FWD, KERNEL_MUL_BWD,
		KERNEL_FILL,
		KERNEL_SLICE_COLS_FWD, KERNEL_SLICE_COLS_BWD,
		KERNEL_BIAS_ADD_ROWS, KERNEL_COLSUM_ACC, KERNEL_COPY_COLS, KERNEL_GATHER_ROWS, KERNEL_SCATTER_ROWS,
		KERNEL_HEAD_SLICE_FWD, KERNEL_HEAD_SLICE_BWD,
		// norms (training_norm)
		KERNEL_RMSNORM_FWD, KERNEL_RMSNORM_BWD, KERNEL_RMSNORM_DW,
		KERNEL_L2NORM_FWD, KERNEL_L2NORM_BWD,
		KERNEL_GATED_RMSNORM_FWD, KERNEL_GATED_RMSNORM_BWD, KERNEL_GATED_RMSNORM_DW,
		// rotary + hadamard (training_rope, training_transform)
		KERNEL_ROPE_TRAIN, KERNEL_HADAMARD_TRAIN,
		// loss (training_loss)
		KERNEL_CE_ROWS,
		// attention (training_attention)
		KERNEL_ATTN_BWD_DELTA,
		KERNEL_ATTN_CHUNK_SOFTMAX, KERNEL_ATTN_CHUNK_DS, KERNEL_ATTN_SINK_FIX,
		// the one dense GEMM and its operand kernels (training_gemm2)
		KERNEL_CAST_F32_BF16, KERNEL_CAST_F32_BF16_2D, KERNEL_CAST_F32_BF16_P3, KERNEL_DEQUANTIZE_TO_BF16,
		KERNEL_GEMM_BF16_NT, KERNEL_GEMM_BF16_NN, KERNEL_GEMM_BF16_TN, KERNEL_GEMM_BF16_TT, KERNEL_GEMM_SPLITK_REDUCE,
		// ROCm-only kernels (training_gemm2: see RocmOnlyTrainingKernels)
		KERNEL_WMMA_PEAK, KERNEL_HADAMARD_TRAIN_WAVE, KERNEL_DELTA_RULE_FWD_WAVE_D128, KERNEL_DELTA_RULE_BWD_WAVE_D128, KERNEL_CAST_F32_BF16_MUL, KERNEL_LORA_T_N1, KERNEL_LORA_T_N2, KERNEL_LORA_T_N4, KERNEL_LORA_DT_N1, KERNEL_LORA_DT_N2, KERNEL_LORA_DT_N4, KERNEL_LORA_TAIL, KERNEL_LORA_BT, KERNEL_CAST_F32_F16_DEVICE_SCALE, KERNEL_FLASH_PREP_T, KERNEL_FLASH_ABSMAX, KERNEL_FLASH_DSC, KERNEL_FLASH_ROWSTATS, KERNEL_FLASH_ATTENTION_BWD_DQ_H64, KERNEL_FLASH_ATTENTION_BWD_DQ_H128, KERNEL_FLASH_ATTENTION_BWD_DQ_H256, KERNEL_FLASH_ATTENTION_BWD_DQ_H512, KERNEL_FLASH_ATTENTION_BWD_DKV_H64, KERNEL_FLASH_ATTENTION_BWD_DKV_H128, KERNEL_FLASH_ATTENTION_BWD_DV_H256, KERNEL_FLASH_ATTENTION_BWD_DK_H256, KERNEL_FLASH_ATTENTION_BWD_DV_H512, KERNEL_FLASH_ATTENTION_BWD_DK_H512, KERNEL_FLASH_ATTENTION_FWD_H64, KERNEL_FLASH_ATTENTION_FWD_H128, KERNEL_FLASH_ATTENTION_FWD_H256, KERNEL_FLASH_ATTENTION_FWD_H512,
		// delta net (training_deltanet)
		KERNEL_CAUSAL_CONV1D_FWD, KERNEL_CAUSAL_CONV1D_BWD_DX, KERNEL_CAUSAL_CONV1D_BWD_DW,
		KERNEL_DELTA_RULE_FWD_D64, KERNEL_DELTA_RULE_BWD_D64, KERNEL_DELTA_RULE_FWD_D128, KERNEL_DELTA_RULE_BWD_D128,
		KERNEL_DELTA_RULE_REDUCE_HEADS,
		// grouped mixture of experts (training_moe; owned by the MoE work)
		KERNEL_MOE_TOPK, KERNEL_MOE_BUCKET, KERNEL_MOE_TILES, KERNEL_MOE_GATE_UP_FWD, KERNEL_MOE_DOWN_FWD, KERNEL_MOE_COMBINE_FWD,
		KERNEL_MOE_DOWN_BWD, KERNEL_MOE_GATE_UP_BWD, KERNEL_MOE_DW, KERNEL_MOE_DXSUM, KERNEL_MOE_DLOGIT,
		// optimizer (training_optim)
		KERNEL_SUMSQ_PARTIAL, KERNEL_ADAMW_STEP,
		// neural fields (training_field)
		KERNEL_HASHGRID_FWD, KERNEL_HASHGRID_BWD, KERNEL_RAY_MARCH, KERNEL_SH_ENCODE,
		KERNEL_VOLUME_RENDER_FWD, KERNEL_VOLUME_RENDER_BWD, KERNEL_VOLUME_LOSS,
	}
}

// RocmOnlyTrainingKernels are the kernels of TrainingKernelNames that exist on the ROCm platform only (faster
// variants of a kernel every platform has, or probes). The trainer must use them only when the platform has them;
// the portable kernel they accelerate stays the one code path elsewhere.
func RocmOnlyTrainingKernels() map[string]bool {
	return map[string]bool{KERNEL_WMMA_PEAK: true, KERNEL_HADAMARD_TRAIN_WAVE: true, KERNEL_DELTA_RULE_FWD_WAVE_D128: true, KERNEL_DELTA_RULE_BWD_WAVE_D128: true}
}

// Gemm2Tile is the output tile edge (square) and the threadgroup size of the gemm_bf16_*_kernel family on platform (a driver name). A
// launch has ceil(M / tile) * ceil(N / tile) threadgroups in x and batch * ksplit in y. Metal runs 64 x 64 tiles on 128 threads (small
// tiles keep several threadgroups per core); ROCm and CUDA run 128 x 128 on 256.
func Gemm2Tile(platform string) (tile, threads int) {
	if platform == "metal" {
		return 64, 128
	}
	return 128, 256
}
