//go:build amd64 && !purego

#include "textflag.h"

// AVX2 row dequantizers: quantized weight blocks -> float32, bit-identical to
// the pure-Go dequantRow (same operation order: each value is one int->float
// conversion, one multiply by the block factor, and for K-quants one subtract of
// the min term; no FMA contraction). They let the exact-activation matmul stream
// the weights once at quantized size and feed a float FMA dot product.

// func dequantQ8_0AVX2(w *byte, out *float32, nb int)
TEXT ·dequantQ8_0AVX2(SB), NOSPLIT, $0-24
	MOVQ w+0(FP), SI
	MOVQ out+8(FP), DI
	MOVQ nb+16(FP), CX
	TESTQ CX, CX
	JZ    dq8done

dq8loop:
	MOVWLZX (SI), AX
	VMOVD AX, X1
	VCVTPH2PS X1, X1
	VBROADCASTSS X1, Y1
	VPMOVSXBD 2(SI), Y4
	VPMOVSXBD 10(SI), Y5
	VPMOVSXBD 18(SI), Y6
	VPMOVSXBD 26(SI), Y7
	VCVTDQ2PS Y4, Y4
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VMULPS Y1, Y4, Y4
	VMULPS Y1, Y5, Y5
	VMULPS Y1, Y6, Y6
	VMULPS Y1, Y7, Y7
	VMOVUPS Y4, (DI)
	VMOVUPS Y5, 32(DI)
	VMOVUPS Y6, 64(DI)
	VMOVUPS Y7, 96(DI)
	ADDQ $34, SI
	ADDQ $128, DI
	DECQ CX
	JNZ  dq8loop

dq8done:
	VZEROUPPER
	RET

// func dequantQ4_0AVX2(w *byte, out *float32, nb int)
// GGUF block_q4_0: element j = low nibble of byte j, element j+16 = high nibble.
TEXT ·dequantQ4_0AVX2(SB), NOSPLIT, $0-24
	MOVQ w+0(FP), SI
	MOVQ out+8(FP), DI
	MOVQ nb+16(FP), CX
	MOVL $0x0F0F0F0F, AX
	VMOVD AX, X15
	VPBROADCASTD X15, X15
	MOVL $8, AX
	VMOVD AX, X9
	VPBROADCASTD X9, Y9
	TESTQ CX, CX
	JZ    dq4done

dq4loop:
	MOVWLZX (SI), AX
	VMOVD AX, X1
	VCVTPH2PS X1, X1
	VBROADCASTSS X1, Y1
	VMOVDQU 2(SI), X2
	VPSRLW $4, X2, X3
	VPAND X15, X2, X2
	VPAND X15, X3, X3
	VPMOVZXBD X2, Y4
	VPSRLDQ $8, X2, X2
	VPMOVZXBD X2, Y5
	VPMOVZXBD X3, Y6
	VPSRLDQ $8, X3, X3
	VPMOVZXBD X3, Y7
	VPSUBD Y9, Y4, Y4
	VPSUBD Y9, Y5, Y5
	VPSUBD Y9, Y6, Y6
	VPSUBD Y9, Y7, Y7
	VCVTDQ2PS Y4, Y4
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VMULPS Y1, Y4, Y4
	VMULPS Y1, Y5, Y5
	VMULPS Y1, Y6, Y6
	VMULPS Y1, Y7, Y7
	VMOVUPS Y4, (DI)
	VMOVUPS Y5, 32(DI)
	VMOVUPS Y6, 64(DI)
	VMOVUPS Y7, 96(DI)
	ADDQ $18, SI
	ADDQ $128, DI
	DECQ CX
	JNZ  dq4loop

dq4done:
	VZEROUPPER
	RET

// DEQK converts one 32-value chunk of unsigned quants (qy, low 128 bits qx) to
// floats: value = q * FQ[j] - FM[j], stored at out + 128*j bytes.
#define DEQK(qy, qx, j) \
	VBROADCASTSS (4*(j))(SP), Y8; \
	VBROADCASTSS (32+4*(j))(SP), Y9; \
	VPMOVZXBD qx, Y2; \
	VPSRLDQ $8, qx, X6; \
	VPMOVZXBD X6, Y3; \
	VEXTRACTI128 $1, qy, X7; \
	VPMOVZXBD X7, Y4; \
	VPSRLDQ $8, X7, X7; \
	VPMOVZXBD X7, Y5; \
	VCVTDQ2PS Y2, Y2; \
	VCVTDQ2PS Y3, Y3; \
	VCVTDQ2PS Y4, Y4; \
	VCVTDQ2PS Y5, Y5; \
	VMULPS Y8, Y2, Y2; \
	VMULPS Y8, Y3, Y3; \
	VMULPS Y8, Y4, Y4; \
	VMULPS Y8, Y5, Y5; \
	VSUBPS Y9, Y2, Y2; \
	VSUBPS Y9, Y3, Y3; \
	VSUBPS Y9, Y4, Y4; \
	VSUBPS Y9, Y5, Y5; \
	VMOVUPS Y2, (128*(j))(DI); \
	VMOVUPS Y3, (128*(j)+32)(DI); \
	VMOVUPS Y4, (128*(j)+64)(DI); \
	VMOVUPS Y5, (128*(j)+96)(DI)

// KSCALES decodes the 12 packed bytes at 4(SI) into per-sub-block float factors
// FQ[j]=d*sc_j at 0(SP) and FM[j]=dmin*m_j at 32(SP) (ggml get_scale_min_k4 via
// the 32-bit-word trick). d and dmin are broadcast in Y10 / Y11.
#define KSCALES \
	MOVWLZX (SI), AX; \
	VMOVD AX, X10; \
	VCVTPH2PS X10, X10; \
	VBROADCASTSS X10, Y10; \
	MOVWLZX 2(SI), AX; \
	VMOVD AX, X11; \
	VCVTPH2PS X11, X11; \
	VBROADCASTSS X11, Y11; \
	MOVL 4(SI), R8; \
	MOVL 8(SI), R9; \
	MOVL 12(SI), R10; \
	MOVL R10, R11; \
	SHRL $4, R11; \
	ANDL $0x0F0F0F0F, R11; \
	MOVL R9, R12; \
	SHRL $6, R12; \
	ANDL $0x03030303, R12; \
	SHLL $4, R12; \
	ORL  R12, R11; \
	MOVL R9, R12; \
	ANDL $0x3F3F3F3F, R12; \
	MOVL R8, R13; \
	SHRL $6, R13; \
	ANDL $0x03030303, R13; \
	SHLL $4, R13; \
	ANDL $0x0F0F0F0F, R10; \
	ORL  R13, R10; \
	ANDL $0x3F3F3F3F, R8; \
	SHLQ $32, R10; \
	ORQ  R10, R8; \
	SHLQ $32, R11; \
	ORQ  R11, R12; \
	VMOVQ R8, X2; \
	VPMOVZXBD X2, Y2; \
	VCVTDQ2PS Y2, Y2; \
	VMULPS Y10, Y2, Y2; \
	VMOVUPS Y2, 0(SP); \
	VMOVQ R12, X3; \
	VPMOVZXBD X3, Y3; \
	VCVTDQ2PS Y3, Y3; \
	VMULPS Y11, Y3, Y3; \
	VMOVUPS Y3, (32+0)(SP)

#define DEQKPAIR(qoff, j) \
	VMOVDQU qoff(SI), Y14; \
	VPAND Y15, Y14, Y0; \
	VPSRLW $4, Y14, Y1; \
	VPAND Y15, Y1, Y1; \
	DEQK(Y0, X0, j); \
	DEQK(Y1, X1, j+1)

// func dequantQ4_KAVX2(w *byte, out *float32, nsb int)
TEXT ·dequantQ4_KAVX2(SB), NOSPLIT, $64-24
	MOVQ w+0(FP), SI
	MOVQ out+8(FP), DI
	MOVQ nsb+16(FP), CX
	MOVL $0x0F0F0F0F, AX
	VMOVD AX, X15
	VPBROADCASTD X15, Y15
	TESTQ CX, CX
	JZ    dq4kdone

dq4kloop:
	KSCALES
	DEQKPAIR(16, 0)
	DEQKPAIR(48, 2)
	DEQKPAIR(80, 4)
	DEQKPAIR(112, 6)
	ADDQ $144, SI
	ADDQ $1024, DI
	DECQ CX
	JNZ  dq4kloop

dq4kdone:
	VZEROUPPER
	RET

// Q5_K: as Q4_K plus bit j of qh[l] (moved to bit 4) merged into the quant.
#define DQ5BITS_L(s) VPSLLW $s, Y13, Y6
#define DQ5BITS_R(s) VPSRLW $s, Y13, Y6
#define DQ5BITS_0() VMOVDQA Y13, Y6

#define DEQ5PAIR(qoff, j, LOBITS, HIBITS) \
	VMOVDQU qoff(SI), Y14; \
	VPAND Y15, Y14, Y0; \
	VPSRLW $4, Y14, Y1; \
	VPAND Y15, Y1, Y1; \
	LOBITS; \
	VPAND Y12, Y6, Y6; \
	VPOR Y6, Y0, Y0; \
	HIBITS; \
	VPAND Y12, Y6, Y6; \
	VPOR Y6, Y1, Y1; \
	DEQK(Y0, X0, j); \
	DEQK(Y1, X1, j+1)

// func dequantQ5_KAVX2(w *byte, out *float32, nsb int)
TEXT ·dequantQ5_KAVX2(SB), NOSPLIT, $64-24
	MOVQ w+0(FP), SI
	MOVQ out+8(FP), DI
	MOVQ nsb+16(FP), CX
	MOVL $0x0F0F0F0F, AX
	VMOVD AX, X15
	VPBROADCASTD X15, Y15
	MOVL $0x10101010, AX
	VMOVD AX, X12
	VPBROADCASTD X12, Y12
	TESTQ CX, CX
	JZ    dq5kdone

dq5kloop:
	KSCALES
	VMOVDQU 16(SI), Y13
	DEQ5PAIR(48, 0, DQ5BITS_L(4), DQ5BITS_L(3))
	DEQ5PAIR(80, 2, DQ5BITS_L(2), DQ5BITS_L(1))
	DEQ5PAIR(112, 4, DQ5BITS_0(), DQ5BITS_R(1))
	DEQ5PAIR(144, 6, DQ5BITS_R(2), DQ5BITS_R(3))
	ADDQ $176, SI
	ADDQ $1024, DI
	DECQ CX
	JNZ  dq5kloop

dq5kdone:
	VZEROUPPER
	RET

// Q6_K. Register plan: Y15=0x0F, Y14=0x30, Y13=0x20 (bytes); X1 = d (float).
// A chunk builds its 32 signed quants (q6 - 32) in Y2; elements 0..15 scale by
// d*sc[so], 16..31 by d*sc[so+1]. out byte offset = 512*half + 128*chunk.
#define DQ6LOW(qloff) \
	VMOVDQU qloff(SI), Y2; \
	VPAND Y15, Y2, Y2

#define DQ6HIGH(qloff) \
	VMOVDQU qloff(SI), Y2; \
	VPSRLW $4, Y2, Y2; \
	VPAND Y15, Y2, Y2

#define DQ6OUT(ooff, so) \
	VPAND Y14, Y3, Y3; \
	VPOR Y3, Y2, Y2; \
	VPSUBB Y13, Y2, Y2; \
	VPMOVSXBD X2, Y4; \
	VPSRLDQ $8, X2, X6; \
	VPMOVSXBD X6, Y5; \
	VEXTRACTI128 $1, Y2, X7; \
	VPMOVSXBD X7, Y6; \
	VPSRLDQ $8, X7, X7; \
	VPMOVSXBD X7, Y7; \
	MOVBQSX so(R8), AX; \
	VMOVD AX, X8; \
	VCVTDQ2PS X8, X8; \
	VMULSS X1, X8, X8; \
	VBROADCASTSS X8, Y8; \
	MOVBQSX (so+1)(R8), BX; \
	VMOVD BX, X9; \
	VCVTDQ2PS X9, X9; \
	VMULSS X1, X9, X9; \
	VBROADCASTSS X9, Y9; \
	VCVTDQ2PS Y4, Y4; \
	VCVTDQ2PS Y5, Y5; \
	VCVTDQ2PS Y6, Y6; \
	VCVTDQ2PS Y7, Y7; \
	VMULPS Y8, Y4, Y4; \
	VMULPS Y8, Y5, Y5; \
	VMULPS Y9, Y6, Y6; \
	VMULPS Y9, Y7, Y7; \
	VMOVUPS Y4, (ooff)(DI); \
	VMOVUPS Y5, (ooff+32)(DI); \
	VMOVUPS Y6, (ooff+64)(DI); \
	VMOVUPS Y7, (ooff+96)(DI)

#define DQ6HALF(qlo, qho, oo, so) \
	DQ6LOW(qlo); \
	VMOVDQU qho(SI), Y3; \
	VPSLLW $4, Y3, Y3; \
	DQ6OUT(oo, so); \
	DQ6LOW(qlo+32); \
	VMOVDQU qho(SI), Y3; \
	VPSLLW $2, Y3, Y3; \
	DQ6OUT(oo+128, so+2); \
	DQ6HIGH(qlo); \
	VMOVDQU qho(SI), Y3; \
	DQ6OUT(oo+256, so+4); \
	DQ6HIGH(qlo+32); \
	VMOVDQU qho(SI), Y3; \
	VPSRLW $2, Y3, Y3; \
	DQ6OUT(oo+384, so+6)

// func dequantQ6_KAVX2(w *byte, out *float32, nsb int)
TEXT ·dequantQ6_KAVX2(SB), NOSPLIT, $0-24
	MOVQ w+0(FP), SI
	MOVQ out+8(FP), DI
	MOVQ nsb+16(FP), CX
	MOVL $0x0F0F0F0F, AX
	VMOVD AX, X15
	VPBROADCASTD X15, Y15
	MOVL $0x30303030, AX
	VMOVD AX, X14
	VPBROADCASTD X14, Y14
	MOVL $0x20202020, AX
	VMOVD AX, X13
	VPBROADCASTD X13, Y13
	TESTQ CX, CX
	JZ    dq6done

dq6loop:
	MOVWLZX 208(SI), AX
	VMOVD AX, X1
	VCVTPH2PS X1, X1
	LEAQ 192(SI), R8
	DQ6HALF(0, 128, 0, 0)
	DQ6HALF(64, 160, 512, 8)
	ADDQ $210, SI
	ADDQ $1024, DI
	DECQ CX
	JNZ  dq6loop

dq6done:
	VZEROUPPER
	RET

// func dotF32x2x4AVX2(w0, w1, a *float32, lda, n int, out *[8]float64)
// n must be a multiple of 4. Every 4 floats of the two weight rows and the four activation rows are widened to doubles
// (VCVTPS2PD) and fused into eight float64 accumulators, so products are exact and the sums round only in float64.
TEXT ·dotF32x2x4AVX2(SB), NOSPLIT, $0-48
	MOVQ w0+0(FP), SI
	MOVQ w1+8(FP), R12
	MOVQ a+16(FP), DI
	MOVQ lda+24(FP), BX
	MOVQ n+32(FP), CX
	MOVQ out+40(FP), R8
	SHLQ $2, BX
	LEAQ (DI)(BX*1), R9
	LEAQ (R9)(BX*1), R10
	LEAQ (R10)(BX*1), R11
	VXORPD Y0, Y0, Y0
	VXORPD Y1, Y1, Y1
	VXORPD Y2, Y2, Y2
	VXORPD Y3, Y3, Y3
	VXORPD Y4, Y4, Y4
	VXORPD Y5, Y5, Y5
	VXORPD Y6, Y6, Y6
	VXORPD Y7, Y7, Y7
	SHRQ $2, CX
	JZ   d24reduce

d24loop:
	VCVTPS2PD (SI), Y8
	VCVTPS2PD (R12), Y9
	VCVTPS2PD (DI), Y10
	VCVTPS2PD (R9), Y11
	VCVTPS2PD (R10), Y12
	VCVTPS2PD (R11), Y13
	VFMADD231PD Y10, Y8, Y0
	VFMADD231PD Y10, Y9, Y4
	VFMADD231PD Y11, Y8, Y1
	VFMADD231PD Y11, Y9, Y5
	VFMADD231PD Y12, Y8, Y2
	VFMADD231PD Y12, Y9, Y6
	VFMADD231PD Y13, Y8, Y3
	VFMADD231PD Y13, Y9, Y7
	ADDQ $16, SI
	ADDQ $16, R12
	ADDQ $16, DI
	ADDQ $16, R9
	ADDQ $16, R10
	ADDQ $16, R11
	DECQ CX
	JNZ  d24loop

d24reduce:
	VEXTRACTF128 $1, Y0, X8
	VADDPD X8, X0, X0
	VHADDPD X0, X0, X0
	VMOVSD X0, 0(R8)
	VEXTRACTF128 $1, Y1, X8
	VADDPD X8, X1, X1
	VHADDPD X1, X1, X1
	VMOVSD X1, 8(R8)
	VEXTRACTF128 $1, Y2, X8
	VADDPD X8, X2, X2
	VHADDPD X2, X2, X2
	VMOVSD X2, 16(R8)
	VEXTRACTF128 $1, Y3, X8
	VADDPD X8, X3, X3
	VHADDPD X3, X3, X3
	VMOVSD X3, 24(R8)
	VEXTRACTF128 $1, Y4, X8
	VADDPD X8, X4, X4
	VHADDPD X4, X4, X4
	VMOVSD X4, 32(R8)
	VEXTRACTF128 $1, Y5, X8
	VADDPD X8, X5, X5
	VHADDPD X5, X5, X5
	VMOVSD X5, 40(R8)
	VEXTRACTF128 $1, Y6, X8
	VADDPD X8, X6, X6
	VHADDPD X6, X6, X6
	VMOVSD X6, 48(R8)
	VEXTRACTF128 $1, Y7, X8
	VADDPD X8, X7, X7
	VHADDPD X7, X7, X7
	VMOVSD X7, 56(R8)
	VZEROUPPER
	RET

// Per-lane shift counts for PQ2_0 code extraction: codes 0..7 of a 16-code dword, then 8..15.
DATA pq2ShiftLo<>+0(SB)/4, $0
DATA pq2ShiftLo<>+4(SB)/4, $2
DATA pq2ShiftLo<>+8(SB)/4, $4
DATA pq2ShiftLo<>+12(SB)/4, $6
DATA pq2ShiftLo<>+16(SB)/4, $8
DATA pq2ShiftLo<>+20(SB)/4, $10
DATA pq2ShiftLo<>+24(SB)/4, $12
DATA pq2ShiftLo<>+28(SB)/4, $14
GLOBL pq2ShiftLo<>(SB), RODATA|NOPTR, $32
DATA pq2ShiftHi<>+0(SB)/4, $16
DATA pq2ShiftHi<>+4(SB)/4, $18
DATA pq2ShiftHi<>+8(SB)/4, $20
DATA pq2ShiftHi<>+12(SB)/4, $22
DATA pq2ShiftHi<>+16(SB)/4, $24
DATA pq2ShiftHi<>+20(SB)/4, $26
DATA pq2ShiftHi<>+24(SB)/4, $28
DATA pq2ShiftHi<>+28(SB)/4, $30
GLOBL pq2ShiftHi<>(SB), RODATA|NOPTR, $32

// func dequantPQ2_0AVX2(w *byte, out *float32, nb int)
// Prism block_pq2_0: half scale + 32 bytes of 2-bit codes (element j = bits (j%4)*2 of byte j/4);
// value = (code-1)*scale. Per 4-byte group (16 codes): broadcast, variable-shift, mask, convert,
// subtract 1, scale -- the same operation order as dequantPQ2_0.
TEXT ·dequantPQ2_0AVX2(SB), NOSPLIT, $0-24
	MOVQ w+0(FP), SI
	MOVQ out+8(FP), DI
	MOVQ nb+16(FP), CX
	VMOVDQU pq2ShiftLo<>(SB), Y10
	VMOVDQU pq2ShiftHi<>(SB), Y11
	MOVL $3, AX
	VMOVD AX, X12
	VPBROADCASTD X12, Y12
	MOVL $0x3F800000, AX
	VMOVD AX, X13
	VPBROADCASTD X13, Y13
	TESTQ CX, CX
	JZ    dqp2done

dqp2loop:
	MOVWLZX (SI), AX
	VMOVD AX, X1
	VCVTPH2PS X1, X1
	VBROADCASTSS X1, Y1
	MOVQ $8, BX
	LEAQ 2(SI), R8
	MOVQ DI, R9

dqp2grp:
	VPBROADCASTD (R8), Y2
	VPSRLVD Y10, Y2, Y3
	VPSRLVD Y11, Y2, Y4
	VPAND Y12, Y3, Y3
	VPAND Y12, Y4, Y4
	VCVTDQ2PS Y3, Y3
	VCVTDQ2PS Y4, Y4
	VSUBPS Y13, Y3, Y3
	VSUBPS Y13, Y4, Y4
	VMULPS Y1, Y3, Y3
	VMULPS Y1, Y4, Y4
	VMOVUPS Y3, (R9)
	VMOVUPS Y4, 32(R9)
	ADDQ $4, R8
	ADDQ $64, R9
	DECQ BX
	JNZ  dqp2grp

	ADDQ $34, SI
	ADDQ $512, DI
	DECQ CX
	JNZ  dqp2loop

dqp2done:
	VZEROUPPER
	RET

// func dequantQ4_1AVX2(w *byte, out *float32, nb int)
// GGUF block_q4_1: half d, half m, then 16 nibble bytes (element j = low nibble of byte j, j+16 = high nibble);
// w = q*d + m, computed as an unfused multiply then add so it is bit-identical to the Go dequantizer.
TEXT ·dequantQ4_1AVX2(SB), NOSPLIT, $0-24
	MOVQ w+0(FP), SI
	MOVQ out+8(FP), DI
	MOVQ nb+16(FP), CX
	MOVL $0x0F0F0F0F, AX
	VMOVD AX, X15
	VPBROADCASTD X15, X15
	TESTQ CX, CX
	JZ    dq41done

dq41loop:
	VMOVD (SI), X1
	VCVTPH2PS X1, X1
	VBROADCASTSS X1, Y10
	VPSHUFD $0x55, X1, X11
	VBROADCASTSS X11, Y11
	VMOVDQU 4(SI), X2
	VPSRLW $4, X2, X3
	VPAND X15, X2, X2
	VPAND X15, X3, X3
	VPMOVZXBD X2, Y4
	VPSRLDQ $8, X2, X2
	VPMOVZXBD X2, Y5
	VPMOVZXBD X3, Y6
	VPSRLDQ $8, X3, X3
	VPMOVZXBD X3, Y7
	VCVTDQ2PS Y4, Y4
	VCVTDQ2PS Y5, Y5
	VCVTDQ2PS Y6, Y6
	VCVTDQ2PS Y7, Y7
	VMULPS Y10, Y4, Y4
	VMULPS Y10, Y5, Y5
	VMULPS Y10, Y6, Y6
	VMULPS Y10, Y7, Y7
	VADDPS Y11, Y4, Y4
	VADDPS Y11, Y5, Y5
	VADDPS Y11, Y6, Y6
	VADDPS Y11, Y7, Y7
	VMOVUPS Y4, (DI)
	VMOVUPS Y5, 32(DI)
	VMOVUPS Y6, 64(DI)
	VMOVUPS Y7, 96(DI)
	ADDQ $20, SI
	ADDQ $128, DI
	DECQ CX
	JNZ  dq41loop

dq41done:
	VZEROUPPER
	RET
