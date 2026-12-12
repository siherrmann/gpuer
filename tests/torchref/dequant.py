"""Independent numpy implementations of the GGUF block formats.

Transcribed from ggml's dequantize_row_* reference functions, deliberately
without consulting this repo's Metal kernels or Go oracles. That independence is
the entire point: cpuQ4KGemv in tests/shaders encoded a WRONG Q4_K sub-block
layout for several rounds and its test passed the whole time, because a kernel
compared against an oracle that shares its misunderstanding agrees with the bug.

Layouts, per ggml:
  q4_0  18 B / 32: half d, then 16 bytes; value j<16 = (q[j] & 0xF) - 8,
                   value j+16 = (q[j] >> 4) - 8.
  q8_0  34 B / 32: half d, then 32 int8.
  q4_K 144 B /256: half d, half dmin, 12 packed 6-bit scale/min pairs, 128
                   nibble bytes. Each 64-value group takes the LOW nibbles of
                   q[0..31] with scale `is`, then the HIGH nibbles of those SAME
                   bytes with scale `is+1`.
  q5_K 176 B /256: as q4_K plus qh[32] carrying one 5th bit per value; bit s of
                   qh[l] belongs to sub-block s, index l.
  q6_K 210 B /256: ql[128], qh[64], 16 int8 scales, half d at offset 208.
  pq2_0 34 B /128: half d, 32 B of 2-bit codes; w = (code - 1) * d.
"""
import numpy as np


def _half(b, off):
    return np.frombuffer(b[off:off + 2].tobytes(), dtype="<f2")[0].astype(np.float64)


def _scale_min_k4(j, sc):
    """ggml get_scale_min_k4: the 6-bit scale/min pack shared by Q4_K and Q5_K."""
    if j < 4:
        return sc[j] & 63, sc[j + 4] & 63
    return ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))


def dequant_row(fmt, row, in_dim):
    out = np.zeros(in_dim, dtype=np.float64)
    if fmt == "q4_0":
        for b in range((in_dim + 31) // 32):
            blk = row[b * 18:(b + 1) * 18]
            d = _half(blk, 0)
            for j in range(32):
                idx = b * 32 + j
                if idx >= in_dim:
                    break
                q = int(blk[2 + (j % 16)])
                v = (q & 0x0F) if j < 16 else (q >> 4)
                out[idx] = d * (v - 8)
    elif fmt == "q8_0":
        for b in range((in_dim + 31) // 32):
            blk = row[b * 34:(b + 1) * 34]
            d = _half(blk, 0)
            for j in range(32):
                idx = b * 32 + j
                if idx >= in_dim:
                    break
                out[idx] = d * np.int8(blk[2 + j])
    elif fmt in ("q4_K", "q5_K"):
        sz = 144 if fmt == "q4_K" else 176
        for sb in range((in_dim + 255) // 256):
            blk = row[sb * sz:(sb + 1) * sz]
            d, dmin = _half(blk, 0), _half(blk, 2)
            scales = blk[4:16]
            qs = blk[16:144] if fmt == "q4_K" else blk[48:176]
            qh = None if fmt == "q4_K" else blk[16:48]
            for j in range(256):
                idx = sb * 256 + j
                if idx >= in_dim:
                    break
                s, l = j // 32, j % 32
                sc, mn = _scale_min_k4(s, scales)
                nib = int(qs[(s // 2) * 32 + l])
                q = (nib & 0x0F) if (s % 2 == 0) else (nib >> 4)
                if qh is not None:
                    q |= ((int(qh[l]) >> s) & 1) << 4
                out[idx] = q * d * float(sc) - dmin * float(mn)
    elif fmt == "q6_K":
        for sb in range((in_dim + 255) // 256):
            blk = row[sb * 210:(sb + 1) * 210]
            ql, qh, scales = blk[0:128], blk[128:192], blk[192:208]
            d = _half(blk, 208)
            for n in (0, 128):
                for l in range(32):
                    is_ = n // 16 + l // 16
                    qlA, qlB, qhX = int(ql[n // 2 + l]), int(ql[n // 2 + l + 32]), int(qh[n // 4 + l])
                    qs = [
                        ((qlA & 0x0F) | (((qhX >> 0) & 3) << 4)) - 32,
                        ((qlB & 0x0F) | (((qhX >> 2) & 3) << 4)) - 32,
                        ((qlA >> 4) | (((qhX >> 4) & 3) << 4)) - 32,
                        ((qlB >> 4) | (((qhX >> 6) & 3) << 4)) - 32,
                    ]
                    for t in range(4):
                        idx = sb * 256 + n + l + 32 * t
                        if idx >= in_dim:
                            continue
                        out[idx] = d * np.int8(scales[is_ + 2 * t]) * qs[t]
    elif fmt == "pq2_0":
        # Prism ternary g128: 34 B / 128 weights = half d, then 32 B of 2-bit codes;
        # weight j = ((qs[j/4] >> (2*(j%4))) & 3) - 1) * d  (00=-1, 01=0, 10=+1, 11=+2).
        for b in range((in_dim + 127) // 128):
            blk = row[b * 34:(b + 1) * 34]
            d = _half(blk, 0)
            qs = np.asarray(blk[2:34], dtype=np.int64)
            codes = ((qs[:, None] >> (2 * np.arange(4))[None, :]) & 3).reshape(-1)
            n = min(128, in_dim - b * 128)
            out[b * 128:b * 128 + n] = d * (codes[:n] - 1).astype(np.float64)
    else:
        raise ValueError("unknown format " + fmt)
    return out


def dequant_matrix(fmt, blob, out_dim, in_dim):
    bytes_per = {"q4_0": 18, "q8_0": 34, "q4_K": 144, "q5_K": 176, "q6_K": 210, "pq2_0": 34}[fmt]
    elems = 32 if fmt in ("q4_0", "q8_0") else (128 if fmt == "pq2_0" else 256)
    row_bytes = ((in_dim + elems - 1) // elems) * bytes_per
    W = np.zeros((out_dim, in_dim), dtype=np.float64)
    for r in range(out_dim):
        W[r] = dequant_row(fmt, blob[r * row_bytes:(r + 1) * row_bytes], in_dim)
    return W
