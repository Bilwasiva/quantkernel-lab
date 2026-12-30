"""Bit-accurate OCP FP8 (E4M3/E5M2), FP4 (E2M1), INT4/INT8, MXFP4 & NVFP4 microscaling emulators."""

from __future__ import annotations

import bisect
import math
from typing import List, Sequence, Tuple

# Exact OCP FP4 E2M1 positive representable magnitudes (1 sign bit, 2 exp bits, 1 mantissa bit)
FP4_E2M1_LEVELS: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_MAX = 6.0
FP8_E4M3_MAX = 448.0
FP8_E5M2_MAX = 57344.0


def _build_positive_fp_grid(exp_bits: int, mant_bits: int, bias: int, max_finite: float) -> Tuple[float, ...]:
    """Enumerate every exact non-negative finite representable value for an IEEE/OCP minifloat format."""
    vals = {0.0}
    num_exp = 1 << exp_bits
    num_mant = 1 << mant_bits
    # Subnormals (exp_field == 0)
    for m in range(1, num_mant):
        v = (m / num_mant) * (2.0 ** (1 - bias))
        if v <= max_finite:
            vals.add(v)
    # Normals (exp_field >= 1)
    for e in range(1, num_exp):
        for m in range(num_mant):
            v = (1.0 + m / num_mant) * (2.0 ** (e - bias))
            if v <= max_finite:
                vals.add(v)
    return tuple(sorted(vals))


_FP8_E4M3_GRID: Tuple[float, ...] = _build_positive_fp_grid(4, 3, 7, FP8_E4M3_MAX)
_FP8_E5M2_GRID: Tuple[float, ...] = _build_positive_fp_grid(5, 2, 15, FP8_E5M2_MAX)


def _round_to_grid(val: float, grid: Tuple[float, ...]) -> float:
    """Round scalar to nearest representable minifloat magnitude using tie-to-even."""
    if val == 0.0:
        return 0.0
    sign = -1.0 if val < 0.0 else 1.0
    mag = abs(val)
    if mag >= grid[-1]:
        return sign * grid[-1]
    idx = bisect.bisect_left(grid, mag)
    if idx == 0:
        return sign * grid[0]
    lo = grid[idx - 1]
    hi = grid[idx]
    d_lo = mag - lo
    d_hi = hi - mag
    if d_lo < d_hi:
        chosen = lo
    elif d_hi < d_lo:
        chosen = hi
    else:
        # Exact tie: round to even index in the monotonically sorted grid
        chosen = hi if (idx % 2 == 0) else lo
    return sign * chosen


def quantize_fp8_e4m3_scalar(x: float) -> float:
    return _round_to_grid(x, _FP8_E4M3_GRID)


def quantize_fp8_e5m2_scalar(x: float) -> float:
    return _round_to_grid(x, _FP8_E5M2_GRID)


def quantize_fp4_e2m1_scalar(x: float) -> float:
    return _round_to_grid(x, FP4_E2M1_LEVELS)


def _max_abs_matrix(mat: Sequence[Sequence[float]]) -> float:
    m = 0.0
    for row in mat:
        for v in row:
            av = abs(v)
            if av > m:
                m = av
    return m


def quantize_int_tensor(mat: Sequence[Sequence[float]], bits: int = 8) -> List[List[float]]:
    """Symmetric per-tensor INT quantization (e.g., INT8 [-127,127] or INT4 [-7,7])."""
    qmax = (1 << (bits - 1)) - 1
    amax = _max_abs_matrix(mat)
    if amax == 0.0:
        return [[0.0 for _ in row] for row in mat]
    scale = amax / qmax
    inv = 1.0 / scale
    out: List[List[float]] = []
    for row in mat:
        qrow = []
        for v in row:
            q = round(v * inv)
            if q > qmax:
                q = qmax
            elif q < -qmax:
                q = -qmax
            qrow.append(q * scale)
        out.append(qrow)
    return out


def quantize_fp8_tensor(mat: Sequence[Sequence[float]], fmt: str = "e4m3") -> List[List[float]]:
    """Per-tensor FP8 quantization (E4M3 or E5M2) with global FP32 dynamic scaling."""
    if fmt == "e4m3":
        fmax = FP8_E4M3_MAX
        qfn = quantize_fp8_e4m3_scalar
    elif fmt == "e5m2":
        fmax = FP8_E5M2_MAX
        qfn = quantize_fp8_e5m2_scalar
    else:
        raise ValueError(f"Unsupported FP8 format: {fmt}")

    amax = _max_abs_matrix(mat)
    if amax == 0.0:
        return [[0.0 for _ in row] for row in mat]
    scale = amax / fmax
    inv = 1.0 / scale
    return [[qfn(v * inv) * scale for v in row] for row in mat]


def quantize_mxfp4_block(mat: Sequence[Sequence[float]], block_size: int = 32) -> List[List[float]]:
    """
    OCP Microscaling FP4 (MXFP4): groups of `block_size` elements along the reduction axis
    share a power-of-two E8M0 block scale exponent (effective 4 + 8/block_size bits/param).
    """
    out: List[List[float]] = []
    for row in mat:
        n = len(row)
        qrow: List[float] = []
        for start in range(0, n, block_size):
            blk = row[start : start + block_size]
            bmax = max((abs(v) for v in blk), default=0.0)
            if bmax == 0.0:
                qrow.extend(0.0 for _ in blk)
                continue
            # Shared E8M0 power-of-2 exponent so max(blk)/scale <= FP4_MAX
            exp = math.ceil(math.log2(bmax / FP4_MAX))
            exp = max(-127, min(127, exp))
            scale = math.ldexp(1.0, exp)
            inv = 1.0 / scale
            qrow.extend(quantize_fp4_e2m1_scalar(v * inv) * scale for v in blk)
        out.append(qrow)
    return out


def quantize_nvfp4_block(mat: Sequence[Sequence[float]], block_size: int = 16) -> List[List[float]]:
    """
    NVIDIA Blackwell Microscaling FP4 (NVFP4): dual-level scaling combining a global FP32
    tensor scale with fine-grained FP8 E4M3 block scales over groups of 16 elements
    (effective 4 + 8/block_size bits/param).
    """
    amax = _max_abs_matrix(mat)
    if amax == 0.0:
        return [[0.0 for _ in row] for row in mat]
    # Global FP32 scale maps tensor maximum into FP8_E4M3_MAX * FP4_MAX dynamic envelope
    global_scale = amax / (FP8_E4M3_MAX * FP4_MAX)
    if global_scale == 0.0:
        global_scale = 1e-12

    out: List[List[float]] = []
    for row in mat:
        n = len(row)
        qrow: List[float] = []
        for start in range(0, n, block_size):
            blk = row[start : start + block_size]
            bmax = max((abs(v) for v in blk), default=0.0)
            if bmax == 0.0:
                qrow.extend(0.0 for _ in blk)
                continue
            raw_blk_scale = bmax / (FP4_MAX * global_scale)
            # Quantize block scale to exact FP8 E4M3 (avoiding underflow to 0)
            fp8_blk_scale = max(quantize_fp8_e4m3_scalar(raw_blk_scale), _FP8_E4M3_GRID[1])
            eff_scale = fp8_blk_scale * global_scale
            inv = 1.0 / eff_scale
            qrow.extend(quantize_fp4_e2m1_scalar(v * inv) * eff_scale for v in blk)
        out.append(qrow)
    return out
