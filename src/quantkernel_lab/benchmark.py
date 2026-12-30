"""Deterministic FP8/NVFP4/MXFP4/QuaRot/SmoothQuant matrix-multiplication fidelity benchmark."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

from .formats import (
    quantize_fp8_tensor,
    quantize_int_tensor,
    quantize_mxfp4_block,
    quantize_nvfp4_block,
)
from .transforms import (
    crest_factor,
    excess_kurtosis,
    hadamard_rotate_matrix,
    make_rademacher_signs,
    smoothquant_migrate,
)


@dataclass
class RegimeResult:
    regime: str
    effective_bpp: float
    compression_vs_fp16: float
    sqnr_db: float
    rel_l2_error_pct: float
    cosine_similarity: float


def _matmul_t(x: Sequence[Sequence[float]], w_t: Sequence[Sequence[float]]) -> List[List[float]]:
    """Compute Y = X @ W_t^T where X is [M, K] and W_t is [N, K]."""
    return [[sum(a * b for a, b in zip(xr, wr)) for wr in w_t] for xr in x]


def _evaluate_error(ref: Sequence[Sequence[float]], approx: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    sig_pow = 0.0
    err_pow = 0.0
    dot = 0.0
    approx_pow = 0.0
    for r_row, a_row in zip(ref, approx):
        for r, a in zip(r_row, a_row):
            sig_pow += r * r
            d = r - a
            err_pow += d * d
            dot += r * a
            approx_pow += a * a
    sqnr_db = 99.0 if err_pow == 0.0 else 10.0 * math.log10(sig_pow / err_pow)
    rel_l2_pct = 100.0 * math.sqrt(err_pow / max(sig_pow, 1e-18))
    cos_sim = dot / max(math.sqrt(sig_pow * approx_pow), 1e-18)
    return round(sqnr_db, 2), round(rel_l2_pct, 3), round(cos_sim, 6)


def generate_outlier_workload(
    rows: int = 32,
    in_dim: int = 128,
    out_dim: int = 64,
    outlier_channels: int = 2,
    outlier_scale: float = 16.0,
    seed: int = 2026,
) -> tuple[List[List[float]], List[List[float]]]:
    """
    Synthesize realistic Transformer linear-layer activations X [rows, in_dim] exhibiting systemic
    high-magnitude outlier channels (~1.56% sparsity, 16x bulk scale) paired with smooth weights W_t [out_dim, in_dim].
    """
    rng = random.Random(seed)
    outlier_idx = set(range(0, outlier_channels * 17, 17))

    x_mat: List[List[float]] = []
    for _ in range(rows):
        row = []
        for j in range(in_dim):
            val = rng.gauss(0.0, 0.9)
            if j in outlier_idx:
                val = (1.0 if (j % 2 == 0) else -1.0) * outlier_scale + rng.gauss(0.0, 1.2)
            row.append(val)
        x_mat.append(row)

    w_t_mat: List[List[float]] = [
        [rng.gauss(0.0, 1.0 / math.sqrt(in_dim)) for _ in range(in_dim)] for _ in range(out_dim)
    ]
    return x_mat, w_t_mat


def run_quantization_benchmark(seed: int = 2026) -> Dict[str, object]:
    x_mat, w_t_mat = generate_outlier_workload(seed=seed)
    y_ref = _matmul_t(x_mat, w_t_mat)

    # Outlier diagnostics before vs after Hadamard rotation
    raw_crest = round(crest_factor(x_mat), 2)
    raw_kurt = round(excess_kurtosis(x_mat), 2)
    signs = make_rademacher_signs(len(x_mat[0]), seed=seed)
    x_rot = hadamard_rotate_matrix(x_mat, signs)
    w_t_rot = hadamard_rotate_matrix(w_t_mat, signs)
    rot_crest = round(crest_factor(x_rot), 2)
    rot_kurt = round(excess_kurtosis(x_rot), 2)

    # Exact linear invariance check for Hadamard rotation
    y_rot_fp64 = _matmul_t(x_rot, w_t_rot)
    rot_inv_err = max(
        abs(a - b)
        for r1, r2 in zip(y_ref, y_rot_fp64)
        for a, b in zip(r1, r2)
    )

    # SmoothQuant migration (alpha = 0.5)
    x_sq, w_t_sq, _ = smoothquant_migrate(x_mat, w_t_mat, alpha=0.5)

    regimes: List[RegimeResult] = []
    specs = [
        ("INT8 Per-Tensor (W8A8)", 8.0, quantize_int_tensor(x_mat, 8), quantize_int_tensor(w_t_mat, 8)),
        ("FP8 E4M3 Per-Tensor (W8A8)", 8.0, quantize_fp8_tensor(x_mat, "e4m3"), quantize_fp8_tensor(w_t_mat, "e4m3")),
        ("FP8 E5M2 Per-Tensor (W8A8)", 8.0, quantize_fp8_tensor(x_mat, "e5m2"), quantize_fp8_tensor(w_t_mat, "e5m2")),
        ("INT4 Naive Per-Tensor (W4A4)", 4.0, quantize_int_tensor(x_mat, 4), quantize_int_tensor(w_t_mat, 4)),
        ("INT4 + SmoothQuant (alpha=0.5)", 4.0, quantize_int_tensor(x_sq, 4), quantize_int_tensor(w_t_sq, 4)),
        ("QuaRot Hadamard + INT4 (W4A4)", 4.0, quantize_int_tensor(x_rot, 4), quantize_int_tensor(w_t_rot, 4)),
        ("MXFP4 Block-32 (E8M0)", 4.25, quantize_mxfp4_block(x_mat, 32), quantize_mxfp4_block(w_t_mat, 32)),
        ("NVFP4 Block-16 (FP8-Scale)", 4.50, quantize_nvfp4_block(x_mat, 16), quantize_nvfp4_block(w_t_mat, 16)),
        ("QuaRot Hadamard + MXFP4-32", 4.25, quantize_mxfp4_block(x_rot, 32), quantize_mxfp4_block(w_t_rot, 32)),
        ("QuaRot Hadamard + NVFP4-16", 4.50, quantize_nvfp4_block(x_rot, 16), quantize_nvfp4_block(w_t_rot, 16)),
    ]

    for name, bpp, qx, qw in specs:
        y_q = _matmul_t(qx, qw)
        sqnr, rel_err, cos_s = _evaluate_error(y_ref, y_q)
        regimes.append(
            RegimeResult(
                regime=name,
                effective_bpp=bpp,
                compression_vs_fp16=round(16.0 / bpp, 2),
                sqnr_db=sqnr,
                rel_l2_error_pct=rel_err,
                cosine_similarity=cos_s,
            )
        )

    return {
        "version": "1.0.0",
        "seed": seed,
        "shape": {"rows": len(x_mat), "in_dim": len(x_mat[0]), "out_dim": len(w_t_mat)},
        "outlier_compression": {
            "raw_crest_factor": raw_crest,
            "rotated_crest_factor": rot_crest,
            "crest_reduction_ratio": round(raw_crest / max(rot_crest, 1e-9), 2),
            "raw_excess_kurtosis": raw_kurt,
            "rotated_excess_kurtosis": rot_kurt,
            "hadamard_invariance_max_abs_err": rot_inv_err,
        },
        "regimes": [asdict(r) for r in regimes],
    }
