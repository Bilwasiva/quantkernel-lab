"""Outlier-suppression linear transforms: O(n log n) Hadamard Rotation (QuaRot/SpinQuant) & SmoothQuant."""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple


def fwht(vec: Sequence[float]) -> List[float]:
    """
    Orthonormal Fast Walsh-Hadamard Transform in O(n log n) time (n must be a power of 2).
    Satisfies H @ H^T = I (involution: fwht(fwht(x)) == x up to FP64 rounding).
    """
    n = len(vec)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 length, got {n}")
    a = [float(x) for x in vec]
    h = 1
    while h < n:
        step = h << 1
        for i in range(0, n, step):
            for j in range(i, i + h):
                u = a[j]
                v = a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h = step
    inv_sqrt = 1.0 / math.sqrt(n)
    return [x * inv_sqrt for x in a]


def make_rademacher_signs(dim: int, seed: int = 2026) -> List[float]:
    """Generate deterministic +-1 Rademacher diagonal signs for randomized Hadamard rotation R = H D."""
    rng = random.Random(seed)
    return [1.0 if rng.random() < 0.5 else -1.0 for _ in range(dim)]


def hadamard_rotate_matrix(mat: Sequence[Sequence[float]], signs: Sequence[float]) -> List[List[float]]:
    """
    Apply right-multiplication by orthonormal randomized Hadamard matrix R = D H^T
    to every row of `mat`: row' = fwht(row * signs).
    Because R R^T = I, (X R) (W^T R)^T = X W^T holds identically for exact arithmetic,
    while concentrating heavy-tailed channel outliers into near-Gaussian sub-vectors.
    """
    out: List[List[float]] = []
    for row in mat:
        signed = [v * s for v, s in zip(row, signs)]
        out.append(fwht(signed))
    return out


def smoothquant_migrate(
    x_mat: Sequence[Sequence[float]],
    w_t_mat: Sequence[Sequence[float]],
    alpha: float = 0.5,
    eps: float = 1e-6,
) -> Tuple[List[List[float]], List[List[float]], List[float]]:
    """
    SmoothQuant per-channel activation-to-weight quantization difficulty migration:
        s_j = max(|X[:, j]|)^alpha / max(|W_t[:, j]|)^(1 - alpha)
    Transforms X' = X diag(s)^-1 and W_t' = W_t diag(s), preserving X' @ (W_t')^T == X @ W_t^T.
    Here `w_t_mat` has shape [out_features, in_features] (each row is one output neuron's weight vector).
    """
    in_dim = len(x_mat[0])
    x_col_max = [max(abs(row[j]) for row in x_mat) for j in range(in_dim)]
    w_col_max = [max(abs(row[j]) for row in w_t_mat) for j in range(in_dim)]

    scales: List[float] = []
    for j in range(in_dim):
        num = (max(x_col_max[j], eps)) ** alpha
        den = (max(w_col_max[j], eps)) ** (1.0 - alpha)
        scales.append(max(num / den, eps))

    x_smooth = [[row[j] / scales[j] for j in range(in_dim)] for row in x_mat]
    w_t_smooth = [[row[j] * scales[j] for j in range(in_dim)] for row in w_t_mat]
    return x_smooth, w_t_smooth, scales


def crest_factor(mat: Sequence[Sequence[float]]) -> float:
    """Compute peak-to-RMS ratio (max|x| / rms(x)); sensitive indicator of quantization-hostile outliers."""
    flat = [v for row in mat for v in row]
    if not flat:
        return 0.0
    rms = math.sqrt(sum(v * v for v in flat) / len(flat))
    if rms == 0.0:
        return 0.0
    return max(abs(v) for v in flat) / rms


def excess_kurtosis(mat: Sequence[Sequence[float]]) -> float:
    """Compute sample excess kurtosis (0.0 for Gaussian, >> 10 for LLM outlier activations)."""
    flat = [v for row in mat for v in row]
    n = len(flat)
    if n == 0:
        return 0.0
    mean = sum(flat) / n
    m2 = sum((v - mean) ** 2 for v in flat) / n
    if m2 == 0.0:
        return 0.0
    m4 = sum((v - mean) ** 4 for v in flat) / n
    return (m4 / (m2 * m2)) - 3.0
