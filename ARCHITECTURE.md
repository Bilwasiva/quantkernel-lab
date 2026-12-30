# Architecture — QuantKernel-Lab

`quantkernel-lab` is a zero-dependency pure-Python 3.10–3.13 reference implementation of modern LLM quantization numerics, microscaling block formats, and outlier-suppression linear transforms.

## 1. End-to-End Quantization & Verification Flow

```text
  Heavy-Tailed Transformer Activations X [M, K]  +  Weights W [N, K]
                        │
                        ▼
  ┌──────────────────────────────────────────────┐
  │  Linear Invariance Pre-Transforms            │
  │  • QuaRot / SpinQuant: R = H·D (FWHT O(KlgK))│  X' = X R,  W' = W R  =>  X' W'^T == X W^T
  │  • SmoothQuant: s_j = |X_j|^α / |W_j|^(1-α)  │  X' = X S⁻¹, W' = W S =>  X' W'^T == X W^T
  └─────────────────────┬────────────────────────┘
                        │  Outlier crest factor & kurtosis collapsed
                        ▼
  ┌──────────────────────────────────────────────┐
  │  Bit-Exact Minifloat & Microscaling Grids    │
  │  • OCP FP8 E4M3 (max 448) / E5M2 (max 57344) │
  │  • OCP MXFP4 (Block-32, E8M0 exp, 4.25 bpp)  │
  │  • Blackwell NVFP4 (Block-16, FP8, 4.50 bpp) │
  └─────────────────────┬────────────────────────┘
                        │
                        ▼
  ┌──────────────────────────────────────────────┐
  │  MatMul Fidelity & CI Regression Gate        │
  │  SQNR (dB) · Relative L2 Error · CosSim      │
  └──────────────────────────────────────────────┘
```

## 2. Numerical Fidelity Guarantees

- **Exact Tie-to-Even Minifloat Grids (`formats.py`):** Enumerates every exact finite normal and subnormal representable value for FP8 E4M3, FP8 E5M2, and FP4 E2M1 (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`), avoiding approximate uniform-rounding shortcuts.
- **Orthonormal FWHT (`transforms.py`):** Normalized by $1/\sqrt{n}$ so `fwht(fwht(x)) == x` and dot products are invariant to $< 10^{-12}$ max absolute error in FP64.
- **Dual-Level NVFP4 Scaling:** Combines a global FP32 tensor envelope with per-16-element FP8 E4M3 block scales, dramatically reducing quantization step waste relative to power-of-two `E8M0` scales in MXFP4.
