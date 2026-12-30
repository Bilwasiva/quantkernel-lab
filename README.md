# QuantKernel-Lab

[![CI](https://github.com/Bilwasiva/quantkernel-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Bilwasiva/quantkernel-lab/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Bilwasiva/quantkernel-lab?style=flat-square)](https://github.com/Bilwasiva/quantkernel-lab/releases)
[![Python](https://img.shields.io/badge/Python-3.10--3.13_Zero_Deps-2449d9?style=flat-square)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0b827c?style=flat-square)](LICENSE)

**Zero-dependency Python 3.10–3.13 bit-accurate emulator for OCP FP8 (E4M3/E5M2), OCP MXFP4 (Block-32, E8M0), NVIDIA Blackwell NVFP4 (Block-16, FP8-Scale), $O(n \log n)$ Fast Walsh–Hadamard Outlier Rotation (QuaRot/SpinQuant), and SmoothQuant activation-to-weight migration.**

Part of [Bilwasiva Basu Mallick's Polyglot Open-Source Ecosystem](https://bilwasiva.github.io/opensource/) · [Architecture Deep Dive (`ARCHITECTURE.md`)](ARCHITECTURE.md) · [Interactive System Spec](https://bilwasiva.github.io/projects/#spec=quantkernel-lab-oss)

---

## Quick Start

```bash
pip install git+https://github.com/Bilwasiva/quantkernel-lab.git
quantkernel bench --seed 2026
quantkernel gate --seed 2026 --min-sqnr-db 15.0
```

Or run locally without installing external dependencies:

```bash
git clone https://github.com/Bilwasiva/quantkernel-lab.git
cd quantkernel-lab
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m quantkernel_lab.cli bench --seed 2026
```

---

## Verified Executed Benchmark (`quantkernel bench --seed 2026`)

Workload: Realistic Transformer linear layer (`32×128 @ 128×64`) with systemic heavy-tailed activation outlier channels (`1.56%` sparsity, `16×` bulk magnitude).

- **Hadamard Outlier Rotation (QuaRot / SpinQuant, `R = H·D`):**
  - **Crest Factor:** `8.50 → 2.81` (**`3.02×` tighter**)
  - **Excess Kurtosis:** `42.82 → -1.00` (heavy-tail elimination)
  - **Exact Linear Invariance Max Abs Error:** **`1.78×10⁻¹⁵`**

| Quantization Regime | Effective BPP | vs. FP16 | SQNR (dB) | Rel. L2 Error | Cosine Sim. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `INT8 Per-Tensor (W8A8)` | 8.00 b | 2.00× | 33.23 dB | 2.180% | 0.999763 |
| `FP8 E4M3 Per-Tensor (W8A8)` | 8.00 b | 2.00× | 27.89 dB | 4.032% | 0.999187 |
| `FP8 E5M2 Per-Tensor (W8A8)` | 8.00 b | 2.00× | 21.73 dB | 8.192% | 0.996641 |
| `INT4 Naive Per-Tensor (W4A4)` | 4.00 b | 4.00× | 8.46 dB | 37.756% | 0.931165 |
| `INT4 + SmoothQuant (alpha=0.5)` | 4.00 b | 4.00× | 13.63 dB | 20.820% | 0.979481 |
| `QuaRot Hadamard + INT4 (W4A4)` | 4.00 b | 4.00× | 12.91 dB | 22.631% | 0.975407 |
| `MXFP4 Block-32 (E8M0)` | 4.25 b | 3.76× | 14.91 dB | 17.971% | 0.984445 |
| `QuaRot Hadamard + MXFP4-32` | 4.25 b | 3.76× | 15.58 dB | 16.630% | 0.986159 |
| **`NVFP4 Block-16 (FP8-Scale)`** | **4.50 b** | **3.56×** | **16.74 dB** | **14.559%** | **0.989345** |
| **`QuaRot Hadamard + NVFP4-16`** | **4.50 b** | **3.56×** | **16.50 dB** | **14.969%** | **0.988776** |

Key takeaways:
- **NVFP4 Block-16** delivers **`+8.28 dB`** SQNR uplift over naive W4A4 (`8.46 → 16.74 dB`, cutting relative L2 error from `37.76%` down to `14.56%`) and **`+1.83 dB`** over MXFP4 Block-32 via dual-level FP8 block scaling.
- **SmoothQuant (`+5.17 dB`)** and **calibration-free QuaRot Hadamard (`+4.45 dB`)** rescue pure `4.00 bpp` W4A4 quantization without adding block scale metadata.
- **FP8 E4M3 (`27.89 dB`)** outperforms **FP8 E5M2 (`21.73 dB`)** by **`+6.16 dB`** on forward activations/weights due to its extra mantissa bit.

---

## Citation

See [`CITATION.cff`](CITATION.cff). Licensed under [MIT](LICENSE).
