"""QuantKernel-Lab: Zero-dependency FP8, NVFP4/MXFP4, Hadamard Rotation & SmoothQuant Lab."""

__version__ = "1.0.0"

from .formats import (
    FP4_E2M1_LEVELS,
    quantize_fp8_e4m3_scalar,
    quantize_fp8_e5m2_scalar,
    quantize_fp4_e2m1_scalar,
    quantize_int_tensor,
    quantize_fp8_tensor,
    quantize_mxfp4_block,
    quantize_nvfp4_block,
)
from .transforms import (
    fwht,
    hadamard_rotate_matrix,
    smoothquant_migrate,
    crest_factor,
    excess_kurtosis,
)
from .benchmark import run_quantization_benchmark

__all__ = [
    "__version__",
    "FP4_E2M1_LEVELS",
    "quantize_fp8_e4m3_scalar",
    "quantize_fp8_e5m2_scalar",
    "quantize_fp4_e2m1_scalar",
    "quantize_int_tensor",
    "quantize_fp8_tensor",
    "quantize_mxfp4_block",
    "quantize_nvfp4_block",
    "fwht",
    "hadamard_rotate_matrix",
    "smoothquant_migrate",
    "crest_factor",
    "excess_kurtosis",
    "run_quantization_benchmark",
]
