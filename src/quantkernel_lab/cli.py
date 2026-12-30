"""Zero-dependency CLI for QuantKernel-Lab."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .benchmark import run_quantization_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quantkernel",
        description="Zero-dependency FP8/NVFP4/MXFP4, Hadamard rotation (QuaRot) & SmoothQuant lab.",
    )
    sub = parser.add_subparsers(dest="cmd")

    p_bench = sub.add_parser("bench", help="Run deterministic 9-regime LLM outlier quantization benchmark")
    p_bench.add_argument("--seed", type=int, default=2026)
    p_bench.add_argument("--json", action="store_true", dest="as_json")

    p_gate = sub.add_parser("gate", help="CI precision regression gate on QuaRot + NVFP4-16 SQNR")
    p_gate.add_argument("--seed", type=int, default=2026)
    p_gate.add_argument("--min-sqnr-db", type=float, default=16.0)

    sub.add_parser("version", help="Show version")

    args = parser.parse_args(argv)

    if args.cmd == "version":
        print(f"quantkernel-lab v{__version__} (pure Python stdlib, 0 third-party dependencies)")
        return 0

    if args.cmd == "bench":
        res = run_quantization_benchmark(seed=args.seed)
        if args.as_json:
            print(json.dumps(res, indent=2))
            return 0
        oc = res["outlier_compression"]
        print(f"QuantKernel-Lab v{__version__} | Outlier Workload 32x128 @ 128x64 | Seed={args.seed}\n")
        print(
            f"Hadamard Outlier Rotation (QuaRot/SpinQuant): "
            f"Crest Factor {oc['raw_crest_factor']} -> {oc['rotated_crest_factor']} ({oc['crest_reduction_ratio']}x tighter) | "
            f"Excess Kurtosis {oc['raw_excess_kurtosis']} -> {oc['rotated_excess_kurtosis']} | "
            f"Invariance Err={oc['hadamard_invariance_max_abs_err']:.2e}\n"
        )
        print(f"{'Quantization Regime':<34} {'EffBPP':>7} {'vsFP16':>7} {'SQNR(dB)':>9} {'RelL2%':>8} {'CosSim':>9}")
        print("-" * 79)
        for r in res["regimes"]:
            print(
                f"{r['regime']:<34} {r['effective_bpp']:>6.2f}b {r['compression_vs_fp16']:>6.2f}x "
                f"{r['sqnr_db']:>8.2f} {r['rel_l2_error_pct']:>7.3f}% {r['cosine_similarity']:>9.6f}"
            )
        return 0

    if args.cmd == "gate":
        res = run_quantization_benchmark(seed=args.seed)
        target = next(r for r in res["regimes"] if r["regime"] == "QuaRot Hadamard + NVFP4-16")
        ok = target["sqnr_db"] >= args.min_sqnr_db
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] QuaRot+NVFP4-16 SQNR={target['sqnr_db']:.2f} dB (min required {args.min_sqnr_db:.2f} dB)")
        return 0 if ok else 2

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
