import unittest

from quantkernel_lab.benchmark import run_quantization_benchmark
from quantkernel_lab.cli import main as cli_main
from quantkernel_lab.formats import (
    quantize_fp4_e2m1_scalar,
    quantize_fp8_e4m3_scalar,
    quantize_fp8_e5m2_scalar,
)
from quantkernel_lab.transforms import fwht, smoothquant_migrate


class TestQuantKernelLab(unittest.TestCase):
    def test_exact_minifloat_grids(self) -> None:
        self.assertEqual(quantize_fp4_e2m1_scalar(0.0), 0.0)
        self.assertEqual(quantize_fp4_e2m1_scalar(1.6), 1.5)
        self.assertEqual(quantize_fp4_e2m1_scalar(99.0), 6.0)
        self.assertEqual(quantize_fp4_e2m1_scalar(-3.1), -3.0)
        self.assertEqual(quantize_fp8_e4m3_scalar(500.0), 448.0)
        self.assertEqual(quantize_fp8_e5m2_scalar(100000.0), 57344.0)

    def test_fwht_involution_and_orthogonality(self) -> None:
        vec = [1.0, -2.5, 0.75, 19.0, -0.1, 4.2, 0.0, -7.3]
        inv = fwht(fwht(vec))
        for a, b in zip(vec, inv):
            self.assertAlmostEqual(a, b, places=12)

    def test_smoothquant_exact_invariance(self) -> None:
        x = [[25.0, 0.5, -18.0, 0.2], [-22.0, -0.4, 19.0, 0.3]]
        wt = [[0.1, 0.8, -0.2, 0.6], [-0.3, 0.4, 0.1, -0.5]]
        xs, wts, _ = smoothquant_migrate(x, wt, alpha=0.5)
        for i in range(len(x)):
            for o in range(len(wt)):
                ref = sum(a * b for a, b in zip(x[i], wt[o]))
                mig = sum(a * b for a, b in zip(xs[i], wts[o]))
                self.assertAlmostEqual(ref, mig, places=12)

    def test_benchmark_quarot_nvfp4_dominates_naive_int4(self) -> None:
        res = run_quantization_benchmark(seed=2026)
        oc = res["outlier_compression"]
        self.assertGreater(oc["crest_reduction_ratio"], 1.5)
        self.assertLess(oc["rotated_excess_kurtosis"], 2.0)
        self.assertLess(oc["hadamard_invariance_max_abs_err"], 1e-11)

        by_name = {r["regime"]: r for r in res["regimes"]}
        naive = by_name["INT4 Naive Per-Tensor (W4A4)"]
        sq = by_name["INT4 + SmoothQuant (alpha=0.5)"]
        quarot_int4 = by_name["QuaRot Hadamard + INT4 (W4A4)"]
        mxfp4 = by_name["MXFP4 Block-32 (E8M0)"]
        nvfp4 = by_name["NVFP4 Block-16 (FP8-Scale)"]
        quarot_nvfp4 = by_name["QuaRot Hadamard + NVFP4-16"]

        self.assertGreater(sq["sqnr_db"], naive["sqnr_db"] + 4.5)
        self.assertGreater(quarot_int4["sqnr_db"], naive["sqnr_db"] + 4.0)
        self.assertGreater(nvfp4["sqnr_db"], mxfp4["sqnr_db"] + 1.5)
        self.assertGreater(quarot_nvfp4["sqnr_db"], naive["sqnr_db"] + 7.5)
        self.assertGreater(quarot_nvfp4["cosine_similarity"], 0.985)

    def test_cli_gate(self) -> None:
        self.assertEqual(cli_main(["gate", "--min-sqnr-db", "15.0"]), 0)
        self.assertEqual(cli_main(["gate", "--min-sqnr-db", "45.0"]), 2)


if __name__ == "__main__":
    unittest.main()
