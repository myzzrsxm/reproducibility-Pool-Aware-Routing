"""Regression checks for the third-round statistical analyses."""

from __future__ import annotations

import json
import struct
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_revised"


class TestRevision3Results(unittest.TestCase):
    def test_required_files_exist(self) -> None:
        required = (
            RESULTS / "record_bootstrap_aggregated.csv",
            RESULTS / "record_bootstrap_comparisons.csv",
            RESULTS / "accepted_audit_simulation_raw.csv",
            RESULTS / "accepted_audit_simulation_aggregated.csv",
            RESULTS / "sampling_design_comparison_raw.csv",
            RESULTS / "sampling_design_comparison_aggregated.csv",
            RESULTS / "budget_sweep_revised.png",
            RESULTS / "revision3_analysis_manifest.json",
        )
        for path in required:
            with self.subTest(path=path):
                self.assertTrue(path.is_file(), path)

    def test_bootstrap_point_estimates_match_main_results(self) -> None:
        bootstrap = pd.read_csv(RESULTS / "record_bootstrap_aggregated.csv")
        main = pd.read_csv(RESULTS / "budget_sweep_raw.csv")
        for (budget, policy), point in bootstrap.groupby(
            ["budget", "policy"]
        ):
            row = bootstrap[
                (bootstrap["budget"] == budget)
                & (bootstrap["policy"] == policy)
            ]
            self.assertEqual(len(row), 1)
            # The main sweep encodes the no-audit proxy baseline once at
            # budget 0. The descriptive bootstrap repeats that same baseline
            # under each displayed budget, so compare it with the budget-0
            # main-experiment rows while keeping the budgeted policies exact.
            main_budget = 0 if policy == "proxy" else int(budget)
            main_part = main[
                (main["budget"] == main_budget) & (main["policy"] == policy)
            ]
            self.assertGreater(len(main_part), 0)
            self.assertAlmostEqual(
                float(row.iloc[0]["fnr_mean"]),
                float(main_part["fnr"].mean()),
                places=12,
            )

    def test_bootstrap_intervals_are_ordered_and_in_range(self) -> None:
        frame = pd.read_csv(RESULTS / "record_bootstrap_aggregated.csv")
        low = frame["bootstrap_ci95_low"].to_numpy(dtype=float)
        high = frame["bootstrap_ci95_high"].to_numpy(dtype=float)
        self.assertTrue(np.isfinite(low).all())
        self.assertTrue(np.isfinite(high).all())
        self.assertTrue((low <= high).all())
        self.assertTrue((low >= 0.0).all())
        self.assertTrue((high <= 1.0).all())

    def test_bootstrap_comparison_headline_interval_is_reported(self) -> None:
        frame = pd.read_csv(RESULTS / "record_bootstrap_comparisons.csv")
        row = frame[
            (frame["budget"] == 600)
            & (frame["comparison"] == "pacer_minus_uniform")
        ]
        self.assertEqual(len(row), 1)
        item = row.iloc[0]
        self.assertAlmostEqual(float(item["mean_diff"]), -0.0363, places=4)
        self.assertAlmostEqual(
            float(item["bootstrap_ci95_low"]), -0.0795, places=4
        )
        self.assertAlmostEqual(
            float(item["bootstrap_ci95_high"]), 0.0089, places=4
        )

    def test_full_audit_has_zero_residual_count_bounds(self) -> None:
        frame = pd.read_csv(RESULTS / "accepted_audit_simulation_raw.csv")
        full = frame[np.isclose(frame["audit_rate"], 1.0)]
        self.assertEqual(len(full), 20)
        count_columns = [
            "fn1_r",
            "fn2_r",
            "fp1_r",
            "fp2_r",
            "single_fn_count_ucb",
            "dual_count_ucb",
            "dual_answer_loss_ucb_fraction",
        ]
        for column in count_columns:
            with self.subTest(column=column):
                self.assertTrue((full[column] == 0).all())

    def test_dual_count_bound_and_capped_charge_are_consistent(self) -> None:
        frame = pd.read_csv(RESULTS / "accepted_audit_simulation_raw.csv")
        residual_columns = ["fn1_r", "fn2_r", "fp1_r", "fp2_r"]
        self.assertTrue((frame[residual_columns] >= 0).all().all())
        self.assertTrue(
            (
                frame["single_fn_count_ucb"]
                == frame["fn1_r"] + frame["fn2_r"]
            ).all()
        )
        self.assertTrue(
            (
                frame["dual_count_ucb"]
                == frame["single_fn_count_ucb"]
                + frame["fp1_r"]
                + frame["fp2_r"]
            ).all()
        )
        self.assertTrue(
            (frame["dual_count_ucb"] >= frame["single_fn_count_ucb"]).all()
        )
        expected_charge = np.minimum(
            36.0, frame["dual_count_ucb"].to_numpy(dtype=float)
        ) / 36.0
        self.assertTrue(
            np.allclose(
                frame["dual_answer_loss_ucb_fraction"].to_numpy(),
                expected_charge,
            )
        )

    def test_sampling_designs_preserve_scope_separation(self) -> None:
        raw = pd.read_csv(RESULTS / "sampling_design_comparison_raw.csv")
        aggregated = pd.read_csv(
            RESULTS / "sampling_design_comparison_aggregated.csv"
        )
        self.assertFalse(
            any("adaptive" in column and "ucb" in column for column in raw)
        )
        self.assertTrue(
            (
                aggregated["stratified_exact_record_ucb_mean"]
                >= aggregated["srs_exact_record_ucb_mean"]
            ).all()
        )
        row = aggregated[
            np.isclose(aggregated["budget"], 600)
            & np.isclose(aggregated["audit_rate"], 0.50)
        ]
        self.assertEqual(len(row), 1)
        self.assertAlmostEqual(
            float(row.iloc[0]["adaptive_observed_residual_mean"]),
            61.0,
            places=1,
        )

    def test_manifest_records_scope_and_configuration(self) -> None:
        manifest = json.loads(
            (RESULTS / "revision3_analysis_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(manifest["bootstrap"]["n_bootstrap"], 2000)
        self.assertEqual(
            manifest["accepted_audit_simulation"]["populations"],
            ["fn1", "fn2", "fp1", "fp2"],
        )
        self.assertFalse(
            manifest["sampling_design_comparison"]["adaptive_certificate"]
        )
        self.assertIn(
            "observed residual only",
            manifest["sampling_design_comparison"]["adaptive_scope"],
        )

    def test_revised_figure_is_high_resolution(self) -> None:
        path = RESULTS / "budget_sweep_revised.png"
        with path.open("rb") as handle:
            self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")
            handle.read(8)
            width, height = struct.unpack(">II", handle.read(8))
        self.assertGreaterEqual(width, 2400)
        self.assertGreaterEqual(height, 1000)
        self.assertGreater(path.stat().st_size, 100_000)


if __name__ == "__main__":
    unittest.main()
