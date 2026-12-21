"""Regression checks for the authoritative revised PACER results.

These tests are intentionally fast and read the frozen files in
``results_revised``. They protect the numerical claims used by the manuscript
without rerunning the full ten-split experiment.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_revised"
DATA = ROOT / "data" / "Tweets.csv"


class TestAuthoritativeResults(unittest.TestCase):
    def test_required_files_exist(self) -> None:
        required = (
            RESULTS / "budget_sweep_raw.csv",
            RESULTS / "budget_sweep_aggregated.csv",
            RESULTS / "budget_sweep_comparisons.csv",
            RESULTS / "allocation_grid_raw.csv",
            RESULTS / "allocation_grid_aggregated.csv",
            RESULTS / "allocation_selected_aggregated.csv",
            RESULTS / "nested_prefix_raw.csv",
            RESULTS / "nested_prefix_aggregated.csv",
            RESULTS / "exact_audit_planning.csv",
            RESULTS / "answer_level_fdp_raw.csv",
            RESULTS / "answer_level_fdp_aggregated.csv",
            RESULTS / "revision_run.json",
            DATA,
        )
        for path in required:
            with self.subTest(path=path):
                self.assertTrue(path.is_file(), path)

    def test_dataset_shape(self) -> None:
        frame = pd.read_csv(DATA)
        self.assertEqual(len(frame), 14_640)
        self.assertIn("airline_sentiment", frame.columns)
        self.assertIn("negativereason", frame.columns)
        self.assertIn("retweet_count", frame.columns)
        self.assertIn("tweet_id", frame.columns)

    def test_main_fn_values_match_manuscript(self) -> None:
        frame = pd.read_csv(RESULTS / "budget_sweep_aggregated.csv")
        expected = {
            ("proxy", 600): 0.3968,
            ("uniform", 600): 0.3687,
            ("uniform", 1200): 0.3326,
            ("risk", 600): 0.3577,
            ("risk", 1200): 0.3244,
            ("marginal_gain", 600): 0.3521,
            ("pacer_no_boundary", 600): 0.3521,
            ("pacer_no_boundary", 1200): 0.3243,
            ("pacer", 600): 0.3325,
            ("pacer", 1200): 0.3129,
            ("pacer", 1500): 0.3187,
            ("oracle", 600): 0.0,
        }
        for (policy, budget), target in expected.items():
            with self.subTest(policy=policy, budget=budget):
                row = frame[
                    (frame["policy"] == policy) & (frame["budget"] == budget)
                ]
                self.assertEqual(len(row), 1)
                self.assertAlmostEqual(
                    float(row.iloc[0]["fnr_mean"]), target, places=4
                )

    def test_paired_comparison_at_600_calls(self) -> None:
        frame = pd.read_csv(RESULTS / "budget_sweep_comparisons.csv")
        row = frame[
            (frame["budget"] == 600)
            & (frame["metric"] == "fnr")
            & (frame["comparison"] == "pacer_minus_uniform")
        ]
        self.assertEqual(len(row), 1)
        item = row.iloc[0]
        self.assertAlmostEqual(float(item["mean_diff"]), -0.0362698413, places=7)
        self.assertAlmostEqual(float(item["ci95_half"]), 0.0231193196, places=7)
        self.assertAlmostEqual(float(item["paired_t_p"]), 0.0062266474, places=7)
        self.assertAlmostEqual(float(item["wilcoxon_p"]), 0.0234375, places=7)

    def test_restricted_grid_has_twelve_settings(self) -> None:
        frame = pd.read_csv(RESULTS / "allocation_grid_raw.csv")
        settings = frame[
            ["budget", "gamma", "stage_share1"]
        ].drop_duplicates()
        self.assertEqual(len(settings), 24)  # Twelve settings at two budgets.
        self.assertEqual(
            sorted(settings["gamma"].unique().round(1).tolist()),
            [0.0, 0.1, 0.2, 0.3],
        )
        self.assertEqual(
            sorted(settings["stage_share1"].unique().tolist()),
            [0.25, 0.5, 0.75],
        )
        self.assertGreater(
            len(frame[frame["gamma"] == 0.0]),
            0,
            "The no-audit controls must remain represented.",
        )

    def test_allocation_selected_values(self) -> None:
        frame = pd.read_csv(RESULTS / "allocation_selected_aggregated.csv")
        expected = {
            600: (0.3437301587, 4.9247705314, 0.25, 0.50),
            1200: (0.3353968254, 2.0446806090, 0.25, 0.475),
        }
        for budget, values in expected.items():
            with self.subTest(budget=budget):
                row = frame[frame["budget"] == budget]
                self.assertEqual(len(row), 1)
                item = row.iloc[0]
                self.assertAlmostEqual(
                    float(item["fnr_mean"]), values[0], places=7
                )
                self.assertAlmostEqual(
                    float(item["risk_diagnostic_max_weight_mean"]),
                    values[1],
                    places=7,
                )
                self.assertAlmostEqual(
                    float(item["selected_gamma_mean"]), values[2], places=7
                )
                self.assertAlmostEqual(
                    float(item["selected_stage_share1_mean"]),
                    values[3],
                    places=7,
                )

    def test_nested_prefix_rebound_is_retained(self) -> None:
        frame = pd.read_csv(RESULTS / "nested_prefix_aggregated.csv")
        pacer = frame[frame["policy"] == "pacer"].set_index("budget")
        expected = {
            300: 0.3662698413,
            600: 0.3466,
            900: 0.3354,
            1200: 0.3271,
            1500: 0.3298,
        }
        for budget in (300, 600, 900, 1200, 1500):
            with self.subTest(budget=budget):
                value = float(pacer.loc[budget, "fnr_mean"])
                if budget in (600, 900):
                    # The manuscript prints four decimals except for the first.
                    self.assertAlmostEqual(value, expected[budget], places=3)
                else:
                    self.assertAlmostEqual(value, expected[budget], places=4)
        self.assertGreater(
            float(pacer.loc[1500, "fnr_mean"]),
            float(pacer.loc[1200, "fnr_mean"]),
        )

    def test_displacement_screen_at_1500_calls(self) -> None:
        frame = pd.read_csv(RESULTS / "budget_sweep_raw.csv")
        point = frame[(frame["budget"] == 1500) & (frame["policy"] == "pacer")]
        self.assertEqual(len(point), 10)
        self.assertAlmostEqual(
            float(point["missing_answers"].mean()), 11.4, places=6
        )
        self.assertAlmostEqual(
            float(point["possible_fp_displacement"].mean()), 11.3, places=6
        )

    def test_counterfactual_deletion_weights_and_audit_requests(self) -> None:
        frame = pd.read_csv(RESULTS / "budget_sweep_raw.csv")
        weight_means = frame[
            [
                "deletion_weight1_mean",
                "deletion_weight1_max",
                "deletion_weight2_mean",
                "deletion_weight2_max",
            ]
        ].mean()
        self.assertAlmostEqual(
            weight_means["deletion_weight1_mean"], 0.0291287846, places=7
        )
        self.assertAlmostEqual(
            weight_means["deletion_weight1_max"], 0.5108333333, places=7
        )
        self.assertAlmostEqual(
            weight_means["deletion_weight2_mean"], 0.0355297642, places=7
        )
        self.assertAlmostEqual(
            weight_means["deletion_weight2_max"], 0.5853002070, places=7
        )

        pacer = frame[(frame["policy"] == "pacer") & (frame["budget"] == 600)]
        self.assertEqual(len(pacer), 10)
        self.assertAlmostEqual(float(pacer["audit_a1"].mean()), 37.9, places=6)
        self.assertAlmostEqual(float(pacer["audit_ratio1"].mean()), 0.0453, places=4)
        self.assertAlmostEqual(float(pacer["audit_a2"].mean()), 82.1, places=6)
        self.assertAlmostEqual(float(pacer["audit_ratio2"].mean()), 0.1557, places=4)
        self.assertTrue((pacer["audit_s1"] <= pacer["audit_a1"]).all())
        self.assertTrue((pacer["audit_s2"] <= pacer["audit_a2"]).all())
        self.assertTrue((pacer["audit_s1"] <= pacer["audit_n1"]).all())
        self.assertTrue((pacer["audit_s2"] <= pacer["audit_n2"]).all())

    def test_revised_plug_in_diagnostics_at_selected_budgets(self) -> None:
        frame = pd.read_csv(RESULTS / "budget_sweep_raw.csv")
        expected = {
            ("pacer", 600): (0.3087, 5.4280),
            ("pacer", 1200): (0.1312, 2.4252),
            ("risk", 600): (0.3127, 5.4431),
            ("uniform", 600): (0.3798, 6.6212),
        }
        for (policy, budget), values in expected.items():
            with self.subTest(policy=policy, budget=budget):
                group = frame[
                    (frame["policy"] == policy) & (frame["budget"] == budget)
                ]
                self.assertEqual(len(group), 10)
                self.assertAlmostEqual(
                    float(group["risk_diagnostic_mean_weight"].mean()),
                    values[0],
                    places=4,
                )
                self.assertAlmostEqual(
                    float(group["risk_diagnostic_max_weight"].mean()),
                    values[1],
                    places=4,
                )

    def test_exact_audit_planning_values(self) -> None:
        frame = pd.read_csv(RESULTS / "exact_audit_planning.csv")
        expected = {
            (600, 0.31): 530,
            (600, 0.35): 538,
            (600, 0.40): 544,
            (900, 0.31): 789,
            (900, 0.35): 800,
            (900, 0.40): 812,
            (1200, 0.31): 1046,
            (1200, 0.35): 1062,
            (1200, 0.40): 1078,
        }
        self.assertEqual(len(frame), 9)
        for (population, fraction), n_star in expected.items():
            with self.subTest(population=population, fraction=fraction):
                row = frame[
                    (frame["N"] == population)
                    & (frame["k_over_N"].round(2) == fraction)
                ]
                self.assertEqual(len(row), 1)
                self.assertEqual(int(row.iloc[0]["n_star"]), n_star)
                self.assertGreaterEqual(
                    float(row.iloc[0]["success_probability_at_n_star"]), 0.95
                )
                self.assertLess(
                    float(row.iloc[0]["success_probability_at_n_star_minus_1"]),
                    0.95,
                )

    def test_empirical_answer_level_fdp(self) -> None:
        frame = pd.read_csv(RESULTS / "answer_level_fdp_aggregated.csv")
        expected = {
            600: (0.336111, 0.064749),
            1200: (0.316667, 0.055863),
            1500: (0.322222, 0.057378),
        }
        for budget, values in expected.items():
            with self.subTest(budget=budget):
                row = frame[
                    (frame["budget"] == budget) & (frame["policy"] == "pacer")
                ]
                self.assertEqual(len(row), 1)
                self.assertAlmostEqual(
                    float(row.iloc[0]["answer_fdp_mean"]), values[0], places=6
                )
                self.assertAlmostEqual(
                    float(row.iloc[0]["answer_fdp_sd"]), values[1], places=6
                )


if __name__ == "__main__":
    unittest.main()
