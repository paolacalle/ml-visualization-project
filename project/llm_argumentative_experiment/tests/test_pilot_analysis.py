"""Check denominators, missing values, and the run-count comparison."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feature_aggregator import aggregate_features
from reliability_analysis import cross_model, within_model
from stability_analysis import analyze_stability, pooled_stability


class PilotAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.replies = pd.MultiIndex.from_tuples(
            [("thread", "winner"), ("thread", "loser"), ("thread", "missing")],
            names=["discussion_id", "reply_id"],
        )
        self.features = {
            "binary": {"type": "binary"},
            "count": {"type": "count"},
            "ordinal": {"type": "ordinal", "scoring_rubric": {0: {}, 1: {}, 2: {}}},
        }
        self.values = np.array([
            [[1, 4, 2], [0, 0, 0], [1, 2, 1], [1, 2, 1], [0, 2, 1], [1, 2, 1], [np.nan, 2, 1]],
            [[0, 0, 0], [1, 4, 2], [0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0], [np.nan, 0, 0]],
            [[np.nan, np.nan, np.nan]] * 7,
        ])
        self.pairs = pd.DataFrame({
            "discussion_id": ["thread"], "winning_reply_id": ["winner"], "losing_reply_id": ["loser"],
        })

    def test_positive_agreement_does_not_credit_shared_zeros(self):
        zeros = np.zeros_like(self.values)
        zeros[2] = np.nan
        reliability, prevalence, per_reply = within_model(self.replies, {"gpt": zeros}, self.features)
        binary = reliability.loc[reliability["feature"] == "binary"].iloc[0]
        self.assertEqual(binary["comparable"], 42)
        self.assertEqual(binary["exact_agreement"], 1)
        self.assertTrue(np.isnan(binary["positive_agreement"]))
        self.assertEqual(prevalence.loc[0, "reply_coverage"], 2 / 3)
        self.assertTrue(np.isnan(per_reply.loc[2, "exact_agreement"]))

    def test_aggregation_and_cross_model(self):
        second = self.values.copy()
        second[0, 2:, 0] = np.nan
        aggregated, matrices = aggregate_features(
            self.replies, {"gpt": self.values, "gemini": second}, self.features,
        )
        gemini = aggregated.loc[
            (aggregated["reply_id"] == "winner") & (aggregated["model_name"] == "gemini")
        ].set_index("feature")
        self.assertEqual(gemini.loc["binary", "valid_runs"], 2)
        self.assertEqual(gemini.loc["binary", "mean"], 0.5)
        self.assertTrue(np.isnan(gemini.loc["binary", "majority_vote"]))
        self.assertEqual(gemini.loc["ordinal", "median"], 1)
        self.assertEqual(matrices["concatenated"].shape, (3, 6))
        self.assertTrue(matrices["averaged"].iloc[2].isna().all())
        cross = cross_model(aggregated, ["gpt", "gemini"], self.features).set_index("feature")
        self.assertEqual(cross.loc["binary", "comparable"], 1)
        self.assertAlmostEqual(cross.loc["binary", "mean_absolute_detection_frequency_difference"], 1 / 12)

    def test_subset_counts_and_reversals(self):
        stability, pairs = analyze_stability(self.replies, {"gpt": self.values}, self.pairs, self.features)
        binary = stability.loc[stability["feature"] == "binary"].set_index("run_count")
        paired = pairs.loc[pairs["feature"] == "binary"].set_index("run_count")
        self.assertEqual(binary["subsets"].tolist(), [7, 21, 35, 35, 21, 7, 1])
        self.assertEqual(binary["disjoint_subset_pairs"].tolist(), [21, 105, 70, 0, 0, 0, 0])
        self.assertEqual(binary.loc[7, "mean_absolute_change"], 0)
        self.assertEqual(binary.loc[1, "majority_flips"], 4)
        self.assertAlmostEqual(paired.loc[1, "ranking_flip_rate"], 2 / 6)
        self.assertAlmostEqual(paired.loc[1, "disjoint_ranking_flip_rate"], 8 / 15)
        self.assertAlmostEqual(paired.loc[1, "pair_feature_coverage"], 6 / 7)
        self.assertEqual(paired.loc[7, "pair_feature_coverage"], 1)
        pooled = pooled_stability(stability, pairs)
        self.assertTrue(np.isnan(pooled.loc[pooled["run_count"] == 4, "disjoint_ranking_flip_rate"].iloc[0]))
