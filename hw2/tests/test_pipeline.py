"""Малые примеры с известным ответом. Архив для тестов не нужен."""

import unittest

import numpy as np
import pandas as pd
from models import evaluation as ev
from models.i2i import ListConfig, generate
from models.ranking import examples, lookup
from scipy.sparse import csr_matrix


class ProtocolTest(unittest.TestCase):
    def test_denominator_includes_missing_candidates(self):
        top = {"x": np.array([[0, 1], [1, 2]])}
        targets = {0: {1, 3}, 1: {3}}
        summary, details = ev.evaluate(top, targets, 2)
        d = 1 / np.log2(3)
        self.assertAlmostEqual(details["x"].loc[0, "NDCG@2"], d / (1 + d))
        self.assertAlmostEqual(summary.loc["x", "Recall@2"], 0.25)
        self.assertEqual(len(details["x"]), 2)

    def test_catalog_seen_and_negative_exclusions(self):
        fields = {0: "{'10': 1, '11': 1, '20': 1, '12': 0}", 1: "{'21': 1}"}
        known = csr_matrix([[1, 0, 0], [0, 0, 0]])
        truth, audit = ev.test_targets(fields, [10, 11, 12], known)
        self.assertEqual(truth, {0: {1}})
        self.assertEqual(audit["Ушло целей"].tolist(), [0, 0, 2, 1])
        self.assertEqual(audit["Ушло пользователей"].sum(), 1)

    def test_group_order_and_zero_idcg(self):
        pairs = pd.DataFrame(
            {
                "src": [2, 2, 3],
                "dst": [4, 5, 4],
                "rel": [0.1, 0.9, 0.8],
                "attr": [0.8, 0.2, 0.1],
            }
        )
        valid = pd.DataFrame({"pair": [0, 1, 2], "u": [0, 0, 0], "y": [1, 0, 0]})
        scores = ev.group_ndcg(pairs, valid, 10)
        self.assertAlmostEqual(scores.loc[(0, 2), "rel"], 1 / np.log2(3))
        self.assertEqual(scores.loc[(0, 2), "attr"], 1)
        self.assertTrue(np.isnan(scores.loc[(0, 3), "attr"]))

    def test_recommend_and_train_only_on_observed(self):
        pairs = pd.DataFrame(
            {
                "src": [0, 0, 0, 1, 1],
                "dst": [2, 3, 4, 3, 5],
                "keep": [True, True, False, True, True],
                "score": [1, 0.4, 0.99, 0.4, 0.7],
            }
        )
        index = lookup(pairs, 6)
        likes = csr_matrix([[1, 1, 0, 0, 0, 0]])
        seen = csr_matrix([[1, 1, 1, 0, 0, 0]])
        rec, sizes = ev.recommend(
            pairs,
            index,
            likes,
            seen,
            {"raw": ("score", False), "filtered": ("score", True)},
            3,
            np.arange(6),
        )
        self.assertEqual(sizes.tolist(), [[3, 2]])
        self.assertEqual(rec["raw"].tolist(), [[4, 3, 5]])
        self.assertEqual(rec["filtered"].tolist(), [[3, 5, 4]])
        events = pd.DataFrame(
            {"u": [0, 0, 0], "i": [3, 4, 5], "y": [0, 1, 1], "split": [1, 1, 2]}
        )
        train = examples(pairs, index, likes, events, 1)
        self.assertEqual(train.pair.tolist(), [1, 3])
        self.assertEqual(train.y.tolist(), [0, 0])

    def test_graph_no_self_loops_in_later_blocks(self):
        likes = csr_matrix([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        title = csr_matrix(np.eye(3))
        pairs = generate(likes, title, ListConfig(batch=1, beta=0))
        self.assertEqual(
            list(zip(pairs.src, pairs.dst)), [(0, 1), (0, 2), (1, 0), (2, 0)]
        )
        np.testing.assert_allclose(pairs.rp3, [0.25, 0.25, 0.5, 0.5])
