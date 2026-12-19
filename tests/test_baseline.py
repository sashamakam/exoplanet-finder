import unittest
from itertools import combinations

from baseline import FEATURES, evaluate, fit_baseline, labelled_signals, read_catalogue, split_by_star


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.signals = labelled_signals(read_catalogue())
        cls.parts = split_by_star(cls.signals)

    def test_known_labels_only(self):
        labels = self.signals.groupby("av_training_set")["planet"].unique()
        self.assertEqual({k: list(v) for k, v in labels.items()}, {"PC": [1], "NTP": [0], "AFP": [0]})
        self.assertFalse(self.signals[FEATURES].isna().any().any())

    def test_stars_never_cross_splits(self):
        for left, right in combinations(self.parts, 2):
            self.assertTrue(set(left.kepid).isdisjoint(right.kepid))
        self.assertEqual(sum(map(len, self.parts)), len(self.signals))

    def test_snapshot_regression(self):
        train, validation, _ = self.parts
        model = fit_baseline(train)
        self.assertEqual(list(model.feature_names_in_), FEATURES)
        metrics = evaluate(model, validation)
        self.assertAlmostEqual(metrics["roc_auc"], 0.9494, places=4)
        self.assertEqual(metrics["confusion_matrix"], [[1131, 86], [73, 279]])
