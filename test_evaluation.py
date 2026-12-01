import unittest

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from data_loader import Review
from evaluation import error_rates, paired_book_bootstrap
from train import fit_and_score_models


class EvaluationTests(unittest.TestCase):
    def test_error_rates(self):
        rates = error_rates([0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
        self.assertEqual(rates["false_positive"], 1)
        self.assertEqual(rates["false_negative"], 1)
        self.assertAlmostEqual(rates["ber"], (1 / 2 + 1 / 3) / 2)
        self.assertIsNone(error_rates([1, 1], [1, 0])["ber"])

    def test_bootstrap_identical_predictions(self):
        labels = [0, 1, 0, 1, 0, 1]
        predictions = [0, 1, 1, 1, 0, 0]
        book_ids = ["a", "a", "b", "b", "c", "c"]
        intervals = paired_book_bootstrap(labels, predictions, predictions, book_ids, repeats=100)
        self.assertEqual(intervals["ber_difference"], (0, 0))
        self.assertTrue(0 <= intervals["selected_ber"][0] <= intervals["selected_ber"][1] <= 1)

    def test_model_outputs_align_with_metrics(self):
        train = [Review(str(i), f"{'detailed useful' if i % 2 else 'brief weak'} review {i}",
                        5.0 if i % 2 else 2.0, i % 2) for i in range(40)]
        test = [Review(str(i), f"{'detailed useful' if i % 2 else 'brief weak'} test {i}",
                       5.0 if i % 2 else 2.0, i % 2) for i in range(40, 50)]
        scores, outputs = fit_and_score_models(train, test)
        self.assertEqual(len(scores), 6)
        labels = [review.label for review in test]
        for key, result in outputs.items():
            self.assertEqual(len(result["predictions"]), len(test))
            self.assertTrue(np.all((result["probabilities"] >= 0) & (result["probabilities"] <= 1)))
            self.assertAlmostEqual(scores[key]["balanced_error_rate"],
                                   1 - balanced_accuracy_score(labels, result["predictions"]))


if __name__ == "__main__":
    unittest.main()
