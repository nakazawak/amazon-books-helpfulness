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
        self.assertEqual(error_rates([], [])["n"], 0)

    def test_invalid_decision_vectors(self):
        labels = [0, 1]
        books = ["a", "b"]
        for invalid in ([[0], [1]], [0], [0.9, 0.1], [0, 2]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    error_rates(labels, invalid)
                with self.assertRaises(ValueError):
                    paired_book_bootstrap(labels, invalid, labels, books)
                with self.assertRaises(ValueError):
                    paired_book_bootstrap(labels, labels, invalid, books)
        with self.assertRaises(ValueError):
            error_rates([[0], [1]], labels)
        for ids in (["a"], [["a"], ["b"]]):
            with self.assertRaises(ValueError):
                paired_book_bootstrap(labels, labels, labels, ids)

    def test_bootstrap_needs_two_classes_and_two_books(self):
        with self.assertRaisesRegex(ValueError, "both classes"):
            paired_book_bootstrap([1, 1], [1, 1], [1, 1], ["a", "b"])
        with self.assertRaisesRegex(ValueError, "distinct books"):
            paired_book_bootstrap([0, 1], [0, 1], [0, 0], ["a", "a"])

    def test_bootstrap_resamples_whole_books_in_pairs(self):
        labels = np.array([0, 0, 0, 1, 1, 1, 0])
        selected = np.array([0, 1, 0, 1, 0, 1, 0])
        reference = np.array([1, 1, 0, 0, 1, 1, 1])
        books = np.array(["a", "a", "a", "a", "b", "b", "c"])
        book_names = np.unique(books)
        rng = np.random.default_rng(19)
        errors, differences = [], []
        for _ in range(100):
            draw = rng.choice(book_names, size=len(book_names), replace=True)
            rows = np.concatenate([np.flatnonzero(books == book) for book in draw])
            if len(np.unique(labels[rows])) < 2:
                continue
            first = 1 - balanced_accuracy_score(labels[rows], selected[rows])
            second = 1 - balanced_accuracy_score(labels[rows], reference[rows])
            errors.append(first)
            differences.append(first - second)
        intervals = paired_book_bootstrap(labels, selected, reference, books, seed=19, repeats=100)
        self.assertEqual(intervals["valid_draws"], len(errors))
        self.assertLess(len(errors), 100)
        np.testing.assert_allclose(intervals["selected_ber"], np.quantile(errors, [0.025, 0.975]))
        np.testing.assert_allclose(intervals["ber_difference"], np.quantile(differences, [0.025, 0.975]))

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
