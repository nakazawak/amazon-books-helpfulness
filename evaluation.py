"""Error rates and paired uncertainty for held-out reviews."""

import numpy as np


def error_rates(labels, predictions):
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    positive = labels == 1
    negative = labels == 0
    n_positive = int(positive.sum())
    n_negative = int(negative.sum())
    false_negative = int(np.sum(positive & (predictions == 0)))
    false_positive = int(np.sum(negative & (predictions == 1)))

    fnr = false_negative / n_positive if n_positive else None
    fpr = false_positive / n_negative if n_negative else None
    ber = (fnr + fpr) / 2 if fnr is not None and fpr is not None else None

    return {
        "n": len(labels),
        "positive": n_positive,
        "negative": n_negative,
        "false_negative": false_negative,
        "false_positive": false_positive,
        "fnr": fnr,
        "fpr": fpr,
        "ber": ber,
    }


def paired_book_bootstrap(labels, selected_predictions, reference_predictions, book_ids, *, seed=42, repeats=2000):
    """Estimate BER intervals with books as the resampling unit."""
    labels = np.asarray(labels)
    selected_predictions = np.asarray(selected_predictions)
    reference_predictions = np.asarray(reference_predictions)
    _, book_index = np.unique(book_ids, return_inverse=True)
    n_books = int(book_index.max()) + 1

    positive = labels == 1
    negative = labels == 0
    book_counts = np.array([
        np.bincount(book_index, weights=positive),
        np.bincount(book_index, weights=negative),
        np.bincount(book_index, weights=positive & (selected_predictions == 0)),
        np.bincount(book_index, weights=negative & (selected_predictions == 1)),
        np.bincount(book_index, weights=positive & (reference_predictions == 0)),
        np.bincount(book_index, weights=negative & (reference_predictions == 1)),
    ]).T

    rng = np.random.default_rng(seed)
    selected_errors = []
    differences = []
    for _ in range(repeats):
        draw = rng.integers(n_books, size=n_books)
        pos, neg, selected_fn, selected_fp, reference_fn, reference_fp = book_counts[draw].sum(axis=0)
        if not pos or not neg:
            continue

        selected_ber = (selected_fn / pos + selected_fp / neg) / 2
        reference_ber = (reference_fn / pos + reference_fp / neg) / 2
        selected_errors.append(selected_ber)
        differences.append(selected_ber - reference_ber)

    if not selected_errors:
        raise ValueError("The bootstrap needs examples from both classes.")

    return {
        "selected_ber": tuple(np.quantile(selected_errors, [0.025, 0.975])),
        "ber_difference": tuple(np.quantile(differences, [0.025, 0.975])),
    }
