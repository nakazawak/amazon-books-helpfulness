"""Error rates and paired uncertainty for held-out reviews."""

import numpy as np


def _binary_vector(values, name, length=None):
    values = np.asarray(values)
    if values.ndim != 1 or not np.isin(values, [0, 1]).all():
        raise ValueError(f"{name} must be a one-dimensional array of binary decisions (0 or 1).")
    if length is not None and len(values) != length:
        raise ValueError(f"{name} must have one entry per label.")
    return values


def error_rates(labels, predictions):
    labels = _binary_vector(labels, "labels")
    predictions = _binary_vector(predictions, "predictions", len(labels))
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
    labels = _binary_vector(labels, "labels")
    selected_predictions = _binary_vector(selected_predictions, "selected_predictions", len(labels))
    reference_predictions = _binary_vector(reference_predictions, "reference_predictions", len(labels))
    book_ids = np.asarray(book_ids)
    if book_ids.shape != labels.shape:
        raise ValueError("book_ids must have one entry per label in a one-dimensional array.")
    if not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer.")
    if len(np.unique(labels)) != 2:
        raise ValueError("The bootstrap needs examples from both classes.")
    books, book_index = np.unique(book_ids, return_inverse=True)
    n_books = len(books)
    if n_books < 2:
        raise ValueError("The bootstrap needs reviews from at least two distinct books.")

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
        raise ValueError("None of the book draws contained both classes.")

    return {
        "valid_draws": len(selected_errors),
        "selected_ber": tuple(np.quantile(selected_errors, [0.025, 0.975])),
        "ber_difference": tuple(np.quantile(differences, [0.025, 0.975])),
    }
