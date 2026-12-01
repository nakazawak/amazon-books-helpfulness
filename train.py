"""Train and evaluate starter models on a shared reproducible split."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_loader import load_sample


def features(reviews):
    return np.array(
        [
            [review.text, len(review.text), len(review.text.split()), review.rating]
            for review in reviews
        ],
        dtype=object,
    )


def text_vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=40_000,
        token_pattern=r"(?u)\b\w+\b",
        sublinear_tf=True,
    )


def log_lengths(lengths):
    return np.log1p(np.asarray(lengths, dtype=float))


def make_models():
    numeric_columns = [1, 2, 3]
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "metadata_logistic": make_pipeline(
            ColumnTransformer([("numeric", StandardScaler(), numeric_columns)]),
            LogisticRegression(max_iter=1000),
        ),
        "tfidf_text_logistic": make_pipeline(
            ColumnTransformer([("text", text_vectorizer(), 0)], sparse_threshold=1.0),
            LogisticRegression(max_iter=1000),
        ),
        "numeric_gradient_boosting": make_pipeline(
            ColumnTransformer([("numeric", "passthrough", numeric_columns)]),
            HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=42),
        ),
        "tfidf_metadata_logistic": make_pipeline(
            ColumnTransformer([
                ("text", text_vectorizer(), 0),
                ("numeric", StandardScaler(), numeric_columns),
            ], sparse_threshold=1.0),
            LogisticRegression(max_iter=1000),
        ),
        "tfidf_log_length_stars": make_pipeline(
            ColumnTransformer([
                ("text", text_vectorizer(), 0),
                ("lengths", make_pipeline(FunctionTransformer(log_lengths), StandardScaler()), [1, 2]),
                ("stars", OneHotEncoder(handle_unknown="ignore"), [3]),
            ], sparse_threshold=1.0),
            LogisticRegression(max_iter=1000),
        ),
    }


def split_reviews(reviews, seed=42):
    """Use identical stratified partitions for the EDA and the starter models."""
    labels = [review.label for review in reviews]
    if len(labels) < 20 or min(sum(labels), len(labels) - sum(labels)) < 10:
        raise ValueError("Need at least 10 examples per class after filtering. Scan more reviews.")

    train, holdout = train_test_split(
        reviews, test_size=0.30, random_state=seed, stratify=labels,
    )
    validation, test = train_test_split(
        holdout, test_size=0.50, random_state=seed,
        stratify=[review.label for review in holdout],
    )
    return train, validation, test


def run_experiment(path, sample_size=20_000, seed=42, max_lines=None, evaluate_test=False):
    reviews, counts = load_sample(path, sample_size, seed, max_lines)
    return evaluate_reviews(reviews, counts, seed=seed, max_lines=max_lines, evaluate_test=evaluate_test)


def fit_and_score_models(train, evaluation):
    train_x, train_y = features(train), [review.label for review in train]
    eval_x, eval_y = features(evaluation), [review.label for review in evaluation]

    results = {}
    outputs = {}
    for name, model in make_models().items():
        model.fit(train_x, train_y)
        predictions = model.predict(eval_x)
        probabilities = model.predict_proba(eval_x)[:, 1]
        outputs[name] = {"predictions": predictions, "probabilities": probabilities}
        results[name] = {
            "f1": float(f1_score(eval_y, predictions, zero_division=0)),
            "balanced_error_rate": float(1 - balanced_accuracy_score(eval_y, predictions)),
            "roc_auc": float(roc_auc_score(eval_y, probabilities)),
        }
    return results, outputs


def evaluate_reviews(reviews, counts, *, seed=42, max_lines=None, evaluate_test=False):
    """Score the models on an existing sample, including one prepared by the EDA."""
    train, validation, test = split_reviews(reviews, seed)
    evaluation = test if evaluate_test else validation
    results, _ = fit_and_score_models(train, evaluation)

    return {
        "seed": seed,
        "max_lines": max_lines,
        **counts,
        "positive_rate": sum(review.label for review in reviews) / len(reviews),
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "evaluated_on": "test" if evaluate_test else "validation",
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/reviews_Books_5.json.gz"))
    parser.add_argument("--sample-size", type=int, default=20_000)
    parser.add_argument("--max-lines", type=int, help="Limit the scan to a file prefix for a quick run.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", action="store_true", help="Use only after model choices are fixed.")
    args = parser.parse_args()
    try:
        results = run_experiment(args.data, args.sample_size, args.seed, args.max_lines, args.test)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Experiment failed: {error}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
