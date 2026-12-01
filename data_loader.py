"""Stream the legacy Amazon Books 5-core review file."""

import gzip
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path


MINIMUM_VOTES = 5


def helpful_label(helpful: int, total: int) -> int:
    """A review is positive when at least four fifths of its votes are helpful."""
    return int(5 * helpful >= 4 * total)


@dataclass(frozen=True)
class Review:
    book_id: str
    text: str
    rating: float
    label: int


def load_sample(
    path: Path,
    sample_size: int,
    seed: int,
    max_lines: int | None = None,
    *,
    observe_review: Callable[[str, float, int, int], None] | None = None,
    observe_sample: Callable[[Sequence[Review]], None] | None = None,
) -> tuple[list[Review], dict[str, int]]:
    """Uniformly sample eligible source rows using bounded memory.

    Optional EDA callbacks see each valid nonblank (text, rating, helpful, total)
    record and then the finished reservoir before normalized-text deduplication.
    """
    if sample_size < 1 or (max_lines is not None and max_lines < 1):
        raise ValueError("Sample size and scan limit must be positive.")

    sample = []
    counts = {"scanned": 0, "eligible": 0, "skipped_invalid": 0}
    rng = random.Random(seed)

    with gzip.open(path, mode="rt", encoding="utf-8") as source:
        for line in islice(source, max_lines):
            counts["scanned"] += 1
            try:
                record = json.loads(line)
                helpful, total = record["helpful"]
                text = record["reviewText"]
                rating = record["overall"]
                book_id = record["asin"]
                if (
                    type(helpful) is not int
                    or type(total) is not int
                    or not 0 <= helpful <= total
                    or not isinstance(text, str)
                    or not isinstance(rating, (float, int))
                    or not 1 <= rating <= 5
                    or not isinstance(book_id, str)
                    or not book_id.strip()
                ):
                    raise ValueError("Invalid review fields")
            except (KeyError, TypeError, ValueError):
                counts["skipped_invalid"] += 1
                continue

            if not text.strip():
                continue
            if observe_review is not None:
                observe_review(text, float(rating), helpful, total)
            if total < MINIMUM_VOTES:
                continue

            counts["eligible"] += 1
            index = (
                len(sample) if len(sample) < sample_size
                else rng.randrange(counts["eligible"])
            )
            if index >= sample_size:
                continue

            review = Review(book_id, text, float(rating), helpful_label(helpful, total))
            if index == len(sample):
                sample.append(review)
            else:
                sample[index] = review

    if observe_sample is not None:
        observe_sample(tuple(sample))

    unique = {}
    for review in sample:
        normalized_text = " ".join(review.text.casefold().split())
        unique.setdefault(normalized_text, review)

    counts["sampled"] = len(sample)
    counts["after_deduplication"] = len(unique)
    return list(unique.values()), counts
