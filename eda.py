"""Count voting outcomes and review characteristics during the starter's data scan."""

from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from data_loader import MINIMUM_VOTES, Review, helpful_label, load_sample


VOTE_BINS = ("0", "1–4", "5–9", "10–24", "25–99", "100+")
VOTE_BOUNDARIES = (1, 5, 10, 25, 100)
WORD_BINS = ("1–24", "25–49", "50–99", "100–199", "200–399", "400+")


def _label_counts(reviews: Sequence[Review]) -> dict[str, int]:
    positive = sum(review.label for review in reviews)
    return {"positive": positive, "negative": len(reviews) - positive}


def analyze(
    path: Path,
    sample_size: int = 20_000,
    seed: int = 42,
    max_lines: int | None = None,
) -> tuple[dict, list[Review]]:
    """Summarize source rows and return the exact deduplicated modeling sample."""
    groups = ("below_five", "eligible")
    vote_counts = dict.fromkeys(VOTE_BINS, 0)
    positive_counts = dict.fromkeys(VOTE_BINS, 0)
    rating_counts = {group: Counter(dict.fromkeys(range(1, 6), 0)) for group in groups}
    word_counts = {group: dict.fromkeys(WORD_BINS, 0) for group in groups}
    balances = {"eligible": {"positive": 0, "negative": 0}}

    def observe_review(text: str, rating: float, helpful: int, total: int) -> None:
        vote_bin = VOTE_BINS[bisect_right(VOTE_BOUNDARIES, total)]
        vote_counts[vote_bin] += 1
        group = "eligible" if total >= MINIMUM_VOTES else "below_five"
        rating_counts[group][rating] += 1
        word_bin = bisect_right((25, 50, 100, 200, 400), len(text.split()))
        word_counts[group][WORD_BINS[word_bin]] += 1
        if group == "eligible":
            positive = helpful_label(helpful, total)
            positive_counts[vote_bin] += positive
            label = "positive" if positive else "negative"
            balances[group][label] += 1

    def observe_sample(reviews: Sequence[Review]) -> None:
        balances["sampled"] = _label_counts(reviews)

    reviews, counts = load_sample(
        path, sample_size, seed, max_lines,
        observe_review=observe_review, observe_sample=observe_sample,
    )
    balances["after_deduplication"] = _label_counts(reviews)
    # Invalid fields are rejected before the nonblank-text and minimum-vote rules.
    counts["blank_text"] = counts["scanned"] - counts["skipped_invalid"] - sum(vote_counts.values())
    counts["below_five"] = sum(rating_counts["below_five"].values())

    minimum_vote_sensitivity = {}
    for minimum in (5, 10, 25):
        included_bins = VOTE_BINS[bisect_right(VOTE_BOUNDARIES, minimum):]
        minimum_vote_sensitivity[str(minimum)] = {
            "reviews": sum(vote_counts[key] for key in included_bins),
            "positive": sum(positive_counts[key] for key in included_bins),
        }

    summary = {
        "seed": seed,
        "sample_size": sample_size,
        "max_lines": max_lines,
        "counts": counts,
        "label_counts": balances,
        "vote_counts": vote_counts,
        "minimum_vote_sensitivity": minimum_vote_sensitivity,
        "rating_counts": {
            group: {str(int(star)) if int(star) == star else str(star): count
                    for star, count in sorted(histogram.items())}
            for group, histogram in rating_counts.items()
        },
        "word_length_counts": word_counts,
    }
    return summary, reviews


def plot_distributions(summary):
    """Plot the observed vote distribution and compare the two eligibility groups."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    below_color, eligible_color = "#899CAA", "#146B60"
    fig = plt.figure(figsize=(10.6, 7.0), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=(0.9, 1))
    votes = fig.add_subplot(grid[0, :])
    ratings = fig.add_subplot(grid[1, 0])
    lengths = fig.add_subplot(grid[1, 1])
    fig.subplots_adjust(left=.09, right=.98, top=.85, bottom=.10, wspace=.26, hspace=.54)
    fig.suptitle("Which Amazon book reviews reach five votes?", x=.09, y=.98,
                 ha="left", fontsize=18, fontweight="bold", color="#162E31")

    vote_counts = summary["vote_counts"]
    total = sum(vote_counts.values())
    if total == 0:
        plt.close(fig)
        raise ValueError("The scan contained no valid reviews with text to plot.")
    bars = votes.bar(VOTE_BINS, [vote_counts[key] / total for key in VOTE_BINS],
                     color=[below_color] * 2 + [eligible_color] * 4, width=.65)
    votes.bar_label(bars, labels=[f"{bar.get_height():.1%}" for bar in bars], padding=3)
    votes.set_ylim(0, max(bar.get_height() for bar in bars) * 1.2)
    votes.set_title("Total votes recorded", loc="left")
    votes.set_ylabel("Share of valid,\nnonblank reviews")

    for axis, field, title in ((ratings, "rating_counts", "Star rating given by the reviewer"),
                               (lengths, "word_length_counts", "Review length in words")):
        histograms = summary[field]
        bins = (sorted(set(histograms["below_five"]) | set(histograms["eligible"]), key=float)
                if field == "rating_counts" else WORD_BINS)
        for group, label, color, offset in (
            ("below_five", "Below 5 votes", below_color, -.2),
            ("eligible", "At least 5 votes", eligible_color, .2),
        ):
            counts = histograms[group]
            size = sum(counts.values())
            if size:
                shares = [counts.get(key, 0) / size for key in bins]
                axis.bar([i + offset for i in range(len(bins))], shares, width=.38,
                         color=color, label=label)
        axis.set_xticks(range(len(bins)), bins)
        axis.set_title(title, loc="left")
        axis.set_ylabel("Share within vote group")
    for axis in (votes, ratings, lengths):
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#A7B6BA")
        axis.grid(axis="y", color="#DBE3E4", linewidth=.7)
        axis.set_axisbelow(True)
        axis.tick_params(axis="both", length=0, pad=5)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    handles, labels = ratings.get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(.086, .925), loc="center left", ncol=2,
               borderaxespad=0, frameon=False)
    return fig
