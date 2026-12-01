# Can we predict helpful Amazon book reviews?

CSE 158 / 258 Assignment 2. Given the text and star rating available when an Amazon Books review is posted, predict whether at least 80% of its eventual votes are helpful. The analysis includes only reviews with at least five total votes. In the dataset, `helpful` stores `[helpful votes, total votes]`. Vote counts define eligibility and labels and are excluded from model inputs.

## Quick start

Use Python 3.11–3.13. From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL --retry 3 \
  https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Books_5.json.gz \
  -o data/reviews_Books_5.json.gz
python train.py --max-lines 100000
```

The source is the [legacy Amazon Books 5-core dataset](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) with 8,898,041 reviews. The 5-core file has review text and both vote counts. The documented schema has no verified-purchase field. Keep the compressed download in `data/`, which Git ignores.

For final experiments, run `python train.py` to scan the full file and sample up to 20,000 eligible rows with seed 42. Sampling holds only the requested number of reviews in memory. The quick run scans the first 100,000 lines, so use it to check the setup and record final results using the full scan.

## Starter experiment

- Deduplicate sampled reviews by normalized text before splitting.
- Use the same stratified 70/15/15 train, validation, and test split for every model. Fit preprocessing and models on the training set.
- Compare a majority-class baseline, logistic regression on rating and review length, and logistic regression with TF-IDF plus the same numeric features.
- Report positive-class F1, balanced error rate, and ROC AUC. Use validation while making modeling decisions. Run `python train.py --test` after fixing the protocol and model choices.
- Interpret results for reviews that received at least five votes. This split can include the same book or reviewer on both sides. Use a split grouped by book ID as a follow-up if the team wants to measure generalization to unseen books.

## Team plan

| Owner | First work item | Deliverable |
| --- | --- | --- |
| Teammate 1 | Data and exploratory analysis | Eligibility counts, label balance, and plots of vote count, rating, and text length |
| Teammate 2 | Modeling | Compare text-only TF-IDF with the starter models, then try gradient boosting on numeric features |
| Teammate 3 | Evaluation and related work | Summarize metrics and errors, compare with prior work, and assemble the notebook and video outline |

Use branches and pull requests for each work item. Agree on the sample size, seed, and split protocol before comparing metrics. Each teammate can own the corresponding section of the notebook and presentation.

## Assignment deliverables

Run `jupyter lab` and open `workbook.ipynb`. Fill in the five sections with your analysis, results, and discussion. Execute all cells before exporting, then run `jupyter nbconvert --to html workbook.ipynb` to produce `workbook.html`. The assignment also calls for an approximately 20-minute presentation with its link in `video_url.txt` and a peer grading report in the later peer grading assignment.
