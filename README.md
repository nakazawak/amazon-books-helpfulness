# Can we predict helpful Amazon book reviews?

CSE 158 / 258 Assignment 2. Given the text and star rating available when an Amazon Books review is posted, predict whether at least 80% of its votes were helpful at the dataset snapshot. The analysis includes only reviews with at least five total votes. In the dataset, `helpful` stores `[helpful votes, total votes]`. Vote counts define eligibility and labels and are excluded from model inputs.

**Use only the 2014 Amazon Books 5-core review file, `reviews_Books_5.json.gz`.** It contains both vote counts. For example, four helpful votes out of five qualify as positive, while four out of ten fall below our threshold. [Dataset and field definitions](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) · [Team context and results](context.md)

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

## Steven’s data and exploratory analysis

Across 8,898,041 source rows, 1,506,724 reviews qualified (16.93%). Of those, 825,204 met the 80% helpfulness threshold (54.77%). In the first 100,000 rows, 24.87% qualified and 47.80% of eligible reviews were positive. The team’s 20,000-row sample draws from the full file. Section 2 also compares vote counts, star ratings, and review lengths and checks the association between length and helpfulness within each star rating. [Open the workbook](workbook.ipynb)

To reproduce the figures and counts, start `jupyter lab workbook.ipynb` from the repo root and run through section 2. The default scans the full dataset and saves `outputs/steven-eda.png` and `outputs/steven-eda.json`. Setting `MAX_LINES = 100_000` sends the quick check to `outputs/prefix-100000/`. Section 2 also shows how raising the minimum vote count affects coverage and class balance.

## Modeling experiment

- Deduplicate sampled reviews by normalized text before splitting.
- Use the same stratified 70/15/15 train, validation, and test split for every model. Fit preprocessing and models on the training set.
- Compare the majority class, numeric logistic regression, numeric gradient boosting, text-only TF-IDF logistic regression, and two models that combine text with rating and length. The first combined model uses raw numeric features. The second log-scales character and word counts and gives each star rating its own coefficient.
- Section 3 builds its tables from the current experiment, including differences for text versus text plus numeric features and for the two encodings. It checks the encoding change in three folds drawn from the training split. [Model comparison](workbook.ipynb)
- Use balanced error rate as the primary validation metric and report positive-class F1 and ROC AUC alongside it. The log-length and star-indicator model won on the full-file validation split with 20,000 sampled reviews and seed 42. Quick runs report their own validation rankings and evaluate this same frozen candidate in section 4.
- Section 4 scores all six models on the held-out test split. It reports a paired book-level bootstrap, confusion matrix, ROC curves, and errors by length, rating, and book overlap.
- Interpret results for reviews that received at least five votes. The unseen-book subgroup in section 4 is not a separate book-level split. Section 5 compares the findings with prior research and discusses the limits of the voting labels.

## Team plan

| Owner | First work item | Deliverable |
| --- | --- | --- |
| Steven | Data and exploratory analysis | Eligibility counts, label balance, and plots of vote count, rating, and text length |
| Koji | Modeling | Compare text and numeric features, linear and boosted models, and the two length and star encodings in section 3 |
| Andre | Evaluation and related work | Summarize metrics and errors, compare with prior work, and assemble the notebook and video outline |

Use branches and pull requests for each work item. Agree on the sample size, seed, and split protocol before comparing metrics. Each teammate can own the corresponding section of the notebook and presentation.

## Assignment deliverables

Run the full workbook with `MAX_LINES = None` before exporting. From the activated environment:

```bash
python -m unittest -v test_evaluation
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 workbook.ipynb
jupyter nbconvert --to html --template classic workbook.ipynb
```

Submit `workbook.html` and a one-line `video_url.txt` with the link to the approximately 20-minute presentation. The peer grading report is due in the later peer grading assignment. The HTML export and raw dataset are local files, not tracked in Git.
