# Team context for Assignment 2

## Dataset and prediction target

We use the **2014 Amazon Books 5-core** file, `data/reviews_Books_5.json.gz`, collected through July 2014. The publisher’s 5-core rule keeps reviewers and books with at least five reviews. Our separate rule keeps a review if it has nonblank text, valid fields, and **at least five total votes**. We predict whether at least 80% of those votes were helpful. A review with four helpful votes out of five is positive. Three out of five is negative. The features are the review text, its length, and the star rating. Both vote counts are reserved for eligibility and labeling. [Legacy dataset and schema](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) · [Publisher-requested dataset citation, McAuley et al., SIGIR 2015](https://arxiv.org/abs/1506.04757) · [Setup and download](README.md#quick-start)

## What Steven found

- **Who qualifies.** Of 8,898,041 source rows, 15 had invalid fields, 590 had blank text after field checks, and 7,390,712 had fewer than five votes. That left 1,506,724 eligible reviews (16.93%). Of those, 825,204 (54.77%) were positive.
- **What the vote minimum changes.** At ten total votes, 787,981 reviews qualified and 56.06% were positive. At twenty-five, 277,217 qualified and 58.63% were positive. Raising the minimum from five to twenty-five kept just 18.40% of the original eligible group.
- **Why sample the whole file.** In the first 100,000 rows, 24.87% qualified and 47.80% of eligible reviews were positive. The full-file reservoir sampled 20,000 eligible reviews with seed 42. It contained 10,844 positives (54.22%). All 20,000 remained after deduplicating case- and whitespace-normalized text.
- **Length.** Among eligible reviews, 71.0% had at least 100 words, compared with 36.8% among valid, nonblank reviews below the vote threshold. Within each star rating in training, longer reviews had a higher positive rate. For five-star reviews, the rates were 57.0% under 100 words and 73.7% at 100 words or more. [Executed notebook, section 2](workbook.ipynb)

## Validation and handoff

The stratified review split has 14,000 training, 3,000 validation, and 3,000 test examples. Of the validation reviews, 536 (17.9%) covered a book seen in training. These scores describe eligible reviews from this collection. A test of generalization to new books would require holding out whole books. [Training and scoring code](train.py)

| Starter model | Positive-class F1 ↑ | Balanced error rate ↓ | ROC AUC ↑ |
| --- | ---: | ---: | ---: |
| Majority class | 0.7033 | 0.5000 | 0.5000 |
| Stars and review length | 0.7319 | 0.3321 | 0.7236 |
| TF-IDF, stars, and review length | 0.7436 | 0.3081 | 0.7664 |

Use the TF-IDF model as the benchmark for the next comparison. Run each candidate on the same 3,000 validation reviews and report the change in F1, balanced error rate, and ROC AUC. The table uses one split with seed 42. [Workbook and results](workbook.ipynb)

- **Steven** owns the dataset and EDA. Run section 2 with `MAX_LINES = None` to reproduce the full-file analysis.
- **Koji** owns text-only TF-IDF and gradient boosting on numeric features. Keep the sample, split, and validation metrics fixed when comparing them with the table.
- **Andre** owns error analysis, related work, and final assembly. Evaluate on the test split after model selection. Submit the executed `workbook.html` and a one-line `video_url.txt` containing a viewable YouTube link or a Google Drive MP4 shared with anyone who has the link. Peer grading uses `responses.txt` later.

## Research behind the EDA

McAuley’s textbook plots review length against stars. Mudambi and Schuff studied how review depth and rating extremity relate to perceived helpfulness. Those examples motivated our comparison within each rating. Sipos and colleagues found that voting participation depends on where a review appears and its neighbors. That helps explain why results on reviews with five votes may differ from results on all reviews. [McAuley, *Personalized Machine Learning*, §2.1, fig. 2.2](https://cseweb.ucsd.edu/~jmcauley/pml/pml_book.pdf#page=38) · [Mudambi & Schuff, MIS Quarterly 2010](https://aisel.aisnet.org/misq/vol34/iss1/11/) · [Sipos et al., WWW 2014](https://www.cs.cornell.edu/~rs/papers/Sipos_WWW2014.pdf)
