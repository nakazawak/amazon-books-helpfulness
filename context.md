# Team context for Assignment 2

## Dataset and prediction target

We use the **2014 Amazon Books 5-core** file, `data/reviews_Books_5.json.gz`, collected through July 2014. The publisher’s 5-core rule keeps reviewers and books with at least five reviews. Our separate rule keeps a review if it has nonblank text, valid fields, and **at least five total votes**. We predict whether at least 80% of those votes were helpful. A review with four helpful votes out of five is positive. Three out of five is negative. The features are the review text, its length, and the star rating. Both vote counts are reserved for eligibility and labeling. [Legacy dataset and schema](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) · [Publisher-requested dataset citation, McAuley et al., SIGIR 2015](https://arxiv.org/abs/1506.04757) · [Setup and download](README.md#quick-start)

## What Steven found

- **Who qualifies.** Of 8,898,041 source rows, 15 had invalid fields, 590 had blank text after field checks, and 7,390,712 had fewer than five votes. That left 1,506,724 eligible reviews (16.93%). Of those, 825,204 (54.77%) were positive.
- **What the vote minimum changes.** At ten total votes, 787,981 reviews qualified and 56.06% were positive. At twenty-five, 277,217 qualified and 58.63% were positive. Raising the minimum from five to twenty-five kept just 18.40% of the original eligible group.
- **Why sample the whole file.** In the first 100,000 rows, 24.87% qualified and 47.80% of eligible reviews were positive. The full-file reservoir sampled 20,000 eligible reviews with seed 42. It contained 10,844 positives (54.22%). All 20,000 remained after deduplicating case- and whitespace-normalized text.
- **Length.** Among eligible reviews, 71.0% had at least 100 words, compared with 36.8% among valid, nonblank reviews below the vote threshold. Within each star rating in training, longer reviews had a higher positive rate. For five-star reviews, the rates were 57.0% under 100 words and 73.7% at 100 words or more. [Executed notebook, section 2](workbook.ipynb)

## Validation and handoff

The full run at seed 42 has 14,000 training, 3,000 validation, and 3,000 test examples. Of the validation reviews, 536 (17.9%) cover a book seen in training. These scores describe eligible reviews from this collection. A test of generalization to new books would require holding out whole books. [Training and scoring code](train.py)

Section 3 is the source for model scores. It reports all six classifiers on the same validation rows and gives the change in F1, balanced error rate (BER), and ROC AUC for each controlled comparison. For the two combined models, a second table checks BER in three training-only folds. Use the lowest validation BER to identify the candidate for final evaluation. [Executed model comparison](workbook.ipynb)

- **Steven** owns the dataset and EDA. Run section 2 with `MAX_LINES = None` to reproduce the full-file analysis.
- **Koji** owns the modeling comparison in section 3. The text-only model isolates the wording signal. Numeric boosting tests nonlinear relationships. The two combined models test whether the encoding of rating and length matters once the words are available.
- **Andre** owns error analysis, related work, and final assembly. Evaluate on the test split after model selection. Submit the executed `workbook.html` and a one-line `video_url.txt` containing a viewable YouTube link or a Google Drive MP4 shared with anyone who has the link. Peer grading uses `responses.txt` later.

## Research behind the EDA

McAuley’s textbook plots review length against stars. Mudambi and Schuff studied how review depth and rating extremity relate to perceived helpfulness. Those examples motivated our comparison within each rating. Sipos and colleagues found that voting participation depends on where a review appears and its neighbors. That helps explain why results on reviews with five votes may differ from results on all reviews. [McAuley, *Personalized Machine Learning*, §2.1, fig. 2.2](https://cseweb.ucsd.edu/~jmcauley/pml/pml_book.pdf#page=38) · [Mudambi & Schuff, MIS Quarterly 2010](https://aisel.aisnet.org/misq/vol34/iss1/11/) · [Sipos et al., WWW 2014](https://www.cs.cornell.edu/~rs/papers/Sipos_WWW2014.pdf)

For the combined classifier, McAuley’s examples of nonlinear review-length features and categorical indicators motivated testing two feature changes together. We chose a logarithm for length and compared it with the original model using the same TF-IDF settings and logistic regularization. [McAuley, *Personalized Machine Learning*, §§2.3.1–2.3.2](https://cseweb.ucsd.edu/~jmcauley/pml/pml_book.pdf#page=49)
