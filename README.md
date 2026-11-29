# ⛏️ Data Mining Studio

An interactive web app covering the data mining process: cleaning, exploration, preprocessing,
classification, clustering, association rules and reporting.

## Airline Passenger Satisfaction study
The data goes in `data/raw/train.csv` and `data/raw/test.csv`. It is included in the ZIP but **not pushed to
GitHub**: share it with teammates (Google Drive, USB).

- **Report:** open `reports/report.html`
- **In the app:** page *Airline results*
- **Reproduce:** `python run_analysis.py` (a few minutes)
- **Explore live:** *Data* → Load airline data → *Cleaning* → Apply → *Classification*

## Run it
Windows: double-click `run.bat`. The first start installs the libraries and takes a few minutes.

Or in PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    streamlit run app.py

Linux/macOS: use `python3` and `source .venv/bin/activate`. Tests: `python -m pytest`

## Structure
    app.py            navigation
    run_analysis.py   full study of the airline data
    make_report.py    builds reports/report.html
    reports/          report, figures and tables
    views/            one file per page
    src/dm/           data mining logic
    tests/            automated tests
    data/raw/         your datasets (not pushed to GitHub)

## Where each course topic is
| Topic | Page / module |
|---|---|
| Data cleaning, derived features (TP 1) | Cleaning / `cleaning.py` |
| Statistics and plots, groupby | Exploration |
| Encoding, scaling, imputation, pipelines | Preprocessing / `preprocessing.py` |
| k-NN, Naive Bayes, tree, SVM, logistic, SGD, ensembles, XGBoost | Classification |
| Confusion matrix, ROC, PR, threshold, cross-validation, grid search | Classification tabs |
| Overfitting, imbalance, data leakage | Learning curve, balancing, pipelines |
| k-means, k-medoids, AGNES, DIANA, DBSCAN, OPTICS, internal and external metrics | Clustering |
| Apriori, FP-Growth, support, confidence, lift, benchmark | Association rules |

## Choices and limits
- The data is split before any statistic is learned. SMOTE and undersampling act on training data only.
- k-medoids, DIANA and the Dunn index are written in the project (`clustering.py`).
- Both Gaussian and Categorical Naive Bayes (Laplace correction) are included.
- In the app, large data is sampled; SVM is trained on at most 8,000 rows and k-NN on 30,000.
- Distances for k-NN are tuned through grid search (Euclidean, Manhattan, cosine).
- Clustering uses at most 3000 sampled rows.
- The demo antibiogram is **synthetic**. Do not draw medical conclusions from it.
- Regression is not included.

## Written with AI assistance
This code was produced with the help of an AI assistant. Follow your course rules on declaring it.
