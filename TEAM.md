# Team plan

| Student | Owns | Understand and be able to explain |
|---|---|---|
| 1 | `data.py`, `cleaning.py`, `preprocessing.py`, pages load/clean/explore/preprocess | cleaning rules, encoding, scaling, leakage |
| 2 | `classification.py`, page classify | models, metrics, cross-validation, imbalance |
| 3 | `clustering.py`, `association.py`, `make_report.py`, pages cluster/rules/report/insights | clustering metrics, Apriori vs FP-Growth |

## Daily routine
    git switch main
    git pull
    git switch -c feature/my-task
    # edit, then:
    python -m pytest
    git add .
    git commit -m "Describe the change"
    git push -u origin feature/my-task

Open a Pull Request, ask a teammate to review, then merge.
