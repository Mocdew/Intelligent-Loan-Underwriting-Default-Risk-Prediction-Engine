# Notebooks

Exploratory and diagnostic work. Neither notebook is part of the training or serving
path — that code lives in `src/canborrow/`, is covered by the test suite, and is the only
thing that produces a servable artifact.

| Notebook | Status | Purpose |
| --- | --- | --- |
| `01-exploratory-analysis.ipynb` | Reference | Original exploratory data analysis: distributions, class balance, bivariate relationships against the target, correlation structure, and the first pass at encoding and feature engineering. |
| `02-legacy-model-diagnostics.ipynb` | Historical, not runnable | Diagnostic pass over the pre-rewrite model artifacts. |

## On notebook 02

This notebook diagnosed four defects in the original `loan_default_model.pkl` and
`logistic_regression_model.pkl` artifacts: a scikit-learn version mismatch on
deserialization, scores that overstated absolute risk by roughly 3.7x, an unexamined
0.50 decision threshold, and the absence of any model-derived explanation.

Every one of those findings is now addressed in the pipeline rather than in a notebook:

| Finding | Where it is handled now |
| --- | --- |
| Version-mismatched artifacts | Exact dependency pins; versioned bundles in `src/canborrow/bundle.py` |
| Risk overstatement from class weighting | Training at natural prevalence plus post-hoc calibration, `src/canborrow/training/train.py` |
| Arbitrary 0.50 cutoff | Cost-optimal threshold selection, `src/canborrow/thresholds.py` |
| Hand-written explanation rules | Exact additive attributions, `src/canborrow/explain.py` and `reason_codes.py` |

The notebook loads the two legacy `.pkl` files, which have been removed, so **it will not
execute**. It is retained as a record of the analysis that motivated the rewrite. Recover
the artifacts it expects from git history if you need to re-run it:

```bash
git show a71d825^:loan_default_model.pkl > loan_default_model.pkl
git show a71d825^:logistic_regression_model.pkl > logistic_regression_model.pkl
```
