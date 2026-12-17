"""scripts/container/fit_demographics_final.py: the container formula equals sklearn's decision function."""
import numpy as np

from scripts.container.fit_demographics_final import logit_from_params
from src.baselines.run_baseline import fit_logreg, impute_median, score_logreg


def test_formula_matches_sklearn_and_imputes():
    rng = np.random.default_rng(0)
    age = rng.integers(18, 90, 500).astype(float)
    X = np.stack([age, age ** 2, rng.integers(0, 2, 500).astype(float)], 1)
    y = (rng.random(500) < 1 / (1 + np.exp(-(age - 55) / 10))).astype(int)
    X[3, 0] = np.nan; X[3, 1] = np.nan; X[7, 2] = np.nan
    Xf, med = impute_median(X, np.arange(500))
    m = fit_logreg(Xf, y, seed=0)
    p = {"impute_median": med.tolist(), "scaler_mean": m["scaler"].mean_.tolist(),
         "scaler_scale": m["scaler"].scale_.tolist(), "coef": m["clf"].coef_.ravel().tolist(),
         "intercept": float(m["clf"].intercept_[0])}
    np.testing.assert_allclose(logit_from_params(p, X), score_logreg(m, Xf), atol=1e-4)
