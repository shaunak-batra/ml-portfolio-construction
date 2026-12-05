"""Model builders: ridge and boosting, each with or without PCA.

Rules: PCA is fitted on TRAINING rows only (the pipeline does this when .fit is called on train).
The 12 industry dummies are added AFTER PCA, untouched.
"""
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline


def make_model(kind, num_cols, dummy_cols, use_pca=False, pca_variance=0.90, params=None, seed=42):
    """kind: 'ridge' or 'boosting'. params: dict for the estimator (alpha, max_depth, ...)."""
    params = params or {}
    if kind == "ridge":
        est = Ridge(**params)
    elif kind == "boosting":
        est = HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **params)
    else:
        raise ValueError(kind)
    first = PCA(n_components=pca_variance, svd_solver="full") if use_pca else "passthrough"
    pre = ColumnTransformer([("num", first, num_cols), ("dum", "passthrough", dummy_cols)])
    return Pipeline([("pre", pre), ("est", est)])
