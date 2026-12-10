"""Model builders: ridge and boosting, each with or without PCA.

Rules: PCA is fitted on TRAINING rows only (the pipeline does this when .fit is called on training rows).
The industry dummies are added AFTER PCA, untouched.
"""
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline


class Models():

    @staticmethod
    def make_model(kind, num_cols, dummy_cols, use_pca=False, pca_variance=0.90, params=None, seed=42):
        '''
        Input:
        kind (str) - 'ridge' or 'boosting'
        num_cols (list) - the scaled features (PCA, if used, is applied to these only)
        dummy_cols (list) - industry dummies, passed through unchanged
        use_pca (bool), pca_variance (float) - keep enough components to explain this share of variance
        params (dict) - settings for the estimator (alpha, max_depth, ...)

        Output: an unfitted sklearn Pipeline (PCA or passthrough, then the estimator)
        '''
        params = params or {}
        if kind == 'ridge':
            est = Ridge(**params)
        elif kind == 'boosting':
            est = HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **params)
        else:
            raise ValueError(kind)
        first = PCA(n_components=pca_variance, svd_solver='full') if use_pca else 'passthrough'
        pre = ColumnTransformer([('num', first, num_cols), ('dum', 'passthrough', dummy_cols)])
        return Pipeline([('pre', pre), ('est', est)])
