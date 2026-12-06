import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA


class PCAOutlierDetector(BaseEstimator):
    """
    A class to detect outliers using PCA and Hotelling's T² and Q statistics.
    """

    def __init__(self, k=3, confidence=0.99):
        self.k = k
        self.confidence = confidence

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        n, k = len(X), self.k
        self.n_ = n
        self.pca_full_ = PCA().fit(X)
        self.pca_ = PCA(n_components=k).fit(X)
        self.ev_ = self.pca_.explained_variance_

        # Hotelling T² and its 99% limit (F distribution)
        self.t2_lim_ = (stats.f.ppf(self.confidence, k, n - k) 
                        * k * (n**2 - 1) / (n * (n - k)))

        # Q limit (Jackson - Mudholkar) from the discarded eigenvalues
        lam = self.pca_full_.explained_variance_[k:]
        th1, th2, th3 = lam.sum(), (lam ** 2).sum(), (lam ** 3).sum()
        h0 = 1 - 2 * th1 * th3 / (3 * th2 ** 2)
        ca = stats.norm.ppf(self.confidence)
        self.q_limit_ = th1 * (ca * np.sqrt(2 * th2 * h0 ** 2) / th1 
                               + 1 + th2 * h0 * (h0 - 1) / th1 ** 2) ** (1 / h0)

        return self

    def score_samples(self, X):
        """
        Score a single sample using the fitted PCA model.
        Returns the Hotelling T² and Q statistics for the sample.
        """
        X = np.asarray(X, float)
        T = self.pca_.transform(X)
        t2 = (T ** 2 / self.ev_).sum(axis=1)
        Q = ((X - self.pca_.inverse_transform(T)) ** 2).sum(axis=1)

        return t2, Q

    def flags(self, X):
        t2, Q = self.score_samples(X)
        return t2 > self.t2_lim_, Q > self.q_limit_

    def inlier_mask(self, X, rule="both"):
        """
        True = keep. 'both' removes the only spectra flagged by T2 AND Q;
        'either' removes the spectra flagged by T2 OR Q.
        """
        f_t2, f_q = self.flags(X)
        out =  (f_t2 & f_q) if rule == "both" else (f_t2 | f_q)
        return ~out
    