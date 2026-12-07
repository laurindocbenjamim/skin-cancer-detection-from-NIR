import os
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, confusion_matrix


class PLSDA(BaseEstimator, ClassifierMixin):
    """PLS regression on a 0/1 target; the continuous output is the class score."""
    def __init__(self, n_components=3):
        self.n_components = n_components
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.pls_ = PLSRegression(n_components=self.n_components, scale=False).fit(X, y)
        self.threshold_ = float(np.mean(y)) # training prevalence
        return self
    def decision_function(self, X):
        return self.pls_.predict(X).ravel()
    def predict(self, X):
        return (self.decision_function(X) > self.threshold_).astype(int)

def metrics(y, score, pred):
    tn, fp,fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return dict(auc=roc_auc_score(y, score), bacc=(sens + spec) / 2, sens=sens, spec=spec)

def cross_validation_pipeline(make_pipe, X, y, groups, seeds=(0, 1, 2, 3, 4),
                              n_splits=5, grid=range(1, 13)):
    """Repeated, nested, grouped CV.
        Returns one metrics dict per repetition.
    """
    results = []
    for seed in seeds:
        outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        score = np.zeros(len(y)); pred = np.zeros(len(y), int)
        for tr, te in outer.split(X, y, groups):
            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
            search = GridSearchCV(make_pipe(), {"plsda__n_components": list(grid)},
                              cv=inner, scoring="roc_auc", n_job=-1)
            search.fit(X[tr], y[tr], groups=groups[tr]) # Tuning sees training data only
            score[te] = search.decision_function(X[te])
            pred[te] = search.predict(X[te])
        results.append(metrics(y, score, pred))
    return results