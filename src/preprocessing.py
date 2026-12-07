
import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin

class Absorbance(BaseEstimator, TransformerMixin):
    """
    A class to convert transmittance to absorbance.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """
        Convert transmittance to absorbance using the formula: A = log10(1/T)
        Params:
            X -> The transmittance data to be converted.
        Return:
            The absorbance data after conversion.
        """
        return np.log10(1.0 / np.asarray(X, float))

class SNV(BaseEstimator, TransformerMixin):
    """
    A class to apply Standard Normal Variate (SNV) transformation.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """
        Apply Standard Normal Variate (SNV) transformation to the input data.
        Params:
            X -> The input data to be transformed.
        Return:
            The transformed data after applying SNV.
        """
        X = np.asarray(X, float)
        return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)

class MSC(BaseEstimator, TransformerMixin):
    """
    A class to apply Multiplicative Scatter Correction (MSC).
    """

    def fit(self, X, y=None):
        self.reference_ = np.asarray(X, float).mean(axis=0) # Learned from training data
        return self

    def transform(self, X):
        """
        Apply Multiplicative Scatter Correction (MSC) to the input data.
        Params:
            X -> The input data to be transformed.
        Return:
            out -> The transformed data after applying MSC.
        """
        X = np.asarray(X, float)
        out = np.empty_like(X)
        for i, x in enumerate(X):
            b, a = np.polyfit(self.reference_, x, 1) # Fit a line to the reference spectrum. X = a+b*reference
            out[i] = (x - a) / b # Correct the spectrum
        return out
    
class SavGol(BaseEstimator, TransformerMixin):
    """
    A class to apply Savitzky-Golay filter for smoothing and differentiation.
    """

    def __init__(self, window=11, polyorder=2, deriv=0):
        self.window, self.polyorder, self.deriv = window, polyorder, deriv

    def fit(self, X, y=None): return self

    def transform(self, X):
        """
        Apply Savitzky-Golay filter to the input data.
        Params:
            X -> The input data to be transformed.
        Return:
            The transformed data after applying Savitzky-Golay filter.
        """
        return savgol_filter(np.asarray(X, float), self.window, self.polyorder, deriv=self.deriv, axis=1)

class Trim(BaseEstimator, TransformerMixin):
    """
    A class to trim the edges of the spectra.
    Remove n wavelengths from each edge (use n = window // 2 after Savgol).
    """
    def __init__(self, n=5):
        self.n = n

    def fit(self, X, y=None): return self

    def transform(self, X):
        """
        Trim the edges of the input data.
        Params:
            X -> The input data to be transformed.
        Return:
            The transformed data after trimming the edges.
        """
        return np.asarray(X, float)[:, self.n:-self.n]
    