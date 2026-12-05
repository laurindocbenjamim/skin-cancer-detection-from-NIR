
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy import stats

class PCACalcs:
    @staticmethod
    # This function remove Outliers with PCA algorithm
    def pca(*,X_clean,k:int =3)->None:
        """
        Function to calculate the pca
        Params:
            X -> The vector
            K -> the number of components
        Return:
            T,k ,pca, pca_full, ev, n
        """
        # --- PCA ---
        pca_full = PCA().fit(X_clean)
        print(pca_full.explained_variance_ratio_[:6].round(4))
        print("Cumulative first 3: ", pca_full.explained_variance_ratio_[:3].sum().round(4))
        
        pca = PCA(n_components=k).fit(X_clean) # Centers the data automatically scores
        T = pca.transform(X_clean)
        ev = pca.explained_variance_
        n = len(X_clean)
        return T, k ,pca, pca_full, ev, n

    @staticmethod
    def hotelling(*, T, ev, n, k:int =3)->None:
        """
        Hotelling T² and its 90% limit 
            t2 = (T**2 / ev)
        Params:
            T ->
            ev ->
        Return:
            t2, t2_lim
        """
        t2 = (T**2 / ev).sum(axis=1)
        print(f"n {n} k{k}")
        t2_lim = stats.f.ppf(0.99, k, n - k) * k * (n**2 - 1) / (n * (n - k))

        return t2, t2_lim

    @staticmethod
    def q_residual(*, pca, pca_full,X_clean, T, t2, t2_limit, k:int =3, limit:float =0.99)->None:
        """
        Q residual and its 99% limit (Jackson Mudholkar)
        
        Params:
            T->
            X_clean ->
            
        Return:
            Q, flag_t2, flag_q, q_limit
        """
        Xhat = pca.inverse_transform(T)
        Q = ((X_clean - Xhat) ** 2).sum(axis=1)
        lam = pca_full.explained_variance_[k:]
        th1, th2, th3 = lam.sum(), (lam ** 2).sum(), (lam ** 3).sum()
        h0 = 1 - 2*th1*th3 / (3*th2**2)
        ca = stats.norm.ppf(limit)
        q_limit = th1 * (ca*np.sqrt(2*th2*h0**2)/th1 + 1 + th2*h0*(h0-1)/th1**2) ** (1/h0)

        flag_t2, flag_q = t2 > t2_limit, Q > q_limit

        return Q,flag_t2, flag_q, q_limit