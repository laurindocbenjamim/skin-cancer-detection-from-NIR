
import os
from matplotlib import axis
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy import stats

def check_for_NaN_duplication_and_sanity(*, df, X)->None:
    """
    Sanity checks (do this before any math)

    Params:
        df-> the dataframe, X-> the spectra matrix (774 x 125)
    Return:
        total_duplicated -> Total of duplicated values within the dataset, 
        total_NaN -> total of Null/missing values within the dataset, 
        min_val -> The min value within the dataset, 
        max_val -> The max value within the dataset
    """
    if df is None:
        print("No dataframe has been provided.")
        return None
    else:

        print("====================================== Dataframe Structure ======================================")
        print(df.describe)

        print("====================================== CHECKING FOR NaN, NULL AND DUPLICATED VALUES ======================================")
        total_NaN = np.isnan(X).sum()
        min_val = X.min()
        max_val = X.max()
        total_duplicated = df["img_id"].duplicated().sum()

        print("NaN: ", np.isnan(X).sum())
        print("Min/Max: ", min_val, max_val)
        print("Duplicate ids: ", total_duplicated)

        bad = (X.max(axis=1) > 1) | (X.min(axis=1) < 0)
        print(df.loc[bad, ["img_id", "diagnosis"]].assign(max=X.max(axis=1)[bad], min=X.min(axis=1)[bad]))
        
        return total_duplicated, total_NaN, min_val, max_val, bad


# Plot function
def plot_data(*, X, y, bad, wl)->None:
    """
    Function to plot/visualize the data
    Params:
        X -> The independent variables
        y -> The target variable
        bad -> 
        wl -> Its the wavelengths
    """

    fig, ax = plt.subplots(figsize=(9, 4))
    for lab, color in [(0, "tab:blue"), (1, "tab:red")]:
        sub = X[(y == lab) & ~bad]
        ax.plot(wl, sub.mean(axis=0), color=color, label=f"label {lab}")
        ax.fill_between(wl, sub.mean(0) - sub.std(0), sub.mean(0) + sub.std(0),
                        color=color, alpha=0.2)
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance"); ax.legend()
    plt.show()


def plot_to_check_outliers(*,y_clean, T, t2, t2_lim, q_limit, Q):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    # score plot
    for lab, c in [(0, "tab:blue"), (1, "tab:red")]:
        m = y_clean == lab
        ax[0].scatter(T[m, 0], T[m, 1], s=12, c=c, alpha=0.6, label=f"label {lab}")
    ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[0].legend()

    # influence plot
    ax[1].scatter(t2, Q, s=12, c="gray")
    ax[1].axvline(t2_lim, c="r", ls="--"); ax[1].axhline(q_limit, c="r", ls="--")
    ax[1].set_xscale("log"); ax[1].set_yscale("log");
    ax[1].set_xlabel("Hotelling T² "); ax[1].set_ylabel("Q residual")
    plt.show()

def plot_outlier_against_single_sample(*, meta_clean, X_clean, wl):
    i = np.where(meta_clean.img_id == "IMG_421.jpg")[0][0]
    plt.plot(wl, X_clean.T, c="lightgray", lw=0.3)
    plt.plot(wl, X_clean[i], c="r"); plt.show()

def plot_preprocessed_data(*, X_clean, y_clean, wl, panels):

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (name, Z) in zip(axes.ravel(), panels.items()):
        ax.plot(wl, Z.T, c="lightgray", lw=0.3)
        ax.plot(wl, Z[y_clean == 0].mean(axis=0), c="tab:blue", lw=2)
        ax.plot(wl, Z[y_clean == 1].mean(axis=0), c="tab:red", lw=2)
        ax.set_title(name)
    plt.tight_layout(); plt.show()


# Function to isolate spikes
def repair_isolate_spikes(*, X_clean, wl)->None:
    """
    This function is used to repair isolated spikes (> 1) with linear interpolation from neighbors
    
    Params:
        X_clean ->
        wl -> The Wavelength
    Return: 
        X_out
    """
    X_out = X_clean.copy()
    for i in range(len(X_out)):
        spike = X_out[i] > 1
        if 0 < spike.sum() <= 2:
            X_out[i, spike] = np.interp(wl[spike], wl[~spike], X_out[i, ~spike])
    return X_out

def save_spectrum(X_clean, y_clean,meta_clean, wl, removed):
    # Save the cleaned data
        os.makedirs("datasets/interim", exist_ok=True)
        np.savez("datasets/interim/clean.npz",
                 X=X_clean, y=y_clean, wl=wl,
                 ids=meta_clean.img_id.values, diagnosis=meta_clean.diagnosis.values)
        pd.Series(removed, name="reason").to_csv("datasets/interim/removed_samples.csv")


    

    


