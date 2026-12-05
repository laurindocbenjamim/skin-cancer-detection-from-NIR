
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

# Function to isolate spikes
def repair_isolate_spikes(*, X_clean, wl)->None:
    """
    This function is used to repair isolated spikes (> 1) with linear interpolation from neighbors
    
    Params:
        X_clean ->
        wl -> The Wavelength
    Return: 
        X_clean
    """
    for i in range(len(X_clean)):
        spike = X_clean[i] > 1
        if 0 < spike.sum() <= 2:
            X_clean[i, spike] = np.interp(wl[spike], wl[~spike], X_clean[i, ~spike])
    return X_clean


    

    


