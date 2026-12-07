import os
from pathlib import Path
import pandas as pd
import numpy as np
from src import check_for_NaN_duplication_and_sanity, plot_data, plot_to_check_outliers, plot_outlier_against_single_sample
from src import repair_isolate_spikes, plot_preprocessed_data
from src import PCACalcs
from src import Absorbance, SNV, MSC, SavGol
from src import PCAOutlierDetector

# 1. Definir diretórios do projeto
project_directory = Path.cwd()
datasets_path = os.path.join(project_directory, "datasets", "I+NIR-SC-UFES.csv")

# Pastas de saída organizadas por etapa
if not os.path.exists(datasets_path):
    print(f"Dataset não encontrada: {datasets_path}")
else:
    df = pd.read_csv(datasets_path)
    
    meta = df[["img_id", "diagnosis", "label"]] # Who/what each row is
    X = df.iloc[:, 3:].values # Spectra matrix (774x125)
    wl = df.columns[3:].astype(float).values # Wavelengths in nm
    y = df["label"].values

    print(X.shape, wl[:3], wl[-3:])

    # Print the inspection 
    _, _, _, _, bad = check_for_NaN_duplication_and_sanity(df=df, X=X)

    # plot data
    #plot_data(X=X, y=y, bad=bad,wl=wl)

    # Repair isolated spikes
    X_clean = X.copy()
    X_out = repair_isolate_spikes(X_clean=X_clean, wl=wl)
    # plot data
    #plot_data(X=X, y=y, bad=bad,wl=wl, X_clean_full=X_out)
 
    # Drop rows that are still physically impossible 
    keep = (X_out.min(axis=1) >= 0) & (X_out.max(axis=1) <= 1)
    print("Dropped: ", df.loc[~keep, "img_id"].tolist())

    X_clean = X_out[keep]
    y_clean = y[keep]
    meta_clean = meta[keep].reset_index(drop=True)
    print(X_clean.shape)

    # Check the duplicate ID
    print("Check again the duplicated ID:")
    print(meta_clean[meta_clean.img_id.duplicated(keep=False)])

    # --- PCA ---
    """
    The script bellow was shifted from a class to make the project more organized and clean

    # Remove Outliers with PCA algorithm
        T, k ,pca, pca_full, ev, number_of_samples = PCACalcs.pca(X_clean=X_clean)
    
        # --- Applying Hotelling T² and its 99% limit ---
        t2, t2_lim = PCACalcs.hotelling(T=T,ev=ev, n=number_of_samples, k=k)
    
        # --- Q calculating the residual and its 99% limit (Jackson - Mudholkar) ---
        Q,flag_t2, flag_q, q_limit = PCACalcs.q_residual(pca=pca, pca_full=pca_full, X_clean=X_clean, T=T, t2=t2, t2_limit=t2_lim, k=k)
        print("T2 flagged: ", flag_t2.sum(), " Q flagged: ", flag_q.sum(), " Both: ", (flag_t2 & flag_q).sum())
        print(f"T2 limit (99%): {t2_lim:.2f}")
        print(f"Q limit (99%): {q_limit:.5f} (RMS per wavelength: {np.sqrt(q_limit/X_clean.shape[1]):.4f})")
    
        plot_to_check_outliers(y_clean=y_clean, T=T, t2=t2, t2_lim=t2_lim, q_limit=q_limit, Q=Q)
    
        plot_outlier_against_single_sample(meta_clean=meta_clean, X_clean=X_clean, wl=wl)
    """

    det = PCAOutlierDetector(k=3, confidence=0.99).fit(X_clean)
    flag_t2, flag_q = det.flags(X_clean)
    print("T2 flagged: ", flag_t2.sum(), " Q flagged: ", flag_q.sum(), " Both: ", (flag_t2 & flag_q).sum())
    print(f"T2 limit: {det.t2_lim_:.2f}")
    print(f"Q limit: {det.q_limit_:.5f}")
    t2, Q = det.score_samples(X_clean) # for plotting

    # Record why each spectrum was removed
    removed = {
        "IMG_215.jpg": "Negative values, near-zero signal",
        "IMG_421.jpg": "reflectance ~0.55 (4x typical), T2 ~350",
        "IMG_216.jpg": "near-zero signal (min 0.007, mean 0.044)",
    }
    outliers_to_remove = ["IMG_421.jpg", "IMG_216.jpg"]
    mask = ~meta_clean.img_id.isin(outliers_to_remove)
    
    X_clean = X_clean[mask.values]
    y_clean = y_clean[mask.values]
    meta_clean = meta_clean[mask].reset_index(drop=True)
    print(X_clean.shape, y_clean.shape, meta_clean.shape)


    # Apply preprocessing methods and plot the results
    panels = {
        "Raw": X_clean,
        "Absorbance": Absorbance().fit_transform(X_clean),
        "SNV": SNV().fit_transform(X_clean),
        "MSC": MSC().fit(X_clean).transform(X_clean),
        "SG 1st derivative": SavGol(11, 2, 1).fit_transform(X_clean),
        "SG 2nd derivative": SavGol(11, 2, 2).fit_transform(X_clean)
    }

    d1 = SavGol(11, 2, 1).fit_transform(X_clean)[:, 5:-5]
    wl_d1 = wl[5:-5]

    plot_preprocessed_data(X_clean=X_clean, y_clean=y_clean, wl=wl, panels=panels)

    # Save the cleaned data
    os.makedirs("datasets/interim", exist_ok=True)
    np.savez("datasets/interim/clean.npz",
                X=X_clean, y=y_clean, wl=wl,
                ids=meta_clean.img_id.values.astype(str), 
                diagnosis=meta_clean.diagnosis.values.astype(str))
    pd.Series(removed, name="reason").to_csv("datasets/interim/removed_samples.csv")

    
