import os
import pandas as pd, warnings, numpy as np
from pathlib import Path
from sklearn.pipeline import make_pipeline

from src import check_for_NaN_duplication_and_sanity, plot_data, plot_to_check_outliers, plot_outlier_against_single_sample
from src import Absorbance, SNV, MSC, SavGol, Trim
from src import PLSDA, metrics, cross_validation_pipeline
warnings.filterwarnings("ignore")


# 1. Definir diretórios do projeto
project_directory = Path.cwd()
cleaned_datasets_path = os.path.join(project_directory, "datasets","interim", "clean.npz")

if not os.path.exists(cleaned_datasets_path):
    print(f"Dataset não encontrada: {cleaned_datasets_path}")
else:
    d = np.load(cleaned_datasets_path, allow_pickle=True)
    X, y, ids = d["X"], d["y"], d["ids"].astype(str)
    num = np.array([int(s[4:7]) for s in ids]) # IMG_123.jpg -> 123
    groups = {"ids": ids, "block10": num // 10} # block10 = leakage check

    candidates = {
        "raw":        lambda: make_pipeline(PLSDA()),
        "absorbance": lambda: make_pipeline(Absorbance(), PLSDA()),
        "SNV":        lambda: make_pipeline(SNV(), PLSDA()),
        "MSC":        lambda: make_pipeline(MSC(), PLSDA()),
        "SG1":        lambda: make_pipeline(SavGol(11, 2, 1), Trim(5), PLSDA()),
        "SG2":        lambda: make_pipeline(SavGol(11, 2, 2), Trim(5), PLSDA()),
        "SNV+SG1":    lambda: make_pipeline(SNV(), SavGol(11, 2, 1), Trim(5), PLSDA()),
        "MSC+SG1":    lambda: make_pipeline(MSC(), SavGol(11, 2, 1), Trim(5), PLSDA()),
    }

    rows = []
    for gname, g in groups.items():
        for name, make in candidates.items():
            r = pd.DataFrame(cross_validation_pipeline(make, X, y, g))
            rows.append(dict(groups=gname, prep=name,
                             **{k: f"{r[k].mean():.3f} ± {r[k].std():.3f}" for k in r}))
            print(gname, name, rows[-1]["auc"], rows[-1]["bacc"], flush=True)
    pd.DataFrame(rows).to_csv("datasets/interim/baseline_results.csv", index=False)

    

