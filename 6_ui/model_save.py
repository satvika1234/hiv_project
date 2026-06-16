"""
save_models.py
==============
Run this ONCE to train XGBoost on your curated data + embeddings
and save one model + scaler per drug as .pkl files.

Place in: C:/Users/jeevi/Downloads/HIV/5_ml/
Run:      python save_models.py

Outputs saved to: ./models/
  {DRUG}_xgb.pkl        — trained XGBoost classifier
  {DRUG}_scaler.pkl     — fitted StandardScaler
  drug_metadata.json    — cutoffs, n_samples, AUROC per drug
  epistasis_pairs.json  — co-occurring mutation pairs (from task4 output)
"""

import os, json, pickle, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR    = os.path.dirname(BASE_DIR)
CURATED_DIR    = os.path.join(PROJECT_DIR, "5_ml", "curated")
EMBEDDINGS_DIR = os.path.join(PROJECT_DIR, "5_ml", "embeddings")
OUTPUT_DIR     = os.path.join(BASE_DIR, "models")
TASK4_DIR      = os.path.join(BASE_DIR, "task4_results")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Drug config ──────────────────────────────────────────────────────────────
DRUG_CLASSES = {
    "PI":    ["FPV","ATV","IDV","LPV","NFV","SQV","TPV","DRV"],
    "NRTI":  ["3TC","ABC","AZT","D4T","DDI","TDF"],
    "NNRTI": ["EFV","NVP","ETR","RPV","DOR"],
    "INI":   ["RAL","EVG","DTG","BIC","CAB"],
}

CUTOFFS = {
    "FPV":(3.0,20),"ATV":(3.0,20),"IDV":(3.0,20),"LPV":(3.0,20),
    "NFV":(3.0,20),"SQV":(3.0,20),"TPV":(3.0,20),"DRV":(3.0,20),
    "3TC":(3.0,25),"ABC":(2.0,8),"AZT":(3.0,25),"D4T":(1.5,4),
    "DDI":(2.0,10),"TDF":(1.4,4),
    "EFV":(3.0,25),"NVP":(3.0,25),"ETR":(3.0,25),"RPV":(3.0,25),"DOR":(3.0,25),
    "RAL":(2.5,10),"EVG":(2.5,10),"DTG":(2.5,10),"BIC":(2.5,10),"CAB":(2.5,10),
}

ENZYME_MAP = {
    "PI":"PR","NRTI":"NRTI","NNRTI":"NNRTI","INI":"IN"
}

metadata   = {}
all_aurocs = {}

print("="*60)
print("Saving XGBoost models for all 24 drugs")
print("="*60)

for drug_class, drugs in DRUG_CLASSES.items():
    print(f"\n  {drug_class}")

    # Load embeddings
    F1 = np.load(os.path.join(EMBEDDINGS_DIR, f"{drug_class}_F1.npy")).astype(np.float32)
    F2 = np.load(os.path.join(EMBEDDINGS_DIR, f"{drug_class}_F2.npy")).astype(np.float32)
    F3 = np.load(os.path.join(EMBEDDINGS_DIR, f"{drug_class}_F3.npy")).astype(np.float32)
    emb = np.concatenate([F1, F2, F3], axis=1)

    df = pd.read_csv(os.path.join(CURATED_DIR, f"{drug_class}_curated.csv"),
                     low_memory=False).reset_index(drop=True)
    n  = min(len(df), len(emb))
    df = df.iloc[:n].reset_index(drop=True)
    emb = emb[:n]

    for drug in drugs:
        lcol = f"{drug}_label"
        ccol = f"{drug}_conf"
        if lcol not in df.columns:
            print(f"    {drug:5s}: no label column — skip")
            continue

        mask = df[lcol].notna().values
        y    = df.loc[mask, lcol].values.astype(np.float32)
        conf = (df.loc[mask, ccol].values.astype(np.float32)
                if ccol in df.columns else np.ones(mask.sum(), dtype=np.float32))

        # Subtype B training only (mentor C2)
        if "Subtype" in df.columns:
            b_mask = df.loc[mask, "Subtype"].apply(
                lambda s: str(s).strip() in ("B", "H", "J", "B + G")).values
        else:
            b_mask = np.ones(mask.sum(), dtype=bool)

        # Use high-confidence subtype B sequences for training
        hc_mask = (conf == 1.0) & b_mask
        X_hc    = emb[mask][hc_mask]
        y_hc    = y[hc_mask]

        n_R = int((y_hc == 1).sum())
        n_S = int((y_hc == 0).sum())

        if n_R < 5 or n_S < 5:
            print(f"    {drug:5s}: insufficient data (R={n_R} S={n_S}) — skip")
            continue

        # Class weight
        pos_weight = n_S / max(n_R, 1)

        model_params = dict(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=pos_weight,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
            verbosity=0,
        )

        # CV estimate: scaler must be fit inside each fold to avoid leakage.
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_model = Pipeline([
            ("scaler", StandardScaler()),
            ("xgb", XGBClassifier(**model_params)),
        ])
        scores = cross_val_score(cv_model, X_hc, y_hc,
                                 cv=skf, scoring="roc_auc", n_jobs=-1)
        auroc = float(scores.mean())

        # Final deployable model: fit scaler/model on all available HC data.
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_hc)
        model = XGBClassifier(**model_params)
        model.fit(X_scaled, y_hc)

        # Save model and scaler
        with open(os.path.join(OUTPUT_DIR, f"{drug}_xgb.pkl"), "wb") as f:
            pickle.dump(model, f)
        with open(os.path.join(OUTPUT_DIR, f"{drug}_scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)

        lo, hi = CUTOFFS[drug]
        metadata[drug] = {
            "drug_class":  drug_class,
            "enzyme":      ENZYME_MAP[drug_class],
            "n_S":         n_S,
            "n_R":         n_R,
            "cutoff_lower":lo,
            "cutoff_upper":hi,
            "cv_auroc":    round(auroc, 4),
            "model_file":  f"{drug}_xgb.pkl",
            "scaler_file": f"{drug}_scaler.pkl",
            "note": ("very_limited" if n_R < 30 else
                     "limited"      if n_R < 50 else "ok"),
        }
        print(f"    {drug:5s}: n_S={n_S:5d} n_R={n_R:4d}  "
              f"CV-AUROC={auroc:.4f}  saved")

# Save metadata
with open(os.path.join(OUTPUT_DIR, "drug_metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)
print(f"\nMetadata saved: {len(metadata)} drugs")

# Save epistasis pairs from task4 output
epi_path = os.path.join(TASK4_DIR, "epistasis_pairs.csv")
if os.path.exists(epi_path):
    df_epi = pd.read_csv(epi_path)
    # Keep top 5 pairs per drug
    epi_dict = {}
    for drug, grp in df_epi.groupby("drug"):
        top = grp.nlargest(5, "co_occur_freq")
        epi_dict[drug] = [
            {
                "pair": f"{r.mutation_A}+{r.mutation_B}",
                "mutation_A": r.mutation_A,
                "mutation_B": r.mutation_B,
                "freq": round(float(r.co_occur_freq), 4),
                "count": int(r.co_occur_count),
                "n_resistant": int(r.n_resistant_seqs),
            }
            for _, r in top.iterrows()
        ]
    with open(os.path.join(OUTPUT_DIR, "epistasis_pairs.json"), "w") as f:
        json.dump(epi_dict, f, indent=2)
    print(f"Epistasis pairs saved: {len(epi_dict)} drugs")
else:
    print(f"WARNING: {epi_path} not found — epistasis will be empty in UI")
    with open(os.path.join(OUTPUT_DIR, "epistasis_pairs.json"), "w") as f:
        json.dump({}, f)

print("\n" + "="*60)
print("Done. Models saved to ./models/")
print("Now run: python app.py")
print("="*60)
