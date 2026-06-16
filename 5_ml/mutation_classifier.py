"""
MutationClassifier — per-mutation DRM / polymorphism classifier (Mentor C4)

Uses ESM-2 ±5 amino acid window embeddings around each mutation site.
Output: P(major DRM), P(minor DRM), P(polymorphism)

REQUIRES (from Colab esm_feature.py):
  ./embeddings/{class}_mut_windows.npy   — [N_mut, 11*1280] window embeddings
  ./embeddings/{class}_mut_meta.csv      — mutation metadata per row

RUN LOCALLY:
    pip install numpy pandas scikit-learn xgboost
    python mutation_classifier.py

Outputs → ./task4_results/mutation_classifier_results.csv
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CURATED_DIR = "./curated"
EMBEDDINGS_DIR = "./embeddings"
OUTPUT_DIR = "./task4_results"
WINDOW_RADIUS = 5
POLY_RICH_THRESHOLD = 10  # >10 mutations → polymorphism-rich flag

os.makedirs(OUTPUT_DIR, exist_ok=True)

DRUG_CLASSES = {
    "PI": "PR", "NRTI": "NRTI", "NNRTI": "NNRTI", "INI": "IN",
}

MAJOR_DRMS = {
    "PR":    {10,11,20,24,30,32,33,36,43,46,47,48,50,53,54,58,60,62,
              63,64,71,73,76,77,82,83,84,85,88,90,93},
    "NRTI":  {41,44,65,67,68,69,70,74,75,77,115,116,151,184,210,215,219},
    "NNRTI": {98,100,101,103,106,108,138,179,181,184,188,190,221,225,227,230,318},
    "IN":    {66,92,95,97,118,121,143,147,148,155,163,230},
}

MINOR_DRMS = {
    "PR":    {10,20,33,36,46,63,71,77,93},
    "NRTI":  {44,68,69,70,75,77,116,210},
    "NNRTI": {98,106,108,138,179,188,221,225,227,318},
    "IN":    {92,95,97,121,143,147,163},
}


def classify_mutation_label(mut_name, enzyme_key):
    """Map mutation to major (0), minor (1), or polymorphism (2)."""
    if not mut_name or len(mut_name) < 3:
        return 2
    pos_str = ""
    for c in mut_name[1:]:
        if c.isdigit():
            pos_str += c
        else:
            break
    try:
        pos = int(pos_str)
    except ValueError:
        return 2
    major = MAJOR_DRMS.get(enzyme_key, set())
    minor = MINOR_DRMS.get(enzyme_key, set())
    if pos in major:
        return 0
    if pos in minor:
        return 1
    return 2


def load_mutation_windows(drug_class):
    """Load precomputed window embeddings from Colab export."""
    win_path = os.path.join(EMBEDDINGS_DIR, f"{drug_class}_mut_windows.npy")
    meta_path = os.path.join(EMBEDDINGS_DIR, f"{drug_class}_mut_meta.csv")
    if not os.path.exists(win_path) or not os.path.exists(meta_path):
        return None, None
    X = np.load(win_path).astype(np.float32)
    meta = pd.read_csv(meta_path)
    return X, meta


def train_mutation_classifier(X, y, n_splits=5):
    """Train and CV a 3-class mutation classifier."""
    if len(np.unique(y)) < 2 or len(y) < 20:
        return None
    skf = StratifiedKFold(n_splits=min(n_splits, len(y) // 5), shuffle=True,
                          random_state=42)
    aurocs = []
    for tr, te in skf.split(X, y):
        if len(np.unique(y[te])) < 2:
            continue
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_te = scaler.transform(X[te])
        clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                     n_jobs=-1, class_weight="balanced")
        clf.fit(X_tr, y[tr])
        if len(np.unique(y[te])) == 2:
            # Binary subset AUROC
            mask = np.isin(y[te], np.unique(y[te]))
            prob = clf.predict_proba(X_te)
            pos_cls = 0
            aurocs.append(roc_auc_score(y[te][mask], prob[mask, pos_cls],
                                        multi_class="ovr"))
    return float(np.mean(aurocs)) if aurocs else None


def predict_sequence_mutations(model, scaler, window_embs, mut_names):
    """
    Per-mutation probabilities for a new sequence.
    Returns list of dicts with P(major), P(minor), P(poly).
    """
    X = scaler.transform(window_embs)
    prob = model.predict_proba(X)
    classes = list(model.classes_)
    out = []
    for i, name in enumerate(mut_names):
        p = {c: 0.0 for c in [0, 1, 2]}
        for j, c in enumerate(classes):
            p[c] = prob[i, j]
        out.append({
            "mutation": name,
            "P_major": p.get(0, 0.0),
            "P_minor": p.get(1, 0.0),
            "P_poly": p.get(2, 0.0),
        })
    return out


def polymorphism_rich_flag(mut_count):
    """Heuristic: >10 mutations likely polymorphism-rich quasi-species."""
    return mut_count > POLY_RICH_THRESHOLD


def main():
    print("=" * 70)
    print("MUTATION CLASSIFIER (C4) — per-mutation DRM / poly classification")
    print("=" * 70)

    rows = []
    models_saved = {}

    for drug_class, enzyme_key in DRUG_CLASSES.items():
        print(f"\n  {drug_class}")
        X, meta = load_mutation_windows(drug_class)
        if X is None:
            print(f"    SKIP — run Colab esm_feature.py to export mut_windows")
            continue

        labels = [
            classify_mutation_label(str(m), enzyme_key)
            for m in meta["mutation"]
        ]
        y = np.array(labels, dtype=np.int64)
        print(f"    {len(y)} mutations: major={int((y==0).sum())} "
              f"minor={int((y==1).sum())} poly={int((y==2).sum())}")

        cv_auroc = train_mutation_classifier(X, y)
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                     n_jobs=-1, class_weight="balanced")
        clf.fit(X_s, y)
        models_saved[drug_class] = (clf, scaler)

        rows.append({
            "drug_class": drug_class,
            "n_mutations": len(y),
            "n_major": int((y == 0).sum()),
            "n_minor": int((y == 1).sum()),
            "n_poly": int((y == 2).sum()),
            "cv_auroc_ovr": round(cv_auroc, 4) if cv_auroc else float("nan"),
            "window_radius": WINDOW_RADIUS,
        })
        print(f"    CV AUROC (ovr): {cv_auroc:.4f}" if cv_auroc else "    CV skipped")

    if rows:
        out = pd.DataFrame(rows)
        path = os.path.join(OUTPUT_DIR, "mutation_classifier_results.csv")
        out.to_csv(path, index=False)
        print(f"\nSaved → {path}")

    print("\nAt inference on a NEW sequence:")
    print("  1. Extract ±5 AA ESM-2 window per mutation (Colab)")
    print("  2. MutationClassifier → P(major), P(minor), P(poly)")
    print("  3. If >10 mutations → polymorphism-rich flag")
    print("  4. Report per-mutation confidence alongside drug prediction")


if __name__ == "__main__":
    main()
