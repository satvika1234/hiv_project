"""
TASK 4: ML Classifiers + Ablation + SHAP + Subtype Evaluation
==============================================================
Paper: Hybrid ESM-2 + GNN Framework for HIV Drug Resistance Prediction

RUNS LOCALLY ON YOUR LAPTOP (no GPU needed)
============================================
Required folder structure:
    ./curated/          - PI_curated.csv, NRTI_curated.csv, etc.
    ./embeddings/       - PI_F1.npy, PI_F2.npy, PI_F3.npy, etc.
    ./gnn_results/      - gnn_results.csv (from Task 3 Kaggle run)

Install:
    pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap

Outputs (saved to ./task4_results/):
    Part A: ablation_results.csv        - 5-config ablation study
    Part B: ml_results.csv              - RF, SVM, XGB, MLP per drug
    Part C: shap_results.csv            - SHAP importance per drug
            shap_plots/                 - per-drug SHAP bar charts
    Part D: subtype_stratified.csv      - B vs non-B AUROC
    Part E: steiner_comparison.csv      - vs prior work
    Part F: mutation_analysis.csv       - major/minor + epistasis
    Figures: task4_summary_figure.png
             ablation_figure.png
             ml_comparison_figure.png
"""

import os, sys, json, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from split_utils import load_class_splits, is_subtype_b, filter_b_indices

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from itertools import combinations
from collections import defaultdict

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (StratifiedKFold,
                                     RepeatedStratifiedKFold)
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, confusion_matrix,
                              matthews_corrcoef)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("WARNING: xgboost not installed. pip install xgboost")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("WARNING: shap not installed. pip install shap")

# ─── Paths ─────────────────────────────────────────────────────────────────────
CURATED_DIR    = "./curated"
EMBEDDINGS_DIR = "./embeddings"
GNN_RESULTS    = "./gnn_results/gnn_results.csv"
OUTPUT_DIR     = "./task4_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "shap_plots"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "figures"), exist_ok=True)

print("="*70)
print("TASK 4: ML Classifiers, Ablation, SHAP, Subtype Evaluation")
print("="*70)
print(f"Curated CSV: {os.path.abspath(CURATED_DIR)}")
print(f"Embeddings:  {os.path.abspath(EMBEDDINGS_DIR)}")
print(f"GNN results: {os.path.abspath(GNN_RESULTS)}")
print(f"Output:      {os.path.abspath(OUTPUT_DIR)}")

# ─── Drug classes — all 24 ─────────────────────────────────────────────────────
DRUG_CLASSES = {
    "PI":    ["FPV","ATV","IDV","LPV","NFV","SQV","TPV","DRV"],
    "NRTI":  ["3TC","ABC","AZT","D4T","DDI","TDF"],
    "NNRTI": ["EFV","NVP","ETR","RPV","DOR"],
    "INI":   ["RAL","EVG","DTG","BIC","CAB"],
}

# ─── Major DRM positions (IAS-USA 2023) — from pre.py ─────────────────────────
# These positions are clinically validated major resistance mutations.
# Source: Wensing AM et al. (2022) Topics in Antiviral Medicine
MAJOR_DRMS = {
    "PR":    {10,11,20,24,30,32,33,36,43,46,47,48,50,53,54,58,60,62,
              63,64,71,73,76,77,82,83,84,85,88,90,93},
    "NRTI":  {41,44,65,67,68,69,70,74,75,77,115,116,151,184,210,215,219},
    "NNRTI": {98,100,101,103,106,108,138,179,181,184,188,190,221,225,227,230,318},
    "IN":    {66,92,95,97,118,121,143,147,148,155,163,230},
}

# ─── Minor DRM positions ────────────────────────────────────────────────────────
# Minor mutations: reduce drug binding or enhance replication but alone
# do not cause clinically significant resistance.
# They potentiate major mutations — together they cause higher resistance.
# Source: Johnson VA et al. (2013) Topics in Antiviral Medicine
#         Bennett DE et al. (2009) PLOS ONE (WHO minor DRM list)
MINOR_DRMS = {
    "PR":    {10,20,33,36,46,63,71,77,93},
    # Note: some positions overlap with major — they are major for specific
    # drugs (e.g. L10I is major for certain PIs) but minor for others.
    # In practice: a position is major if in MAJOR_DRMS; otherwise minor
    # if it appears in any IAS-USA table at all.
    "NRTI":  {44,68,69,70,75,77,116,210},
    "NNRTI": {98,106,108,138,179,188,221,225,227,318},
    "IN":    {92,95,97,121,143,147,163},
}

# ─── Steiner 2020 comparison AUROCs ────────────────────────────────────────────
# Source: Steiner MC et al. (2020) Viruses 12(5):560  Table 2
STEINER_2020 = {
    "FPV":0.924,"ATV":0.948,"IDV":0.975,"LPV":0.962,
    "NFV":0.977,"SQV":0.943,"TPV":0.894,"DRV":0.895,
    "3TC":0.974,"ABC":0.890,"AZT":0.910,"D4T":0.832,
    "DDI":0.848,"TDF":0.868,
    "EFV":0.930,"NVP":0.966,"ETR":0.881,"RPV":0.750,
}

# ─── Adaptive CV ───────────────────────────────────────────────────────────────
def get_cv_config(n_hc_R):
    if n_hc_R >= 100: return 5, 3, "3x5=15"
    elif n_hc_R >= 30: return 3, 3, "3x3=9"
    elif n_hc_R >= 5:  return 3, 1, "1x3=3"
    else:               return 0, 0, "insufficient"

# ─── HXB2 references ───────────────────────────────────────────────────────────
HXB2 = {
    "PI": (
        "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYDQ"
        "ILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF"
    ),
    "NRTI": (
        "PISPIETVPVKLKPGMDGPKVKQWPLTEEKIKALVEICTEMEKEGKISKIGPENPYNTPVFAIK"
        "KKDSTKWRKLYPQKIKEQYFEWMGYLENPDKWTVQPIVLPEKDSWTVNDIQKLVGKLNWASQI"
        "YPGIKVRQLCKLLRGTKALTEVIPLTEEAELELAENREILKEPVHGVYYDPSKDLIAEIQKQGQ"
        "GQWTYQIYQEPFKNLKTGKYARMRGAHTNDVKQLTEAVQKITTESIVIWGKTPKFKLPIQKETW"
        "ETWWTEYWQATWIPEWEFVNTPPLVKLWYQLEKEPIVGAETFYVDGAANRETKLGKAGYVTDRG"
        "RQKVVSLTDTTNQKTELQAIHLALQDSGLEIVNIVTDSQYALGIIQAQPDKSESELVSQIIEQL"
        "IKKEKVYLAWVPAHKGIGGNEQVDKLVSAGIRKVLFLDGIDKAQEEHEKYHSNWRAMASDFNLP"
        "PVVAKEIVASCDKCQLKGEAMHGQVDCSPGIWQLDCTHLEGKVIIVAVHVASGYIEAEVIPAET"
        "GQETAYFLLKLAGRWPVKTIHTDNGSNFTSTTVKAACWWAGIKQEFGIPYNPQSQGVVESMN"
    )[:560].ljust(560,"X"),
    "INI": (
        "FLDGIDKAQEEHEKYHSNWRAMASDFNLPPVVAKEIVASCDKCQLKGEAMHGQVDCSPGIWQL"
        "DCTHLEGKVIIVAVHVASGYIEAEVIPAETGQETAYFLLKLAGRWPVKTIHTDNGSNFTSTTVK"
        "AACWWAGIKQEFGIPYNPQSQGVVESMNKELKKIIGQVRDQAEHLKTAVQMAVFIHNFKRKGGI"
        "GGYSAGERIVDIIATDIQTKELQKQITKIQNFRVYYRDSRDPLWKGPAKLLWKGEGAVVIQDNS"
        "DIKVVPRRKAKIIRDYGKQMAGDDCVASRQDED"
    )[:288].ljust(288,"X"),
}
HXB2["NNRTI"] = HXB2["NRTI"]

ENZYME_KEY = {"PI":"PR","NRTI":"NRTI","NNRTI":"NNRTI","INI":"IN"}


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def classify_mutation(mut_name, enzyme_key):
    """
    Classify a named mutation as Major, Minor, or Accessory.

    Major: at a position listed in MAJOR_DRMS — clinically validated,
           causes significant resistance alone.
    Minor: at a position listed in MINOR_DRMS but not MAJOR_DRMS —
           potentiates major mutations, causes little resistance alone.
    Accessory: at a position not in either list — background variation,
               no established resistance role.

    Source for classification threshold:
      Johnson VA et al. (2013) Topics Antivir Med 21(1):6-14
      Bennett DE et al. (2009) PLOS ONE 4(6):e4724
    """
    if not mut_name or len(mut_name) < 3:
        return "Accessory"
    try:
        pos_str = ""
        for c in mut_name[1:]:
            if c.isdigit():
                pos_str += c
            else:
                break
        pos = int(pos_str)
    except:
        return "Accessory"

    major_set = MAJOR_DRMS.get(enzyme_key, set())
    minor_set  = MINOR_DRMS.get(enzyme_key, set())

    if pos in major_set:
        return "Major"
    elif pos in minor_set:
        return "Minor"
    return "Accessory"


def extract_mutations(seq, consensus, enzyme_key):
    """
    Extract named mutations from a sequence vs HXB2 consensus.
    Returns list of dicts with mutation name and classification.
    """
    muts = []
    for pos, (p, r) in enumerate(zip(seq, consensus), 1):
        if p not in ("X","-",".") and r not in ("X","-",".") and p != r:
            name = f"{r}{pos}{p}"
            cls  = classify_mutation(name, enzyme_key)
            muts.append({"name": name, "pos": pos,
                         "wt": r, "mut": p, "class": cls})
    return muts


def load_class(drug_class):
    """Load curated CSV and ESM-2 embeddings for one drug class."""
    df = pd.read_csv(
        os.path.join(CURATED_DIR, f"{drug_class}_curated.csv"),
        low_memory=False).reset_index(drop=True)

    F1 = np.load(os.path.join(EMBEDDINGS_DIR,
                 f"{drug_class}_F1.npy")).astype(np.float32)
    F2 = np.load(os.path.join(EMBEDDINGS_DIR,
                 f"{drug_class}_F2.npy")).astype(np.float32)
    F3 = np.load(os.path.join(EMBEDDINGS_DIR,
                 f"{drug_class}_F3.npy")).astype(np.float32)

    n  = min(len(df), len(F1))
    df = df.iloc[:n].reset_index(drop=True)
    F1, F2, F3 = F1[:n], F2[:n], F3[:n]

    seq_col = next((c for c in ("sequence","Sequence","aa_seq","seq")
                    if c in df.columns), None)
    if seq_col is None:
        raise ValueError(f"No sequence column in {drug_class}_curated.csv")

    ek   = ENZYME_KEY[drug_class]
    muts = [extract_mutations(str(s), HXB2[drug_class], ek)
            for s in df[seq_col]]

    # Binary mutation vector for Steiner 2020 baseline
    all_m = sorted({m["name"] for ms in muts for m in ms})
    m2i   = {m:i for i,m in enumerate(all_m)}
    binvec = np.zeros((n, len(all_m)), dtype=np.float32)
    for i, ms in enumerate(muts):
        for m in ms:
            if m["name"] in m2i:
                binvec[i, m2i[m["name"]]] = 1.0

    print(f"  {drug_class}: {n} seqs  "
          f"emb={F1.shape[1]*3}-dim  "
          f"mutations={len(all_m)} unique")
    return df, F1, F2, F3, binvec, muts, all_m, m2i


def load_drug_labels(df, drug):
    """Load binary labels and confidence weights for one drug."""
    lcol, ccol = f"{drug}_label", f"{drug}_conf"
    if lcol not in df.columns:
        return None, None, None
    mask = df[lcol].notna().values
    y    = df.loc[mask, lcol].values.astype(np.float32)
    conf = (df.loc[mask, ccol].values.astype(np.float32)
            if ccol in df.columns
            else np.ones(mask.sum(), dtype=np.float32))
    return mask, y, conf


# ══════════════════════════════════════════════════════════════════════════════
# METRICS AND CV HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_prob, threshold=0.5):
    if len(np.unique(y_true)) < 2:
        return {k: float("nan") for k in
                ["auroc","auprc","f1","mcc","sens","spec","prec"]}
    yp = (y_prob >= threshold).astype(int)
    try:
        tn,fp,fn,tp = confusion_matrix(y_true,yp).ravel()
    except:
        tn=fp=fn=tp=0
    return {
        "auroc": roc_auc_score(y_true,y_prob),
        "auprc": average_precision_score(y_true,y_prob),
        "f1":    f1_score(y_true,yp,zero_division=0),
        "mcc":   matthews_corrcoef(y_true,yp),
        "sens":  tp/max(tp+fn,1),
        "spec":  tn/max(tn+fp,1),
        "prec":  tp/max(tp+fp,1),
    }

def optimal_threshold(y_true, y_prob):
    best_f1, best_t = 0., 0.5
    for t in np.arange(0.1, 0.95, 0.05):
        f1 = f1_score(y_true,(y_prob>=t).astype(int),zero_division=0)
        if f1 > best_f1: best_f1,best_t = f1,float(t)
    return best_t

def agg(folds, key):
    v = [f[key] for f in folds if not np.isnan(f.get(key,float("nan")))]
    return float(np.mean(v)) if v else float("nan")

def agg_std(folds, key):
    v = [f[key] for f in folds if not np.isnan(f.get(key,float("nan")))]
    return float(np.std(v)) if v else float("nan")

def get_splitter(n_splits, n_repeats):
    if n_repeats > 1:
        return RepeatedStratifiedKFold(
            n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    return StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=42)

def run_cv_model(X_hc, y_hc, X_drug, y_bin, conf,
                 hc_pos, int_pos, build_fn, n_splits, n_repeats,
                 cv_pool_hc=None):
    """
    Run CV for one model on one drug.
    Evaluates on high-confidence test sequences only (conf=1.0).
    Trains on HC-train + all intermediate (conf=0.5 weighted).
    cv_pool_hc: indices into drug-masked array for CV train pool (B-only train split).
    """
    if cv_pool_hc is not None and len(cv_pool_hc) >= 5:
        X_cv = X_drug[cv_pool_hc]
        y_cv = y_bin[cv_pool_hc]
    else:
        X_cv = X_hc
        y_cv = y_hc
        cv_pool_hc = hc_pos

    splitter = get_splitter(n_splits, n_repeats)
    folds    = []
    for hc_tr, hc_te in splitter.split(X_cv, y_cv):
        hc_tr_pos = cv_pool_hc[hc_tr]
        hc_te_pos = cv_pool_hc[hc_te]
        tr_pos    = np.concatenate([hc_tr_pos, int_pos])

        X_tr = X_drug[tr_pos];    y_tr = y_bin[tr_pos]
        X_te = X_drug[hc_te_pos]; y_te = y_bin[hc_te_pos]
        c_tr = conf[tr_pos]

        scaler = StandardScaler()
        X_tr   = scaler.fit_transform(X_tr)
        X_te   = scaler.transform(X_te)

        n_pos = int((y_tr[conf[tr_pos]==1.]==1).sum())
        n_neg = int((y_tr[conf[tr_pos]==1.]==0).sum())
        pw    = n_neg / max(n_pos,1)

        model = build_fn(pw)
        try:
            model.fit(X_tr, y_tr, sample_weight=c_tr)
        except TypeError:
            model.fit(X_tr, y_tr)

        if len(np.unique(y_te)) < 2: continue

        if hasattr(model,"predict_proba"):
            prob = model.predict_proba(X_te)[:,1]
        else:
            d    = model.decision_function(X_te)
            prob = (d-d.min())/(d.max()-d.min()+1e-8)

        folds.append(compute_metrics(y_te, prob))
    return folds


def evaluate_test_split(X_drug, y_bin, conf, train_hc, test_hc, int_pos, build_fn):
    """Train on train_hc + intermediates, evaluate on held-out test_hc."""
    if len(test_hc) < 2 or len(np.unique(y_bin[test_hc])) < 2:
        return {}
    tr_pos = np.concatenate([train_hc, int_pos])
    X_tr = X_drug[tr_pos]
    y_tr = y_bin[tr_pos]
    c_tr = conf[tr_pos]
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_drug[test_hc])
    y_te = y_bin[test_hc]
    n_pos = int((y_tr[conf[tr_pos] == 1.] == 1).sum())
    n_neg = int((y_tr[conf[tr_pos] == 1.] == 0).sum())
    pw = n_neg / max(n_pos, 1)
    model = build_fn(pw)
    try:
        model.fit(X_tr_s, y_tr, sample_weight=c_tr)
    except TypeError:
        model.fit(X_tr_s, y_tr)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_te_s)[:, 1]
    else:
        d = model.decision_function(X_te_s)
        prob = (d - d.min()) / (d.max() - d.min() + 1e-8)
    return compute_metrics(y_te, prob)


def get_drug_training_masks(df, mask, conf, drug_class, drug):
    """B-only training masks and fixed train/val/test splits."""
    subtypes = df["Subtype"].values[mask] if "Subtype" in df.columns else np.array(["B"] * mask.sum())
    b_mask = np.array([is_subtype_b(s) for s in subtypes])
    hc_mask = conf == 1.0
    hc_b_mask = hc_mask & b_mask
    int_pos_b = np.where((~hc_mask) & b_mask)[0]
    splits = load_class_splits(CURATED_DIR, drug_class).get(drug, {})
    if splits.get("train_hc"):
        train_hc = filter_b_indices(np.array(splits["train_hc"]), subtypes)
        val_hc = filter_b_indices(np.array(splits["val_hc"]), subtypes)
        test_hc = filter_b_indices(np.array(splits["test_hc"]), subtypes)
    else:
        train_hc = np.where(hc_b_mask)[0]
        val_hc = np.array([], dtype=np.int64)
        test_hc = np.array([], dtype=np.int64)
    return subtypes, b_mask, hc_b_mask, int_pos_b, train_hc, val_hc, test_hc


# ══════════════════════════════════════════════════════════════════════════════
# PART A — ABLATION STUDY
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("PART A: ABLATION STUDY")
print("="*70)
print("C1 Binary mutation vector  (Steiner 2020 baseline)")
print("C2 ESM-2 F1 only           (global mean embedding)")
print("C3 ESM-2 F1 + F2           (add mutant-position mean)")
print("C4 ESM-2 F1 + F2 + F3     (add delta — full ESM-2 features)")
print("C5 Full GNN                (from Task 3 Kaggle results)")

# Load GNN results
gnn_df = None
if os.path.exists(GNN_RESULTS):
    gnn_df = pd.read_csv(GNN_RESULTS)
    print(f"\nGNN results loaded: {len(gnn_df)} drugs")
else:
    print(f"\nWARNING: GNN results not found at {GNN_RESULTS}")
    print("Copy gnn_results.csv from Kaggle to ./gnn_results/")

ablation_rows = []

for drug_class, drugs in DRUG_CLASSES.items():
    print(f"\n  {drug_class}")
    df, F1, F2, F3, binvec, muts, all_m, m2i = load_class(drug_class)
    emb_full = np.concatenate([F1,F2,F3], axis=1)

    configs = {
        "C1_binary":  binvec,
        "C2_F1":      F1,
        "C3_F1_F2":   np.concatenate([F1,F2], axis=1),
        "C4_F1_F2_F3":emb_full,
    }

    for drug in drugs:
        mask, y_bin, conf = load_drug_labels(df, drug)
        if mask is None: continue

        subtypes, b_mask, hc_b_mask, int_pos_b, train_hc, val_hc, test_hc = \
            get_drug_training_masks(df, mask, conf, drug_class, drug)

        n_hc_b_S = int((y_bin[hc_b_mask] == 0).sum())
        n_hc_b_R = int((y_bin[hc_b_mask] == 1).sum())
        n_splits, n_repeats, cv_lbl = get_cv_config(n_hc_b_R)
        if n_hc_b_R < 5 or n_hc_b_S < 5: continue

        hc_pos = np.where(conf == 1.0)[0]
        X_drug = None  # set per config below
        cv_pool = train_hc if len(train_hc) >= 5 else np.where(hc_b_mask)[0]
        X_hc_b = None

        row = {"drug_class":drug_class,"drug":drug,
               "n_hc_R":n_hc_b_R,"n_hc_S":n_hc_b_S,"cv":cv_lbl,
               "n_test":int(len(test_hc))}

        for cfg, X_full in configs.items():
            X_d = X_full[mask]
            X_hc_b = X_d[cv_pool]
            y_hc_b = y_bin[cv_pool]
            folds = run_cv_model(X_hc_b, y_hc_b, X_d, y_bin, conf,
                                 hc_pos, int_pos_b,
                                 lambda pw: RandomForestClassifier(
                                     n_estimators=200,
                                     class_weight={0:1.,1:pw},
                                     random_state=42,n_jobs=-1),
                                 n_splits, n_repeats,
                                 cv_pool_hc=cv_pool)
            row[f"{cfg}_auroc"] = round(agg(folds,"auroc"),4)
            row[f"{cfg}_std"]   = round(agg_std(folds,"auroc"),4)
            te = evaluate_test_split(
                X_d, y_bin, conf, train_hc, test_hc, int_pos_b,
                lambda pw: RandomForestClassifier(
                    n_estimators=200, class_weight={0:1.,1:pw},
                    random_state=42, n_jobs=-1))
            row[f"{cfg}_test_auroc"] = round(te.get("auroc", float("nan")), 4)

        # C5 from GNN (test_auroc is primary metric for paper)
        if gnn_df is not None:
            m = gnn_df[(gnn_df["drug"]==drug)&
                       (gnn_df["drug_class"]==drug_class)]
            row["C5_GNN_auroc"] = (round(float(m["mean_auroc"].iloc[0]),4)
                                   if len(m) else float("nan"))
            row["C5_GNN_std"]   = (round(float(m["std_auroc"].iloc[0]),4)
                                   if len(m) else float("nan"))
            if len(m) and "test_auroc" in m.columns:
                row["C5_GNN_test_auroc"] = round(float(m["test_auroc"].iloc[0]), 4)
            else:
                row["C5_GNN_test_auroc"] = float("nan")
        else:
            row["C5_GNN_auroc"] = float("nan")
            row["C5_GNN_std"]   = float("nan")

        ablation_rows.append(row)
        print(f"    {drug:5s}: "
              f"C1={row['C1_binary_auroc']:.4f}  "
              f"C2={row['C2_F1_auroc']:.4f}  "
              f"C3={row['C3_F1_F2_auroc']:.4f}  "
              f"C4={row['C4_F1_F2_F3_auroc']:.4f}  "
              f"C5={row['C5_GNN_auroc']}")

df_abl = pd.DataFrame(ablation_rows)
df_abl.to_csv(os.path.join(OUTPUT_DIR,"ablation_results.csv"),index=False)
print(f"\nAblation: {len(df_abl)} drugs saved")
print("Mean AUROC per config:")
for cfg,col in [("C1 Binary","C1_binary_auroc"),
                ("C2 F1","C2_F1_auroc"),
                ("C3 F1+F2","C3_F1_F2_auroc"),
                ("C4 Full ESM-2","C4_F1_F2_F3_auroc"),
                ("C5 GNN","C5_GNN_auroc")]:
    if col in df_abl:
        v = df_abl[col].dropna()
        print(f"  {cfg:18s}: {v.mean():.4f} (n={len(v)})")


# ══════════════════════════════════════════════════════════════════════════════
# PART B — ML CLASSIFIERS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("PART B: ML CLASSIFIERS")
print("="*70)

ml_rows   = []
shap_data = {}   # (drug_class, drug) → (model, X_scaled, y)

for drug_class, drugs in DRUG_CLASSES.items():
    print(f"\n  {drug_class}")
    df, F1, F2, F3, binvec, muts, all_m, m2i = load_class(drug_class)
    emb_full = np.concatenate([F1,F2,F3], axis=1)

    for drug in drugs:
        mask, y_bin, conf = load_drug_labels(df, drug)
        if mask is None: continue

        subtypes, b_mask, hc_b_mask, int_pos_b, train_hc, val_hc, test_hc = \
            get_drug_training_masks(df, mask, conf, drug_class, drug)

        n_hc_b_S = int((y_bin[hc_b_mask] == 0).sum())
        n_hc_b_R = int((y_bin[hc_b_mask] == 1).sum())
        n_splits, n_repeats, cv_lbl = get_cv_config(n_hc_b_R)
        if n_hc_b_R < 5 or n_hc_b_S < 5: continue

        hc_pos = np.where(conf == 1.0)[0]
        cv_pool = train_hc if len(train_hc) >= 5 else np.where(hc_b_mask)[0]
        X_drug = emb_full[mask]
        X_hc_b = X_drug[cv_pool]
        y_hc_b = y_bin[cv_pool]

        n_pos = int((y_bin[hc_b_mask] == 1).sum())
        n_neg = int((y_bin[hc_b_mask] == 0).sum())
        pw_glob = n_neg / max(n_pos, 1)

        print(f"\n    {drug:5s} [{cv_lbl}]  B-HC-R={n_hc_b_R}  B-HC-S={n_hc_b_S}")
        row = {"drug_class":drug_class,"drug":drug,
               "n_hc_R":n_hc_b_R,"n_hc_S":n_hc_b_S,"cv":cv_lbl,
               "n_test":int(len(test_hc))}

        # ── Random Forest ──────────────────────────────────────────────────
        folds = run_cv_model(X_hc_b, y_hc_b, X_drug, y_bin, conf, hc_pos,
                             int_pos_b,
                             lambda pw: RandomForestClassifier(
                                 n_estimators=200,
                                 class_weight={0:1.,1:pw},
                                 random_state=42,n_jobs=-1),
                             n_splits, n_repeats, cv_pool_hc=cv_pool)
        for k in ["auroc","auprc","f1","mcc","sens","spec"]:
            row[f"RF_{k}"] = round(agg(folds,k),4)
        row["RF_std"] = round(agg_std(folds,"auroc"),4)
        te_rf = evaluate_test_split(X_drug, y_bin, conf, train_hc, test_hc,
                                    int_pos_b,
                                    lambda pw: RandomForestClassifier(
                                        n_estimators=200,
                                        class_weight={0:1.,1:pw},
                                        random_state=42,n_jobs=-1))
        row["RF_test_auroc"] = round(te_rf.get("auroc", float("nan")), 4)

        # Train final RF on B HC for SHAP
        scaler_shap = StandardScaler()
        b_hc_pos = np.where(hc_b_mask)[0]
        X_shap = scaler_shap.fit_transform(X_drug[b_hc_pos])
        rf_shap = RandomForestClassifier(n_estimators=200,
            class_weight={0:1.,1:pw_glob},random_state=42,n_jobs=-1)
        rf_shap.fit(X_shap, y_bin[hc_b_mask])
        shap_data[(drug_class,drug)] = (rf_shap, X_shap, y_bin[hc_b_mask])

        # ── SVM (LinearSVC + calibration) ─────────────────────────────────
        folds = run_cv_model(X_hc_b, y_hc_b, X_drug, y_bin, conf, hc_pos,
                             int_pos_b,
                             lambda pw: CalibratedClassifierCV(
                                 LinearSVC(C=1.,
                                     class_weight={0:1.,1:pw},
                                     max_iter=3000,random_state=42),
                                 cv=3),
                             n_splits, n_repeats, cv_pool_hc=cv_pool)
        for k in ["auroc","auprc","f1","mcc","sens","spec"]:
            row[f"SVM_{k}"] = round(agg(folds,k),4)
        row["SVM_std"] = round(agg_std(folds,"auroc"),4)
        te_svm = evaluate_test_split(X_drug, y_bin, conf, train_hc, test_hc,
                                     int_pos_b,
                                     lambda pw: CalibratedClassifierCV(
                                         LinearSVC(C=1., class_weight={0:1.,1:pw},
                                                   max_iter=3000, random_state=42),
                                         cv=3))
        row["SVM_test_auroc"] = round(te_svm.get("auroc", float("nan")), 4)

        # ── XGBoost ───────────────────────────────────────────────────────
        if HAS_XGB:
            folds = run_cv_model(X_hc_b, y_hc_b, X_drug, y_bin, conf, hc_pos,
                                 int_pos_b,
                                 lambda pw: XGBClassifier(
                                     n_estimators=200,max_depth=5,
                                     learning_rate=0.1,scale_pos_weight=pw,
                                     random_state=42,n_jobs=-1,
                                     eval_metric="logloss",
                                     verbosity=0),
                                 n_splits, n_repeats, cv_pool_hc=cv_pool)
            for k in ["auroc","auprc","f1","mcc","sens","spec"]:
                row[f"XGB_{k}"] = round(agg(folds,k),4)
            row["XGB_std"] = round(agg_std(folds,"auroc"),4)
            te_xgb = evaluate_test_split(X_drug, y_bin, conf, train_hc, test_hc,
                                         int_pos_b,
                                         lambda pw: XGBClassifier(
                                             n_estimators=200, max_depth=5,
                                             learning_rate=0.1,
                                             scale_pos_weight=pw,
                                             random_state=42, n_jobs=-1,
                                             eval_metric="logloss",
                                             verbosity=0))
            row["XGB_test_auroc"] = round(te_xgb.get("auroc", float("nan")), 4)

        # ── MLP ───────────────────────────────────────────────────────────
        folds = run_cv_model(X_hc_b, y_hc_b, X_drug, y_bin, conf, hc_pos,
                             int_pos_b,
                             lambda pw: MLPClassifier(
                                 hidden_layer_sizes=(512,256),
                                 activation="relu",solver="adam",
                                 learning_rate_init=1e-3,
                                 max_iter=300,
                                 early_stopping=True,
                                 validation_fraction=0.15,
                                 random_state=42),
                             n_splits, n_repeats, cv_pool_hc=cv_pool)
        for k in ["auroc","auprc","f1","mcc","sens","spec"]:
            row[f"MLP_{k}"] = round(agg(folds,k),4)
        row["MLP_std"] = round(agg_std(folds,"auroc"),4)
        te_mlp = evaluate_test_split(X_drug, y_bin, conf, train_hc, test_hc,
                                     int_pos_b,
                                     lambda pw: MLPClassifier(
                                         hidden_layer_sizes=(512, 256),
                                         activation="relu", solver="adam",
                                         learning_rate_init=1e-3, max_iter=300,
                                         early_stopping=True,
                                         validation_fraction=0.15,
                                         random_state=42))
        row["MLP_test_auroc"] = round(te_mlp.get("auroc", float("nan")), 4)

        ml_rows.append(row)
        clfs = ["RF","SVM","XGB","MLP"] if HAS_XGB else ["RF","SVM","MLP"]
        parts = [f"{c}={row.get(f'{c}_auroc',float('nan')):.4f}"
                 for c in clfs]
        print(f"      " + "  ".join(parts))

df_ml = pd.DataFrame(ml_rows)
df_ml.to_csv(os.path.join(OUTPUT_DIR,"ml_results.csv"),index=False)
print(f"\nML results: {len(df_ml)} drugs saved")
print("Mean AUROC per classifier:")
for c in (["RF","SVM","XGB","MLP"] if HAS_XGB else ["RF","SVM","MLP"]):
    col = f"{c}_auroc"
    if col in df_ml:
        v = df_ml[col].dropna()
        print(f"  {c}: {v.mean():.4f} (n={len(v)})")


# ══════════════════════════════════════════════════════════════════════════════
# PART C — SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("PART C: SHAP EXPLAINABILITY")
print("="*70)

shap_rows = []

if not HAS_SHAP:
    print("SHAP not installed — skipping. pip install shap")
else:
    for (drug_class, drug), (model, X_data, y_data) in shap_data.items():
        try:
            print(f"  {drug_class}/{drug}...", end=" ", flush=True)
            explainer   = shap.TreeExplainer(model)
            n_samp      = min(200, len(X_data))
            idx         = np.random.default_rng(42).choice(
                len(X_data), n_samp, replace=False)
            sv          = explainer.shap_values(X_data[idx])
            # For binary RF, sv is list [class0, class1]
            sv_pos      = sv[1] if isinstance(sv, list) else sv

            mean_abs    = np.abs(sv_pos).mean(axis=0)   # [3840]
            f1_imp = float(mean_abs[:1280].mean())
            f2_imp = float(mean_abs[1280:2560].mean())
            f3_imp = float(mean_abs[2560:].mean())
            total  = f1_imp + f2_imp + f3_imp + 1e-12
            pct    = [f1_imp/total*100, f2_imp/total*100, f3_imp/total*100]

            print(f"F1={pct[0]:.1f}%  F2={pct[1]:.1f}%  F3={pct[2]:.1f}%")

            top20 = np.argsort(mean_abs)[-20:][::-1]
            def dim_name(d):
                if d<1280:   return f"F1_d{d}"
                elif d<2560: return f"F2_d{d-1280}"
                else:        return f"F3_d{d-2560}"

            for rank,(d,v) in enumerate(zip(top20, mean_abs[top20])):
                shap_rows.append({
                    "drug_class":drug_class,"drug":drug,
                    "rank":rank+1,
                    "dim":int(d),"feature":dim_name(d),
                    "block":"F1" if d<1280 else("F2" if d<2560 else "F3"),
                    "mean_abs_shap":float(v),
                    "pct_F1":round(pct[0],2),
                    "pct_F2":round(pct[1],2),
                    "pct_F3":round(pct[2],2),
                })

            # Per-drug SHAP figure
            fig, axes = plt.subplots(1,2,figsize=(14,5))
            fig.suptitle(f"SHAP — {drug} ({drug_class})",
                         fontsize=13,fontweight="bold")
            # Block contribution
            axes[0].bar(["F1 Global","F2 Mutant","F3 Delta"],
                        pct,
                        color=["#4C72B0","#DD8452","#55A868"],
                        edgecolor="white",width=0.5)
            axes[0].set_ylabel("% SHAP importance")
            axes[0].set_ylim(0,110)
            axes[0].set_title("Feature Block Contribution")
            for i,v in enumerate(pct):
                axes[0].text(i,v+1,f"{v:.1f}%",ha="center",fontsize=10)
            axes[0].spines[["top","right"]].set_visible(False)
            # Top-20 dims
            n_plot = min(20,len(top20))
            fcols  = ["#4C72B0" if d<1280 else
                      ("#DD8452" if d<2560 else "#55A868")
                      for d in top20[:n_plot]]
            axes[1].barh(range(n_plot),
                         mean_abs[top20[:n_plot]][::-1],
                         color=fcols[::-1],edgecolor="white")
            axes[1].set_yticks(range(n_plot))
            axes[1].set_yticklabels(
                [dim_name(d) for d in top20[:n_plot]][::-1],fontsize=8)
            axes[1].set_xlabel("Mean |SHAP|")
            axes[1].set_title("Top 20 Feature Dimensions")
            axes[1].spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            fig.savefig(os.path.join(OUTPUT_DIR,"shap_plots",
                        f"{drug_class}_{drug}_shap.png"),
                        dpi=120,bbox_inches="tight")
            plt.close(fig)

        except Exception as e:
            print(f"FAILED: {e}")

df_shap = pd.DataFrame(shap_rows)
df_shap.to_csv(os.path.join(OUTPUT_DIR,"shap_results.csv"),index=False)
print(f"\nSHAP: {len(df_shap)} rows saved")


# ══════════════════════════════════════════════════════════════════════════════
# PART D — SUBTYPE-STRATIFIED EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("PART D: SUBTYPE-STRATIFIED EVALUATION")
print("="*70)
print("Train on subtype B only, evaluate on non-B (out-of-distribution)")

sub_rows = []

for drug_class, drugs in DRUG_CLASSES.items():
    df, F1, F2, F3, binvec, muts, all_m, m2i = load_class(drug_class)
    emb_full = np.concatenate([F1,F2,F3], axis=1)

    if "Subtype" not in df.columns:
        continue

    for drug in drugs:
        mask, y_bin, conf = load_drug_labels(df, drug)
        if mask is None: continue

        hc_mask  = (conf==1.0)
        subtypes = df["Subtype"].values[mask]
        b_mask   = (subtypes=="B") & hc_mask
        nonb_mask = (subtypes!="B") & hc_mask

        n_b_R  = int((y_bin[b_mask]==1).sum())
        n_b_S  = int((y_bin[b_mask]==0).sum())
        n_nb_R = int((y_bin[nonb_mask]==1).sum())
        n_nb_S = int((y_bin[nonb_mask]==0).sum())

        if n_b_R < 10 or n_nb_R < 3:
            continue

        X_drug  = emb_full[mask]
        X_b     = X_drug[b_mask]; y_b = y_bin[b_mask]
        X_nb    = X_drug[nonb_mask]; y_nb = y_bin[nonb_mask]
        pw_b    = n_b_S/max(n_b_R,1)

        scaler  = StandardScaler()
        X_b_s   = scaler.fit_transform(X_b)
        X_nb_s  = scaler.transform(X_nb)

        # Train on B, test on non-B
        rf = RandomForestClassifier(n_estimators=200,
            class_weight={0:1.,1:pw_b},random_state=42,n_jobs=-1)
        rf.fit(X_b_s, y_b)

        auroc_nb = float("nan")
        if len(np.unique(y_nb)) > 1:
            auroc_nb = roc_auc_score(y_nb, rf.predict_proba(X_nb_s)[:,1])

        # Within-B 3-fold for comparison
        skf = StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
        b_aurocs = []
        for tr,te in skf.split(X_b_s,y_b):
            if len(np.unique(y_b[te]))<2: continue
            rf2 = RandomForestClassifier(n_estimators=200,
                class_weight={0:1.,1:pw_b},random_state=42,n_jobs=-1)
            rf2.fit(X_b_s[tr],y_b[tr])
            b_aurocs.append(roc_auc_score(y_b[te],
                rf2.predict_proba(X_b_s[te])[:,1]))

        auroc_b = float(np.mean(b_aurocs)) if b_aurocs else float("nan")
        gap     = auroc_nb-auroc_b if not np.isnan(auroc_nb) else float("nan")

        sub_rows.append({
            "drug_class":drug_class,"drug":drug,
            "n_B_S":n_b_S,"n_B_R":n_b_R,
            "n_nonB_S":n_nb_S,"n_nonB_R":n_nb_R,
            "auroc_B":   round(auroc_b,4),
            "auroc_nonB":round(auroc_nb,4) if not np.isnan(auroc_nb) else float("nan"),
            "gap":       round(gap,4) if not np.isnan(gap) else float("nan"),
        })
        print(f"  {drug:5s}: B={auroc_b:.4f}  nonB={auroc_nb:.4f}  "
              f"gap={gap:+.4f}  "
              f"[B:S={n_b_S},R={n_b_R}  nonB:S={n_nb_S},R={n_nb_R}]")

df_sub = pd.DataFrame(sub_rows)
df_sub.to_csv(os.path.join(OUTPUT_DIR,"subtype_stratified.csv"),index=False)
print(f"\nSubtype: {len(df_sub)} drugs saved")
if len(df_sub):
    valid = df_sub.dropna(subset=["auroc_nonB"])
    print(f"Mean B AUROC:    {df_sub['auroc_B'].mean():.4f}")
    print(f"Mean nonB AUROC: {valid['auroc_nonB'].mean():.4f}")
    print(f"Mean gap:        {valid['gap'].mean():+.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# PART E — COMPARISON VS STEINER 2020
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("PART E: COMPARISON VS STEINER 2020")
print("="*70)

comp_rows = []
for _, r in df_ml.iterrows():
    drug   = r["drug"]
    st2020 = STEINER_2020.get(drug, float("nan"))
    clfs   = ["RF","SVM","XGB","MLP"] if HAS_XGB else ["RF","SVM","MLP"]
    best_c = max(clfs,
                 key=lambda c: r.get(f"{c}_auroc",float("nan"))
                 if not np.isnan(r.get(f"{c}_auroc",float("nan")))
                 else -1)
    best_a = r.get(f"{best_c}_auroc", float("nan"))

    gnn_a  = float("nan")
    if gnn_df is not None:
        m = gnn_df[(gnn_df["drug"]==drug)&
                   (gnn_df["drug_class"]==r["drug_class"])]
        if len(m): gnn_a = float(m["mean_auroc"].iloc[0])

    imp_ml  = best_a  - st2020 if not np.isnan(st2020) else float("nan")
    imp_gnn = gnn_a   - st2020 if not np.isnan(st2020) else float("nan")

    comp_rows.append({
        "drug_class":r["drug_class"],"drug":drug,
        "Steiner_2020":st2020,
        "Best_ML":best_c,"Best_ML_AUROC":round(best_a,4),
        "GNN_AUROC":round(gnn_a,4) if not np.isnan(gnn_a) else float("nan"),
        "Imp_ML":round(imp_ml,4) if not np.isnan(imp_ml) else float("nan"),
        "Imp_GNN":round(imp_gnn,4) if not np.isnan(imp_gnn) else float("nan"),
    })

df_comp = pd.DataFrame(comp_rows)
df_comp.to_csv(os.path.join(OUTPUT_DIR,"steiner_comparison.csv"),index=False)

print(f"{'Drug':5s} {'Class':5s} {'Steiner':>8s} {'Best_ML':>8s} "
      f"{'GNN':>8s} {'Imp_ML':>8s} {'Imp_GNN':>9s}")
print("-"*62)
for _,r in df_comp.iterrows():
    def fmt(x,plus=False):
        if np.isnan(x): return "  N/A "
        return (f"+{x:.4f}" if plus and x>0 else f"{x:.4f}")
    print(f"{r['drug']:5s} {r['drug_class']:5s} "
          f"{fmt(r['Steiner_2020']):>8s} "
          f"{fmt(r['Best_ML_AUROC']):>8s} "
          f"{fmt(r['GNN_AUROC']):>8s} "
          f"{fmt(r['Imp_ML'],True):>8s} "
          f"{fmt(r['Imp_GNN'],True):>9s}")

v = df_comp.dropna(subset=["Steiner_2020","Imp_GNN"])
if len(v):
    print(f"\nOverall GNN improvement: +{v['Imp_GNN'].mean():.4f} "
          f"over Steiner 2020 ({len(v)} drugs)")


# ══════════════════════════════════════════════════════════════════════════════
# PART F — MAJOR/MINOR MUTATION ANALYSIS + EPISTASIS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("PART F: MUTATION CLASSIFICATION + EPISTASIS ANALYSIS")
print("="*70)
print("""
For each drug class, this analysis:
1. Counts major vs minor mutations per sequence
2. Identifies which major mutations are most frequent in resistant seqs
3. Identifies mutation pairs that co-occur most in resistant sequences
   (epistasis candidates — these are the mutations that together drive
   resistance, captured by the GNN co-occurrence graph in Task 3)
""")

mut_analysis_rows = []
epistasis_rows    = []

for drug_class, drugs in DRUG_CLASSES.items():
    df, F1, F2, F3, binvec, muts_all, all_m, m2i = load_class(drug_class)
    ek = ENZYME_KEY[drug_class]

    # Per-sequence mutation counts
    for i, ms in enumerate(muts_all):
        n_major = sum(1 for m in ms if m["class"]=="Major")
        n_minor = sum(1 for m in ms if m["class"]=="Minor")
        n_access= sum(1 for m in ms if m["class"]=="Accessory")
        mut_analysis_rows.append({
            "drug_class":drug_class,
            "seq_idx":i,
            "n_major":n_major,
            "n_minor":n_minor,
            "n_accessory":n_access,
            "n_total":len(ms),
        })

    for drug in drugs:
        mask, y_bin, conf = load_drug_labels(df, drug)
        if mask is None: continue

        hc_mask = (conf==1.0)
        y_hc    = y_bin[hc_mask]
        mask_idx= np.where(mask)[0]

        # Resistant vs susceptible HC sequences
        res_idx = [mask_idx[i] for i in np.where(hc_mask)[0]
                   if y_bin[hc_mask][np.where(hc_mask)[0].tolist().index(i)
                                     if i in np.where(hc_mask)[0] else -1]==1]
        # Simpler approach
        hc_idxs      = np.where(hc_mask)[0]
        res_local_idx= [hc_idxs[i] for i,v in enumerate(y_hc) if v==1]
        sus_local_idx= [hc_idxs[i] for i,v in enumerate(y_hc) if v==0]

        # Map to global muts_all indices
        res_global = [mask_idx[i] for i in res_local_idx]
        sus_global = [mask_idx[i] for i in sus_local_idx]

        # Top major mutations in resistant sequences
        mut_freq_res = defaultdict(int)
        for gi in res_global:
            for m in muts_all[gi]:
                if m["class"] == "Major":
                    mut_freq_res[m["name"]] += 1

        top_major = sorted(mut_freq_res.items(),
                           key=lambda x:-x[1])[:10]

        # Epistasis: co-occurring major mutation pairs in resistant seqs
        pair_freq = defaultdict(int)
        for gi in res_global:
            major_names = [m["name"] for m in muts_all[gi]
                           if m["class"]=="Major"]
            for a, b in combinations(sorted(major_names), 2):
                pair_freq[(a,b)] += 1

        top_pairs = sorted(pair_freq.items(),
                           key=lambda x:-x[1])[:10]
        n_res = len(res_global)

        for pair, count in top_pairs:
            freq = count/max(n_res,1)
            epistasis_rows.append({
                "drug_class":drug_class,"drug":drug,
                "mutation_A":pair[0],"mutation_B":pair[1],
                "co_occur_count":count,
                "co_occur_freq":round(freq,4),
                "n_resistant_seqs":n_res,
            })

        if top_pairs:
            print(f"  {drug:5s} ({drug_class}): "
                  f"Top major DRM: {top_major[0][0] if top_major else 'none'}  "
                  f"Top pair: {top_pairs[0][0][0]}+{top_pairs[0][0][1]} "
                  f"({top_pairs[0][1]}/{n_res} resistant seqs)")

df_mut = pd.DataFrame(mut_analysis_rows)
df_epi = pd.DataFrame(epistasis_rows)
df_mut.to_csv(os.path.join(OUTPUT_DIR,"mutation_counts.csv"),index=False)
df_epi.to_csv(os.path.join(OUTPUT_DIR,"epistasis_pairs.csv"),index=False)
print(f"\nMutation counts: {len(df_mut)} rows saved")
print(f"Epistasis pairs: {len(df_epi)} rows saved")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("GENERATING FIGURES")
print("="*70)

cc = {"PI":"#4C72B0","NRTI":"#DD8452","NNRTI":"#55A868","INI":"#C44E52"}

# ── Figure 1: Ablation study ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(18,6))
fig.patch.set_facecolor("white")

cfgs  = ["C1_binary","C2_F1","C3_F1_F2","C4_F1_F2_F3","C5_GNN"]
cnames= ["C1 Binary\n(Steiner 2020)","C2 F1","C3 F1+F2",
         "C4 F1+F2+F3\n(Full ESM-2)","C5 GNN\n(Ours)"]
ccols = ["#c6dbef","#9ecae1","#6baed6","#2171b5","#08306b"]

x = np.arange(len(df_abl))
w = 0.15
for ki,(cfg,nm,col) in enumerate(zip(cfgs,cnames,ccols)):
    key = f"{cfg}_auroc"
    if key not in df_abl.columns: continue
    vals = df_abl[key].fillna(0).values
    ax.bar(x+(ki-2)*w, vals, w, color=col, label=nm,
           edgecolor="white",lw=0.5)

ax.set_xticks(x)
ax.set_xticklabels(df_abl["drug"].values,rotation=45,ha="right",fontsize=9)
ax.set_ylabel("AUROC",fontsize=11)
ax.set_ylim(0.5,1.05)
ax.axhline(0.5,color="grey",ls="--",lw=0.8,alpha=0.5)
ax.set_title("Ablation Study — Contribution of Each Component",
             fontsize=13,fontweight="bold",loc="left")
ax.legend(fontsize=9,ncol=5)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"figures","ablation_figure.png"),
            dpi=150,bbox_inches="tight",facecolor="white")
plt.close(fig)
print("  Ablation figure saved")

# ── Figure 2: ML Classifier comparison ──────────────────────────────────────
clfs      = ["RF","SVM","XGB","MLP"] if HAS_XGB else ["RF","SVM","MLP"]
clf_colors= ["#4C72B0","#DD8452","#55A868","#C44E52"]

fig, axes = plt.subplots(2,1,figsize=(18,12))
fig.patch.set_facecolor("white")

# Panel 1: AUROC comparison
ax = axes[0]
x  = np.arange(len(df_ml))
w  = 0.20
for ki,(clf,col) in enumerate(zip(clfs,clf_colors)):
    key  = f"{clf}_auroc"
    if key not in df_ml.columns: continue
    vals = df_ml[key].fillna(0).values
    ax.bar(x+(ki-len(clfs)/2+0.5)*w, vals, w,
           color=col,label=clf,edgecolor="white",lw=0.5)

ax.set_xticks(x)
ax.set_xticklabels(df_ml["drug"].values,rotation=45,ha="right",fontsize=9)
ax.set_ylabel("AUROC",fontsize=11)
ax.set_ylim(0.5,1.05)
ax.set_title("ML Classifier Comparison (F1+F2+F3 features)",
             fontsize=12,fontweight="bold",loc="left")
ax.legend(fontsize=10)
ax.spines[["top","right"]].set_visible(False)

# Panel 2: Sensitivity vs Specificity scatter
ax = axes[1]
markers = {"PI":"o","NRTI":"s","NNRTI":"^","INI":"D"}
for clf,col in zip(clfs[:2],clf_colors[:2]):  # RF and XGB
    scol_s = f"{clf}_sens"; scol_p = f"{clf}_spec"
    if scol_s not in df_ml.columns: continue
    for cls, grp in df_ml.groupby("drug_class"):
        ax.scatter(grp[scol_s], grp[scol_p],
                   c=cc[cls], marker=markers[cls], s=80,
                   label=f"{clf}/{cls}" if clf=="RF" else "",
                   alpha=0.8, edgecolors="white",lw=0.5)

ax.set_xlabel("Sensitivity (Recall for Resistant class)",fontsize=11)
ax.set_ylabel("Specificity (Recall for Susceptible class)",fontsize=11)
ax.set_xlim(0,1.05); ax.set_ylim(0,1.05)
ax.axhline(0.5,color="grey",ls="--",lw=0.5)
ax.axvline(0.5,color="grey",ls="--",lw=0.5)
ax.set_title("Sensitivity vs Specificity (Random Forest, all drugs)",
             fontsize=12,fontweight="bold",loc="left")
ax.spines[["top","right"]].set_visible(False)
# Legend for drug classes
for cls,col in cc.items():
    ax.scatter([],[],c=col,marker=markers[cls],s=60,label=cls)
ax.legend(fontsize=9,title="Drug class")

plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"figures","ml_comparison_figure.png"),
            dpi=150,bbox_inches="tight",facecolor="white")
plt.close(fig)
print("  ML comparison figure saved")

# ── Figure 3: Comprehensive 5-panel summary ──────────────────────────────────
fig = plt.figure(figsize=(22,22))
fig.patch.set_facecolor("white")
gs  = gridspec.GridSpec(3,2,figure=fig,hspace=0.48,wspace=0.35)

# A: Ablation (mean per class)
ax = fig.add_subplot(gs[0,:])
cfgs_short = ["C1_binary","C2_F1","C3_F1_F2","C4_F1_F2_F3","C5_GNN"]
cnames_s   = ["C1 Binary","C2 F1","C3 F1+F2","C4 Full ESM-2","C5 GNN"]
ccols_s    = ["#c6dbef","#9ecae1","#6baed6","#2171b5","#08306b"]
cls_order  = ["PI","NRTI","NNRTI","INI"]
x3 = np.arange(len(cls_order))
w3 = 0.15
for ki,(cfg,nm,col) in enumerate(zip(cfgs_short,cnames_s,ccols_s)):
    key = f"{cfg}_auroc"
    if key not in df_abl.columns: continue
    means = [df_abl[df_abl["drug_class"]==c][key].mean()
             for c in cls_order]
    ax.bar(x3+(ki-2)*w3,means,w3,color=col,label=nm,
           edgecolor="white",lw=0.5)
ax.set_xticks(x3); ax.set_xticklabels(cls_order,fontsize=12)
ax.set_ylabel("Mean AUROC"); ax.set_ylim(0.6,1.05)
ax.set_title("A  Ablation Study (mean AUROC per drug class)",
             fontsize=12,fontweight="bold",loc="left")
ax.legend(fontsize=9,ncol=5)
ax.spines[["top","right"]].set_visible(False)

# B: ML classifiers mean per class
ax = fig.add_subplot(gs[1,0])
for ki,(clf,col) in enumerate(zip(clfs,clf_colors)):
    key   = f"{clf}_auroc"
    if key not in df_ml.columns: continue
    means = [df_ml[df_ml["drug_class"]==c][key].mean() for c in cls_order]
    ax.bar(x3+(ki-len(clfs)/2+0.5)*w3,means,w3,color=col,
           label=clf,edgecolor="white",lw=0.5)
ax.set_xticks(x3); ax.set_xticklabels(cls_order,fontsize=11)
ax.set_ylabel("Mean AUROC"); ax.set_ylim(0.6,1.05)
ax.set_title("B  ML Classifiers — Mean AUROC by Drug Class",
             fontsize=12,fontweight="bold",loc="left")
ax.legend(fontsize=9)
ax.spines[["top","right"]].set_visible(False)

# C: SHAP feature block contribution
ax = fig.add_subplot(gs[1,1])
if len(df_shap):
    shp = (df_shap.groupby(["drug","drug_class"])
           [["pct_F1","pct_F2","pct_F3"]].mean().reset_index())
    x4  = np.arange(len(shp))
    bot = np.zeros(len(shp))
    for col,lbl,c in zip(["pct_F1","pct_F2","pct_F3"],
                          ["F1 Global","F2 Mutant","F3 Delta"],
                          ["#4C72B0","#DD8452","#55A868"]):
        ax.bar(x4, shp[col], bottom=bot, color=c,
               label=lbl, edgecolor="white",lw=0.3)
        bot += shp[col].values
    ax.set_xticks(x4)
    ax.set_xticklabels(shp["drug"].values,rotation=45,ha="right",fontsize=8)
    ax.set_ylabel("% SHAP importance")
    ax.set_ylim(0,110)
    ax.set_title("C  SHAP Feature Block Contribution per Drug",
                 fontsize=12,fontweight="bold",loc="left")
    ax.legend(fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

# D: Subtype stratified
ax = fig.add_subplot(gs[2,0])
if len(df_sub):
    xs = np.arange(len(df_sub))
    ax.bar(xs-0.2, df_sub["auroc_B"],   0.35,
           label="Subtype B",   color="#4C72B0",edgecolor="white")
    ax.bar(xs+0.2, df_sub["auroc_nonB"],0.35,
           label="Non-B", color="#DD8452",edgecolor="white",alpha=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels(df_sub["drug"].values,rotation=45,ha="right",fontsize=9)
    ax.set_ylabel("AUROC"); ax.set_ylim(0.5,1.05)
    ax.set_title("D  Subtype-Stratified Evaluation",
                 fontsize=12,fontweight="bold",loc="left")
    ax.legend(fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

# E: Improvement vs Steiner 2020
ax = fig.add_subplot(gs[2,1])
cv = df_comp.dropna(subset=["Imp_GNN"])
if len(cv):
    xe   = np.arange(len(cv))
    cols = ["#2ca02c" if v>=0 else "#d62728" for v in cv["Imp_GNN"]]
    ax.bar(xe, cv["Imp_GNN"],color=cols,edgecolor="white",lw=0.5)
    ax.axhline(0,color="black",lw=0.8)
    ax.set_xticks(xe)
    ax.set_xticklabels(cv["drug"].values,rotation=45,ha="right",fontsize=9)
    ax.set_ylabel("AUROC improvement")
    ax.set_title("E  GNN Improvement vs Steiner 2020\n"
                 "(green = improvement, red = worse)",
                 fontsize=12,fontweight="bold",loc="left")
    ax.spines[["top","right"]].set_visible(False)

plt.suptitle(
    "Task 4 — ESM-2+GNN HIV Drug Resistance: ML, Ablation, SHAP, Subtypes",
    fontsize=14,fontweight="bold",y=1.002)
fig.savefig(os.path.join(OUTPUT_DIR,"figures","task4_summary_figure.png"),
            dpi=150,bbox_inches="tight",facecolor="white")
plt.close(fig)
print("  Summary figure saved")


# ── Figure 4: Major vs Minor mutation frequency per drug class ───────────────
fig, axes = plt.subplots(1,4,figsize=(20,5))
fig.patch.set_facecolor("white")
for ax, drug_class in zip(axes, ["PI","NRTI","NNRTI","INI"]):
    sub = df_mut[df_mut["drug_class"]==drug_class]
    if len(sub)==0: continue
    ax.hist(sub["n_major"],bins=15,color="#4C72B0",alpha=0.7,
            label="Major",edgecolor="white")
    ax.hist(sub["n_minor"],bins=15,color="#DD8452",alpha=0.7,
            label="Minor",edgecolor="white")
    ax.set_title(f"{drug_class}",fontsize=12,fontweight="bold")
    ax.set_xlabel("Mutations per sequence")
    ax.set_ylabel("Count")
    ax.legend(fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
plt.suptitle("Major vs Minor DRM Distribution per Drug Class",
             fontsize=13,fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"figures","mutation_distribution.png"),
            dpi=150,bbox_inches="tight",facecolor="white")
plt.close(fig)
print("  Mutation distribution figure saved")


# ══════════════════════════════════════════════════════════════════════════════
# MASTER SUMMARY CSV
# ══════════════════════════════════════════════════════════════════════════════

master = df_ml.copy()
if len(df_abl):
    abl_cols = (["drug_class","drug"] +
                [f"{c}_auroc" for c in cfgs_short if f"{c}_auroc" in df_abl.columns])
    master = master.merge(df_abl[abl_cols], on=["drug_class","drug"], how="left")
if len(df_comp):
    master = master.merge(
        df_comp[["drug_class","drug","Steiner_2020","Imp_GNN"]],
        on=["drug_class","drug"], how="left")

master.to_csv(os.path.join(OUTPUT_DIR,"task4_master.csv"),index=False)


# ══════════════════════════════════════════════════════════════════════════════
# FINAL PRINT
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("TASK 4 COMPLETE")
print("="*70)
print(f"\nAll outputs in: {os.path.abspath(OUTPUT_DIR)}/")
print("""
  ablation_results.csv        — 5-config ablation (C1 to C5)
  ml_results.csv              — RF, SVM, XGB, MLP per drug
  shap_results.csv            — Top-20 SHAP dims per drug
  shap_plots/                 — Per-drug SHAP bar charts (PNG)
  subtype_stratified.csv      — B vs non-B AUROC per drug
  steiner_comparison.csv      — Comparison vs Steiner 2020
  mutation_counts.csv         — Major/minor counts per sequence
  epistasis_pairs.csv         — Co-occurring mutation pairs in resistant seqs
  task4_master.csv            — All results merged

  figures/ablation_figure.png           — Ablation study bar chart
  figures/ml_comparison_figure.png      — ML classifier AUROC + scatter
  figures/task4_summary_figure.png      — 5-panel summary figure
  figures/mutation_distribution.png     — Major vs minor distribution
""")

print("WHAT EACH OUTPUT MEANS FOR THE PAPER:")
print("""
  ablation_results.csv → Table 2: proves each ESM-2 feature adds value
  ml_results.csv       → Table 3: RF/SVM/XGB/MLP vs GNN comparison
  steiner_comparison   → Table 4: improvement over prior work
  shap_results.csv     → Supplement: feature importance analysis
  subtype_stratified   → Table 5: subtype generalisation (novel finding)
  epistasis_pairs.csv  → Table 6: mutation pairs driving resistance
                          (from GNN co-occurrence graph analysis)
""")

print("="*70)
print("UI WEBAPP CHECKLIST (for next phase):")
print("""
  Input:  raw amino acid sequence
  Output:
    1. Which enzyme (PR / RT / IN)         — from sequence length + anchors
    2. Which subtype (B/C/A/AE/AG)         — from trained subtype classifier
    3. Mutations present                   — extracted vs subtype-specific WT
    4. Major mutations                     — flagged with IAS-USA source
    5. Minor mutations                     — flagged with literature source
    6. Natural subtype polymorphisms       — flagged, NOT resistance
    7. Per-drug prediction: S / I / R      — from GNN model
    8. Three-tier label (susceptible /
       intermediate / resistant)           — with probability score
    9. Which mutation pairs together
       drive resistance to each drug       — from epistasis_pairs.csv
   10. Confidence level                    — from model probability
""")