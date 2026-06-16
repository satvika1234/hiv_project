"""
TASK 4 — FAST VERSION (Parts B to F only)
==========================================
Part A (Ablation) is already done and saved.
This script runs Parts B, C, D, E, F only.

SPEED CHANGES vs original:
  - 5-fold CV only (was 3x5=15) — 3x faster
  - RF: 100 trees (was 200) — 2x faster
  - XGB: 100 estimators (was 200) — 2x faster
  - SVM and MLP removed from Part B (RF + XGB only)
  - SHAP: 100 samples per drug (was 200)
  - n_jobs=-1 everywhere

Expected runtime: ~45-60 minutes on your laptop
"""

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from itertools import combinations
from collections import defaultdict

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, confusion_matrix,
                              matthews_corrcoef)
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("xgboost not found — pip install xgboost")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("shap not found — pip install shap")

# ─── Paths ─────────────────────────────────────────────────────────────────────
CURATED_DIR    = "./curated"
EMBEDDINGS_DIR = "./embeddings"
GNN_RESULTS    = "./gnn_results/gnn_results.csv"
OUTPUT_DIR     = "./task4_results"   # same as before — appends results

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "shap_plots"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "figures"), exist_ok=True)

print("="*70)
print("TASK 4 FAST — Parts B to F")
print("="*70)
print(f"Output: {os.path.abspath(OUTPUT_DIR)}")

# ─── Drug classes ──────────────────────────────────────────────────────────────
DRUG_CLASSES = {
    "PI":    ["FPV","ATV","IDV","LPV","NFV","SQV","TPV","DRV"],
    "NRTI":  ["3TC","ABC","AZT","D4T","DDI","TDF"],
    "NNRTI": ["EFV","NVP","ETR","RPV","DOR"],
    "INI":   ["RAL","EVG","DTG","BIC","CAB"],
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

STEINER_2020 = {
    "FPV":0.924,"ATV":0.948,"IDV":0.975,"LPV":0.962,
    "NFV":0.977,"SQV":0.943,"TPV":0.894,"DRV":0.895,
    "3TC":0.974,"ABC":0.890,"AZT":0.910,"D4T":0.832,
    "DDI":0.848,"TDF":0.868,
    "EFV":0.930,"NVP":0.966,"ETR":0.881,"RPV":0.750,
}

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

# ─── Load GNN results ──────────────────────────────────────────────────────────
gnn_df = None
if os.path.exists(GNN_RESULTS):
    gnn_df = pd.read_csv(GNN_RESULTS)
    print(f"GNN results: {len(gnn_df)} drugs")
else:
    print(f"WARNING: {GNN_RESULTS} not found")


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def classify_mut(name, ek):
    try:
        pos = int("".join(c for c in name[1:] if c.isdigit()))
    except:
        return "Accessory"
    if pos in MAJOR_DRMS.get(ek, set()): return "Major"
    if pos in MINOR_DRMS.get(ek, set()): return "Minor"
    return "Accessory"

def extract_muts(seq, consensus, ek):
    return [{"name":f"{r}{pos}{p}","pos":pos,"class":classify_mut(f"{r}{pos}{p}",ek)}
            for pos,(p,r) in enumerate(zip(seq,consensus),1)
            if p not in ("X","-",".") and r not in ("X","-",".") and p!=r]

def load_class(dc):
    df = pd.read_csv(os.path.join(CURATED_DIR,f"{dc}_curated.csv"),
                     low_memory=False).reset_index(drop=True)
    F1 = np.load(os.path.join(EMBEDDINGS_DIR,f"{dc}_F1.npy")).astype(np.float32)
    F2 = np.load(os.path.join(EMBEDDINGS_DIR,f"{dc}_F2.npy")).astype(np.float32)
    F3 = np.load(os.path.join(EMBEDDINGS_DIR,f"{dc}_F3.npy")).astype(np.float32)
    n  = min(len(df),len(F1))
    df = df.iloc[:n].reset_index(drop=True)
    F1,F2,F3 = F1[:n],F2[:n],F3[:n]
    seq_col = next((c for c in ("sequence","Sequence","aa_seq","seq")
                    if c in df.columns),None)
    ek   = ENZYME_KEY[dc]
    muts = [extract_muts(str(s),HXB2[dc],ek) for s in df[seq_col]]
    print(f"  {dc}: {n} seqs")
    return df, np.concatenate([F1,F2,F3],axis=1), muts

def load_labels(df, drug):
    lcol,ccol = f"{drug}_label",f"{drug}_conf"
    if lcol not in df.columns: return None,None,None
    mask = df[lcol].notna().values
    y    = df.loc[mask,lcol].values.astype(np.float32)
    conf = (df.loc[mask,ccol].values.astype(np.float32)
            if ccol in df.columns else np.ones(mask.sum(),dtype=np.float32))
    return mask,y,conf

def metrics(y_true, y_prob, t=0.5):
    if len(np.unique(y_true))<2:
        return {k:float("nan") for k in ["auroc","auprc","f1","mcc","sens","spec"]}
    yp = (y_prob>=t).astype(int)
    try: tn,fp,fn,tp = confusion_matrix(y_true,yp).ravel()
    except: tn=fp=fn=tp=0
    return {"auroc":roc_auc_score(y_true,y_prob),
            "auprc":average_precision_score(y_true,y_prob),
            "f1":   f1_score(y_true,yp,zero_division=0),
            "mcc":  matthews_corrcoef(y_true,yp),
            "sens": tp/max(tp+fn,1),
            "spec": tn/max(tn+fp,1)}

def agg(folds,k):
    v=[f[k] for f in folds if not np.isnan(f.get(k,float("nan")))]
    return float(np.mean(v)) if v else float("nan")

def run_5fold(X_hc, y_hc, X_drug, y_bin, conf, hc_pos, int_pos, build_fn):
    """Fast 5-fold CV — single repeat."""
    skf   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for tr,te in skf.split(X_hc,y_hc):
        hc_tr = hc_pos[tr]; hc_te = hc_pos[te]
        tr_pos = np.concatenate([hc_tr,int_pos])
        X_tr = X_drug[tr_pos]; y_tr = y_bin[tr_pos]; c_tr = conf[tr_pos]
        X_te = X_drug[hc_te]; y_te = y_bin[hc_te]
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr); X_te = sc.transform(X_te)
        npos = int((y_tr[conf[tr_pos]==1.]==1).sum())
        nneg = int((y_tr[conf[tr_pos]==1.]==0).sum())
        pw   = nneg/max(npos,1)
        m    = build_fn(pw)
        try:    m.fit(X_tr,y_tr,sample_weight=c_tr)
        except: m.fit(X_tr,y_tr)
        if len(np.unique(y_te))<2: continue
        prob = (m.predict_proba(X_te)[:,1]
                if hasattr(m,"predict_proba") else m.decision_function(X_te))
        folds.append(metrics(y_te,prob))
    return folds


# ══════════════════════════════════════════════════════════════════════════════
# PART B — ML CLASSIFIERS (RF + XGB only, 5-fold)
# ══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*70)
print("PART B: ML CLASSIFIERS (RF + XGB, 5-fold)")
print("="*70)

ml_rows   = []
shap_data = {}

for dc, drugs in DRUG_CLASSES.items():
    print(f"\n  {dc}")
    df, emb, muts_all = load_class(dc)

    for drug in drugs:
        mask,y_bin,conf = load_labels(df,drug)
        if mask is None: continue
        hc  = (conf==1.0)
        nR  = int((y_bin[hc]==1).sum())
        nS  = int((y_bin[hc]==0).sum())
        if nR<5 or nS<5: continue

        hc_pos  = np.where(hc)[0]
        int_pos = np.where(~hc)[0]
        X       = emb[mask]
        X_hc    = X[hc_pos]
        y_hc    = y_bin[hc]

        row = {"drug_class":dc,"drug":drug,"n_hc_R":nR,"n_hc_S":nS}

        # Random Forest
        folds = run_5fold(X_hc,y_hc,X,y_bin,conf,hc_pos,int_pos,
            lambda pw: RandomForestClassifier(
                n_estimators=100,class_weight={0:1.,1:pw},
                random_state=42,n_jobs=-1))
        for k in ["auroc","auprc","f1","mcc","sens","spec"]:
            row[f"RF_{k}"] = round(agg(folds,k),4)

        # Train final RF for SHAP
        sc2  = StandardScaler()
        Xs   = sc2.fit_transform(X[hc_pos])
        pw2  = nS/max(nR,1)
        rfsh = RandomForestClassifier(n_estimators=100,
               class_weight={0:1.,1:pw2},random_state=42,n_jobs=-1)
        rfsh.fit(Xs,y_bin[hc])
        shap_data[(dc,drug)] = (rfsh,Xs,y_bin[hc])

        # XGBoost
        if HAS_XGB:
            folds = run_5fold(X_hc,y_hc,X,y_bin,conf,hc_pos,int_pos,
                lambda pw: XGBClassifier(
                    n_estimators=100,max_depth=5,learning_rate=0.1,
                    scale_pos_weight=pw,random_state=42,n_jobs=-1,
                    eval_metric="logloss",verbosity=0))
            for k in ["auroc","auprc","f1","mcc","sens","spec"]:
                row[f"XGB_{k}"] = round(agg(folds,k),4)

        ml_rows.append(row)
        clf_str = [f"RF={row['RF_auroc']:.4f}"]
        if HAS_XGB: clf_str.append(f"XGB={row.get('XGB_auroc',float('nan')):.4f}")
        print(f"    {drug:5s}: {'  '.join(clf_str)}")

df_ml = pd.DataFrame(ml_rows)
df_ml.to_csv(os.path.join(OUTPUT_DIR,"ml_results.csv"),index=False)
print(f"\nML results: {len(df_ml)} drugs saved")
for c in (["RF","XGB"] if HAS_XGB else ["RF"]):
    v = df_ml[f"{c}_auroc"].dropna()
    print(f"  Mean {c} AUROC: {v.mean():.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# PART C — SHAP (100 samples, fast)
# ══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*70)
print("PART C: SHAP EXPLAINABILITY")
print("="*70)

shap_rows = []

if not HAS_SHAP:
    print("shap not installed — skipping")
else:
    for (dc,drug),(model,X_data,y_data) in shap_data.items():
        try:
            print(f"  {dc}/{drug}...",end=" ",flush=True)
            exp  = shap.TreeExplainer(model)
            n    = min(100,len(X_data))
            idx  = np.random.default_rng(42).choice(len(X_data),n,replace=False)
            sv   = exp.shap_values(X_data[idx])
            sv   = sv[1] if isinstance(sv,list) else sv
            ma   = np.abs(sv).mean(axis=0)

            f1i  = float(ma[:1280].mean())
            f2i  = float(ma[1280:2560].mean())
            f3i  = float(ma[2560:].mean())
            tot  = f1i+f2i+f3i+1e-12
            pct  = [f1i/tot*100,f2i/tot*100,f3i/tot*100]

            print(f"F1={pct[0]:.1f}% F2={pct[1]:.1f}% F3={pct[2]:.1f}%")

            top20 = np.argsort(ma)[-20:][::-1]
            def dn(d): return f"F1_d{d}" if d<1280 else (f"F2_d{d-1280}" if d<2560 else f"F3_d{d-2560}")

            for rank,(d,v) in enumerate(zip(top20,ma[top20])):
                shap_rows.append({
                    "drug_class":dc,"drug":drug,"rank":rank+1,
                    "dim":int(d),"feature":dn(d),
                    "block":"F1" if d<1280 else("F2" if d<2560 else "F3"),
                    "mean_abs_shap":float(v),
                    "pct_F1":round(pct[0],2),
                    "pct_F2":round(pct[1],2),
                    "pct_F3":round(pct[2],2),
                })

            # Quick SHAP figure
            fig,axes = plt.subplots(1,2,figsize=(12,4))
            fig.suptitle(f"SHAP — {drug} ({dc})",fontsize=12,fontweight="bold")
            axes[0].bar(["F1","F2","F3"],pct,
                        color=["#4C72B0","#DD8452","#55A868"],
                        edgecolor="white",width=0.5)
            axes[0].set_ylim(0,110)
            axes[0].set_ylabel("% SHAP")
            axes[0].set_title("Feature Block")
            for i,v2 in enumerate(pct): axes[0].text(i,v2+1,f"{v2:.1f}%",ha="center")
            axes[0].spines[["top","right"]].set_visible(False)

            n_p   = min(20,len(top20))
            fcols = ["#4C72B0" if d<1280 else("#DD8452" if d<2560 else "#55A868")
                     for d in top20[:n_p]]
            axes[1].barh(range(n_p),ma[top20[:n_p]][::-1],
                         color=fcols[::-1],edgecolor="white")
            axes[1].set_yticks(range(n_p))
            axes[1].set_yticklabels([dn(d) for d in top20[:n_p]][::-1],fontsize=7)
            axes[1].set_xlabel("Mean |SHAP|")
            axes[1].set_title("Top 20 Dimensions")
            axes[1].spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            fig.savefig(os.path.join(OUTPUT_DIR,"shap_plots",
                        f"{dc}_{drug}_shap.png"),dpi=100,bbox_inches="tight")
            plt.close(fig)

        except Exception as e:
            print(f"FAILED: {e}")

df_shap = pd.DataFrame(shap_rows)
df_shap.to_csv(os.path.join(OUTPUT_DIR,"shap_results.csv"),index=False)
print(f"\nSHAP: {len(df_shap)} rows saved")


# ══════════════════════════════════════════════════════════════════════════════
# PART D — SUBTYPE EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*70)
print("PART D: SUBTYPE-STRATIFIED EVALUATION")
print("="*70)

sub_rows = []

for dc, drugs in DRUG_CLASSES.items():
    df, emb, muts_all = load_class(dc)
    if "Subtype" not in df.columns: continue

    for drug in drugs:
        mask,y_bin,conf = load_labels(df,drug)
        if mask is None: continue
        hc      = (conf==1.0)
        subs    = df["Subtype"].values[mask]
        b_mask  = (subs=="B")&hc
        nb_mask = (subs!="B")&hc
        nBR = int((y_bin[b_mask]==1).sum())
        nBS = int((y_bin[b_mask]==0).sum())
        nnR = int((y_bin[nb_mask]==1).sum())
        nnS = int((y_bin[nb_mask]==0).sum())
        if nBR<10 or nnR<3: continue

        X     = emb[mask]
        sc    = StandardScaler()
        Xb    = sc.fit_transform(X[b_mask]);  yb = y_bin[b_mask]
        Xnb   = sc.transform(X[nb_mask]);     ynb= y_bin[nb_mask]
        pw    = nBS/max(nBR,1)

        rf = RandomForestClassifier(n_estimators=100,
             class_weight={0:1.,1:pw},random_state=42,n_jobs=-1)
        rf.fit(Xb,yb)

        auroc_nb = float("nan")
        if len(np.unique(ynb))>1:
            auroc_nb = roc_auc_score(ynb,rf.predict_proba(Xnb)[:,1])

        # Within-B 3-fold
        skf = StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
        ba  = []
        for tr,te in skf.split(Xb,yb):
            if len(np.unique(yb[te]))<2: continue
            rf2 = RandomForestClassifier(n_estimators=100,
                  class_weight={0:1.,1:pw},random_state=42,n_jobs=-1)
            rf2.fit(Xb[tr],yb[tr])
            ba.append(roc_auc_score(yb[te],rf2.predict_proba(Xb[te])[:,1]))

        auroc_b = float(np.mean(ba)) if ba else float("nan")
        gap     = auroc_nb-auroc_b if not np.isnan(auroc_nb) else float("nan")

        sub_rows.append({
            "drug_class":dc,"drug":drug,
            "n_B_S":nBS,"n_B_R":nBR,"n_nonB_S":nnS,"n_nonB_R":nnR,
            "auroc_B":  round(auroc_b,4),
            "auroc_nonB":round(auroc_nb,4) if not np.isnan(auroc_nb) else float("nan"),
            "gap":round(gap,4) if not np.isnan(gap) else float("nan"),
        })
        print(f"  {drug:5s}: B={auroc_b:.4f}  nonB={auroc_nb:.4f}  "
              f"gap={gap:+.4f}  [B:S={nBS}R={nBR} nonB:S={nnS}R={nnR}]")

df_sub = pd.DataFrame(sub_rows)
df_sub.to_csv(os.path.join(OUTPUT_DIR,"subtype_stratified.csv"),index=False)
print(f"\nSubtype: {len(df_sub)} drugs saved")
if len(df_sub):
    v = df_sub.dropna(subset=["auroc_nonB"])
    print(f"Mean B AUROC:    {df_sub['auroc_B'].mean():.4f}")
    print(f"Mean nonB AUROC: {v['auroc_nonB'].mean():.4f}")
    print(f"Mean gap:        {v['gap'].mean():+.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# PART E — COMPARISON VS STEINER 2020
# ══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*70)
print("PART E: COMPARISON VS STEINER 2020")
print("="*70)

comp_rows = []
for _,r in df_ml.iterrows():
    drug  = r["drug"]
    st    = STEINER_2020.get(drug,float("nan"))
    rf_a  = r.get("RF_auroc",float("nan"))
    xgb_a = r.get("XGB_auroc",float("nan")) if HAS_XGB else float("nan")
    best_a= max([x for x in [rf_a,xgb_a] if not np.isnan(x)],
                default=float("nan"))
    gnn_a = float("nan")
    if gnn_df is not None:
        m = gnn_df[(gnn_df["drug"]==drug)&(gnn_df["drug_class"]==r["drug_class"])]
        if len(m): gnn_a = float(m["mean_auroc"].iloc[0])

    def imp(x): return round(x-st,4) if not (np.isnan(x) or np.isnan(st)) else float("nan")

    comp_rows.append({
        "drug_class":r["drug_class"],"drug":drug,
        "Steiner_2020":st,
        "RF_AUROC":round(rf_a,4),"XGB_AUROC":round(xgb_a,4) if not np.isnan(xgb_a) else float("nan"),
        "GNN_AUROC":round(gnn_a,4) if not np.isnan(gnn_a) else float("nan"),
        "Imp_ML":imp(best_a),"Imp_GNN":imp(gnn_a),
    })

df_comp = pd.DataFrame(comp_rows)
df_comp.to_csv(os.path.join(OUTPUT_DIR,"steiner_comparison.csv"),index=False)

def fmt(x,plus=False):
    if np.isnan(x): return "  N/A "
    return (f"+{x:.4f}" if plus and x>0 else f"{x:.4f}")

print(f"{'Drug':5s} {'Class':5s} {'Steiner':>8s} {'RF':>7s} "
      f"{'XGB':>7s} {'GNN':>7s} {'ImpGNN':>8s}")
print("-"*56)
for _,r in df_comp.iterrows():
    print(f"{r['drug']:5s} {r['drug_class']:5s} "
          f"{fmt(r['Steiner_2020']):>8s} "
          f"{fmt(r['RF_AUROC']):>7s} "
          f"{fmt(r['XGB_AUROC']):>7s} "
          f"{fmt(r['GNN_AUROC']):>7s} "
          f"{fmt(r['Imp_GNN'],True):>8s}")

v = df_comp.dropna(subset=["Steiner_2020","Imp_GNN"])
if len(v):
    print(f"\nMean GNN improvement: +{v['Imp_GNN'].mean():.4f} ({len(v)} drugs)")


# ══════════════════════════════════════════════════════════════════════════════
# PART F — MUTATION ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*70)
print("PART F: MUTATION CLASSIFICATION + EPISTASIS")
print("="*70)

mut_rows = []
epi_rows = []

for dc, drugs in DRUG_CLASSES.items():
    df, emb, muts_all = load_class(dc)

    for i,ms in enumerate(muts_all):
        mut_rows.append({
            "drug_class":dc,"seq_idx":i,
            "n_major":sum(1 for m in ms if m["class"]=="Major"),
            "n_minor":sum(1 for m in ms if m["class"]=="Minor"),
            "n_accessory":sum(1 for m in ms if m["class"]=="Accessory"),
            "n_total":len(ms),
        })

    for drug in drugs:
        mask,y_bin,conf = load_labels(df,drug)
        if mask is None: continue
        hc = (conf==1.0)
        hc_idx = np.where(hc)[0]
        y_hc   = y_bin[hc]
        mask_idx = np.where(mask)[0]

        res_global = [mask_idx[i] for i in hc_idx if y_hc[list(hc_idx).index(i)]==1
                      if i in list(hc_idx)]
        # Simpler:
        res_global = [mask_idx[hc_idx[i]] for i,v in enumerate(y_hc) if v==1]

        pair_freq = defaultdict(int)
        for gi in res_global:
            major = [m["name"] for m in muts_all[gi] if m["class"]=="Major"]
            for a,b in combinations(sorted(major),2):
                pair_freq[(a,b)] += 1

        top_pairs = sorted(pair_freq.items(),key=lambda x:-x[1])[:10]
        nR = len(res_global)

        for pair,count in top_pairs:
            epi_rows.append({
                "drug_class":dc,"drug":drug,
                "mutation_A":pair[0],"mutation_B":pair[1],
                "co_occur_count":count,
                "co_occur_freq":round(count/max(nR,1),4),
                "n_resistant_seqs":nR,
            })

        if top_pairs and nR > 0:
            print(f"  {drug:5s}: top pair "
                  f"{top_pairs[0][0][0]}+{top_pairs[0][0][1]} "
                  f"({top_pairs[0][1]}/{nR} res seqs)")

df_mut = pd.DataFrame(mut_rows)
df_epi = pd.DataFrame(epi_rows)
df_mut.to_csv(os.path.join(OUTPUT_DIR,"mutation_counts.csv"),index=False)
df_epi.to_csv(os.path.join(OUTPUT_DIR,"epistasis_pairs.csv"),index=False)
print(f"\nMutation counts: {len(df_mut)} rows")
print(f"Epistasis pairs: {len(df_epi)} rows")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════════

print("\n"+"="*70)
print("GENERATING FIGURES")
print("="*70)

cc = {"PI":"#4C72B0","NRTI":"#DD8452","NNRTI":"#55A868","INI":"#C44E52"}

# Load ablation results (already done in Part A)
abl_path = os.path.join(OUTPUT_DIR,"ablation_results.csv")
df_abl   = pd.read_csv(abl_path) if os.path.exists(abl_path) else pd.DataFrame()

# ── Figure 1: 5-panel summary ─────────────────────────────────────────────────
fig = plt.figure(figsize=(22,20))
fig.patch.set_facecolor("white")
gs  = gridspec.GridSpec(3,2,figure=fig,hspace=0.48,wspace=0.35)
cls_order = ["PI","NRTI","NNRTI","INI"]
x3 = np.arange(4)

# A: Ablation (mean per class) — from saved ablation_results.csv
ax = fig.add_subplot(gs[0,:])
if len(df_abl):
    cfgs   = ["C1_binary","C2_F1","C3_F1_F2","C4_F1_F2_F3","C5_GNN"]
    cnames = ["C1 Binary","C2 F1","C3 F1+F2","C4 Full ESM-2","C5 GNN"]
    ccols2 = ["#c6dbef","#9ecae1","#6baed6","#2171b5","#08306b"]
    w3     = 0.15
    for ki,(cfg,nm,col) in enumerate(zip(cfgs,cnames,ccols2)):
        key  = f"{cfg}_auroc"
        if key not in df_abl.columns: continue
        means = [df_abl[df_abl["drug_class"]==c][key].mean()
                 for c in cls_order]
        ax.bar(x3+(ki-2)*w3,means,w3,color=col,label=nm,
               edgecolor="white",lw=0.5)
ax.set_xticks(x3); ax.set_xticklabels(cls_order,fontsize=12)
ax.set_ylabel("Mean AUROC",fontsize=11); ax.set_ylim(0.6,1.05)
ax.set_title("A  Ablation Study — Mean AUROC per Drug Class",
             fontsize=12,fontweight="bold",loc="left")
ax.legend(fontsize=9,ncol=5)
ax.spines[["top","right"]].set_visible(False)

# B: RF vs XGB per class
ax = fig.add_subplot(gs[1,0])
clfs   = ["RF","XGB"] if HAS_XGB else ["RF"]
colors = ["#4C72B0","#DD8452"]
w4     = 0.25
for ki,(clf,col) in enumerate(zip(clfs,colors)):
    key   = f"{clf}_auroc"
    if key not in df_ml.columns: continue
    means = [df_ml[df_ml["drug_class"]==c][key].mean() for c in cls_order]
    ax.bar(x3+(ki-0.5)*w4,means,w4,color=col,label=clf,edgecolor="white")
ax.set_xticks(x3); ax.set_xticklabels(cls_order,fontsize=11)
ax.set_ylabel("Mean AUROC",fontsize=11); ax.set_ylim(0.6,1.05)
ax.set_title("B  ML Classifiers — Mean AUROC",
             fontsize=12,fontweight="bold",loc="left")
ax.legend(fontsize=10); ax.spines[["top","right"]].set_visible(False)

# C: SHAP feature block
ax = fig.add_subplot(gs[1,1])
if len(df_shap):
    shp = (df_shap.groupby("drug")[["pct_F1","pct_F2","pct_F3"]]
           .mean().reset_index())
    xs4 = np.arange(len(shp)); bot = np.zeros(len(shp))
    for col,lbl,c in zip(["pct_F1","pct_F2","pct_F3"],
                          ["F1 Global","F2 Mutant","F3 Delta"],
                          ["#4C72B0","#DD8452","#55A868"]):
        ax.bar(xs4,shp[col],bottom=bot,color=c,label=lbl,
               edgecolor="white",lw=0.3)
        bot += shp[col].values
    ax.set_xticks(xs4)
    ax.set_xticklabels(shp["drug"].values,rotation=45,ha="right",fontsize=8)
    ax.set_ylabel("% SHAP"); ax.set_ylim(0,110)
    ax.set_title("C  SHAP Feature Contribution per Drug",
                 fontsize=12,fontweight="bold",loc="left")
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

# D: Subtype
ax = fig.add_subplot(gs[2,0])
if len(df_sub):
    xs5 = np.arange(len(df_sub))
    ax.bar(xs5-0.2,df_sub["auroc_B"],0.35,
           label="Subtype B",color="#4C72B0",edgecolor="white")
    ax.bar(xs5+0.2,df_sub["auroc_nonB"],0.35,
           label="Non-B",color="#DD8452",edgecolor="white",alpha=0.85)
    ax.set_xticks(xs5)
    ax.set_xticklabels(df_sub["drug"].values,rotation=45,ha="right",fontsize=9)
    ax.set_ylabel("AUROC"); ax.set_ylim(0.5,1.05)
    ax.set_title("D  Subtype-Stratified Evaluation",
                 fontsize=12,fontweight="bold",loc="left")
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

# E: Improvement vs Steiner
ax = fig.add_subplot(gs[2,1])
cv = df_comp.dropna(subset=["Imp_GNN"])
if len(cv):
    xe   = np.arange(len(cv))
    cols = ["#2ca02c" if v>=0 else "#d62728" for v in cv["Imp_GNN"]]
    ax.bar(xe,cv["Imp_GNN"],color=cols,edgecolor="white",lw=0.5)
    ax.axhline(0,color="black",lw=0.8)
    ax.set_xticks(xe)
    ax.set_xticklabels(cv["drug"].values,rotation=45,ha="right",fontsize=9)
    ax.set_ylabel("AUROC improvement")
    ax.set_title("E  GNN vs Steiner 2020\n(green=improvement, red=worse)",
                 fontsize=12,fontweight="bold",loc="left")
    ax.spines[["top","right"]].set_visible(False)

plt.suptitle("Task 4 Summary — ESM-2+GNN HIV Drug Resistance",
             fontsize=14,fontweight="bold",y=1.002)
fig.savefig(os.path.join(OUTPUT_DIR,"figures","task4_summary_figure.png"),
            dpi=150,bbox_inches="tight",facecolor="white")
plt.close(fig)
print("  Summary figure saved")

# ── Figure 2: Ablation bar chart (all drugs) ──────────────────────────────────
if len(df_abl):
    fig,ax = plt.subplots(figsize=(18,6))
    fig.patch.set_facecolor("white")
    cfgs2  = ["C1_binary","C2_F1","C3_F1_F2","C4_F1_F2_F3","C5_GNN"]
    cnames2= ["C1 Binary (Steiner 2020)","C2 F1","C3 F1+F2",
               "C4 F1+F2+F3 (Full ESM-2)","C5 GNN (Ours)"]
    ccols3 = ["#c6dbef","#9ecae1","#6baed6","#2171b5","#08306b"]
    x6 = np.arange(len(df_abl)); w6 = 0.15
    for ki,(cfg,nm,col) in enumerate(zip(cfgs2,cnames2,ccols3)):
        key = f"{cfg}_auroc"
        if key not in df_abl.columns: continue
        ax.bar(x6+(ki-2)*w6,df_abl[key].fillna(0),w6,color=col,
               label=nm,edgecolor="white",lw=0.5)
    ax.set_xticks(x6)
    ax.set_xticklabels(df_abl["drug"].values,rotation=45,ha="right",fontsize=9)
    ax.set_ylabel("AUROC",fontsize=11); ax.set_ylim(0.5,1.05)
    ax.set_title("Ablation Study — All 24 Drugs",
                 fontsize=13,fontweight="bold",loc="left")
    ax.legend(fontsize=9,ncol=5)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR,"figures","ablation_figure.png"),
                dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    print("  Ablation figure saved")

# ── Figure 3: Mutation distribution ──────────────────────────────────────────
fig,axes = plt.subplots(1,4,figsize=(20,5))
fig.patch.set_facecolor("white")
for ax,dc in zip(axes,["PI","NRTI","NNRTI","INI"]):
    sub = df_mut[df_mut["drug_class"]==dc]
    if len(sub)==0: continue
    ax.hist(sub["n_major"],bins=15,color="#4C72B0",alpha=0.7,
            label="Major",edgecolor="white")
    ax.hist(sub["n_minor"],bins=15,color="#DD8452",alpha=0.7,
            label="Minor",edgecolor="white")
    ax.set_title(dc,fontsize=12,fontweight="bold")
    ax.set_xlabel("Mutations per sequence")
    ax.set_ylabel("Count")
    ax.legend(fontsize=9)
    ax.spines[["top","right"]].set_visible(False)
plt.suptitle("Major vs Minor DRM Distribution",fontsize=13,fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR,"figures","mutation_distribution.png"),
            dpi=150,bbox_inches="tight",facecolor="white")
plt.close(fig)
print("  Mutation distribution figure saved")


# ── Master CSV ────────────────────────────────────────────────────────────────
master = df_ml.copy()
if len(df_abl):
    abl_keep = (["drug_class","drug"] +
                [c for c in df_abl.columns if c.endswith("_auroc")])
    master = master.merge(df_abl[[c for c in abl_keep if c in df_abl.columns]],
                          on=["drug_class","drug"],how="left")
if len(df_comp):
    master = master.merge(
        df_comp[["drug_class","drug","Steiner_2020","Imp_GNN"]],
        on=["drug_class","drug"],how="left")
master.to_csv(os.path.join(OUTPUT_DIR,"task4_master.csv"),index=False)


print("\n"+"="*70)
print("TASK 4 COMPLETE")
print("="*70)
print(f"\nAll outputs: {os.path.abspath(OUTPUT_DIR)}/")
print("""
  ablation_results.csv      — already done (Part A from earlier run)
  ml_results.csv            — RF + XGB per drug
  shap_results.csv          — SHAP importance
  shap_plots/               — per-drug SHAP charts
  subtype_stratified.csv    — B vs non-B
  steiner_comparison.csv    — vs Steiner 2020
  mutation_counts.csv       — major/minor per sequence
  epistasis_pairs.csv       — co-occurring mutation pairs
  task4_master.csv          — everything merged
  figures/task4_summary_figure.png
  figures/ablation_figure.png
  figures/mutation_distribution.png
""")