"""
TASK 3 — HIV Drug Resistance Prediction (FINAL v3)
Hybrid ESM-2 + Mutation Co-occurrence GNN

ALL 24 DRUGS INCLUDED. No drug is skipped.
Adaptive CV per drug based on resistant sample count:
  R >= 100  :  3x5 = 15 folds
  R  30-99  :  3x3 =  9 folds
  R   5-29  :  1x3 =  3 folds  (flagged as limited)
  R    < 5  :  train-on-all / eval-on-all-HC (flagged as train_eval)
               NOTE: optimistic — excluded from cross-class mean AUROC

Changes vs v2 (all methodological fixes, nothing else changed):
  RED-1  Early stopping now uses a held-out val split (15% of training
         fold), never the test fold.
  RED-2  optimal_threshold() is called on val predictions; the chosen
         threshold is then applied to the test set.  Spec@opt is now a
         genuine out-of-sample estimate.
  RED-3  Mutation graph is rebuilt per fold using only training-fold
         sequences → node features no longer leak test embeddings.
  YLW-1  pos_weight computed from actual training fold class counts
         (after val split), not global counts.
  YLW-2  Weight-decay excluded from bias and LayerNorm parameters via
         separate param groups.
  YLW-3  Graph pooling upgraded from mean to learned attention over
         present mutation nodes.
  YLW-4  train_eval drugs excluded from per-class mean AUROC in
         Cell 10 summary (still printed individually).

Kaggle setup:
  1. Settings > Accelerator > GPU T4 x1
  2. Add dataset: hiv-curated     (PI_curated.csv etc.)
  3. Add dataset: hiv-embeddings  (PI_F1.npy, PI_F2.npy, PI_F3.npy)
  4. Run all cells
"""

# ============================================================
# CELL 1 - Environment
# ============================================================
print("="*70)
print("CELL 1: ENVIRONMENT")
print("="*70)

import subprocess, sys, os, json, warnings
warnings.filterwarnings("ignore")
import torch

print(f"PyTorch: {torch.__version__}")
_use_gpu = False
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    print(f"GPU: {name} (sm_{major}{minor})")
    if major >= 7:
        try:
            torch.zeros(1).cuda() + torch.zeros(1).cuda()
            _use_gpu = True
            print("GPU: OK")
        except:
            print("GPU kernel failed, using CPU")
    else:
        print(f"GPU sm_{major}{minor} < sm_70, using CPU")
else:
    print("No GPU, using CPU")

DEVICE = "cuda" if _use_gpu else "cpu"
print(f"Device: {DEVICE.upper()}")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch-geometric"])
print("PyG installed")


# ============================================================
# CELL 2 - Imports and config
# ============================================================
print("\n" + "="*70)
print("CELL 2: IMPORTS AND CONFIG")
print("="*70)

import numpy as np
import pandas as pd
from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from sklearn.model_selection import (StratifiedKFold, RepeatedStratifiedKFold,
                                     train_test_split)
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, confusion_matrix)

def _find(fname):
    for root, _, files in os.walk("/kaggle/input"):
        if fname in files:
            return root
    return None

CURATED_DIR    = _find("PI_curated.csv")
EMBEDDINGS_DIR = _find("PI_F1.npy")
OUTPUT_DIR     = "/kaggle/working/gnn_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

if not CURATED_DIR:
    raise FileNotFoundError("PI_curated.csv not found. Add hiv-curated dataset.")
if not EMBEDDINGS_DIR:
    raise FileNotFoundError("PI_F1.npy not found. Add hiv-embeddings dataset.")

print(f"CSV:    {CURATED_DIR}")
print(f"EMB:    {EMBEDDINGS_DIR}")
print(f"OUT:    {OUTPUT_DIR}")
print(f"Device: {DEVICE.upper()}")

# Hyperparameters
BATCH_SIZE             = 64
GNN_HIDDEN             = 256
GNN_LAYERS             = 3
LEARNING_RATE          = 1e-3
WEIGHT_DECAY           = 1e-5
EPOCHS                 = 100
PATIENCE               = 15
ALPHA_FOCAL            = 0.25
GAMMA_FOCAL            = 2.0
COOCCURRENCE_THRESHOLD = 0.05
# Fixed val split from curated JSON; inner val only if splits missing
VAL_FRACTION           = 0.15

# Subtype B training scope (B-like subtypes per SUBTYPE_ALIAS in pre.py)
B_LIKE_SUBTYPES = frozenset({"B", "H", "J", "B + G"})

def is_subtype_b(subtype):
    return str(subtype).strip() in B_LIKE_SUBTYPES

def load_class_splits(drug_class):
    path = os.path.join(CURATED_DIR, f"{drug_class}_splits.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}

def filter_b_indices(indices, subtypes_masked):
    return np.array(
        [i for i in indices if is_subtype_b(subtypes_masked[i])],
        dtype=np.int64,
    )

# ALL 24 drugs - nothing excluded
DRUG_CLASSES = {
    "PI":    ["FPV", "ATV", "IDV", "LPV", "NFV", "SQV", "TPV", "DRV"],
    "NRTI":  ["3TC", "ABC", "AZT", "D4T", "DDI", "TDF"],
    "NNRTI": ["EFV", "NVP", "ETR", "RPV", "DOR"],
    "INI":   ["RAL", "EVG", "DTG", "BIC", "CAB"],
}

def get_cv_config(n_hc_R):
    """Adaptive CV based on resistant sample count."""
    if n_hc_R >= 100: return 5, 3, "3x5=15"
    elif n_hc_R >= 30: return 3, 3, "3x3=9"
    elif n_hc_R >= 5:  return 3, 1, "1x3=3 [limited]"
    else:               return 0, 0, "train_eval"

print(f"\nAll 24 drugs included. Adaptive CV based on R count.")
print(f"R>=100: 3x5=15 folds | R>=30: 3x3=9 | R>=5: 1x3=3 | R<5: train_eval")


# ============================================================
# CELL 3 - Reference sequences
# ============================================================
print("\n" + "="*70)
print("CELL 3: HXB2 REFERENCES")
print("="*70)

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
    )[:560].ljust(560, "X"),
    "INI": (
        "FLDGIDKAQEEHEKYHSNWRAMASDFNLPPVVAKEIVASCDKCQLKGEAMHGQVDCSPGIWQL"
        "DCTHLEGKVIIVAVHVASGYIEAEVIPAETGQETAYFLLKLAGRWPVKTIHTDNGSNFTSTTVK"
        "AACWWAGIKQEFGIPYNPQSQGVVESMNKELKKIIGQVRDQAEHLKTAVQMAVFIHNFKRKGGI"
        "GGYSAGERIVDIIATDIQTKELQKQITKIQNFRVYYRDSRDPLWKGPAKLLWKGEGAVVIQDNS"
        "DIKVVPRRKAKIIRDYGKQMAGDDCVASRQDED"
    )[:288].ljust(288, "X"),
}
HXB2["NNRTI"] = HXB2["NRTI"]

def extract_mutations(seq, consensus):
    muts = []
    for pos, (p, r) in enumerate(zip(seq, consensus), 1):
        if p not in ("X","-",".") and r not in ("X","-",".") and p != r:
            muts.append(f"{r}{pos}{p}")
    return muts

print("PR=99aa  RT=560aa  IN=288aa")


# ============================================================
# CELL 4 - Data loading
# ============================================================
print("\n" + "="*70)
print("CELL 4: DATA LOADING")
print("="*70)

def load_class_data(drug_class):
    df = pd.read_csv(
        os.path.join(CURATED_DIR, f"{drug_class}_curated.csv"),
        low_memory=False).reset_index(drop=True)

    parts = [np.load(os.path.join(EMBEDDINGS_DIR, f"{drug_class}_{t}.npy")
                     ).astype(np.float32) for t in ("F1","F2","F3")]
    emb = np.concatenate(parts, axis=1)

    n = min(len(df), len(emb))
    df, emb = df.iloc[:n].reset_index(drop=True), emb[:n]

    seq_col = next((c for c in ("sequence","Sequence","aa_seq","seq")
                    if c in df.columns), None)
    if seq_col is None:
        raise ValueError(f"No sequence column in {drug_class}_curated.csv")

    muts = [extract_mutations(str(s), HXB2[drug_class]) for s in df[seq_col]]
    print(f"  {drug_class}: {len(df)} seqs  emb={emb.shape}")
    return df, emb, muts


def load_drug_labels(df, drug):
    lcol, ccol = f"{drug}_label", f"{drug}_conf"
    if lcol not in df.columns:
        return None, None, None, None

    mask = df[lcol].notna().values
    y    = df.loc[mask, lcol].values.astype(np.float32)
    conf = (df.loc[mask, ccol].values.astype(np.float32)
            if ccol in df.columns else np.ones(mask.sum(), dtype=np.float32))
    tier = np.where(y==0, 'S', np.where(conf==0.5, 'I', 'R'))

    n_S = int((tier=='S').sum())
    n_I = int((tier=='I').sum())
    n_R = int((tier=='R').sum())
    hc  = conf == 1.0
    print(f"    {drug:5s}  S={n_S:4d}  I={n_I:4d}  R={n_R:4d}  "
          f"HC-S={int((y[hc]==0).sum())}  HC-R={int((y[hc]==1).sum())}")
    return mask, y, conf, tier

print("Functions defined.")


# ============================================================
# CELL 5 - Mutation graph
# ============================================================
print("\n" + "="*70)
print("CELL 5: MUTATION GRAPH")
print("="*70)

def build_mutation_graph(muts_list, emb, thresh=COOCCURRENCE_THRESHOLD):
    """
    Build co-occurrence graph from a list of mutation sets and their
    corresponding embeddings.  Called once globally (for train_eval path)
    and once per fold (for standard CV path) so node features never
    include test-fold sequences.
    """
    all_m = sorted({m for ms in muts_list for m in ms})
    n_m   = len(all_m)
    if n_m < 2: return None, None, None

    m2i  = {m:i for i,m in enumerate(all_m)}
    d    = emb.shape[1]
    nsum = np.zeros((n_m, d), dtype=np.float64)
    ncnt = np.zeros(n_m, dtype=np.int64)
    for e, ms in zip(emb, muts_list):
        for m in ms:
            nsum[m2i[m]] += e
            ncnt[m2i[m]] += 1
    nfeat = (nsum / ncnt[:,None].clip(min=1)).astype(np.float32)

    n_seq = len(muts_list)
    msets = [set(ms) for ms in muts_list]
    edges, weights = [], []
    for i,j in combinations(range(n_m), 2):
        mi,mj = all_m[i], all_m[j]
        sc    = sum(1 for s in msets if mi in s and mj in s) / n_seq
        if sc >= thresh:
            edges   += [[i,j],[j,i]]
            weights += [sc, sc]

    if not edges:
        edges   = [[i,i] for i in range(n_m)]
        weights = [1.0]*n_m

    g = Data(
        x          = torch.tensor(nfeat, dtype=torch.float32),
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous(),
        edge_attr  = torch.tensor(weights, dtype=torch.float32).unsqueeze(1),
        num_nodes  = n_m,
    )
    return g, m2i, all_m


def build_indicator(muts_list, m2i, n_m):
    """Binary indicator matrix [n_seqs, n_mut_nodes].
    Mutations absent from m2i (i.e. unseen in training) are silently ignored —
    the test sequence simply gets a zero for that node."""
    arr = np.zeros((len(muts_list), n_m), dtype=np.float32)
    for i,ms in enumerate(muts_list):
        for m in ms:
            if m in m2i: arr[i, m2i[m]] = 1.0
    return torch.tensor(arr, dtype=torch.float32)

print("Graph functions defined.")


# ============================================================
# CELL 6 - Model
# ============================================================
print("\n" + "="*70)
print("CELL 6: HYBRID GNN MODEL")
print("="*70)

class HybridGNN(nn.Module):
    """
    Two-branch model:
      Branch 1 (Sequence): MLP over [F1||F2||F3] (3840-dim ESM-2)
      Branch 2 (Graph):    GraphSAGE over mutation co-occurrence graph,
                           pooled with learned per-node attention weights
                           (replaces plain mean-pool → preserves importance
                            signal across mutation nodes).
    Fused with learned attention gate.
    """
    def __init__(self, emb_dim=3840, hidden=256, n_layers=3, drop=0.2):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Linear(emb_dim, hidden), nn.LayerNorm(hidden),
            nn.ReLU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.node_proj = nn.Linear(emb_dim, hidden)
        self.sage = nn.ModuleList([SAGEConv(hidden, hidden)
                                   for _ in range(n_layers)])
        self.gdrop = nn.Dropout(drop)

        # YLW-3: learned attention pooling over present mutation nodes
        # replaces (ind @ nh) / cnt
        self.node_attn = nn.Linear(hidden, 1)

        self.gate  = nn.Sequential(
            nn.Linear(hidden*2, hidden), nn.Tanh(),
            nn.Linear(hidden, 2), nn.Softmax(dim=1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden//2), nn.ReLU(),
            nn.Dropout(drop), nn.Linear(hidden//2, 1),
        )

    def _gnn(self, x, ei):
        h = F.relu(self.node_proj(x))
        for k, conv in enumerate(self.sage):
            hn = conv(h, ei)
            if k < len(self.sage) - 1:
                hn = F.relu(self.gdrop(hn))
            h = h + hn
        return h

    def _attn_pool(self, nh, ind):
        """
        Attention pooling over mutation nodes present in each sequence.
        nh  : [n_mut, hidden]
        ind : [batch, n_mut]  binary presence indicator
        Returns [batch, hidden]
        """
        # Node attention scores: [n_mut]
        scores = self.node_attn(nh).squeeze(-1)                  # [n_mut]
        # Expand to batch and mask absent nodes with -inf
        scores = scores.unsqueeze(0).expand(ind.size(0), -1)     # [batch, n_mut]
        scores = scores.masked_fill(ind == 0, float('-inf'))
        weights = torch.softmax(scores, dim=1)                    # [batch, n_mut]
        # Sequences with zero mutations get nan from softmax(-inf); replace with 0
        weights = torch.nan_to_num(weights, nan=0.0)
        return weights @ nh                                       # [batch, hidden]

    def forward(self, sx, ind, gx, ei):
        s      = self.seq(sx)
        nh     = self._gnn(gx, ei)
        g      = self._attn_pool(nh, ind)
        w      = self.gate(torch.cat([s, g], 1))
        fused  = w[:,0:1]*s + w[:,1:2]*g
        return self.head(fused).squeeze(1), w

_m = HybridGNN()
print(f"HybridGNN: {sum(p.numel() for p in _m.parameters()):,} parameters")
del _m


# ============================================================
# CELL 7 - Loss
# ============================================================
print("\n" + "="*70)
print("CELL 7: LOSS")
print("="*70)

class ConfFocalLoss(nn.Module):
    """
    Focal loss (Lin 2017) weighted by confidence from Task 1 Stage E.
    Intermediate sequences (conf=0.5) contribute half gradient.
    pos_weight handles class imbalance per drug.
    """
    def __init__(self, alpha=ALPHA_FOCAL, gamma=GAMMA_FOCAL):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets, conf, pos_weight=1.0):
        p   = torch.sigmoid(logits)
        bce = F.binary_cross_entropy(p, targets, reduction="none")
        bce = torch.where(targets==1., bce*pos_weight, bce)
        pt  = torch.where(targets==1., p, 1.-p)
        return (self.alpha*(1-pt)**self.gamma*bce*conf).mean()

print("ConfFocalLoss defined.")


# ============================================================
# CELL 8 - Training helpers
# ============================================================
print("\n" + "="*70)
print("CELL 8: TRAINING HELPERS")
print("="*70)

def get_param_groups(model):
    """
    YLW-2: exclude bias parameters and LayerNorm weights/biases from
    weight decay.  These 1-D parameters do not benefit from L2 shrinkage
    and applying it can harm training stability.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # 1-D tensors (LN weight, LN bias, all bias terms) → no decay
        if p.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay,    "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def make_loader(X, y, conf, idx, bs, shuffle):
    ds = TensorDataset(
        torch.tensor(X,    dtype=torch.float32),
        torch.tensor(y,    dtype=torch.float32),
        torch.tensor(conf, dtype=torch.float32),
        torch.tensor(idx,  dtype=torch.long),
    )
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=False)


def train_epoch(model, opt, crit, loader, ind_gpu, gx, ei, dev, pw):
    model.train()
    tot = 0.
    for bX, by, bc, bidx in loader:
        bX=bX.to(dev); by=by.to(dev); bc=bc.to(dev)
        bind = ind_gpu[bidx]
        opt.zero_grad()
        logits, _ = model(bX, bind, gx, ei)
        loss = crit(logits, by, bc, pos_weight=pw)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item() * len(by)
    return tot / max(len(loader.dataset), 1)


@torch.no_grad()
def predict(model, loader, ind_gpu, gx, ei, dev):
    model.eval()
    probs, tgts = [], []
    for bX, by, _, bidx in loader:
        bX=bX.to(dev); bind=ind_gpu[bidx]
        logits, _ = model(bX, bind, gx, ei)
        probs.extend(torch.sigmoid(logits).cpu().numpy())
        tgts.extend(by.numpy())
    return np.array(probs), np.array(tgts)


def optimal_threshold(y_true, y_prob):
    """
    Find threshold maximising F1.
    RED-2 fix: this is now called on VAL predictions only; the returned
    threshold is then applied to the held-out TEST set.
    """
    best_f1, best_t = 0., 0.5
    for t in np.arange(0.1, 0.95, 0.05):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def metrics(y_true, y_prob, thresh=0.5):
    if len(np.unique(y_true)) < 2:
        return {k: float('nan') for k in
                ['auroc','auprc','f1','sens','spec','prec']}
    yp = (y_prob >= thresh).astype(int)
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
    except:
        tn=fp=fn=tp=0
    return {
        'auroc': roc_auc_score(y_true, y_prob),
        'auprc': average_precision_score(y_true, y_prob),
        'f1':    f1_score(y_true, yp, zero_division=0),
        'sens':  tp/max(tp+fn,1),
        'spec':  tn/max(tn+fp,1),
        'prec':  tp/max(tp+fp,1),
    }


def aggregate(fold_res, key):
    v = [f[key] for f in fold_res if not np.isnan(f.get(key, float('nan')))]
    return float(np.mean(v)) if v else float('nan')

def aggregate_std(fold_res, key):
    v = [f[key] for f in fold_res if not np.isnan(f.get(key, float('nan')))]
    return float(np.std(v)) if v else float('nan')

print("Helpers defined.")


# ============================================================
# CELL 9 - Train all 24 drugs
# ============================================================
print("\n" + "="*70)
print("CELL 9: TRAINING ALL 24 DRUGS")
print("="*70)

all_results     = []
all_fold_detail = []

for drug_class, drugs in DRUG_CLASSES.items():
    print(f"\n{'='*70}")
    print(f"  {drug_class}")
    print(f"{'='*70}")

    df, emb, muts_list = load_class_data(drug_class)
    emb_dim = emb.shape[1]

    for drug in drugs:
        print(f"\n  {'─'*68}")
        print(f"  Drug: {drug}")

        mask, y_bin, conf, tier = load_drug_labels(df, drug)
        if mask is None:
            print(f"    No label column")
            continue

        # Subtype B training filter (mentor C2)
        mask_indices = np.where(mask)[0]
        subtypes_masked = df.loc[mask, "Subtype"].values if "Subtype" in df.columns else np.array(["B"] * mask.sum())
        b_mask_masked = np.array([is_subtype_b(s) for s in subtypes_masked])

        drug_splits = load_class_splits(drug_class).get(drug, {})
        use_fixed_splits = bool(drug_splits.get("train_hc"))

        n_S = int((tier=='S').sum())
        n_I = int((tier=='I').sum())
        n_R = int((tier=='R').sum())

        if n_R == 0 or n_S == 0:
            print(f"    Only one class — skip")
            continue

        hc_mask = (conf == 1.0)
        n_hc_S  = int((y_bin[hc_mask]==0).sum())
        n_hc_R  = int((y_bin[hc_mask]==1).sum())

        # B-only HC counts for CV config
        hc_b_mask = hc_mask & b_mask_masked
        n_hc_b_S  = int((y_bin[hc_b_mask]==0).sum())
        n_hc_b_R  = int((y_bin[hc_b_mask]==1).sum())

        if use_fixed_splits:
            train_hc = filter_b_indices(np.array(drug_splits["train_hc"]), subtypes_masked)
            val_hc   = filter_b_indices(np.array(drug_splits["val_hc"]), subtypes_masked)
            test_hc  = filter_b_indices(np.array(drug_splits["test_hc"]), subtypes_masked)
            cv_R     = len(train_hc) if len(train_hc) else n_hc_b_R
            n_splits, n_repeats, cv_label = get_cv_config(
                int((y_bin[train_hc]==1).sum()) if len(train_hc) else n_hc_b_R)
            print(f"    Fixed split: train={len(train_hc)} val={len(val_hc)} "
                  f"test={len(test_hc)} (subtype B only)")
        else:
            train_hc = np.where(hc_b_mask)[0]
            val_hc   = np.array([], dtype=np.int64)
            test_hc  = np.array([], dtype=np.int64)
            n_splits, n_repeats, cv_label = get_cv_config(n_hc_b_R)
            print(f"    WARNING: no splits JSON — legacy CV on all B HC samples")

        if n_hc_b_R < 5:
            note = "train_eval"
        elif n_hc_b_R < 30:
            note = "very_limited"
        elif n_hc_b_R < 50:
            note = "limited"
        else:
            note = "ok"

        print(f"    S={n_S}  I={n_I}  R={n_R}  |  "
              f"B-HC-S={n_hc_b_S}  B-HC-R={n_hc_b_R}  |  "
              f"CV={cv_label}  [{note}]")

        X_drug    = emb[mask]
        hc_pos    = np.where(hc_mask)[0]
        int_pos_b = np.where((~hc_mask) & b_mask_masked)[0]

        # muts_drug: mutation lists aligned to drug-masked rows
        muts_drug = [muts_list[i] for i in mask_indices]

        # CV pool = fixed train split (B only) or all B HC
        cv_pool_hc = train_hc if len(train_hc) >= 5 else np.where(hc_b_mask)[0]
        X_cv_hc    = X_drug[cv_pool_hc]
        y_cv_hc    = y_bin[cv_pool_hc]

        # ── train_eval path (n_hc_b_R < 5) ────────────────────────────────────
        if n_hc_b_R < 5:
            print(f"    [train_eval] Training on B only "
                  f"HC-S={n_hc_b_S} HC-R={n_hc_b_R}. "
                  f"Eval = train set (optimistic).")

            b_hc_pos = np.where(hc_b_mask)[0]
            all_pos  = np.concatenate([b_hc_pos, int_pos_b])

            # Graph from ALL sequences (no leakage issue — no held-out set)
            graph_te, m2i_te, muts_te = build_mutation_graph(
                [muts_drug[i] for i in all_pos], X_drug[all_pos])
            if graph_te is None:
                print(f"    [train_eval] Too few mutations — skip")
                continue
            n_mut_te  = len(muts_te)
            gx_te     = graph_te.x.to(DEVICE)
            ei_te     = graph_te.edge_index.to(DEVICE)
            ind_te_full = build_indicator(muts_drug, m2i_te, n_mut_te)

            pw_S = int((y_bin[all_pos][conf[all_pos]==1.0] == 0).sum())
            pw_R = int((y_bin[all_pos][conf[all_pos]==1.0] == 1).sum())
            pos_weight_te = float(pw_S) / max(pw_R, 1)

            tr_loader = make_loader(
                X_drug[all_pos], y_bin[all_pos], conf[all_pos],
                np.arange(len(all_pos), dtype=np.int64),
                BATCH_SIZE, True)
            ev_loader = make_loader(
                X_drug[b_hc_pos], y_bin[b_hc_pos], conf[b_hc_pos],
                np.arange(len(b_hc_pos), dtype=np.int64),
                BATCH_SIZE, False)

            ind_tr_te = ind_te_full[all_pos].to(DEVICE)
            ind_ev_te = ind_te_full[b_hc_pos].to(DEVICE)

            model  = HybridGNN(emb_dim, GNN_HIDDEN, GNN_LAYERS).to(DEVICE)
            opt    = torch.optim.AdamW(get_param_groups(model),
                                       lr=LEARNING_RATE)
            crit   = ConfFocalLoss()

            for epoch in range(EPOCHS):
                train_epoch(model, opt, crit, tr_loader,
                            ind_tr_te, gx_te, ei_te, DEVICE, pos_weight_te)

            y_prob, y_true = predict(model, ev_loader,
                                     ind_ev_te, gx_te, ei_te, DEVICE)
            m05   = metrics(y_true, y_prob, thresh=0.5)
            # No val available → report opt same as t05
            opt_t = 0.5
            mopt  = m05

            print(f"    [train_eval]  "
                  f"AUROC={m05['auroc']:.4f}  "
                  f"Sens={m05['sens']:.3f}  "
                  f"Spec@0.5={m05['spec']:.3f}")

            all_fold_detail.append({
                'drug_class':drug_class,'drug':drug,'fold':1,
                **m05,
                'f1_opt':mopt['f1'],'sens_opt':mopt['sens'],
                'spec_opt':mopt['spec'],'opt_thresh':opt_t,
                'best_epoch':EPOCHS,'n_hc_S':n_hc_S,'n_hc_R':n_hc_R,
            })
            all_results.append({
                'drug_class':drug_class,'drug':drug,
                'n_S':n_S,'n_I':n_I,'n_R':n_R,
                'n_hc_S':n_hc_S,'n_hc_R':n_hc_R,
                'cv':cv_label,'note':note,
                'mean_auroc':m05['auroc'],'std_auroc':0.0,
                'mean_auprc':m05['auprc'],
                'mean_f1_t05':m05['f1'],
                'mean_sens_t05':m05['sens'],
                'mean_spec_t05':m05['spec'],
                'mean_f1_opt':mopt['f1'],
                'mean_sens_opt':mopt['sens'],
                'mean_spec_opt':mopt['spec'],
                'mean_opt_thresh':opt_t,
            })

            del model, opt, crit, ind_tr_te, ind_ev_te, gx_te, ei_te
            if DEVICE == "cuda": torch.cuda.empty_cache()
            continue
        # ── end train_eval ───────────────────────────────────────────────────

        # ── Standard adaptive CV on train pool (B only) ─────────────────────
        if n_repeats > 1:
            splitter = RepeatedStratifiedKFold(
                n_splits=n_splits, n_repeats=n_repeats, random_state=42
            ).split(X_cv_hc, y_cv_hc)
        else:
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=42
            ).split(X_cv_hc, y_cv_hc)

        fold_res    = []
        total_folds = n_splits * n_repeats
        fold_num    = 0

        for hc_tr, hc_te in splitter:
            fold_num += 1

            hc_tr_pos = cv_pool_hc[hc_tr]
            hc_te_pos = cv_pool_hc[hc_te]
            tr_pos    = np.concatenate([hc_tr_pos, int_pos_b])

            # ── RED-3: per-fold graph from training sequences only ───────────
            muts_tr_fold = [muts_drug[i] for i in tr_pos]
            graph_fold, m2i_fold, muts_fold = build_mutation_graph(
                muts_tr_fold, X_drug[tr_pos])
            if graph_fold is None:
                # Degenerate: no co-occurring mutations; use self-loops
                n_mf = max(len({m for ms in muts_tr_fold for m in ms}), 1)
                feat = np.zeros((n_mf, emb_dim), dtype=np.float32)
                graph_fold = Data(
                    x          = torch.tensor(feat),
                    edge_index = torch.arange(n_mf).repeat(2,1),
                    num_nodes  = n_mf)
                m2i_fold  = {}
                muts_fold = []
            n_mut_fold   = len(muts_fold) if muts_fold else 1
            gx_fold      = graph_fold.x.to(DEVICE)
            ei_fold      = graph_fold.edge_index.to(DEVICE)
            # Indicators built for the whole drug dataset using fold's m2i;
            # test mutations unseen in training get silently zeroed out.
            ind_drug_fold = build_indicator(muts_drug, m2i_fold, n_mut_fold)
            # ── end RED-3 ────────────────────────────────────────────────────

            # ── Val split: fixed val_hc from JSON, or inner 15% fallback ─────
            if len(val_hc) >= 4 and len(np.unique(y_bin[val_hc])) > 1:
                actual_tr_pos = tr_pos
                val_pos_arr   = val_hc
            else:
                y_tr_bin = y_bin[tr_pos]
                try:
                    actual_tr_idx, val_idx = train_test_split(
                        np.arange(len(tr_pos)),
                        test_size=VAL_FRACTION,
                        stratify=y_tr_bin,
                        random_state=fold_num * 13,
                    )
                except ValueError:
                    actual_tr_idx = np.arange(len(tr_pos))
                    val_idx       = actual_tr_idx
                actual_tr_pos = tr_pos[actual_tr_idx]
                val_pos_arr   = tr_pos[val_idx]

            # YLW-1: pos_weight from actual training data (post-val-split)
            y_atr         = y_bin[actual_tr_pos]
            hc_atr        = conf[actual_tr_pos] == 1.0
            pw_S_fold     = int((y_atr[hc_atr] == 0).sum())
            pw_R_fold     = int((y_atr[hc_atr] == 1).sum())
            pos_weight    = float(pw_S_fold) / max(pw_R_fold, 1)
            # ── end val split ────────────────────────────────────────────────

            tr_loader  = make_loader(
                X_drug[actual_tr_pos], y_bin[actual_tr_pos],
                conf[actual_tr_pos],
                np.arange(len(actual_tr_pos), dtype=np.int64),
                BATCH_SIZE, True)
            val_loader = make_loader(
                X_drug[val_pos_arr], y_bin[val_pos_arr],
                conf[val_pos_arr],
                np.arange(len(val_pos_arr), dtype=np.int64),
                BATCH_SIZE, False)
            te_loader  = make_loader(
                X_drug[hc_te_pos], y_bin[hc_te_pos],
                conf[hc_te_pos],
                np.arange(len(hc_te_pos), dtype=np.int64),
                BATCH_SIZE, False)

            ind_tr  = ind_drug_fold[actual_tr_pos].to(DEVICE)
            ind_val = ind_drug_fold[val_pos_arr].to(DEVICE)
            ind_te  = ind_drug_fold[hc_te_pos].to(DEVICE)

            # YLW-2: weight decay excluded from biases + LN params
            model  = HybridGNN(emb_dim, GNN_HIDDEN, GNN_LAYERS).to(DEVICE)
            opt    = torch.optim.AdamW(get_param_groups(model),
                                       lr=LEARNING_RATE)
            crit   = ConfFocalLoss()
            sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="max", patience=5, factor=0.5)

            best_auroc, no_imp, best_ep = 0., 0, 0
            best_state = None

            for epoch in range(EPOCHS):
                train_epoch(model, opt, crit, tr_loader,
                            ind_tr, gx_fold, ei_fold, DEVICE, pos_weight)

                # RED-1: early stopping on VAL, not test
                y_prob_val, y_true_val = predict(
                    model, val_loader, ind_val, gx_fold, ei_fold, DEVICE)
                if len(np.unique(y_true_val)) > 1:
                    a = roc_auc_score(y_true_val, y_prob_val)
                    sched.step(a)
                    if a > best_auroc:
                        best_auroc = a
                        best_state = {k:v.clone()
                                      for k,v in model.state_dict().items()}
                        no_imp = 0; best_ep = epoch + 1
                    else:
                        no_imp += 1
                    if no_imp >= PATIENCE: break

            if best_state:
                model.load_state_dict(best_state)

            # RED-2: optimal threshold tuned on VAL predictions
            y_prob_val, y_true_val = predict(
                model, val_loader, ind_val, gx_fold, ei_fold, DEVICE)
            opt_t = optimal_threshold(y_true_val, y_prob_val)

            # Final metrics on held-out TEST only
            y_prob, y_true = predict(model, te_loader,
                                     ind_te, gx_fold, ei_fold, DEVICE)
            m05  = metrics(y_true, y_prob, thresh=0.5)
            mopt = metrics(y_true, y_prob, thresh=opt_t)

            fold_res.append({
                'auroc':    m05['auroc'], 'auprc': m05['auprc'],
                'f1_t05':   m05['f1'],   'sens_t05': m05['sens'],
                'spec_t05': m05['spec'],
                'f1_opt':   mopt['f1'],  'sens_opt': mopt['sens'],
                'spec_opt': mopt['spec'],'opt_thresh': opt_t,
            })

            print(f"    Fold {fold_num:2d}/{total_folds}  "
                  f"AUROC={m05['auroc']:.4f}  "
                  f"Sens={m05['sens']:.3f}  "
                  f"Spec@0.5={m05['spec']:.3f}  "
                  f"Spec@opt({opt_t:.2f})={mopt['spec']:.3f}  "
                  f"ep={best_ep}")

            all_fold_detail.append({
                'drug_class':drug_class,'drug':drug,'fold':fold_num,
                **m05,
                'f1_opt':mopt['f1'],'sens_opt':mopt['sens'],
                'spec_opt':mopt['spec'],'opt_thresh':opt_t,
                'best_epoch':best_ep,'n_hc_S':n_hc_S,'n_hc_R':n_hc_R,
            })

            del model, opt, crit, sched
            del ind_tr, ind_val, ind_te
            del gx_fold, ei_fold, ind_drug_fold, graph_fold
            if DEVICE == "cuda": torch.cuda.empty_cache()

        # ── Held-out test evaluation (15% fixed test, B only) ───────────────
        test_auroc = float("nan")
        test_auprc = float("nan")
        test_spec_opt = float("nan")
        test_sens_opt = float("nan")

        if (len(test_hc) >= 2
                and len(np.unique(y_bin[test_hc])) > 1
                and len(train_hc) >= 2):
            final_tr_pos = np.concatenate([train_hc, int_pos_b])
            muts_final = [muts_drug[i] for i in final_tr_pos]
            graph_fin, m2i_fin, muts_fin = build_mutation_graph(
                muts_final, X_drug[final_tr_pos])
            if graph_fin is None:
                n_mf = max(len({m for ms in muts_final for m in ms}), 1)
                feat = np.zeros((n_mf, emb_dim), dtype=np.float32)
                graph_fin = Data(
                    x=torch.tensor(feat),
                    edge_index=torch.arange(n_mf).repeat(2, 1),
                    num_nodes=n_mf)
                m2i_fin = {}
                muts_fin = []
            n_mut_fin = len(muts_fin) if muts_fin else 1
            gx_fin = graph_fin.x.to(DEVICE)
            ei_fin = graph_fin.edge_index.to(DEVICE)
            ind_fin = build_indicator(muts_drug, m2i_fin, n_mut_fin)

            y_fin = y_bin[final_tr_pos]
            hc_fin = conf[final_tr_pos] == 1.0
            pw_S = int((y_fin[hc_fin] == 0).sum())
            pw_R = int((y_fin[hc_fin] == 1).sum())
            pos_weight_fin = float(pw_S) / max(pw_R, 1)

            tr_loader = make_loader(
                X_drug[final_tr_pos], y_bin[final_tr_pos], conf[final_tr_pos],
                np.arange(len(final_tr_pos), dtype=np.int64),
                BATCH_SIZE, True)
            val_loader_fin = None
            if len(val_hc) >= 4 and len(np.unique(y_bin[val_hc])) > 1:
                val_loader_fin = make_loader(
                    X_drug[val_hc], y_bin[val_hc], conf[val_hc],
                    np.arange(len(val_hc), dtype=np.int64),
                    BATCH_SIZE, False)
            te_loader_fin = make_loader(
                X_drug[test_hc], y_bin[test_hc], conf[test_hc],
                np.arange(len(test_hc), dtype=np.int64),
                BATCH_SIZE, False)

            ind_tr_fin = ind_fin[final_tr_pos].to(DEVICE)
            ind_val_fin = (ind_fin[val_hc].to(DEVICE)
                           if val_loader_fin else ind_tr_fin)
            ind_te_fin = ind_fin[test_hc].to(DEVICE)

            model = HybridGNN(emb_dim, GNN_HIDDEN, GNN_LAYERS).to(DEVICE)
            opt = torch.optim.AdamW(get_param_groups(model), lr=LEARNING_RATE)
            crit = ConfFocalLoss()
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="max", patience=5, factor=0.5)

            best_auroc, no_imp, best_ep = 0., 0, 0
            best_state = None
            for epoch in range(EPOCHS):
                train_epoch(model, opt, crit, tr_loader,
                            ind_tr_fin, gx_fin, ei_fin, DEVICE, pos_weight_fin)
                if val_loader_fin:
                    y_pv, y_tv = predict(model, val_loader_fin,
                                         ind_val_fin, gx_fin, ei_fin, DEVICE)
                    if len(np.unique(y_tv)) > 1:
                        a = roc_auc_score(y_tv, y_pv)
                        sched.step(a)
                        if a > best_auroc:
                            best_auroc = a
                            best_state = {k: v.clone()
                                          for k, v in model.state_dict().items()}
                            no_imp = 0
                        else:
                            no_imp += 1
                        if no_imp >= PATIENCE:
                            break

            if best_state:
                model.load_state_dict(best_state)

            if val_loader_fin:
                y_pv, y_tv = predict(model, val_loader_fin,
                                     ind_val_fin, gx_fin, ei_fin, DEVICE)
                opt_t_fin = optimal_threshold(y_tv, y_pv)
            else:
                opt_t_fin = 0.5

            y_prob_te, y_true_te = predict(
                model, te_loader_fin, ind_te_fin, gx_fin, ei_fin, DEVICE)
            m_te = metrics(y_true_te, y_prob_te, thresh=opt_t_fin)
            test_auroc = m_te["auroc"]
            test_auprc = m_te["auprc"]
            test_spec_opt = m_te["spec"]
            test_sens_opt = m_te["sens"]
            print(f"    [TEST] AUROC={test_auroc:.4f}  "
                  f"Sens={test_sens_opt:.3f}  Spec={test_spec_opt:.3f}  "
                  f"(n={len(test_hc)}, B only)")

            del model, opt, crit, sched, gx_fin, ei_fin, ind_fin, graph_fin
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

        # Aggregate CV folds (train-pool only)
        row = {
            'drug_class':drug_class,'drug':drug,
            'n_S':n_S,'n_I':n_I,'n_R':n_R,
            'n_hc_S':n_hc_S,'n_hc_R':n_hc_R,
            'n_b_hc_S':n_hc_b_S,'n_b_hc_R':n_hc_b_R,
            'cv':cv_label,'note':note,
            'mean_auroc':    aggregate(fold_res,'auroc'),
            'std_auroc':     aggregate_std(fold_res,'auroc'),
            'mean_auprc':    aggregate(fold_res,'auprc'),
            'mean_f1_t05':   aggregate(fold_res,'f1_t05'),
            'mean_sens_t05': aggregate(fold_res,'sens_t05'),
            'mean_spec_t05': aggregate(fold_res,'spec_t05'),
            'mean_f1_opt':   aggregate(fold_res,'f1_opt'),
            'mean_sens_opt': aggregate(fold_res,'sens_opt'),
            'mean_spec_opt': aggregate(fold_res,'spec_opt'),
            'mean_opt_thresh':aggregate(fold_res,'opt_thresh'),
            'test_auroc':    test_auroc,
            'test_auprc':    test_auprc,
            'test_sens_opt': test_sens_opt,
            'test_spec_opt': test_spec_opt,
            'n_test':        int(len(test_hc)),
        }
        all_results.append(row)

        print(f"\n  {drug}  [{cv_label}]  [{note}]")
        print(f"    S={n_S}  I={n_I}  R={n_R}")
        print(f"    CV AUROC:        {row['mean_auroc']:.4f} +/- {row['std_auroc']:.4f}")
        if not np.isnan(test_auroc):
            print(f"    TEST AUROC:      {test_auroc:.4f}  (held-out, B only)")
        print(f"    AUPRC:           {row['mean_auprc']:.4f}")
        print(f"    @ threshold=0.5: "
              f"Sens={row['mean_sens_t05']:.4f}  "
              f"Spec={row['mean_spec_t05']:.4f}  "
              f"F1={row['mean_f1_t05']:.4f}")
        print(f"    @ optimal thresh({row['mean_opt_thresh']:.2f}): "
              f"Sens={row['mean_sens_opt']:.4f}  "
              f"Spec={row['mean_spec_opt']:.4f}  "
              f"F1={row['mean_f1_opt']:.4f}")
        if note != 'ok':
            print(f"    NOTE: {note} — treat results with caution")

    if DEVICE == "cuda": torch.cuda.empty_cache()


# ============================================================
# CELL 10 - Save and summarise
# ============================================================
print("\n" + "="*70)
print("CELL 10: RESULTS")
print("="*70)

df_res  = pd.DataFrame(all_results)
df_fold = pd.DataFrame(all_fold_detail)

df_res.to_csv(os.path.join(OUTPUT_DIR, "gnn_results.csv"), index=False)
df_fold.to_csv(os.path.join(OUTPUT_DIR, "gnn_fold_details.csv"), index=False)
print(f"gnn_results.csv      ({len(df_res)} drugs)")
print(f"gnn_fold_details.csv ({len(df_fold)} fold rows)")

print("\n" + "="*70)
print("FINAL SUMMARY — ALL 24 DRUGS")
print("="*70)
print(f"{'Drug':5s} {'Class':5s} {'S':>5s} {'I':>5s} {'R':>5s} "
      f"{'AUROC':>9s} {'Sens@.5':>8s} {'Spec@.5':>8s} "
      f"{'Spec@opt':>9s} {'CV':>12s} {'Note'}")
print("-"*100)

for _, r in df_res.iterrows():
    a   = f"{r['mean_auroc']:.4f}" if not np.isnan(r['mean_auroc']) else "  N/A  "
    s05 = f"{r['mean_sens_t05']:.4f}" if not np.isnan(r.get('mean_sens_t05',float('nan'))) else "  N/A "
    p05 = f"{r['mean_spec_t05']:.4f}" if not np.isnan(r.get('mean_spec_t05',float('nan'))) else "  N/A "
    sop = f"{r['mean_spec_opt']:.4f}"  if not np.isnan(r.get('mean_spec_opt',float('nan'))) else "  N/A "
    print(f"{r['drug']:5s} {r['drug_class']:5s} "
          f"{r['n_S']:5d} {r['n_I']:5d} {r['n_R']:5d} "
          f"{a:>9s} {s05:>8s} {p05:>8s} {sop:>9s} "
          f"{r['cv']:>12s} {r['note']}")

# YLW-4: exclude train_eval drugs from per-class mean AUROC
valid     = df_res.dropna(subset=['mean_auroc'])
cv_valid  = valid[valid['note'] != 'train_eval']   # proper out-of-sample only
te_valid  = valid[valid['note'] == 'train_eval']

print()
print(f"Drugs with proper CV:   {len(cv_valid)}/24")
print(f"Drugs (train_eval):     {len(te_valid)}/24  "
      f"[excluded from class means below — in-sample estimates]")
print(f"Insufficient data:      {len(df_res)-len(valid)}/24")
print()
print("Per-class mean AUROC (proper CV drugs only):")
for cls in ['PI','NRTI','NNRTI','INI']:
    sub = cv_valid[cv_valid['drug_class']==cls]
    if len(sub):
        print(f"  {cls:5s}: mean AUROC = {sub['mean_auroc'].mean():.4f}  "
              f"({len(sub)} drugs)")
    sub_te = te_valid[te_valid['drug_class']==cls]
    if len(sub_te):
        print(f"         train_eval:   "
              f"{', '.join(sub_te['drug'].tolist())}  "
              f"(optimistic — do not include in benchmarks)")

print("\n" + "="*70)
print("COMPLETE. Outputs in: " + OUTPUT_DIR)
print("  gnn_results.csv      — per-drug aggregated metrics (all 24 drugs)")
print("  gnn_fold_details.csv — per-fold raw metrics")
print("="*70)