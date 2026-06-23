"""
TASK 3 - Masked Multi-Task HIV Drug Resistance Prediction

Architecture:
  ESM-2 F1/F2/F3 embeddings (unchanged) + GraphSAGE mutation graph
  -> attention fusion shared encoder z (256d)
  -> hierarchical drug-class head
  -> drug-specific 3-class heads

Labels:
  0 = Susceptible
  1 = Intermediate
  2 = Resistant
 -1 = Missing phenotype for that drug

Leakage controls:
  - Graph is rebuilt from training sequences only for each run.
  - Validation is used only for early stopping.
  - Test samples are never used in graph construction.
"""

import json
import os
import subprocess
import sys
import warnings
from itertools import combinations

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch-geometric"])
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv


def _find(fname):
    for root, _, files in os.walk("/kaggle/input"):
        if fname in files:
            return root
    return None


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CURATED_DIR = _find("PI_curated.csv") or os.path.join(ROOT, "2_preprocessing", "curated")
EMBEDDINGS_DIR = _find("PI_F1.npy") or os.path.join(ROOT, "3_feature", "embeddings")
OUTPUT_DIR = "/kaggle/working/gnn_multitask_results" if os.path.exists("/kaggle") else os.path.join(
    os.path.dirname(__file__), "gnn-multitask-results"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 64
HIDDEN = 256
GNN_LAYERS = 3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EPOCHS = 100
PATIENCE = 15
COOCCURRENCE_THRESHOLD = 0.05
FOCAL_GAMMA = 2.0

B_LIKE_SUBTYPES = frozenset({"B", "H", "J", "B + G"})

DRUG_CLASSES = {
    "PI": ["FPV", "ATV", "IDV", "LPV", "NFV", "SQV", "TPV", "DRV"],
    "NRTI": ["3TC", "ABC", "AZT", "D4T", "DDI", "TDF"],
    "NNRTI": ["EFV", "NVP", "ETR", "RPV", "DOR"],
    "INSTI": ["RAL", "EVG", "DTG", "BIC", "CAB"],
}

CSV_CLASS = {"PI": "PI", "NRTI": "NRTI", "NNRTI": "NNRTI", "INSTI": "INI"}

CUTOFFS = {
    "FPV": (3.0, 20.0), "ATV": (3.0, 20.0), "IDV": (3.0, 20.0),
    "LPV": (3.0, 20.0), "NFV": (3.0, 20.0), "SQV": (3.0, 20.0),
    "TPV": (3.0, 20.0), "DRV": (3.0, 20.0),
    "AZT": (3.0, 25.0), "3TC": (3.0, 25.0),
    "D4T": (1.5, 4.0), "DDI": (2.0, 10.0),
    "ABC": (2.0, 8.0), "TDF": (1.4, 4.0),
    "EFV": (3.0, 25.0), "NVP": (3.0, 25.0),
    "ETR": (3.0, 25.0), "RPV": (3.0, 25.0), "DOR": (3.0, 25.0),
    "RAL": (2.5, 10.0), "EVG": (2.5, 10.0), "DTG": (2.5, 10.0),
    "BIC": (2.5, 10.0), "CAB": (2.5, 10.0),
}

HXB2 = {
    "PI": (
        "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYDQ"
        "ILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF"
    ),
    "NRTI": (
        "PISPIETVPVKLKPGMDGPKVKQWPLTEEKIKALVEICTEMEKEGKISKIGPENPYNTPVFAIK"
        "KKDSTKWRKLYPQKIKEQYFEWMGYLENPDKWTVNDIQKLVGKLNWASQI"
        "YPGIKVRQLCKLLRGTKALTEVIPLTEEAELELAENREILKEPVHGVYYDPSKDLIAEIQKQGQ"
        "GQWTYQIYQEPFKNLKTGKYARMRGAHTNDVKQLTEAVQKITTESIVIWGKTPKFKLPIQKETW"
        "ETWWTEYWQATWIPEWEFVNTPPLVKLWYQLEKEPIVGAETFYVDGAANRETKLGKAGYVTDRG"
        "RQKVVSLTDTTNQKTELQAIHLALQDSGLEIVNIVTDSQYALGIIQAQPDKSESELVSQIIEQL"
        "IKKEKVYLAWVPAHKGIGGNEQVDKLVSAGIRKVLFLDGIDKAQEEHEKYHSNWRAMASDFNLP"
        "PVVAKEIVASCDKCQLKGEAMHGQVDCSPGIWQLDCTHLEGKVIIVAVHVASGYIEAEVIPAET"
        "GQETAYFLLKLAGRWPVKTIHTDNGSNFTSTTVKAACWWAGIKQEFGIPYNPQSQGVVESMN"
    )[:560].ljust(560, "X"),
    "INSTI": (
        "FLDGIDKAQEEHEKYHSNWRAMASDFNLPPVVAKEIVASCDKCQLKGEAMHGQVDCSPGIWQL"
        "DCTHLEGKVIIVAVHVASGYIEAEVIPAETGQETAYFLLKLAGRWPVKTIHTDNGSNFTSTTVK"
        "AACWWAGIKQEFGIPYNPQSQGVVESMNKELKKIIGQVRDQAEHLKTAVQMAVFIHNFKRKGGI"
        "GGYSAGERIVDIIATDIQTKELQKQITKIQNFRVYYRDSRDPLWKGPAKLLWKGEGAVVIQDNS"
        "DIKVVPRRKAKIIRDYGKQMAGDDCVASRQDED"
    )[:288].ljust(288, "X"),
}
HXB2["NNRTI"] = HXB2["NRTI"]


def is_subtype_b(subtype):
    return str(subtype).strip() in B_LIKE_SUBTYPES


def extract_mutations(seq, consensus, prefix):
    muts = []
    for pos, (aa, ref) in enumerate(zip(seq, consensus), 1):
        if aa not in ("X", "-", ".") and ref not in ("X", "-", ".") and aa != ref:
            muts.append(f"{prefix}:{ref}{pos}{aa}")
    return muts


def load_class_splits(csv_class):
    path = os.path.join(CURATED_DIR, f"{csv_class}_splits.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_class_data(task_class):
    csv_class = CSV_CLASS[task_class]
    df = pd.read_csv(os.path.join(CURATED_DIR, f"{csv_class}_curated.csv"), low_memory=False)
    parts = [
        np.load(os.path.join(EMBEDDINGS_DIR, f"{csv_class}_{tag}.npy")).astype(np.float32)
        for tag in ("F1", "F2", "F3")
    ]
    emb = np.concatenate(parts, axis=1)
    n = min(len(df), len(emb))
    df, emb = df.iloc[:n].reset_index(drop=True), emb[:n]

    seq_col = next((c for c in ("sequence", "Sequence", "aa_seq", "seq") if c in df.columns), None)
    if seq_col is None:
        raise ValueError(f"No sequence column in {csv_class}_curated.csv")

    muts = [extract_mutations(str(s), HXB2[task_class], task_class) for s in df[seq_col]]
    return df, emb, muts


def build_label_matrix(df, drugs):
    labels = np.full((len(df), len(drugs)), -1, dtype=np.int64)
    for j, drug in enumerate(drugs):
        tri_col = f"{drug}_3class"
        mask_col = f"{drug}_mask"
        if tri_col in df.columns:
            tri = pd.to_numeric(df[tri_col], errors="coerce").fillna(-1).astype(np.int64)
            if mask_col in df.columns:
                mask = pd.to_numeric(df[mask_col], errors="coerce").fillna(0).astype(np.int64)
                tri = tri.where(mask == 1, -1)
            labels[:, j] = tri.clip(lower=-1, upper=2).values
            continue

        if drug not in df.columns:
            continue
        lo, hi = CUTOFFS[drug]
        fc = pd.to_numeric(df[drug], errors="coerce")
        labels[fc.notna() & (fc <= lo), j] = 0
        labels[fc.notna() & (fc > lo) & (fc <= hi), j] = 1
        labels[fc.notna() & (fc > hi), j] = 2
    return labels


def class_split_from_drug_splits(df, task_class, labels, drugs):
    splits = load_class_splits(CSV_CLASS[task_class])
    b_mask = np.array([is_subtype_b(s) for s in df.get("Subtype", pd.Series(["B"] * len(df)))])
    train, val, test = set(), set(), set()

    for j, drug in enumerate(drugs):
        drug_splits = splits.get(drug, {})
        labelled_orig = np.where(labels[:, j] != -1)[0]
        labelled_orig = np.array([i for i in labelled_orig if b_mask[i]], dtype=np.int64)
        for key, target in (("train_hc", train), ("val_hc", val), ("test_hc", test)):
            for local_idx in drug_splits.get(key, []):
                if local_idx < len(labelled_orig):
                    target.add(int(labelled_orig[local_idx]))

    labelled_any = set(np.where(((labels != -1).any(axis=1)) & b_mask)[0].tolist())
    if not train or not val or not test:
        idx = np.array(sorted(labelled_any), dtype=np.int64)
        y_any = (labels[idx] != -1).sum(axis=1)
        strat = np.minimum(y_any, 3)
        if len(np.unique(strat)) < 2 or np.min(np.bincount(strat)) < 2:
            strat = None
        train_idx, temp_idx = train_test_split(
            idx, test_size=0.30, random_state=42, stratify=strat
        )
        y_temp = (labels[temp_idx] != -1).sum(axis=1)
        strat_temp = np.minimum(y_temp, 3)
        if len(np.unique(strat_temp)) < 2 or np.min(np.bincount(strat_temp)) < 2:
            strat_temp = None
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=0.50, random_state=42, stratify=strat_temp
        )
        train, val, test = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())

    # Make the split exclusive. Test wins, then val, then train. This prevents
    # a sample appearing in graph construction and held-out evaluation.
    test = test
    val = val - test
    train = (labelled_any - val - test) | (train - val - test)
    return np.array(sorted(train), dtype=np.int64), np.array(sorted(val), dtype=np.int64), np.array(sorted(test), dtype=np.int64)


def build_mutation_graph(muts_list, emb, thresh=COOCCURRENCE_THRESHOLD):
    all_m = sorted({m for ms in muts_list for m in ms})
    n_m = len(all_m)
    if n_m < 2:
        feat = np.zeros((1, emb.shape[1]), dtype=np.float32)
        return Data(x=torch.tensor(feat), edge_index=torch.zeros((2, 1), dtype=torch.long), num_nodes=1), {}, []

    m2i = {m: i for i, m in enumerate(all_m)}
    nsum = np.zeros((n_m, emb.shape[1]), dtype=np.float64)
    ncnt = np.zeros(n_m, dtype=np.int64)
    for e, ms in zip(emb, muts_list):
        for m in ms:
            nsum[m2i[m]] += e
            ncnt[m2i[m]] += 1
    nfeat = (nsum / ncnt[:, None].clip(min=1)).astype(np.float32)

    msets = [set(ms) for ms in muts_list]
    edges = []
    for i, j in combinations(range(n_m), 2):
        co = sum(1 for s in msets if all_m[i] in s and all_m[j] in s) / max(len(msets), 1)
        if co >= thresh:
            edges += [[i, j], [j, i]]
    if not edges:
        edges = [[i, i] for i in range(n_m)]

    return (
        Data(
            x=torch.tensor(nfeat, dtype=torch.float32),
            edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(),
            num_nodes=n_m,
        ),
        m2i,
        all_m,
    )


def build_indicator(muts_list, m2i, n_m):
    arr = np.zeros((len(muts_list), n_m), dtype=np.float32)
    for i, muts in enumerate(muts_list):
        for m in muts:
            if m in m2i:
                arr[i, m2i[m]] = 1.0
    return torch.tensor(arr, dtype=torch.float32)


class MaskedMultiTaskGNN(nn.Module):
    def __init__(self, emb_dim, drug_classes, hidden=256, n_layers=3, drop=0.2):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Linear(emb_dim, hidden), nn.LayerNorm(hidden),
            nn.ReLU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.node_proj = nn.Linear(emb_dim, hidden)
        self.sage = nn.ModuleList([SAGEConv(hidden, hidden) for _ in range(n_layers)])
        self.gdrop = nn.Dropout(drop)
        self.node_attn = nn.Linear(hidden, 1)
        self.gate = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.Tanh(),
            nn.Linear(hidden, 2), nn.Softmax(dim=1),
        )

        self.class_heads = nn.ModuleDict({
            cls: nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(drop))
            for cls in drug_classes
        })
        self.drug_heads = nn.ModuleDict({
            cls: nn.ModuleDict({
                drug: nn.Linear(hidden, 3)
                for drug in drugs
            })
            for cls, drugs in drug_classes.items()
        })

    def _gnn(self, x, edge_index):
        h = F.relu(self.node_proj(x))
        for k, conv in enumerate(self.sage):
            hn = conv(h, edge_index)
            if k < len(self.sage) - 1:
                hn = F.relu(self.gdrop(hn))
            h = h + hn
        return h

    def _attn_pool(self, nh, ind):
        scores = self.node_attn(nh).squeeze(-1).unsqueeze(0).expand(ind.size(0), -1)
        scores = scores.masked_fill(ind == 0, float("-inf"))
        weights = torch.nan_to_num(torch.softmax(scores, dim=1), nan=0.0)
        return weights @ nh

    def encode(self, sx, ind, gx, edge_index):
        s = self.seq(sx)
        nh = self._gnn(gx, edge_index)
        g = self._attn_pool(nh, ind)
        w = self.gate(torch.cat([s, g], dim=1))
        z = w[:, 0:1] * s + w[:, 1:2] * g
        return z

    def forward(self, sx, ind, gx, edge_index, task_class):
        z = self.encode(sx, ind, gx, edge_index)
        h = self.class_heads[task_class](z)
        return {drug: head(h) for drug, head in self.drug_heads[task_class].items()}, z


class MaskedMultiTaskLoss(nn.Module):
    def __init__(self, drugs, class_weights=None, use_focal=False, gamma=2.0):
        super().__init__()
        self.drugs = drugs
        self.class_weights = class_weights or {}
        self.use_focal = use_focal
        self.gamma = gamma

    def forward(self, logits_by_drug, y):
        losses, n_obs = [], 0
        for j, drug in enumerate(self.drugs):
            target = y[:, j]
            mask = target != -1
            if not mask.any():
                continue
            logits = logits_by_drug[drug][mask]
            target = target[mask]
            weight = self.class_weights.get(drug)
            if weight is not None:
                weight = weight.to(logits.device)
            ce = F.cross_entropy(logits, target, weight=weight, reduction="none")
            if self.use_focal:
                pt = torch.exp(-ce)
                ce = ((1.0 - pt) ** self.gamma) * ce
            losses.append(ce.mean())
            n_obs += int(mask.sum().item())
        if not losses:
            return torch.zeros((), device=y.device, requires_grad=True), 0
        return torch.stack(losses).mean(), n_obs


def make_loader(X, Y, idx, shuffle):
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(Y, dtype=torch.long),
        torch.tensor(idx, dtype=torch.long),
    )
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=False)


def class_weights_for_drugs(Y_train, drugs):
    weights = {}
    for j, drug in enumerate(drugs):
        y = Y_train[:, j]
        y = y[y != -1]
        if len(y) == 0:
            weights[drug] = torch.ones(3, dtype=torch.float32)
            continue
        counts = np.bincount(y, minlength=3).astype(np.float32)
        total = counts.sum()
        w = np.ones(3, dtype=np.float32)
        for c in range(3):
            if counts[c] > 0:
                w[c] = total / counts[c]
        weights[drug] = torch.tensor(w, dtype=torch.float32)
    return weights


def get_param_groups(model):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}]


def train_epoch(model, loader, ind_gpu, gx, ei, task_class, criterion, opt):
    model.train()
    total_loss, total_obs = 0.0, 0
    for bx, by, bidx in loader:
        bx, by = bx.to(DEVICE), by.to(DEVICE)
        bind = ind_gpu[bidx]
        opt.zero_grad()
        logits, _ = model(bx, bind, gx, ei, task_class)
        loss, n_obs = criterion(logits, by)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += float(loss.item()) * max(n_obs, 1)
        total_obs += n_obs
    return total_loss / max(total_obs, 1)


@torch.no_grad()
def predict(model, loader, ind_gpu, gx, ei, task_class, drugs):
    model.eval()
    probs = {drug: [] for drug in drugs}
    labels = {drug: [] for drug in drugs}
    for bx, by, bidx in loader:
        bx = bx.to(DEVICE)
        logits, _ = model(bx, ind_gpu[bidx], gx, ei, task_class)
        for j, drug in enumerate(drugs):
            p = F.softmax(logits[drug], dim=1).cpu().numpy()
            probs[drug].append(p)
            labels[drug].append(by[:, j].numpy())
    return (
        {drug: np.vstack(parts) for drug, parts in probs.items()},
        {drug: np.concatenate(parts) for drug, parts in labels.items()},
    )


def drug_metrics(y, p):
    mask = y != -1
    y = y[mask]
    p = p[mask]
    if len(y) == 0:
        return {k: float("nan") for k in ("auroc", "macro_f1", "weighted_f1", "mcc", "balanced_accuracy")}
    pred = p.argmax(axis=1)
    out = {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y, pred) if len(np.unique(y)) > 1 else float("nan"),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if len(np.unique(y)) > 1 else float("nan"),
    }
    try:
        out["auroc"] = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=[0, 1, 2])
    except ValueError:
        out["auroc"] = float("nan")
    return out


def mean_val_macro_f1(model, loader, ind_gpu, gx, ei, task_class, drugs):
    probs, labels = predict(model, loader, ind_gpu, gx, ei, task_class, drugs)
    vals = []
    for drug in drugs:
        m = drug_metrics(labels[drug], probs[drug])
        if not np.isnan(m["macro_f1"]):
            vals.append(m["macro_f1"])
    return float(np.mean(vals)) if vals else 0.0


VARIANTS = [
    {"name": "B_multitask", "class_weighting": False, "focal": False},
    {"name": "C_multitask_class_weighting", "class_weighting": True, "focal": False},
    {"name": "D_multitask_class_weighting_focal", "class_weighting": True, "focal": True},
]


def log_label_counts(task_class, labels, drugs):
    print(f"\n{task_class}: {len(labels)} sequences contributing to encoder training/evaluation pool")
    rows = []
    for j, drug in enumerate(drugs):
        y = labels[:, j]
        row = {
            "drug_class": task_class,
            "drug": drug,
            "susceptible": int((y == 0).sum()),
            "intermediate": int((y == 1).sum()),
            "resistant": int((y == 2).sum()),
            "missing": int((y == -1).sum()),
            "labeled": int((y != -1).sum()),
        }
        rows.append(row)
        print(
            f"  {drug:5s} labeled={row['labeled']:4d} missing={row['missing']:4d} "
            f"S={row['susceptible']:4d} I={row['intermediate']:4d} R={row['resistant']:4d}"
        )
    return rows


def run_variant(task_class, df, emb, muts_list, labels, train_idx, val_idx, test_idx, variant):
    drugs = DRUG_CLASSES[task_class]
    graph, m2i, muts = build_mutation_graph([muts_list[i] for i in train_idx], emb[train_idx])
    gx = graph.x.to(DEVICE)
    ei = graph.edge_index.to(DEVICE)
    ind_all = build_indicator(muts_list, m2i, max(len(muts), 1)).to(DEVICE)

    tr_loader = make_loader(emb[train_idx], labels[train_idx], np.arange(len(train_idx)), True)
    val_loader = make_loader(emb[val_idx], labels[val_idx], np.arange(len(val_idx)), False)
    te_loader = make_loader(emb[test_idx], labels[test_idx], np.arange(len(test_idx)), False)

    ind_tr = ind_all[train_idx]
    ind_val = ind_all[val_idx]
    ind_te = ind_all[test_idx]

    class_weights = class_weights_for_drugs(labels[train_idx], drugs) if variant["class_weighting"] else None
    model = MaskedMultiTaskGNN(emb.shape[1], DRUG_CLASSES, HIDDEN, GNN_LAYERS).to(DEVICE)
    opt = torch.optim.AdamW(get_param_groups(model), lr=LEARNING_RATE)
    criterion = MaskedMultiTaskLoss(
        drugs,
        class_weights=class_weights,
        use_focal=variant["focal"],
        gamma=FOCAL_GAMMA,
    )

    best_score, best_state, no_imp, best_epoch = -1.0, None, 0, 0
    for epoch in range(EPOCHS):
        train_epoch(model, tr_loader, ind_tr, gx, ei, task_class, criterion, opt)
        score = mean_val_macro_f1(model, val_loader, ind_val, gx, ei, task_class, drugs)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
            best_epoch = epoch + 1
        else:
            no_imp += 1
        if no_imp >= PATIENCE:
            break

    if best_state:
        model.load_state_dict(best_state)

    probs, y_true = predict(model, te_loader, ind_te, gx, ei, task_class, drugs)
    rows = []
    for drug in drugs:
        m = drug_metrics(y_true[drug], probs[drug])
        rows.append({
            "variant": variant["name"],
            "drug_class": task_class,
            "drug": drug,
            "best_epoch": best_epoch,
            "n_encoder_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "n_labeled_test": int((y_true[drug] != -1).sum()),
            **m,
        })
    return rows


def load_single_drug_baseline():
    candidates = [
        os.path.join(os.path.dirname(__file__), "gnn-results", "gnn_results.csv"),
        os.path.join(OUTPUT_DIR, "gnn_results.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            df = pd.read_csv(path)
            rows = []
            for _, r in df.iterrows():
                rows.append({
                    "variant": "A_current_single_drug_model",
                    "drug_class": "INSTI" if r.get("drug_class") == "INI" else r.get("drug_class"),
                    "drug": r.get("drug"),
                    "auroc": r.get("mean_auroc", np.nan),
                    "macro_f1": r.get("mean_f1_opt", np.nan),
                    "weighted_f1": np.nan,
                    "mcc": np.nan,
                    "balanced_accuracy": np.nan,
                    "source": path,
                })
            return rows
    return []


def main():
    print("=" * 70)
    print("MASKED MULTI-TASK HIV DRUG RESISTANCE GNN")
    print("=" * 70)
    print(f"CSV: {CURATED_DIR}")
    print(f"EMB: {EMBEDDINGS_DIR}")
    print(f"OUT: {OUTPUT_DIR}")
    print(f"Device: {DEVICE}")

    all_metrics = load_single_drug_baseline()
    all_counts = []

    for task_class, drugs in DRUG_CLASSES.items():
        df, emb, muts_list = load_class_data(task_class)
        labels = build_label_matrix(df, drugs)
        b_mask = np.array([is_subtype_b(s) for s in df.get("Subtype", pd.Series(["B"] * len(df)))])
        labels_for_log = labels[b_mask]
        all_counts.extend(log_label_counts(task_class, labels_for_log, drugs))

        train_idx, val_idx, test_idx = class_split_from_drug_splits(df, task_class, labels, drugs)
        print(
            f"  Split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} "
            f"(exclusive, subtype B/B-like)"
        )

        for variant in VARIANTS:
            print(f"  Running {task_class} {variant['name']}...")
            rows = run_variant(task_class, df, emb, muts_list, labels, train_idx, val_idx, test_idx, variant)
            all_metrics.extend(rows)
            pd.DataFrame(all_metrics).to_csv(os.path.join(OUTPUT_DIR, "multitask_ablation_results.csv"), index=False)

            for r in rows:
                print(
                    f"    {r['drug']:5s} AUROC={r['auroc']:.4f} MacroF1={r['macro_f1']:.4f} "
                    f"WeightedF1={r['weighted_f1']:.4f} MCC={r['mcc']:.4f} "
                    f"BalAcc={r['balanced_accuracy']:.4f}"
                )
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    pd.DataFrame(all_counts).to_csv(os.path.join(OUTPUT_DIR, "multitask_label_counts.csv"), index=False)
    pd.DataFrame(all_metrics).to_csv(os.path.join(OUTPUT_DIR, "multitask_ablation_results.csv"), index=False)

    print("\nComplete.")
    print(f"  {os.path.join(OUTPUT_DIR, 'multitask_label_counts.csv')}")
    print(f"  {os.path.join(OUTPUT_DIR, 'multitask_ablation_results.csv')}")


if __name__ == "__main__":
    main()
