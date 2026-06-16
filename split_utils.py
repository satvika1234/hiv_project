"""
Shared train/val/test split utilities for HIV resistance pipeline.
70% train (CV pool) / 15% val (early stopping + threshold) / 15% test (held-out).

Splits are stored per drug in {drug_class}_splits.json inside curated/.
Indices refer to positions within the drug-labelled subset (mask==True rows).
"""

import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

# Subtypes treated as B for training (matches SUBTYPE_ALIAS in pre.py)
B_LIKE_SUBTYPES = frozenset({"B", "H", "J", "B + G"})


def is_subtype_b(subtype: str) -> bool:
    """Return True if subtype is B or B-like (H, J, B+G)."""
    return str(subtype).strip() in B_LIKE_SUBTYPES


def create_drug_splits(y_hc: np.ndarray, hc_indices: np.ndarray,
                       random_state: int = 42) -> dict | None:
    """
    Stratified 70/15/15 split on high-confidence labelled indices.

    Parameters
    ----------
    y_hc       : labels for HC samples only
    hc_indices : indices into drug-masked array (0..n_labelled-1)

    Returns dict with train_hc, val_hc, test_hc lists, or None if too small.
    """
    if len(hc_indices) < 15 or len(np.unique(y_hc)) < 2:
        return None

    train_idx, temp_idx = train_test_split(
        hc_indices, test_size=0.30, stratify=y_hc, random_state=random_state,
    )
    y_temp = y_hc[np.isin(hc_indices, temp_idx)]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=y_temp, random_state=random_state,
    )
    return {
        "train_hc": [int(i) for i in train_idx],
        "val_hc": [int(i) for i in val_idx],
        "test_hc": [int(i) for i in test_idx],
        "n_hc": int(len(hc_indices)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
    }


def save_class_splits(df, drugs, drug_class, output_dir, random_state=42):
    """Create and save per-drug splits for one drug class."""
    splits = {}
    for drug in drugs:
        lcol, ccol = f"{drug}_label", f"{drug}_conf"
        if lcol not in df.columns:
            continue
        mask = df[lcol].notna().values
        y = df.loc[mask, lcol].values.astype(np.float32)
        conf = (
            df.loc[mask, ccol].values.astype(np.float32)
            if ccol in df.columns
            else np.ones(mask.sum(), dtype=np.float32)
        )
        hc_mask = conf == 1.0
        hc_indices = np.where(hc_mask)[0]
        y_hc = y[hc_mask]
        split = create_drug_splits(y_hc, hc_indices, random_state=random_state)
        if split:
            splits[drug] = split

    path = os.path.join(output_dir, f"{drug_class}_splits.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(f"    Splits saved → {path} ({len(splits)} drugs)")
    return splits


def load_class_splits(splits_dir, drug_class):
    """Load splits JSON for a drug class. Returns {} if missing."""
    path = os.path.join(splits_dir, f"{drug_class}_splits.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def filter_b_indices(indices, subtypes_masked):
    """Filter drug-masked indices to subtype B only."""
    return np.array(
        [i for i in indices if is_subtype_b(subtypes_masked[i])],
        dtype=np.int64,
    )
