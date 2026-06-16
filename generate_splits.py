"""
Generate train/val/test split JSONs from existing curated CSVs.
Run after pre.py curation (or standalone to add splits to old curated files).

    python generate_splits.py

Writes {class}_splits.json to ./2_preprocessing/curated/ and ./5_ml/curated/
"""

import os
import pandas as pd

from split_utils import save_class_splits

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLIT_CONFIGS = {
    "PI":    ["FPV", "ATV", "IDV", "LPV", "NFV", "SQV", "TPV", "DRV"],
    "NRTI":  ["3TC", "ABC", "AZT", "D4T", "DDI", "TDF"],
    "NNRTI": ["EFV", "NVP", "ETR", "RPV", "DOR"],
    "INI":   ["RAL", "EVG", "DTG", "BIC", "CAB"],
}

for cls, drugs in SPLIT_CONFIGS.items():
    for curated_dir in [
        os.path.join(ROOT, "2_preprocessing", "curated"),
        os.path.join(ROOT, "5_ml", "curated"),
    ]:
        path = os.path.join(curated_dir, f"{cls}_curated.csv")
        if os.path.exists(path):
            df = pd.read_csv(path, low_memory=False)
            print(f"  {cls} → {curated_dir}")
            save_class_splits(df, drugs, cls, curated_dir)

print("Done.")
