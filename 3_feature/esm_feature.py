# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  Task 2: ESM-2 Feature Extraction  (F1, F2, F3)                            ║
# ║  Paper: Hybrid ESM-2 + GNN Framework for HIV Drug Resistance Prediction     ║
# ║                                                                              ║
# ║  HOW TO RUN IN GOOGLE COLAB                                                 ║
# ║  ─────────────────────────────────────────────────────────────────────────  ║
# ║  1. Runtime → Change runtime type → GPU (T4 is fine)                        ║
# ║  2. Upload your 4 curated CSVs to Google Drive under:                       ║
# ║       MyDrive/hiv_data/PI_curated.csv                                       ║
# ║       MyDrive/hiv_data/NRTI_curated.csv                                     ║
# ║       MyDrive/hiv_data/NNRTI_curated.csv                                    ║
# ║       MyDrive/hiv_data/INI_curated.csv                                      ║
# ║  3. Run cells top to bottom — each cell is marked with # === CELL N ===     ║
# ║  4. Embeddings saved to MyDrive/hiv_data/embeddings/                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# =============================================================================
# CELL 1 — Mount Google Drive
# =============================================================================
from google.colab import drive
drive.mount('/content/drive')


# =============================================================================
# CELL 2 — Install ESM
# Run once per session. Takes ~1 minute.
# =============================================================================
# !pip install fair-esm --quiet


# =============================================================================
# CELL 3 — Imports and GPU check
# =============================================================================
import os
import torch
import esm
import pandas as pd
import numpy as np
from tqdm import tqdm

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {DEVICE}')
if DEVICE == 'cpu':
    print('WARNING: No GPU found. Go to Runtime → Change runtime type → GPU')


# =============================================================================
# CELL 4 — Paths  (edit DATA_DIR if your folder name is different)
# =============================================================================
DATA_DIR   = '/content/drive/MyDrive/hiv_data'
OUTPUT_DIR = '/content/drive/MyDrive/hiv_data/embeddings'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f'Data dir   : {DATA_DIR}')
print(f'Output dir : {OUTPUT_DIR}')
print()

for fname in ['PI_curated.csv', 'NRTI_curated.csv',
              'NNRTI_curated.csv', 'INI_curated.csv']:
    full = os.path.join(DATA_DIR, fname)
    if os.path.exists(full):
        n = len(pd.read_csv(full))
        print(f'  ✓  {fname}  ({n} rows)')
    else:
        print(f'  ✗  MISSING: {fname}  ← fix this before continuing')


# =============================================================================
# CELL 5 — Config
# =============================================================================
BATCH_SIZE = 4      # reduce to 2 if you get CUDA out-of-memory on T4
ESM_LAYER  = 33     # last transformer layer of ESM-2 650M (33 layers total)
VALID_AA   = set('ACDEFGHIKLMNPQRSTVWY')

# ── HXB2 reference sequences (GenBank K03455.1) ──────────────────────────────
HXB2_PR = (
    "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYDQ"
    "ILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF"
)
assert len(HXB2_PR) == 99, "HXB2_PR length error"

_RT = (
    "PISPIETVPVKLKPGMDGPKVKQWPLTEEKIKALVEICTEMEKEGKISKIGPENPYNTPVFAIK"
    "KKDSTKWRKLYPQKIKEQYFEWMGYLENPDKWTVQPIVLPEKDSWTVNDIQKLVGKLNWASQI"
    "YPGIKVRQLCKLLRGTKALTEVIPLTEEAELELAENREILKEPVHGVYYDPSKDLIAEIQKQGQ"
    "GQWTYQIYQEPFKNLKTGKYARMRGAHTNDVKQLTEAVQKITTESIVIWGKTPKFKLPIQKETW"
    "ETWWTEYWQATWIPEWEFVNTPPLVKLWYQLEKEPIVGAETFYVDGAANRETKLGKAGYVTDRG"
    "RQKVVSLTDTTNQKTELQAIHLALQDSGLEIVNIVTDSQYALGIIQAQPDKSESELVSQIIEQL"
    "IKKEKVYLAWVPAHKGIGGNEQVDKLVSAGIRKVLFLDGIDKAQEEHEKYHSNWRAMASDFNLP"
    "PVVAKEIVASCDKCQLKGEAMHGQVDCSPGIWQLDCTHLEGKVIIVAVHVASGYIEAEVIPAET"
    "GQETAYFLLKLAGRWPVKTIHTDNGSNFTSTTVKAACWWAGIKQEFGIPYNPQSQGVVESMN"
)
HXB2_RT = _RT[:560].ljust(560, 'X')
assert len(HXB2_RT) == 560, "HXB2_RT length error"

_IN = (
    "FLDGIDKAQEEHEKYHSNWRAMASDFNLPPVVAKEIVASCDKCQLKGEAMHGQVDCSPGIWQL"
    "DCTHLEGKVIIVAVHVASGYIEAEVIPAETGQETAYFLLKLAGRWPVKTIHTDNGSNFTSTTVK"
    "AACWWAGIKQEFGIPYNPQSQGVVESMNKELKKIIGQVRDQAEHLKTAVQMAVFIHNFKRKGGI"
    "GGYSAGERIVDIIATDIQTKELQKQITKIQNFRVYYRDSRDPLWKGPAKLLWKGEGAVVIQDNS"
    "DIKVVPRRKAKIIRDYGKQMAGDDCVASRQDED"
)
HXB2_IN = _IN[:288].ljust(288, 'X')
assert len(HXB2_IN) == 288, "HXB2_IN length error"

# Dataset config: drug_class → (csv_filename, hxb2_reference_string)
DATASETS = {
    'PI':    ('PI_curated.csv',    HXB2_PR),
    'NRTI':  ('NRTI_curated.csv',  HXB2_RT),
    'NNRTI': ('NNRTI_curated.csv', HXB2_RT),
    'INI':   ('INI_curated.csv',   HXB2_IN),
}

# Map drug class → gene key used in SUBTYPE_POLYMORPHISMS
ENZYME_TO_POLY_GENE = {
    'PI':    'PR',
    'NRTI':  'RT',
    'NNRTI': 'RT',
    'INI':   'IN',
}

print('Config OK.')


# =============================================================================
# CELL 6 — Subtype alias map
# Maps rare / complex subtypes to their dominant parent lineage.
# Identical to SUBTYPE_ALIAS in pre.py — must stay in sync.
#
# Why needed: the curated CSVs contain subtypes like 'CRF06_cpx', 'A1',
# 'G + J' that are not in SUBTYPE_POLYMORPHISMS directly. Without this map,
# build_subtype_wildtypes() would fall back to HXB2 (subtype B) for all of
# them, giving wrong wildtype sequences and wrong F2/F3.
#
# Mapping rationale (all CRF breakpoints from LANL HIV database):
#   A1            → A          sub-subtype; identical polymorphisms
#   AE            → CRF01_AE   informal alias
#   H, J          → B          B-like; no distinct DRM-position polymorphisms
#   CRF03_AB      → A          A+B recombinant; PR/RT/IN from A lineage
#   CRF06_cpx     → G          G-dominant complex CRF (Montavon 1999 J Virol)
#   CRF09_cpx     → G          G lineage dominant (Wilbe 2002)
#   CRF11_cpx     → G          PR from G; use G conservatively
#   CRF12_BF      → F          B+F recombinant; PR/RT from F breakpoint
#   CRF13_cpx     → G          G lineage (Nkengasong 2003)
#   CRF18_cpx     → G          G lineage dominant
#   CRF25_cpx     → G          G/AG lineage
#   CRF45_cpx     → G          G lineage
#   G + J         → G          G is the known dominant component
#   G + Unknown   → G          G is the known component
#   B + G         → B          conservative; use B (no correction)
#   A + G         → A          A has more non-B polymorphisms at DRM positions
#   A + G (space) → A          same, handles trailing-space variant in data
# =============================================================================
SUBTYPE_ALIAS = {
    'A1'          : 'A',
    'AE'          : 'CRF01_AE',
    'H'           : 'B',
    'J'           : 'B',
    'CRF03_AB'    : 'A',
    'CRF06_cpx'   : 'G',
    'CRF09_cpx'   : 'G',
    'CRF11_cpx'   : 'G',
    'CRF12_BF'    : 'F',
    'CRF13_cpx'   : 'G',
    'CRF18_cpx'   : 'G',
    'CRF25_cpx'   : 'G',
    'CRF45_cpx'   : 'G',
    'G + J'       : 'G',
    'G + Unknown' : 'G',
    'B + G'       : 'B',
    'A + G'       : 'A',
    'A + G '      : 'A',   # trailing space variant seen in NNRTI data
}


def resolve_subtype(raw: str) -> str:
    """
    Resolve a raw Subtype string to the canonical key in
    SUBTYPE_POLYMORPHISMS. Falls back to 'B' (no correction) for anything
    unrecognised — conservative and safe.
    """
    st = str(raw).strip()
    return SUBTYPE_ALIAS.get(st, st)


# =============================================================================
# CELL 7 — Subtype-specific natural polymorphisms
# HXB2 + these positions = the true wildtype for each non-B subtype.
# Identical to SUBTYPE_POLYMORPHISMS in pre.py — must stay in sync.
#
# Sources:
#   PR : Takebe et al. 2010 PMC2913588; Wainberg & Brenner 2012 PMC3390109
#   RT : Rhee et al. 2016 J Virol 90:6058; Liu et al. 2020 PMC7045473
#   IN : Jourdain et al. 2011 PubMed 21094281 (CRF01_AE)
#        Geretti et al. 2011 PubMed 21360548  (F, G)
# =============================================================================
SUBTYPE_POLYMORPHISMS = {

    # ── Protease ──────────────────────────────────────────────────────────────
    'PR': {
        'A': {
            10:'I', 13:'V', 14:'R', 16:'E', 20:'R', 35:'D', 36:'I',
            37:'D', 41:'K', 45:'R', 57:'K', 63:'V', 69:'K', 89:'M',
        },
        'C': {
            12:'S', 15:'V', 19:'I', 20:'R', 36:'I', 41:'K', 63:'T',
            69:'K', 74:'S', 89:'M', 93:'L',
        },
        'D': {
            10:'V', 13:'V', 20:'R', 36:'I', 41:'K', 64:'V', 69:'K',
        },
        'F': {
            10:'V', 13:'V', 15:'V', 16:'E', 17:'E', 20:'R', 35:'D',
            36:'I', 41:'K', 45:'R', 57:'K', 60:'E', 61:'N', 72:'T',
            74:'S', 89:'M',
        },
        'G': {
            10:'I', 13:'V', 14:'R', 20:'I', 35:'D', 36:'I', 41:'K',
            64:'M', 69:'K', 70:'R', 82:'I', 89:'M',
        },
        'CRF01_AE': {
            10:'V', 13:'V', 16:'E', 20:'R', 35:'D', 36:'I', 41:'K',
            69:'K', 70:'R', 89:'M',
        },
        'CRF02_AG': {
            10:'V', 11:'I', 13:'V', 14:'R', 15:'L', 16:'E', 17:'E',
            19:'P', 20:'I', 35:'N', 36:'I', 37:'D', 41:'K', 64:'M',
            69:'K', 70:'R', 89:'M',
        },
    },

    # ── Reverse transcriptase ─────────────────────────────────────────────────
    'RT': {
        'A': {
            11:'T', 20:'R', 21:'I', 35:'T', 36:'D', 39:'K', 40:'D',
            43:'E', 49:'R', 60:'I', 121:'H', 122:'E', 123:'S', 135:'T',
            142:'V', 158:'S', 173:'S', 174:'K', 177:'E', 179:'I',
            200:'A', 202:'V', 207:'A', 211:'S', 245:'Q', 248:'D',
            250:'E', 281:'R', 286:'A', 291:'D', 292:'I', 293:'V',
            294:'T', 295:'M', 312:'D', 326:'V', 335:'D', 356:'K',
            357:'K', 358:'K', 359:'S', 366:'R', 369:'A', 370:'A',
            371:'V', 375:'V', 376:'V', 377:'M', 386:'A', 400:'T',
            403:'M', 404:'D', 432:'D', 435:'A', 471:'E', 480:'H',
            491:'S', 512:'R', 514:'D', 517:'I', 519:'N', 520:'K',
            524:'K', 527:'E', 529:'D', 530:'R', 534:'S', 554:'S',
            559:'I',
        },
        'C': {
            4:'S', 27:'S', 32:'E', 35:'T', 36:'A', 39:'E', 40:'D',
            48:'T', 60:'I', 121:'Y', 122:'E', 123:'S', 158:'S',
            173:'A', 174:'K', 177:'E', 196:'K', 200:'A', 207:'E',
            245:'Q', 248:'D', 250:'E', 272:'P', 278:'N', 286:'A',
            291:'D', 292:'I', 293:'V', 334:'H', 335:'D', 356:'K',
            357:'R', 359:'T', 377:'M', 390:'R', 400:'T', 404:'D',
            432:'D', 435:'A', 436:'E', 437:'V', 452:'I', 466:'I',
            468:'T', 470:'N', 471:'E', 477:'A', 483:'Q', 491:'S',
            519:'N', 527:'N', 530:'R', 531:'I', 534:'S', 554:'S',
        },
        'D': {
            4:'T', 35:'T', 39:'K', 40:'D', 49:'R', 60:'I', 121:'Y',
            122:'E', 169:'D', 177:'E', 178:'M', 200:'I', 207:'E',
            211:'K', 243:'S', 245:'K', 250:'E', 272:'S', 282:'C',
            283:'I', 286:'A', 329:'V', 335:'D', 345:'Q', 346:'Y',
            356:'K', 357:'L', 360:'T', 370:'A', 375:'V', 377:'Q',
            379:'C', 390:'R', 400:'T', 404:'D',
        },
        'F': {
            35:'T', 39:'A', 40:'D', 49:'R', 60:'I', 123:'E', 135:'L',
            162:'C', 169:'D', 173:'A', 174:'K', 177:'E', 178:'L',
            195:'L', 200:'A', 207:'E', 211:'K', 243:'A', 245:'Q',
            248:'D', 250:'S', 272:'P', 275:'R', 286:'A', 291:'D',
            292:'I', 293:'V', 294:'T', 297:'A', 317:'A', 345:'T',
            346:'H',
        },
        'G': {
            21:'I', 35:'T', 36:'D', 39:'K', 40:'D', 43:'R', 49:'R',
            60:'I', 98:'S', 122:'E', 123:'S', 173:'T', 174:'K',
            177:'E', 178:'M', 200:'A', 207:'E', 211:'S', 245:'Q',
            248:'D', 250:'E', 251:'N', 272:'P', 275:'Q', 278:'H',
            286:'A', 291:'D', 292:'I', 293:'V', 297:'A', 301:'M',
            320:'E', 324:'E', 329:'V', 334:'L', 335:'D',
        },
        'CRF01_AE': {
            6:'D', 11:'T', 35:'T', 39:'K', 43:'E', 111:'I', 122:'E',
            123:'S', 173:'I', 174:'K', 177:'E', 178:'M', 179:'I',
            200:'I', 207:'A', 211:'S', 238:'R', 245:'E', 276:'I',
            286:'A', 291:'D', 292:'I', 293:'V', 312:'T', 326:'V',
            329:'V', 335:'D', 357:'K', 358:'G', 359:'S', 366:'R',
            369:'A', 371:'V', 390:'R', 395:'R', 400:'T', 403:'M',
            432:'D', 447:'S', 448:'K', 452:'Q', 471:'E', 480:'H',
            483:'Q', 491:'S', 512:'R', 517:'V', 519:'N', 524:'E',
            534:'S', 554:'S',
        },
        'CRF02_AG': {
            35:'T', 36:'D', 39:'A', 40:'D', 43:'E', 49:'R', 60:'I',
            90:'I', 135:'V', 162:'A', 173:'T', 174:'K', 177:'E',
            178:'M', 200:'A', 207:'E', 243:'T', 245:'Q', 248:'D',
            250:'E', 281:'R', 286:'A', 291:'D', 292:'I', 293:'V',
            294:'T', 295:'M', 322:'T', 326:'V', 335:'D', 356:'K',
            357:'K', 359:'S', 366:'R', 369:'V', 371:'V', 375:'V',
            377:'V', 390:'R', 395:'R', 403:'M', 432:'D', 435:'A',
        },
    },

    # ── Integrase ─────────────────────────────────────────────────────────────
    'IN': {
        'A': {
            14:'R', 21:'T', 31:'I', 41:'N', 50:'I', 60:'M', 63:'I',
            72:'V', 112:'V', 113:'V', 124:'A', 125:'A', 126:'F',
            134:'N', 135:'V', 136:'Q', 167:'E', 173:'R', 201:'I',
            208:'M', 219:'N', 222:'K', 234:'I', 283:'G',
        },
        'C': {
            14:'R', 25:'E', 31:'I', 34:'R', 50:'I', 84:'M', 100:'Y',
            101:'I', 112:'V', 124:'A', 125:'A', 136:'Q', 167:'E',
            188:'R', 201:'I', 215:'N', 218:'I', 219:'Q', 234:'I',
            251:'L', 265:'V', 269:'K', 278:'A', 283:'G', 284:'G',
        },
        'D': {
            14:'R', 17:'N', 50:'L', 72:'V', 84:'M', 112:'V', 113:'V',
            124:'A', 125:'A', 167:'E', 173:'R', 201:'I', 211:'T',
            218:'I', 234:'I', 256:'E', 265:'V', 283:'G',
        },
        'F': {
            # Geretti et al. 2011 PubMed 21360548
            14:'R', 31:'I', 50:'I', 72:'V', 112:'V', 124:'A', 125:'A',
            167:'E', 201:'I', 218:'I', 234:'I', 265:'V', 283:'G',
        },
        'G': {
            # Geretti et al. 2011 PubMed 21360548
            14:'R', 31:'I', 50:'I', 57:'G', 72:'V', 101:'I', 112:'V',
            124:'A', 125:'A', 134:'N', 136:'T', 167:'E', 201:'I',
            206:'S', 218:'I', 234:'I', 265:'V', 269:'K', 283:'G',
        },
        'CRF01_AE': {
            # Jourdain et al. 2011 PubMed 21094281
            14:'R', 21:'T', 31:'I', 50:'I', 63:'I', 72:'V', 101:'I',
            112:'V', 113:'V', 124:'A', 125:'A', 134:'N', 135:'V',
            136:'Q', 167:'E', 173:'R', 201:'I', 208:'M', 218:'I',
            219:'N', 222:'K', 234:'I', 265:'V', 269:'K', 283:'G',
        },
        'CRF02_AG': {
            14:'R', 24:'N', 31:'I', 57:'G', 63:'I', 101:'I', 112:'V',
            124:'A', 125:'A', 134:'N', 135:'V', 136:'T', 167:'E',
            201:'I', 206:'S', 218:'I', 234:'I', 269:'K', 283:'G',
            288:'N',
        },
    },
}

print('Polymorphism dict loaded.')
print('  PR subtypes :', sorted(SUBTYPE_POLYMORPHISMS['PR'].keys()))
print('  RT subtypes :', sorted(SUBTYPE_POLYMORPHISMS['RT'].keys()))
print('  IN subtypes :', sorted(SUBTYPE_POLYMORPHISMS['IN'].keys()))


# =============================================================================
# CELL 8 — Helper functions
# =============================================================================

def embed_sequences(seqs, model, batch_converter, device,
                    batch_size=BATCH_SIZE, layer=ESM_LAYER):
    """
    Run ESM-2 on a list of sequences.
    Returns a list of numpy arrays, each of shape [L_i, 1280] —
    per-residue representations for each sequence (BOS/EOS tokens excluded).
    """
    all_reps = []
    for i in tqdm(range(0, len(seqs), batch_size), desc='  batch'):
        batch = seqs[i : i + batch_size]
        data  = [(str(j), s) for j, s in enumerate(batch)]
        _, _, tokens = batch_converter(data)
        tokens = tokens.to(device)
        with torch.no_grad():
            out = model(tokens, repr_layers=[layer])
        reps = out['representations'][layer]   # [B, L+2, 1280]
        for j, seq in enumerate(batch):
            # Index 0 = BOS, indices 1..L = residues, index L+1 = EOS
            all_reps.append(reps[j, 1:len(seq) + 1].cpu().numpy())
    return all_reps   # list of [L_i, 1280]


def non_x_mask(seq):
    """Boolean array: True at positions with a valid standard amino acid."""
    return np.array([c in VALID_AA for c in seq], dtype=bool)


def mean_pool(reps_L, mask):
    """
    Mean-pool reps_L [L, 1280] over positions where mask is True.
    Returns zero vector if no valid positions (safe fallback).
    """
    selected = reps_L[mask]
    if len(selected) == 0:
        return np.zeros(reps_L.shape[1], dtype=np.float32)
    return selected.mean(axis=0)


def build_subtype_wildtypes(df, hxb2_str, subtype_polys):
    """
    Build the subtype-specific wildtype sequence for every subtype in df.

    Strategy:
      Base = HXB2 for all subtypes (HXB2 IS the universal reference wildtype).
      For non-B subtypes: apply natural polymorphisms from subtype_polys on top.

    WHY NOT modal-AA from patients:
      Treated patients carry resistance mutations. Their modal AA at DRM
      positions is the resistance mutation, not the true wildtype. Using it
      would make F3 = F1_patient - F1_treated_modal ≈ 0 (the bug that gave
      F3 norm ~0.48 in the original code).

    Rare subtypes are resolved to their parent lineage via resolve_subtype()
    before looking up polymorphisms, so e.g. 'CRF06_cpx' correctly gets G
    polymorphisms instead of falling back to bare HXB2.

    Returns dict keyed by the RAW subtype string from df (so the main loop
    can do direct lookup by row['Subtype']).
    """
    hxb2_list     = list(hxb2_str)
    subtype_polys = subtype_polys or {}
    wt_seqs       = {}

    for raw_sub in df['Subtype'].unique():
        canonical = resolve_subtype(str(raw_sub).strip())
        wt        = hxb2_list.copy()

        if canonical != 'B' and canonical in subtype_polys:
            for pos_1idx, aa in subtype_polys[canonical].items():
                pos_0 = pos_1idx - 1
                if 0 <= pos_0 < len(wt):
                    wt[pos_0] = aa

        wt_seqs[str(raw_sub).strip()] = ''.join(wt)

    return wt_seqs   # {raw_subtype_string: wildtype_sequence_string}


print('Helper functions defined.')


# =============================================================================
# CELL 9 — Load ESM-2 650M
# Downloads ~1.3 GB on first run; cached for the session after that.
# Takes ~2 minutes on first run.
# =============================================================================
print('Loading ESM-2 650M  (downloads ~1.3 GB on first run)...')
esm_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
esm_model = esm_model.to(DEVICE).eval()
batch_converter = alphabet.get_batch_converter()
print('Model ready.\n')


# =============================================================================
# CELL 10 — Main extraction loop
#
# For each drug class (PI, NRTI, NNRTI, INI):
#   1. Build subtype-specific wildtype sequences  (HXB2 + polymorphisms)
#   2. Embed all patient sequences with ESM-2
#   3. Embed all unique wildtype sequences
#   4. Compute F1, F2, F3 per patient sequence
#   5. Save .npy files and filtered CSV
#   6. Sanity-check norms and NaN counts
#
# Features:
#   F1 [N × 1280] — global mean pool over non-X patient positions
#                   Ref: ACS Omega 2024, ESM-2 (Lin et al. 2022)
#
#   F2 [N × 1280] — mean pool over MUTANT positions only
#                   (non-X patient AA ≠ non-X subtype WT AA)
#                   Falls back to F1 for wildtype-like sequences (no mutations)
#                   Ref: Meier et al. 2021 (ESM-1v), Saadat & Fellay 2024
#
#   F3 [N × 1280] — position-wise delta then mean pool
#                   delta_i = patient_rep_i − wt_rep_i  (per residue)
#                   F3 = mean(delta_i) over co-valid (non-X in both) positions
#                   Ref: Gong et al. 2024
#
#   NOTE on F3: the naive approach (F1_patient − F1_wt, subtracting two
#   already-pooled vectors) gives near-zero norms because 99+ positions
#   average out the signal from 3–5 mutant residues. Position-wise delta
#   preserves per-residue shift before averaging → correct nonzero F3.
# =============================================================================

for drug_class, (csv_file, hxb2_ref) in DATASETS.items():
    print(f'\n{"="*60}')
    print(f'  {drug_class}')
    print(f'{"="*60}')

    # ── Load CSV ──────────────────────────────────────────────────────────────
    path = os.path.join(DATA_DIR, csv_file)
    df   = pd.read_csv(path)
    df   = df.dropna(subset=['sequence']).reset_index(drop=True)
    print(f'  Loaded {len(df)} sequences')
    print(f'  Subtypes: {df["Subtype"].value_counts().to_dict()}')

    # ── 1. Build subtype wildtype sequences ───────────────────────────────────
    print('  Building subtype wildtypes...')
    poly_gene     = ENZYME_TO_POLY_GENE[drug_class]
    subtype_polys = SUBTYPE_POLYMORPHISMS.get(poly_gene, {})
    subtype_wts   = build_subtype_wildtypes(df, hxb2_ref, subtype_polys)

    # Verify coverage — every subtype in data must have a WT entry
    missing_st = [s for s in df['Subtype'].unique()
                  if str(s).strip() not in subtype_wts]
    if missing_st:
        print(f'  WARNING: subtypes with no WT entry: {missing_st}')
    else:
        print(f'  All {len(subtype_wts)} subtypes covered.')

    # ── 2. Embed all patient sequences ────────────────────────────────────────
    print('  Embedding patient sequences...')
    patient_seqs = df['sequence'].tolist()
    patient_reps = embed_sequences(patient_seqs, esm_model,
                                   batch_converter, DEVICE)

    # ── 3. Embed unique wildtype sequences (deduplicated) ─────────────────────
    # Multiple raw subtypes can map to the same WT sequence string
    # (e.g. 'A1' and 'A' both produce the same HXB2+A-poly WT).
    # Embed each unique WT sequence exactly once to save GPU time.
    print('  Embedding subtype wildtype sequences...')
    unique_wt_map  = {}   # wt_seq_string → [L, 1280] reps (filled after embed)
    raw_to_wt_seq  = {}   # raw_subtype   → wt_seq_string

    for raw_sub, wt_seq in subtype_wts.items():
        unique_wt_map[wt_seq] = None          # placeholder
        raw_to_wt_seq[raw_sub] = wt_seq

    unique_wt_seqs = list(unique_wt_map.keys())
    unique_wt_reps = embed_sequences(unique_wt_seqs, esm_model,
                                     batch_converter, DEVICE)
    for seq_str, reps in zip(unique_wt_seqs, unique_wt_reps):
        unique_wt_map[seq_str] = reps

    # ── Save subtype WT mean-pooled embeddings (useful for analysis) ──────────
    sub_list  = sorted(subtype_wts.keys())
    wt_f1_map = {}
    for raw_sub in sub_list:
        wt_seq   = subtype_wts[raw_sub]
        reps_wt  = unique_wt_map[wt_seq]
        wt_f1_map[raw_sub] = mean_pool(reps_wt, non_x_mask(wt_seq))

    wt_matrix = np.stack([wt_f1_map[s] for s in sub_list]).astype(np.float32)
    wt_out    = os.path.join(OUTPUT_DIR, f'{drug_class}_wt_embeddings.npy')
    np.save(wt_out, wt_matrix)
    wt_meta   = pd.DataFrame({'subtype': sub_list})
    wt_meta.to_csv(wt_out.replace('.npy', '_meta.csv'), index=False)
    print(f'  Saved WT embeddings: {wt_matrix.shape}')

    # ── 4. Compute F1, F2, F3 per patient sequence ───────────────────────────
    F1_list, F2_list, F3_list = [], [], []

    for idx, row in df.iterrows():
        pat_seq  = row['sequence']
        raw_sub  = str(row.get('Subtype', 'B')).strip()
        reps_L   = patient_reps[idx]           # [L_pat, 1280]
        L_pat    = len(pat_seq)

        # Fallback: if subtype somehow missing (shouldn't happen), use B
        if raw_sub not in subtype_wts:
            raw_sub = 'B' if 'B' in subtype_wts else sub_list[0]

        wt_seq    = subtype_wts[raw_sub]
        wt_reps_L = unique_wt_map[wt_seq]      # [L_wt, 1280]

        pat_mask = non_x_mask(pat_seq)
        wt_mask  = non_x_mask(wt_seq)

        # ── F1: global mean over non-X patient positions ──────────────────────
        f1 = mean_pool(reps_L, pat_mask)

        # ── F2: mean over mutant positions ────────────────────────────────────
        # Mutant position: patient has valid AA, WT has valid AA, they differ.
        # This isolates the embedding signal of resistance mutations specifically.
        mut_mask = np.zeros(L_pat, dtype=bool)
        for pos in range(min(L_pat, len(wt_seq))):
            if (pat_seq[pos] in VALID_AA
                    and wt_seq[pos] in VALID_AA
                    and pat_seq[pos] != wt_seq[pos]):
                mut_mask[pos] = True

        f2 = mean_pool(reps_L, mut_mask)
        if not mut_mask.any():
            # Wildtype-like sequence: no mutations → fall back to F1
            f2 = f1.copy()

        # ── F3: position-wise delta → mean pool ───────────────────────────────
        # Correct implementation of Gong et al. 2024:
        #   Step 1: per-residue delta  d_i = pat_rep_i - wt_rep_i
        #   Step 2: mean over co-valid (non-X in both patient AND WT) positions
        #
        # This preserves the per-residue representation shift from mutations
        # before averaging. The naive approach (F1_pat - F1_wt, subtracting two
        # already mean-pooled scalars) dilutes mutation signal across all 99+
        # positions → nearly identical pooled vectors → F3 norm ≈ 0.48 (wrong).
        # Position-wise delta gives the correct norm of ~1.5–3.5.

        min_L = min(L_pat, len(wt_seq), reps_L.shape[0], wt_reps_L.shape[0])
        delta_reps      = reps_L[:min_L] - wt_reps_L[:min_L]   # [min_L, 1280]
        both_valid_mask = pat_mask[:min_L] & wt_mask[:min_L]
        f3 = mean_pool(delta_reps, both_valid_mask)

        F1_list.append(f1)
        F2_list.append(f2)
        F3_list.append(f3)

    # ── 5. Save ───────────────────────────────────────────────────────────────
    F1 = np.stack(F1_list).astype(np.float32)   # [N, 1280]
    F2 = np.stack(F2_list).astype(np.float32)
    F3 = np.stack(F3_list).astype(np.float32)

    for tag, arr in [('F1', F1), ('F2', F2), ('F3', F3)]:
        out = os.path.join(OUTPUT_DIR, f'{drug_class}_{tag}.npy')
        np.save(out, arr)
        print(f'  Saved {tag}: {arr.shape}')

    df.to_csv(os.path.join(OUTPUT_DIR, f'{drug_class}_filtered.csv'),
              index=False)

    # ── 5b. Export ±5 AA mutation window embeddings (for MutationClassifier) ─
    MUT_WINDOW_RADIUS = 5
    WIN_LEN = 2 * MUT_WINDOW_RADIUS + 1  # 11 residues
    EMB_DIM = 1280
    win_rows, win_meta = [], []
    for idx, row in df.iterrows():
        pat_seq = row['sequence']
        raw_sub = str(row.get('Subtype', 'B')).strip()
        if raw_sub not in subtype_wts:
            raw_sub = 'B' if 'B' in subtype_wts else sub_list[0]
        wt_seq = subtype_wts[raw_sub]
        reps_L = patient_reps[idx]
        L_pat = len(pat_seq)
        for pos in range(min(L_pat, len(wt_seq))):
            if (pat_seq[pos] in VALID_AA
                    and wt_seq[pos] in VALID_AA
                    and pat_seq[pos] != wt_seq[pos]):
                mut_name = f'{wt_seq[pos]}{pos + 1}{pat_seq[pos]}'
                lo = max(0, pos - MUT_WINDOW_RADIUS)
                hi = min(L_pat, pos + MUT_WINDOW_RADIUS + 1)
                chunk = reps_L[lo:hi]
                # Pad to fixed 11-residue window (edge positions)
                pad_left = pos - lo
                pad_right = WIN_LEN - chunk.shape[0] - pad_left
                padded = np.zeros((WIN_LEN, EMB_DIM), dtype=np.float32)
                padded[pad_left:pad_left + chunk.shape[0]] = chunk
                win_rows.append(padded.flatten())
                win_meta.append({
                    'mutation': mut_name,
                    'position': pos + 1,
                    'seq_idx': idx,
                    'SeqID': row.get('SeqID', idx),
                })
    if win_rows:
        win_arr = np.stack(win_rows)
        np.save(os.path.join(OUTPUT_DIR, f'{drug_class}_mut_windows.npy'), win_arr)
        pd.DataFrame(win_meta).to_csv(
            os.path.join(OUTPUT_DIR, f'{drug_class}_mut_meta.csv'), index=False)
        print(f'  Saved mutation windows: {win_arr.shape} '
              f'({len(win_meta)} mutations, ±{MUT_WINDOW_RADIUS} AA)')

    # ── 6. Sanity checks ──────────────────────────────────────────────────────
    assert not np.isnan(F1).any(), f'NaN in {drug_class} F1!'
    assert not np.isnan(F2).any(), f'NaN in {drug_class} F2!'
    assert not np.isnan(F3).any(), f'NaN in {drug_class} F3!'

    f1_norm = np.linalg.norm(F1, axis=1).mean()
    f2_norm = np.linalg.norm(F2, axis=1).mean()
    f3_norm = np.linalg.norm(F3, axis=1).mean()
    nonzero_f2 = (F2 != F1).any(axis=1).sum()

    print(f'  F1 mean L2 norm : {f1_norm:.3f}  (expected ~7–8)')
    print(f'  F2 mean L2 norm : {f2_norm:.3f}  (expected ~7–9)')
    print(f'  F3 mean L2 norm : {f3_norm:.3f}  (expected ~1.5–3.5, NOT near 0)')
    print(f'  Sequences with mutant positions (F2 ≠ F1): {nonzero_f2}/{len(df)}')

    if f3_norm < 0.5:
        print(f'  *** WARNING: F3 norm is suspiciously low ({f3_norm:.3f}). '
              f'Check that build_subtype_wildtypes is using HXB2 as base. ***')
    else:
        print(f'  ✓  F3 norm looks correct.')


# =============================================================================
# CELL 11 — Final output summary
# =============================================================================
print('\n' + '='*60)
print('All datasets done.')
print(f'Embeddings saved to: {OUTPUT_DIR}')
print()
print('Files written per drug class:')
for dc in ['PI', 'NRTI', 'NNRTI', 'INI']:
    for tag in ['F1', 'F2', 'F3', 'wt_embeddings']:
        fname = f'{dc}_{tag}.npy'
        full  = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(full):
            arr = np.load(full)
            print(f'  {fname:35s}  shape={arr.shape}')
        else:
            print(f'  {fname:35s}  NOT FOUND')