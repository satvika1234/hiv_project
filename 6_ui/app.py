"""
app.py - Flask Backend for HIV Drug Resistance Predictor
=========================================================
Run: python app.py
Opens at: http://localhost:5000
"""

import os, json, pickle, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# ─── Paths ──────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
TASK4_DIR  = os.path.join(BASE_DIR, "task4_results")
GNN_DIR    = os.path.join(BASE_DIR, "gnn-results")

# ─── Load models ────────────────────────────────────────────────────
print("Loading models...")
with open(os.path.join(MODEL_DIR, "drug_metadata.json")) as f:
    DRUG_META = json.load(f)

with open(os.path.join(MODEL_DIR, "epistasis_pairs.json")) as f:
    EPISTASIS = json.load(f)

epi_csv_path = os.path.join(TASK4_DIR, "epistasis_pairs.csv")
if os.path.exists(epi_csv_path):
    df_epi = pd.read_csv(epi_csv_path)
    EPISTASIS = {}
    for drug, grp in df_epi.groupby("drug"):
        grp = grp.sort_values("co_occur_freq", ascending=False)
        EPISTASIS[drug] = [
            {
                "pair": f"{r.mutation_A}+{r.mutation_B}",
                "mutation_A": r.mutation_A,
                "mutation_B": r.mutation_B,
                "freq": round(float(r.co_occur_freq), 4),
                "count": int(r.co_occur_count),
                "n_resistant": int(r.n_resistant_seqs),
            }
            for _, r in grp.iterrows()
        ]

MODELS, SCALERS = {}, {}
for drug, meta in DRUG_META.items():
    mp = os.path.join(MODEL_DIR, meta["model_file"])
    sp = os.path.join(MODEL_DIR, meta["scaler_file"])
    if os.path.exists(mp) and os.path.exists(sp):
        with open(mp, "rb") as f: MODELS[drug]  = pickle.load(f)
        with open(sp, "rb") as f: SCALERS[drug] = pickle.load(f)
print(f"Loaded {len(MODELS)} drug models")

# ─── Optional performance tables ─────────────────────────────────────
PERF = {}
subtype_perf = {}
ablation_summary = {}

gnn_path = os.path.join(GNN_DIR, "gnn_results.csv")
if os.path.exists(gnn_path):
    df = pd.read_csv(gnn_path)
    for _, r in df.iterrows():
        PERF[r["drug"]] = {
            "auroc": float(r["mean_auroc"]),
            "sens":  float(r["mean_sens_t05"]),
            "spec":  float(r["mean_spec_t05"]),
            "cv":    r["cv"],
            "note":  r.get("note","ok")
        }

sub_path = os.path.join(TASK4_DIR, "subtype_stratified.csv")
if os.path.exists(sub_path):
    df = pd.read_csv(sub_path)
    for _, r in df.iterrows():
        subtype_perf[r["drug"]] = {
            "auroc_B": float(r["auroc_B"]),
            "auroc_nonB": float(r["auroc_nonB"]) if not pd.isna(r["auroc_nonB"]) else None,
            "gap": float(r["gap"]) if not pd.isna(r["gap"]) else None,
        }

abl_path = os.path.join(TASK4_DIR, "ablation_results.csv")
if os.path.exists(abl_path):
    df = pd.read_csv(abl_path)
    for cls in ["PI","NRTI","NNRTI","INI"]:
        sub = df[df["drug_class"] == cls]
        if len(sub):
            ablation_summary[cls] = {
                "C1": float(sub["C1_binary_auroc"].mean()),
                "C2": float(sub["C2_F1_auroc"].mean()),
                "C3": float(sub["C3_F1_F2_auroc"].mean()),
                "C4": float(sub["C4_F1_F2_F3_auroc"].mean()),
                "C5": float(sub["C5_GNN_auroc"].mean()),
            }

# ─── ESM-2 lazy load ────────────────────────────────────────────────
ESM_MODEL = ESM_ALPHABET = ESM_BATCH_CONV = None
ESM_LOADED = False

def load_esm():
    global ESM_MODEL, ESM_ALPHABET, ESM_BATCH_CONV, ESM_LOADED
    if ESM_LOADED: return True
    try:
        import torch
        import esm as esm_lib
        print("Loading ESM-2 650M (first request)...")
        ESM_MODEL, ESM_ALPHABET = esm_lib.pretrained.esm2_t33_650M_UR50D()
        ESM_MODEL = ESM_MODEL.eval()
        if torch.cuda.is_available():
            ESM_MODEL = ESM_MODEL.cuda()
        ESM_BATCH_CONV = ESM_ALPHABET.get_batch_converter()
        ESM_LOADED = True
        print("ESM-2 ready")
        return True
    except Exception as e:
        print(f"ESM-2 not available: {e}")
        return False

# ─── References ─────────────────────────────────────────────────────
HXB2 = {
    "PR": "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYDQILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF",
    "RT": ("PISPIETVPVKLKPGMDGPKVKQWPLTEEKIKALVEICTEMEKEGKISKIGPENPYNTPVFAIK"
           "KKDSTKWRKLYPQKIKEQYFEWMGYLENPDKWTVQPIVLPEKDSWTVNDIQKLVGKLNWASQI"
           "YPGIKVRQLCKLLRGTKALTEVIPLTEEAELELAENREILKEPVHGVYYDPSKDLIAEIQKQGQ"
           "GQWTYQIYQEPFKNLKTGKYARMRGAHTNDVKQLTEAVQKITTESIVIWGKTPKFKLPIQKETW"
           "ETWWTEYWQATWIPEWEFVNTPPLVKLWYQLEKEPIVGAETFYVDGAANRETKLGKAGYVTDRG"
           "RQKVVSLTDTTNQKTELQAIHLALQDSGLEIVNIVTDSQYALGIIQAQPDKSESELVSQIIEQL"
           "IKKEKVYLAWVPAHKGIGGNEQVDKLVSAGIRKVLFLDGIDKAQEEHEKYHSNWRAMASDFNLP"
           "PVVAKEIVASCDKCQLKGEAMHGQVDCSPGIWQLDCTHLEGKVIIVAVHVASGYIEAEVIPAET"
           "GQETAYFLLKLAGRWPVKTIHTDNGSNFTSTTVKAACWWAGIKQEFGIPYNPQSQGVVESMN")[:560].ljust(560,"X"),
    "IN": ("FLDGIDKAQEEHEKYHSNWRAMASDFNLPPVVAKEIVASCDKCQLKGEAMHGQVDCSPGIWQL"
           "DCTHLEGKVIIVAVHVASGYIEAEVIPAETGQETAYFLLKLAGRWPVKTIHTDNGSNFTSTTVK"
           "AACWWAGIKQEFGIPYNPQSQGVVESMNKELKKIIGQVRDQAEHLKTAVQMAVFIHNFKRKGGI"
           "GGYSAGERIVDIIATDIQTKELQKQITKIQNFRVYYRDSRDPLWKGPAKLLWKGEGAVVIQDNS"
           "DIKVVPRRKAKIIRDYGKQMAGDDCVASRQDED")[:288].ljust(288,"X"),
}
HXB2["NNRTI"] = HXB2["RT"]

MAJOR_DRMS = {
    "PR":    {10,11,20,24,30,32,33,36,43,46,47,48,50,53,54,58,60,62,63,64,71,73,76,77,82,83,84,85,88,90,93},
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

# ─── Subtype polymorphisms (PR/RT/IN) ───────────────────────────────
SUBTYPE_POLYMORPHISMS = {
    "PR": {
        "A": {10:"I",13:"V",14:"R",16:"E",20:"R",35:"D",36:"I",37:"D",41:"K",45:"R",57:"K",63:"V",69:"K",89:"M"},
        "C": {12:"S",15:"V",19:"I",20:"R",36:"I",41:"K",63:"T",69:"K",74:"S",89:"M",93:"L"},
        "D": {10:"V",13:"V",20:"R",36:"I",41:"K",64:"V",69:"K"},
        "F": {10:"V",13:"V",15:"V",16:"E",17:"E",20:"R",35:"D",36:"I",41:"K",45:"R",57:"K",60:"E",61:"N",72:"T",74:"S",89:"M"},
        "G": {10:"I",13:"V",14:"R",20:"I",35:"D",36:"I",41:"K",64:"M",69:"K",70:"R",82:"I",89:"M"},
        "CRF01_AE": {10:"V",13:"V",16:"E",20:"R",35:"D",36:"I",41:"K",69:"K",70:"R",89:"M"},
        "CRF02_AG": {10:"V",11:"I",13:"V",14:"R",15:"L",16:"E",17:"E",19:"P",20:"I",35:"N",36:"I",37:"D",41:"K",64:"M",69:"K",70:"R",89:"M"},
    },
    "RT": {
        "A": {11:"T",20:"R",21:"I",35:"T",36:"D",39:"K",40:"D",43:"E",49:"R",60:"I",121:"H",122:"E",123:"S",135:"T",142:"V",158:"S",173:"S",174:"K",177:"E",179:"I",200:"A",202:"V",207:"A",211:"S",245:"Q",248:"D",250:"E",281:"R",286:"A",291:"D",292:"I",293:"V",294:"T",295:"M",312:"D",326:"V",335:"D",356:"K",357:"K",358:"K",359:"S",366:"R",369:"A",370:"A",371:"V",375:"V",376:"V",377:"M",386:"A",400:"T",403:"M",404:"D",432:"D",435:"A",471:"E",480:"H",491:"S",512:"R",514:"D",517:"I",519:"N",520:"K",524:"K",527:"E",529:"D",530:"R",534:"S",554:"S",559:"I"},
        "C": {4:"S",27:"S",32:"E",35:"T",36:"A",39:"E",40:"D",48:"T",60:"I",121:"Y",122:"E",123:"S",158:"S",173:"A",174:"K",177:"E",196:"K",200:"A",207:"E",245:"Q",248:"D",250:"E",272:"P",278:"N",286:"A",291:"D",292:"I",293:"V",334:"H",335:"D",356:"K",357:"R",359:"T",377:"M",390:"R",400:"T",404:"D",432:"D",435:"A",436:"E",437:"V",452:"I",466:"I",468:"T",470:"N",471:"E",477:"A",483:"Q",491:"S",519:"N",527:"N",530:"R",531:"I",534:"S",554:"S"},
        "D": {4:"T",35:"T",39:"K",40:"D",49:"R",60:"I",121:"Y",122:"E",169:"D",177:"E",178:"M",200:"I",207:"E",211:"K",243:"S",245:"K",250:"E",272:"S",282:"C",283:"I",286:"A",329:"V",335:"D",345:"Q",346:"Y",356:"K",357:"L",360:"T",370:"A",375:"V",377:"Q",379:"C",390:"R",400:"T",404:"D"},
        "F": {35:"T",39:"A",40:"D",49:"R",60:"I",123:"E",135:"L",162:"C",169:"D",173:"A",174:"K",177:"E",178:"L",195:"L",200:"A",207:"E",211:"K",243:"A",245:"Q",248:"D",250:"S",272:"P",275:"R",286:"A",291:"D",292:"I",293:"V",294:"T",297:"A",317:"A",345:"T",346:"H"},
        "G": {21:"I",35:"T",36:"D",39:"K",40:"D",43:"R",49:"R",60:"I",98:"S",122:"E",123:"S",173:"T",174:"K",177:"E",178:"M",200:"A",207:"E",211:"S",245:"Q",248:"D",250:"E",251:"N",272:"P",275:"Q",278:"H",286:"A",291:"D",292:"I",293:"V",297:"A",301:"M",320:"E",324:"E",329:"V",334:"L",335:"D"},
        "CRF01_AE": {6:"D",11:"T",35:"T",39:"K",43:"E",111:"I",122:"E",123:"S",173:"I",174:"K",177:"E",178:"M",179:"I",200:"I",207:"A",211:"S",238:"R",245:"E",276:"I",286:"A",291:"D",292:"I",293:"V",312:"T",326:"V",329:"V",335:"D",357:"K",358:"G",359:"S",366:"R",369:"A",371:"V",390:"R",395:"R",400:"T",403:"M",432:"D",447:"S",448:"K",452:"Q",471:"E",480:"H",483:"Q",491:"S",512:"R",517:"V",519:"N",524:"E",534:"S",554:"S"},
        "CRF02_AG": {35:"T",36:"D",39:"A",40:"D",43:"E",49:"R",60:"I",90:"I",135:"V",162:"A",173:"T",174:"K",177:"E",178:"M",200:"A",207:"E",243:"T",245:"Q",248:"D",250:"E",281:"R",286:"A",291:"D",292:"I",293:"V",294:"T",295:"M",322:"T",326:"V",335:"D",356:"K",357:"K",359:"S",366:"R",369:"V",371:"V",375:"V",377:"V",390:"R",395:"R",403:"M",432:"D",435:"A"},
    },
    "IN": {
        "A": {14:"R",21:"T",31:"I",41:"N",50:"I",60:"M",63:"I",72:"V",112:"V",113:"V",124:"A",125:"A",126:"F",134:"N",135:"V",136:"Q",167:"E",173:"R",201:"I",208:"M",219:"N",222:"K",234:"I",283:"G"},
        "C": {14:"R",25:"E",31:"I",34:"R",50:"I",84:"M",100:"Y",101:"I",112:"V",124:"A",125:"A",136:"Q",167:"E",188:"R",201:"I",215:"N",218:"I",219:"Q",234:"I",251:"L",265:"V",269:"K",278:"A",283:"G",284:"G"},
        "D": {14:"R",17:"N",50:"L",72:"V",84:"M",112:"V",113:"V",124:"A",125:"A",167:"E",173:"R",201:"I",211:"T",218:"I",234:"I",256:"E",265:"V",283:"G"},
        "F": {14:"R",31:"I",50:"I",72:"V",112:"V",124:"A",125:"A",167:"E",201:"I",218:"I",234:"I",265:"V",283:"G"},
        "G": {14:"R",31:"I",50:"I",57:"G",72:"V",101:"I",112:"V",124:"A",125:"A",134:"N",136:"T",167:"E",201:"I",206:"S",218:"I",234:"I",265:"V",269:"K",283:"G"},
        "CRF01_AE": {14:"R",21:"T",31:"I",50:"I",63:"I",72:"V",101:"I",112:"V",113:"V",124:"A",125:"A",134:"N",135:"V",136:"Q",167:"E",173:"R",201:"I",208:"M",218:"I",219:"N",222:"K",234:"I",265:"V",269:"K",283:"G"},
        "CRF02_AG": {14:"R",24:"N",31:"I",57:"G",63:"I",101:"I",112:"V",124:"A",125:"A",134:"N",135:"V",136:"T",167:"E",201:"I",206:"S",218:"I",234:"I",269:"K",283:"G",288:"N"},
    },
}

SUBTYPE_ALIAS = {
    "A1":"A","AE":"CRF01_AE","H":"B","J":"B",
    "CRF03_AB":"A","CRF06_cpx":"G","CRF09_cpx":"G","CRF11_cpx":"G",
    "CRF12_BF":"F","CRF13_cpx":"G","CRF18_cpx":"G","CRF25_cpx":"G",
    "CRF45_cpx":"G","G + J":"G","G + Unknown":"G","B + G":"B","A + G":"A","A + G ":"A",
}

def resolve_subtype(raw):
    st = str(raw).strip()
    return SUBTYPE_ALIAS.get(st, st)

# ─── Helpers ─────────────────────────────────────────────────────────
def clean_seq(seq):
    valid = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(aa if aa in valid else "X"
                   for aa in seq.upper().replace(" ","").replace("\n",""))

def identify_enzyme(seq):
    L = len(seq.replace("X",""))
    if  90 <= L <= 110: return "PR"
    if 270 <= L <= 310: return "IN"
    if 250 <= L <= 580: return "RT"
    return None

def identify_subtype(seq, enzyme):
    """
    Infer subtype for PR, RT, IN using subtype-polymorphism matches.

    This is deliberately conservative. The old version selected the subtype
    with the highest raw hit count, which strongly over-called non-B subtypes
    for true subtype-B sequences.
    """
    gene = "PR" if enzyme == "PR" else ("IN" if enzyme == "IN" else "RT")
    poly_map = SUBTYPE_POLYMORPHISMS.get(gene, {})
    if not poly_map:
        return "B", "Unknown", {}

    scores = {}
    for sub, positions in poly_map.items():
        score = 0
        for pos1, aa in positions.items():
            if pos1 - 1 < len(seq) and seq[pos1 - 1] == aa:
                score += 1
        scores[sub] = {
            "hits": score,
            "possible": len(positions),
            "fraction": score / max(len(positions), 1),
        }

    ranked = sorted(scores.items(), key=lambda item: item[1]["hits"], reverse=True)
    best, best_info = ranked[0]
    second_hits = ranked[1][1]["hits"] if len(ranked) > 1 else 0
    best_hits = best_info["hits"]
    margin = best_hits - second_hits

    thresholds = {
        "PR": {"min_hits": 6, "min_fraction": 0.45, "min_margin": 1},
        "RT": {"min_hits": 12, "min_fraction": 0.20, "min_margin": 1},
        "IN": {"min_hits": 9, "min_fraction": 0.40, "min_margin": 1},
    }
    th = thresholds[gene]
    evidence = {
        "best_subtype": best,
        "best_hits": best_hits,
        "second_hits": second_hits,
        "margin": margin,
        "fraction": round(best_info["fraction"], 4),
        "threshold": th,
    }

    if (best_hits < th["min_hits"] or
        best_info["fraction"] < th["min_fraction"] or
        margin < th["min_margin"]):
        return "B", "Unknown", evidence

    regions = {
        "A":"East Africa","C":"India / Southern Africa",
        "D":"East Africa","F":"South America / Europe",
        "G":"West / Central Africa",
        "CRF01_AE":"Southeast Asia","CRF02_AG":"West Africa",
    }
    return best, regions.get(best, "Unknown"), evidence

def extract_mutations(seq, enzyme, subtype):
    ref = HXB2.get(enzyme, "")
    subtype = resolve_subtype(subtype)
    gene = "PR" if enzyme=="PR" else ("IN" if enzyme=="IN" else "RT")
    poly_map = SUBTYPE_POLYMORPHISMS.get(gene, {}).get(subtype, {})

    mutations = []
    for i, (p, r) in enumerate(zip(seq, ref)):
        if p in ("X","-",".") or r in ("X","-","."): continue
        if p == r: continue
        pos  = i + 1
        name = f"{r}{pos}{p}"
        if enzyme == "PR": ek = "PR"
        elif enzyme == "IN": ek = "IN"
        else: ek = "NRTI" if pos <= 240 else "NNRTI"

        if subtype != "B" and poly_map.get(pos) == p:
            cls = "Natural Polymorphism"
        elif pos in MAJOR_DRMS.get(ek,set()):
            cls = "Major DRM"
        elif pos in MINOR_DRMS.get(ek,set()):
            cls = "Minor DRM"
        else:
            cls = "Accessory"

        mutations.append({
            "name": name, "pos": pos, "wt": r, "mut": p, "class": cls
        })
    return mutations

def subtype_polymorphisms_present(seq, enzyme, subtype):
    subtype = resolve_subtype(subtype)
    gene = "PR" if enzyme=="PR" else ("IN" if enzyme=="IN" else "RT")
    poly_map = SUBTYPE_POLYMORPHISMS.get(gene, {}).get(subtype, {})
    present = []
    ref = HXB2.get(enzyme,"")
    for pos, aa in poly_map.items():
        wt = ref[pos-1] if pos-1 < len(ref) else "?"
        name = f"{wt}{pos}{aa}"
        if pos-1 < len(seq) and seq[pos-1] == aa:
            present.append({"pos":pos,"aa":aa,"name":name})
    return present

def embed_sequence_esm2(seq, enzyme):
    import torch
    ref  = HXB2.get(enzyme, "")
    data = [("seq", seq)]
    _, _, tokens = ESM_BATCH_CONV(data)
    device = next(ESM_MODEL.parameters()).device
    tokens = tokens.to(device)
    with torch.no_grad():
        out = ESM_MODEL(tokens, repr_layers=[33])
    reps   = out["representations"][33][0, 1:len(seq)+1, :].cpu().numpy()

    valid  = [i for i,aa in enumerate(seq) if aa != "X"]
    f1     = reps[valid].mean(axis=0) if valid else np.zeros(1280)

    mut_pos = [i for i,(p,r) in enumerate(zip(seq,ref))
               if p not in ("X","-") and r not in ("X","-") and p != r]
    f2 = reps[mut_pos].mean(axis=0) if mut_pos else f1.copy()

    wt_data = [("wt", ref.replace("X","G"))]
    _, _, wt_tokens = ESM_BATCH_CONV(wt_data)
    wt_tokens = wt_tokens.to(device)
    with torch.no_grad():
        wt_out = ESM_MODEL(wt_tokens, repr_layers=[33])
    wt_reps = wt_out["representations"][33][0, 1:len(ref)+1, :].cpu().numpy()
    wt_valid = [i for i,aa in enumerate(ref) if aa != "X"]
    wt_f1    = wt_reps[wt_valid].mean(axis=0) if wt_valid else np.zeros(1280)

    f3 = f1 - wt_f1
    return np.concatenate([f1, f2, f3]).astype(np.float32)

def fallback_features(seq, enzyme):
    ref = HXB2.get(enzyme, "")
    vec = np.zeros(3840, dtype=np.float32)
    for i,(p,r) in enumerate(zip(seq,ref)):
        if i < 1280 and p not in("X","-") and r not in("X","-") and p != r:
            vec[i] = 1.0
    return vec

def predict_drug(drug, features):
    if drug not in MODELS or drug not in SCALERS:
        return None
    X      = features.reshape(1, -1)
    X_sc   = SCALERS[drug].transform(X)
    prob   = float(MODELS[drug].predict_proba(X_sc)[0][1])
    meta   = DRUG_META[drug]
    if prob < 0.30:   label = "Susceptible"
    elif prob < 0.65: label = "Intermediate"
    else:             label = "Resistant"
    perf = PERF.get(drug, {})
    return {
        "drug": drug,
        "drug_class": meta["drug_class"],
        "probability": round(prob, 4),
        "label": label,
        "cutoff_lower": meta["cutoff_lower"],
        "cutoff_upper": meta["cutoff_upper"],
        "model_auroc": meta.get("cv_auroc"),
        "note": meta.get("note","ok"),
        "perf": perf,
        "subtype_perf": subtype_perf.get(drug)
    }

def get_epistasis(drug, mutations):
    mut_names = {m["name"] for m in mutations}
    pairs = EPISTASIS.get(drug, [])
    found = []
    for p in pairs:
        if p["mutation_A"] in mut_names and p["mutation_B"] in mut_names:
            found.append(p)
    return found

def get_cooccurrence_predictions(drug, mutations, top_n=5):
    """Suggest likely partner mutations from known resistant co-occurrence pairs."""
    mut_names = {m["name"] for m in mutations}
    suggestions = []
    for p in EPISTASIS.get(drug, []):
        a = p["mutation_A"]
        b = p["mutation_B"]
        a_present = a in mut_names
        b_present = b in mut_names
        if a_present == b_present:
            continue

        trigger = a if a_present else b
        partner = b if a_present else a
        suggestions.append({
            "drug": drug,
            "trigger_mutation": trigger,
            "predicted_co_mutation": partner,
            "pair": f"{a}+{b}",
            "chance": round(float(p.get("freq", 0.0)), 4),
            "chance_percent": round(float(p.get("freq", 0.0)) * 100, 1),
            "co_occur_count": int(p.get("count", 0)),
            "n_resistant": int(p.get("n_resistant", 0)),
            "basis": "Frequency among resistant training sequences for this drug",
        })

    suggestions.sort(key=lambda x: x["chance"], reverse=True)
    return suggestions[:top_n]

# ─── Routes ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/metadata")
def metadata():
    return jsonify({
        "drug_meta": DRUG_META,
        "performance": PERF,
        "subtype_stratified": subtype_perf,
        "ablation_summary": ablation_summary
    })

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "sequence" not in data:
        return jsonify({"error": "No sequence provided"}), 400

    seq = clean_seq(data["sequence"])
    if len(seq) < 80:
        return jsonify({"error": "Sequence too short. Minimum 80 amino acids."}), 400

    enzyme = identify_enzyme(seq)
    if enzyme is None:
        return jsonify({"error": "Could not identify enzyme. PR~99aa, RT~560aa, IN~288aa."}), 400

    user_subtype = data.get("subtype","").strip()
    if user_subtype:
        subtype = resolve_subtype(user_subtype)
        region = "User provided"
        subtype_evidence = {"user_provided": True}
    else:
        subtype, region, subtype_evidence = identify_subtype(seq, enzyme)
    subtype = resolve_subtype(subtype)

    if not load_esm():
        return jsonify({
            "error": (
                "ESM-2 is required for prediction. The saved XGBoost models "
                "were trained on ESM-2 F1+F2+F3 embeddings, so fallback "
                "position features would give invalid predictions."
            )
        }), 503

    try:
        features = embed_sequence_esm2(seq, enzyme)
        feature_source = "ESM-2 650M (F1+F2+F3)"
    except Exception as exc:
        return jsonify({
            "error": f"Could not generate ESM-2 features for this sequence: {exc}"
        }), 500

    mutations = extract_mutations(seq, enzyme, subtype)
    present_poly = subtype_polymorphisms_present(seq, enzyme, subtype)

    drug_groups = {
        "PR": ["FPV","ATV","IDV","LPV","NFV","SQV","TPV","DRV"],
        "RT": ["3TC","ABC","AZT","D4T","DDI","TDF","EFV","NVP","ETR","RPV","DOR"],
        "IN": ["RAL","EVG","DTG","BIC","CAB"],
    }
    relevant_drugs = drug_groups.get(enzyme, [])
    predictions = []
    for drug in relevant_drugs:
        pred = predict_drug(drug, features)
        if pred:
            pred["epistasis"] = get_epistasis(drug, mutations)
            pred["cooccurrence_predictions"] = get_cooccurrence_predictions(drug, mutations)
            predictions.append(pred)

    cooccurrence_predictions = []
    for pred in predictions:
        cooccurrence_predictions.extend(pred.get("cooccurrence_predictions", []))
    cooccurrence_predictions.sort(key=lambda x: x["chance"], reverse=True)

    n_major = sum(1 for m in mutations if m["class"] == "Major DRM")
    n_minor = sum(1 for m in mutations if m["class"] == "Minor DRM")
    n_poly  = sum(1 for m in mutations if m["class"] == "Natural Polymorphism")
    n_other = len(mutations) - n_major - n_minor - n_poly

    return jsonify({
        "enzyme": enzyme,
        "enzyme_name": {"PR":"Protease","RT":"Reverse Transcriptase","IN":"Integrase"}[enzyme],
        "seq_length": len(seq),
        "subtype": subtype,
        "subtype_region": region,
        "subtype_evidence": subtype_evidence,
        "mutations": mutations,
        "n_major": n_major,
        "n_minor": n_minor,
        "n_poly": n_poly,
        "n_other": n_other,
        "subtype_polymorphisms_present": present_poly,
        "predictions": predictions,
        "cooccurrence_predictions": cooccurrence_predictions[:10],
        "feature_source": feature_source,
    })

if __name__ == "__main__":
    print("\nStarting HIV Drug Resistance Predictor")
    print("Open: http://localhost:5000\n")
    app.run(debug=False, port=5000)
