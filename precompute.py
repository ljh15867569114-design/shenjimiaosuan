# -*- coding: utf-8 -*-
"""
离线预计算脚本 — 运行一次，生成 platform/data/ 下的数据文件。
运行方式（从 platform/ 目录）：
    python precompute.py
或指定筛选目录：
    python precompute.py --screen-dir "C:/path/to/筛选"
"""
import argparse, json, os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

parser = argparse.ArgumentParser()
parser.add_argument("--screen-dir", default=str(Path(__file__).resolve().parent.parent / "筛选"))
parser.add_argument("--excel", default="screen_results_ellagic/ellagic_screening_results.xlsx")
args = parser.parse_args()

SCREEN_DIR = Path(args.screen_dir)
EXCEL_PATH = SCREEN_DIR / args.excel
SOL_DIR    = SCREEN_DIR / "溶解度"
OUT_DIR    = Path(__file__).resolve().parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 加入 tabm 路径 ──────────────────────────────────────────────────────────
for p in [SCREEN_DIR / "费式弧菌" / "tabm-main", SCREEN_DIR / "tabm-main"]:
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import joblib, numpy as np, pandas as pd, torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog("rdApp.*")

_DESC_LIST = [(n, f) for n, f in Descriptors._descList]

def rdkit_vec(smi: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(str(smi).strip()) if smi else None
    arr = []
    for _, fn in _DESC_LIST:
        try:
            v = fn(mol) if mol else np.nan
            arr.append(float(v) if (v is not None and np.isfinite(float(v))) else np.nan)
        except Exception:
            arr.append(np.nan)
    return np.array(arr, np.float32)

# ── 1. 读取筛选结果 ──────────────────────────────────────────────────────────
print(f"读取: {EXCEL_PATH}")
df = pd.read_excel(EXCEL_PATH, engine="openpyxl")
print(f"  共 {len(df)} 行")

# ── 2. 加载溶解度模型元数据 ──────────────────────────────────────────────────
print("加载溶解度模型元数据...")
meta    = joblib.load(SOL_DIR / "meta.joblib")
imputer = joblib.load(SOL_DIR / "imputer.joblib")
scaler  = joblib.load(SOL_DIR / "scaler.joblib")
sel_names = meta["selected_feature_names"]
n_feat = len(sel_names)
print(f"  特征总数: {n_feat}")

rdkit_name_idx = {n: i for i, (n, _) in enumerate(_DESC_LIST)}

drug_col_indices   = [j for j, n in enumerate(sel_names) if n.startswith("drug_")]
cation_col_indices = [j for j, n in enumerate(sel_names) if n.startswith("cation_")]
anion_col_indices  = [j for j, n in enumerate(sel_names) if n.startswith("anion_")]
temp_col_indices   = [j for j, n in enumerate(sel_names)
                      if not any(n.startswith(p) for p in ["drug_","cation_","anion_"])]

il_col_indices = cation_col_indices + anion_col_indices + temp_col_indices
print(f"  drug列:{len(drug_col_indices)}  cation列:{len(cation_col_indices)}  "
      f"anion列:{len(anion_col_indices)}  temp列:{len(temp_col_indices)}")

# ── 3. 预计算所有唯一离子的 RDKit 描述符 ──────────────────────────────────────
unique_cations = df["cation_smiles"].unique().tolist()
unique_anions  = df["anion_smiles"].unique().tolist()
print(f"唯一阳离子: {len(unique_cations)}, 唯一阴离子: {len(unique_anions)}")

print("计算阳离子描述符...")
cat_desc = {}
for i, smi in enumerate(unique_cations):
    if (i+1) % 100 == 0: print(f"  {i+1}/{len(unique_cations)}", end="\r")
    cat_desc[smi] = rdkit_vec(smi)
print(f"  完成 ({len(unique_cations)})")

print("计算阴离子描述符...")
an_desc = {}
for i, smi in enumerate(unique_anions):
    if (i+1) % 50 == 0: print(f"  {i+1}/{len(unique_anions)}", end="\r")
    an_desc[smi] = rdkit_vec(smi)
print(f"  完成 ({len(unique_anions)})")

# ── 4. 构建 IL 非药物特征矩阵 (16502 × n_il_cols) ───────────────────────────
n_pairs = len(df)
n_il_cols = len(il_col_indices)
X_il = np.full((n_pairs, n_il_cols), np.nan, np.float32)

print(f"构建IL特征矩阵 ({n_pairs} × {n_il_cols})...")
for row_i, (_, row) in enumerate(df.iterrows()):
    if (row_i+1) % 2000 == 0: print(f"  {row_i+1}/{n_pairs}", end="\r")
    cat_v = cat_desc.get(row["cation_smiles"], np.full(len(_DESC_LIST), np.nan, np.float32))
    an_v  = an_desc.get(row["anion_smiles"],   np.full(len(_DESC_LIST), np.nan, np.float32))
    local_j = 0
    for j_full in cation_col_indices:
        desc_name = sel_names[j_full][7:]  # remove 'cation_'
        desc_idx = rdkit_name_idx.get(desc_name)
        X_il[row_i, local_j] = cat_v[desc_idx] if desc_idx is not None else np.nan
        local_j += 1
    for j_full in anion_col_indices:
        desc_name = sel_names[j_full][6:]  # remove 'anion_'
        desc_idx = rdkit_name_idx.get(desc_name)
        X_il[row_i, local_j] = an_v[desc_idx] if desc_idx is not None else np.nan
        local_j += 1
    for _ in temp_col_indices:
        X_il[row_i, local_j] = 298.15
        local_j += 1
print(f"  完成")

# ── 5. 存储特征矩阵和配置 ────────────────────────────────────────────────────
np.save(OUT_DIR / "il_nondrugfeat.npy", X_il)
print(f"已保存: data/il_nondrugfeat.npy  shape={X_il.shape}")

feature_config = {
    "sel_names":           sel_names,
    "drug_col_indices":    drug_col_indices,
    "il_col_indices":      il_col_indices,
    "cation_col_indices":  cation_col_indices,
    "anion_col_indices":   anion_col_indices,
    "temp_col_indices":    temp_col_indices,
    "n_features":          n_feat,
    "n_pairs":             n_pairs,
}
with open(OUT_DIR / "feature_config.json", "w", encoding="utf-8") as f:
    json.dump(feature_config, f, ensure_ascii=False)
print("已保存: data/feature_config.json")

# ── 6. 存储 IL 元数据 ────────────────────────────────────────────────────────
meta_list = []
for _, row in df.iterrows():
    meta_list.append({
        "cation_smiles": str(row["cation_smiles"]),
        "anion_smiles":  str(row["anion_smiles"]),
        "biodeg_prob":   round(float(row["biodeg_prob"]), 6),
        "rtil_prob":     round(float(row["rtil_prob"]), 6),
        "EC50_mg_L":     round(float(row["EC50_mg_L"]), 4),
        "CC50_ug_mL":    round(float(row["CC50_ug_mL"]), 4),
        "MW_g_mol":      round(float(row["MW_g_mol"]), 4),
        "sol_ellagic_log10": round(float(row["log10_sol_mol_L"]), 6)
            if "log10_sol_mol_L" in row and not pd.isna(row["log10_sol_mol_L"]) else None,
    })
with open(OUT_DIR / "passing_ils_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta_list, f, ensure_ascii=False, separators=(",", ":"))
print(f"已保存: data/passing_ils_meta.json  ({len(meta_list)} 条)")

print("\n预计算完成！生成文件：")
for p in OUT_DIR.iterdir():
    size = p.stat().st_size / 1024
    print(f"  {p.name:40s} {size:8.1f} KB")
