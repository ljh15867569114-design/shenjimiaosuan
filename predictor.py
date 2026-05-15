# -*- coding: utf-8 -*-
"""
溶解度预测模块 — 在 Flask 启动时加载，每次请求仅跑溶解度推理。
"""
import json, os, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import joblib, numpy as np, torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog("rdApp.*")

# ── 路径配置 ────────────────────────────────────────────────────────────────
BASE     = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
SOL_DIR  = BASE / "models" / "solubility"

# Railway / 本地 tabm 路径
for _p in [BASE / "tabm", BASE / "models" / "tabm"]:
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_DESC_LIST = [(n, f) for n, f in Descriptors._descList]

# ── 全局状态（load_models() 后填充）────────────────────────────────────────
_loaded      = False
_il_feat     = None   # (N, n_il_cols) float32
_meta        = None   # list of N dicts
_drug_cols   = None   # list of ints — 全特征矩阵中 drug_* 的列索引
_il_cols     = None   # list of ints — 全特征矩阵中 IL 特征的列索引
_sel_names   = None   # list of str, length n_features
_n_feat      = None
_imputer     = None
_scaler      = None
_model       = None
_device      = None


def load_models():
    global _loaded, _il_feat, _meta, _drug_cols, _il_cols
    global _sel_names, _n_feat, _imputer, _scaler, _model, _device

    if _loaded:
        return

    # ── feature config ────────────────────────────────────────────────────
    with open(DATA_DIR / "feature_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    _sel_names = cfg["sel_names"]
    _drug_cols = cfg["drug_col_indices"]
    _il_cols   = cfg["il_col_indices"]
    _n_feat    = cfg["n_features"]

    # ── IL 非药物特征矩阵 ─────────────────────────────────────────────────
    _il_feat = np.load(DATA_DIR / "il_nondrugfeat.npy")   # (N, n_il_cols)

    # ── IL 元数据 ─────────────────────────────────────────────────────────
    with open(DATA_DIR / "passing_ils_meta.json", encoding="utf-8") as f:
        _meta = json.load(f)

    # ── 溶解度模型 ────────────────────────────────────────────────────────
    import tabm  # noqa: F401 — 需先把 tabm 源码目录加入 sys.path

    _imputer = joblib.load(SOL_DIR / "imputer.joblib")
    _scaler  = joblib.load(SOL_DIR / "scaler.joblib")

    raw = torch.load(SOL_DIR / "solubility_model.pt",
                     map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        state   = raw["state_dict"]
        pt_meta = raw.get("meta", {})
    else:
        state   = raw
        pt_meta = {}

    blk0       = state.get("backbone.blocks.0.0.weight")
    k_ckpt     = blk0.shape[0]  if blk0 is not None else 32
    d_block    = blk0.shape[2]  if blk0 is not None else 512
    n_blocks   = sum(1 for k in state
                     if k.startswith("backbone.blocks.") and k.endswith(".0.weight"))
    arch_type  = pt_meta.get("arch_type", "tabm-packed")

    _model = tabm.TabM.make(
        n_num_features=_n_feat,
        cat_cardinalities=[],
        d_out=1,
        num_embeddings=None,
        arch_type=arch_type,
        k=k_ckpt,
        d_block=d_block,
        n_blocks=n_blocks,
    )
    _model.load_state_dict(state)
    _model.eval()
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _model  = _model.to(_device)

    _loaded = True
    print(f"[predictor] 已加载: {len(_meta)} 对IL  |  特征维度={_n_feat}  |  设备={_device}")


def _compute_drug_features(drug_smiles: str) -> np.ndarray:
    """返回 drug_* 列对应的 184 维特征向量。"""
    mol = Chem.MolFromSmiles(drug_smiles.strip()) if drug_smiles else None
    rdkit_name_idx = {n: i for i, (n, _) in enumerate(_DESC_LIST)}
    drug_rdkit = {}
    if mol is not None:
        for name, fn in _DESC_LIST:
            try:
                v = fn(mol)
                drug_rdkit[name] = float(v) if (v is not None and np.isfinite(float(v))) else np.nan
            except Exception:
                drug_rdkit[name] = np.nan

    feat = np.full(len(_drug_cols), np.nan, np.float32)
    for k, j_full in enumerate(_drug_cols):
        desc_name = _sel_names[j_full][5:]   # strip 'drug_'
        feat[k] = drug_rdkit.get(desc_name, np.nan)
    return feat


def predict(drug_smiles: str, top_n: int = 10) -> dict:
    """
    输入药物 SMILES，返回 top_n 个最优离子液体预测结果。
    返回 dict: {results: [...], total_passed: int, drug_valid: bool}
    """
    if not _loaded:
        load_models()

    mol = Chem.MolFromSmiles(drug_smiles.strip()) if drug_smiles else None
    drug_valid = mol is not None

    # ── 构建完整特征矩阵 (N × n_feat) ─────────────────────────────────────
    N = _il_feat.shape[0]
    X = np.empty((N, _n_feat), np.float32)
    X[:, _il_cols]   = _il_feat                    # IL 部分（预计算）
    X[:, _drug_cols] = _compute_drug_features(drug_smiles)  # 广播到所有行

    # ── Impute → Scale → 推理 ──────────────────────────────────────────────
    X   = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X_i = _imputer.transform(X)
    X_s = _scaler.transform(X_i)
    Xt  = torch.as_tensor(X_s, dtype=torch.float32, device=_device)
    with torch.no_grad():
        preds = _model(Xt, None).squeeze(-1).mean(1).cpu().numpy()

    # ── 排序 & 返回 ───────────────────────────────────────────────────────
    top_n   = max(1, min(top_n, N))
    order   = np.argsort(preds)[::-1][:top_n]
    results = []
    for rank, idx in enumerate(order, 1):
        il  = _meta[idx]
        sol = float(preds[idx])
        results.append({
            "rank":          rank,
            "cation_smiles": il["cation_smiles"],
            "anion_smiles":  il["anion_smiles"],
            "cation_name":   _smiles_to_label(il["cation_smiles"], "阳离子"),
            "anion_name":    _smiles_to_label(il["anion_smiles"],  "阴离子"),
            "biodeg_prob":   il["biodeg_prob"],
            "rtil_prob":     il["rtil_prob"],
            "EC50_mg_L":     il["EC50_mg_L"],
            "CC50_ug_mL":    il["CC50_ug_mL"],
            "log10_sol":     round(sol, 4),
            "sol_mol_L":     round(float(10 ** sol), 6),
        })

    return {
        "drug_valid":    drug_valid,
        "total_passed":  N,
        "total_screened": 1640507,
        "top_n":         top_n,
        "results":       results,
    }


def _smiles_to_label(smiles: str, fallback: str) -> str:
    """用 SMILES 的前20字符做简易标签（不暴露完整结构）。"""
    s = smiles.strip()
    return s[:28] + ("…" if len(s) > 28 else "")
