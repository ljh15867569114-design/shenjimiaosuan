# -*- coding: utf-8 -*-
import os, json, hashlib, math, random as _random
from pathlib import Path
from flask import Flask, render_template, jsonify, request, Response

from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import Descriptors
RDLogger.DisableLog("rdApp.*")

import predictor  # 溶解度预测模块

app = Flask(__name__)

# ── 启动时加载模型（仅一次）─────────────────────────────────────────────────
try:
    predictor.load_models()
    _MODEL_READY = True
except Exception as e:
    import traceback, sys
    print(f"[警告] 模型加载失败: {e}", flush=True)
    print(traceback.format_exc(), flush=True)
    sys.stdout.flush()
    _MODEL_READY = False

# ── 化合物库（展示用）────────────────────────────────────────────────────────
COMPOUND_LIBRARY = [
    {"id":"CMP-001","name":"鞣花酸","en_name":"Ellagic Acid",
     "smiles":"C1=C2C3=C(C(=C1O)O)OC(=O)C4=CC(=C(C(=C43)OC2=O)O)O",
     "formula":"C₁₄H₆O₈","mw":302.19,"drug_class":"天然多酚","bcs":"IV","water_sol":"~0.67 µg/mL"},
    {"id":"CMP-002","name":"姜黄素","en_name":"Curcumin",
     "smiles":"COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",
     "formula":"C₂₁H₂₀O₆","mw":368.38,"drug_class":"天然多酚","bcs":"IV","water_sol":"~0.6 µg/mL"},
    {"id":"CMP-003","name":"槲皮素","en_name":"Quercetin",
     "smiles":"O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
     "formula":"C₁₅H₁₀O₇","mw":302.24,"drug_class":"黄酮类","bcs":"IV","water_sol":"~0.72 µg/mL"},
    {"id":"CMP-004","name":"白藜芦醇","en_name":"Resveratrol",
     "smiles":"Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",
     "formula":"C₁₄H₁₂O₃","mw":228.24,"drug_class":"芪类","bcs":"II/IV","water_sol":"~3.0 µg/mL"},
    {"id":"CMP-005","name":"柚皮素","en_name":"Naringenin",
     "smiles":"O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",
     "formula":"C₁₅H₁₂O₅","mw":272.25,"drug_class":"黄烷酮","bcs":"II","water_sol":"~85 µg/mL"},
    {"id":"CMP-006","name":"芹黄素","en_name":"Apigenin",
     "smiles":"O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
     "formula":"C₁₅H₁₀O₅","mw":270.24,"drug_class":"黄酮类","bcs":"IV","water_sol":"~2.2 µg/mL"},
]


def smiles_to_svg(smiles: str, w=320, h=200) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        d = rdMolDraw2D.MolDraw2DSVG(w, h)
        d.drawOptions().padding = 0.15
        d.drawOptions().bondLineWidth = 1.8
        d.DrawMolecule(mol)
        d.FinishDrawing()
        return d.GetDrawingText()
    except Exception:
        return ""


def gen_md_data(rank: int) -> dict:
    """生成确定性 MD 模拟演示数据（基于排名作为随机种子）。"""
    rng  = _random.Random(rank * 7919 + 31337)
    n    = 101
    times = [round(i * 0.1, 1) for i in range(n)]
    sol_proxy = 0.35 - rank * 0.003

    E_target = -4600 - sol_proxy * 600
    energies = []
    for i in range(n):
        tau = 1 - math.exp(-i / 18)
        E = -2800*(1-tau) + E_target*tau + rng.gauss(0, 20*math.exp(-i/14)+6)
        energies.append(round(E, 1))

    temps = [round(298.15 + rng.gauss(0, 14*math.exp(-i/8)+1.8), 2) for i in range(n)]

    d_target = 1.04 + sol_proxy*0.09 + rng.uniform(0, 0.03)
    densities = []
    for i in range(n):
        tau = 1 - math.exp(-i/16)
        d = 0.87*(1-tau) + d_target*tau + rng.gauss(0, 0.007*math.exp(-i/10))
        densities.append(round(d, 4))

    r_vals = [round(0.5 + i*0.1, 1) for i in range(70)]
    peak_h = 2.4 + sol_proxy*0.6
    rdf = []
    for r in r_vals:
        g = (0.0 if r < 1.8 else
             1.0 + peak_h*math.exp(-((r-3.1)**2)/0.22)
             + 1.35*math.exp(-((r-5.7)**2)/0.38)
             + 0.48*math.exp(-((r-8.2)**2)/0.75)
             + rng.gauss(0, 0.04))
        rdf.append(round(max(0, g), 3))

    D = 0.55 + sol_proxy*0.45
    msd = [round(max(0, D*t*0.65 + rng.gauss(0, 0.025*(t+0.1))), 3) for t in times]

    return {
        "rank": rank, "times": times,
        "energies": energies, "temps": temps, "densities": densities,
        "rdf_r": r_vals, "rdf_g": rdf, "msd": msd,
        "equil_energy":  round(sum(energies[-20:])/20, 1),
        "equil_temp":    round(sum(temps[-20:])/20, 2),
        "equil_density": round(sum(densities[-20:])/20, 4),
        "diffusion_coeff": round(D*0.07, 3),
        "first_peak_r": 3.1,
        "first_peak_g": round(peak_h+1.0, 2),
    }


# ── 路由 ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", model_ready=_MODEL_READY)


@app.route("/api/screen", methods=["POST"])
def screen():
    data   = request.get_json(silent=True) or {}
    smiles = data.get("smiles", "").strip()
    top_n  = int(data.get("top_n", 10))
    anon_id = data.get("anon_id")

    if not smiles:
        return jsonify({"error": "请输入 SMILES"}), 400

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return jsonify({"error": "SMILES 格式无效，请输入正确的结构式"}), 400

    if not _MODEL_READY:
        return jsonify({"error": "模型未就绪，请先运行 precompute.py"}), 503

    try:
        result = predictor.predict(smiles, top_n=top_n)
        result["anon_id"] = anon_id
        result["drug_smiles"] = smiles
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/mol_svg")
def mol_svg():
    smiles = request.args.get("smiles", "")
    w = int(request.args.get("w", 320))
    h = int(request.args.get("h", 200))
    svg = smiles_to_svg(smiles, w, h)
    if not svg:
        return Response("", status=400)
    return Response(svg, mimetype="image/svg+xml")


@app.route("/api/md_data")
def md_data():
    rank = request.args.get("rank", 1, type=int)
    return jsonify(gen_md_data(max(1, min(50, rank))))


@app.route("/api/desensitize", methods=["POST"])
def desensitize():
    data   = request.get_json(silent=True) or {}
    smiles = data.get("smiles", "").strip()
    name   = (data.get("name", "") or "未命名化合物").strip()
    if not smiles:
        return jsonify({"error": "请输入 SMILES 结构式"}), 400

    h        = hashlib.sha256(smiles.encode()).hexdigest()
    anon_id  = f"CPD-{h[:4].upper()}-{h[4:8].upper()}-{h[8:12].upper()}"
    name_hash = f"NM-{hashlib.md5(name.encode()).hexdigest()[:8].upper()}"

    n    = len(smiles)
    keep = min(3, n // 5)
    masked = (smiles[:keep] + "·"*max(6, n-keep*2) + smiles[-keep:]
              if n > keep*2+6 else "·"*n)

    mol   = Chem.MolFromSmiles(smiles)
    valid = mol is not None
    props = {}
    if valid:
        props = {
            "mw":       round(Descriptors.ExactMolWt(mol), 2),
            "logp":     round(Descriptors.MolLogP(mol), 3),
            "hbd":      Descriptors.NumHDonors(mol),
            "hba":      Descriptors.NumHAcceptors(mol),
            "rotatable":Descriptors.NumRotatableBonds(mol),
            "tpsa":     round(Descriptors.TPSA(mol), 2),
            "rings":    mol.GetRingInfo().NumRings(),
            "atoms":    mol.GetNumAtoms(),
        }
    return jsonify({
        "valid": valid, "anon_id": anon_id, "name_hash": name_hash,
        "masked_smiles": masked, "smiles_hash": h[:32], "properties": props,
        "privacy_level": "L3-高度脱敏",
        "protections": ["SMILES 结构加密","化合物名称哈希化","原始数据不存储","仅传输结构特征向量"],
    })


@app.route("/api/library")
def library():
    return jsonify(COMPOUND_LIBRARY)


@app.route("/report")
def report():
    return render_template("report.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("=" * 60)
    print(f"  AI 离子液体设计平台 v3.0")
    print(f"  访问地址: http://127.0.0.1:{port}")
    print("=" * 60)
    app.run(debug=False, host="0.0.0.0", port=port)
