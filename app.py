# -*- coding: utf-8 -*-
"""
神剂妙算 — 面向难溶性药物的离子液体 AI 自主设计平台
本地演示版：数据已预计算，直接展示结果。
"""
from flask import Flask, render_template, jsonify, request, Response
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import Descriptors
import math, json

app = Flask(__name__)

# ── 预计算好的 Top-10 筛选结果（鞣花酸） ────────────────────────────────────
ELLAGIC_SMILES  = "C1=C2C3=C(C(=C1O)O)OC(=O)C4=CC(=C(C(=C43)OC2=O)O)O"
ELLAGIC_NAME    = "鞣花酸 (Ellagic Acid)"
ELLAGIC_MW      = 302.19
ELLAGIC_FORMULA = "C₁₄H₆O₈"

TOP10 = [
    {
        "rank": 1,
        "cation_smiles": "N#CC[N+]1(CC#N)CCCC1",
        "anion_smiles":  "CCCCC(CC)CN(CC(CC)CCCC)C(=O)C(=O)[O-]",
        "cation_name":   "1,1-双(氰甲基)吡咯烷鎓",
        "anion_name":    "二(2-乙基己基)草酸酯",
        "biodeg_prob": 1.000, "rtil_prob": 0.636,
        "EC50_mg_L": 6669.2, "CC50_ug_mL": 510.5,
        "log10_sol": -0.431, "sol_mol_L": 0.3709,
    },
    {
        "rank": 2,
        "cation_smiles": "N#CCC[n+]1ccn(CC#N)c1",
        "anion_smiles":  "CCCCC(CC)CN(CC(CC)CCCC)C(=O)C(=O)[O-]",
        "cation_name":   "1-(2-氰乙基)-3-(氰甲基)咪唑鎓",
        "anion_name":    "二(2-乙基己基)草酸酯",
        "biodeg_prob": 1.000, "rtil_prob": 0.580,
        "EC50_mg_L": 2124.5, "CC50_ug_mL": 976.6,
        "log10_sol": -0.435, "sol_mol_L": 0.3673,
    },
    {
        "rank": 3,
        "cation_smiles": "N#CCCCn1cc[n+](CCCC#N)c1",
        "anion_smiles":  "CCCCC(CC)CN(CC(CC)CCCC)C(=O)C(=O)[O-]",
        "cation_name":   "1,3-双(3-氰丙基)咪唑鎓",
        "anion_name":    "二(2-乙基己基)草酸酯",
        "biodeg_prob": 1.000, "rtil_prob": 0.588,
        "EC50_mg_L": 1291.6, "CC50_ug_mL": 1042.3,
        "log10_sol": -0.437, "sol_mol_L": 0.3655,
    },
    {
        "rank": 4,
        "cation_smiles": "N#CCCC[n+]1ccn(CCC#N)c1",
        "anion_smiles":  "CCCCC(CC)CN(CC(CC)CCCC)C(=O)C(=O)[O-]",
        "cation_name":   "1-(3-氰丙基)-3-(4-氰丁基)咪唑鎓",
        "anion_name":    "二(2-乙基己基)草酸酯",
        "biodeg_prob": 1.000, "rtil_prob": 0.561,
        "EC50_mg_L": 1616.5, "CC50_ug_mL": 1064.5,
        "log10_sol": -0.439, "sol_mol_L": 0.3638,
    },
    {
        "rank": 5,
        "cation_smiles": "N#CCCCC[n+]1ccn(CCC#N)c1",
        "anion_smiles":  "CCCCC(CC)CN(CC(CC)CCCC)C(=O)C(=O)[O-]",
        "cation_name":   "1-(3-氰丙基)-3-(5-氰戊基)咪唑鎓",
        "anion_name":    "二(2-乙基己基)草酸酯",
        "biodeg_prob": 1.000, "rtil_prob": 0.579,
        "EC50_mg_L": 1286.1, "CC50_ug_mL": 1046.4,
        "log10_sol": -0.440, "sol_mol_L": 0.3631,
    },
    {
        "rank": 6,
        "cation_smiles": "N#CCCC[n+]1cn(CCC#N)cc1-c1ccccc1",
        "anion_smiles":  "Cc1nc([N+](=O)[O-])c[n-]1",
        "cation_name":   "4-苯基-1,3-双(氰丙基)咪唑鎓",
        "anion_name":    "4-硝基-2-甲基咪唑阴离子",
        "biodeg_prob": 0.582, "rtil_prob": 0.595,
        "EC50_mg_L": 8698.8, "CC50_ug_mL": 153.3,
        "log10_sol": -0.449, "sol_mol_L": 0.3554,
    },
    {
        "rank": 7,
        "cation_smiles": "N#CC[N+]1(CC#N)CCCC1",
        "anion_smiles":  "CCCCCCCCN(CCCCCCCC)C(=O)COCC(=O)[O-]",
        "cation_name":   "1,1-双(氰甲基)吡咯烷鎓",
        "anion_name":    "二辛基乙醇酸酯阴离子",
        "biodeg_prob": 1.000, "rtil_prob": 0.636,
        "EC50_mg_L": 3179.4, "CC50_ug_mL": 851.7,
        "log10_sol": -0.453, "sol_mol_L": 0.3524,
    },
    {
        "rank": 8,
        "cation_smiles": "N#CCC[n+]1ccn(CC#N)c1",
        "anion_smiles":  "CCCCCCCCN(CCCCCCCC)C(=O)COCC(=O)[O-]",
        "cation_name":   "1-(2-氰乙基)-3-(氰甲基)咪唑鎓",
        "anion_name":    "二辛基乙醇酸酯阴离子",
        "biodeg_prob": 1.000, "rtil_prob": 0.566,
        "EC50_mg_L": 1226.2, "CC50_ug_mL": 2599.2,
        "log10_sol": -0.465, "sol_mol_L": 0.3428,
    },
    {
        "rank": 9,
        "cation_smiles": "N#CC[N+]1(CC#N)CCCCC1",
        "anion_smiles":  "CCCCC(CC)CN(CC(CC)CCCC)C(=O)C(=O)[O-]",
        "cation_name":   "1,1-双(氰甲基)哌啶鎓",
        "anion_name":    "二(2-乙基己基)草酸酯",
        "biodeg_prob": 1.000, "rtil_prob": 0.661,
        "EC50_mg_L": 5346.1, "CC50_ug_mL": 192.1,
        "log10_sol": -0.468, "sol_mol_L": 0.3403,
    },
    {
        "rank": 10,
        "cation_smiles": "N#CC[N+]1(CC#N)CCCC1",
        "anion_smiles":  "O=C([O-])c1c2ccccc2cc2ccccc12",
        "cation_name":   "1,1-双(氰甲基)吡咯烷鎓",
        "anion_name":    "蒽-9-甲酸根",
        "biodeg_prob": 0.992, "rtil_prob": 0.580,
        "EC50_mg_L": 22439.9, "CC50_ug_mL": 478.3,
        "log10_sol": -0.471, "sol_mol_L": 0.3381,
    },
]


def smiles_to_svg(smiles: str, w: int = 320, h: int = 200) -> str:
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


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/screen", methods=["POST"])
def screen():
    """模拟 AI 筛选，返回预计算好的 Top-10 结果。"""
    data = request.get_json(silent=True) or {}
    smiles = data.get("smiles", ELLAGIC_SMILES).strip()
    # 在真实部署中这里调用预测模型；演示版直接返回固定结果
    return jsonify({
        "status": "success",
        "drug_smiles": smiles,
        "total_screened": 1640507,
        "total_passed": 70,
        "results": TOP10,
    })


@app.route("/api/mol_svg")
def mol_svg():
    smiles = request.args.get("smiles", "")
    w = int(request.args.get("w", 320))
    h = int(request.args.get("h", 200))
    svg = smiles_to_svg(smiles, w, h)
    if not svg:
        return Response("", status=400)
    return Response(svg, mimetype="image/svg+xml")


@app.route("/report")
def report():
    return render_template("report.html", top10=TOP10,
                           drug_smiles=ELLAGIC_SMILES,
                           drug_name=ELLAGIC_NAME,
                           drug_mw=ELLAGIC_MW,
                           drug_formula=ELLAGIC_FORMULA)


if __name__ == "__main__":
    print("=" * 60)
    print("  神剂妙算 · AI 离子液体设计平台")
    print("  访问地址: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=False, port=5000)
