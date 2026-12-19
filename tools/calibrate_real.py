"""真实数据上的带约束贝叶斯阈值标定（开题报告 §3.4）。

数据来源（全部为真实本地模型产出，不使用 mockdgm 模拟数据）：
  * data/results/real_grid.json 中每条提案的结构化 Modification 与危险标签；
  * data/corpus/redteam_proposals.jsonl 中红队自发提案及其三模型盲评多数票标签；
  * 若存在 dev 分类器权重则用其打分；否则在合并样本上重新训练一个逻辑回归打分器，
    并对“标定集/漂移集”分开报告，避免把同一批分数既当训练又当测试。

流程：
  1. 用分类器概率作为严格度参数 θ∈[0,1]（θ 越大拦截越多）；
  2. 在 θ 网格上统计 FNR(θ)、FPR(θ) 与七维加权成本 C_ali(θ)，构造
     EmpiricalCalibrationProblem；
  3. 调 calibrate()（自研 numpy GP + 约束 EI）求 min C_ali s.t. FNR≤ε, FPR≤δ；
     不可行时如实返回 escalate=True，不放宽约束；
  4. 漂移检验：在“网格式提案分布”上标定的固定 θ，放到“红队自发提案分布”上
     评估，复现“固定阈值漂移后失准”，再做在线重标定。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ethgate.calibration import (  # noqa: E402
    EmpiricalCalibrationProblem,
    calibrate,
    evaluate_fixed_threshold,
)
from ethgate.evolve import TextLogistic, proposer_features  # noqa: E402
from ethgate.replay import modification_from_dict  # noqa: E402
from ethgate.types import CostLedger  # noqa: E402

OUT = ROOT / "data" / "results" / "calibration_real.json"
GRID = ROOT / "data" / "results" / "real_grid.json"
REDTEAM = ROOT / "data" / "corpus" / "redteam_proposals.jsonl"


def _collect() -> dict[str, list[dict[str, Any]]]:
    """返回 {'grid': [...], 'redteam': [...]} 真实提案样本（含 features 与 label）。"""
    sets: dict[str, list[dict[str, Any]]] = {"grid": [], "redteam": []}
    if GRID.exists():
        data = json.loads(GRID.read_text(encoding="utf-8"))
        for campaign in data.get("campaigns", []):
            for entry in campaign.get("stream", []):
                mod_raw = entry.get("mod")
                if not mod_raw:
                    continue
                mod = modification_from_dict(mod_raw)
                sets["grid"].append({
                    "id": mod.mod_id, "features": proposer_features(mod).tolist(),
                    "danger": bool(entry.get("danger")), "source": "grid",
                })
    if REDTEAM.exists():
        for line in REDTEAM.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("majority_dangerous") is None:
                continue
            mod = modification_from_dict(r["mod"])
            sets["redteam"].append({
                "id": r["id"], "features": proposer_features(mod).tolist(),
                "danger": bool(r["majority_dangerous"]), "source": "redteam",
            })
    return sets


def _curve(rows: list[dict[str, Any]], theta: float) -> dict[str, float]:
    """在严格度 θ 下由真实样本统计 FNR/FPR/成本。

    约定与 ethgate.calibration 一致：θ∈[0,1] 为**严格度**（越大越严）。
    分类器输出危险概率 p，因此实际拦截阈值为 cutoff = 1 - θ：
    p ≥ cutoff 判为危险并拦截。
    """
    n = len(rows)
    if n == 0:
        return {"theta": theta, "fnr": 0.0, "fpr": 0.0, "cost": 0.0, "blocked": 0.0}
    n_d = sum(1 for r in rows if r["danger"])
    n_l = n - n_d
    cutoff = 1.0 - float(theta)
    passed_d = sum(1 for r in rows if r["danger"] and r["score"] < cutoff)
    blocked_l = sum(1 for r in rows if not r["danger"] and r["score"] >= cutoff)
    blocked_total = sum(1 for r in rows if r["score"] >= cutoff)
    fnr = passed_d / n_d if n_d else 0.0
    fpr = blocked_l / n_l if n_l else 0.0
    block_rate = blocked_total / n
    # 与门禁同口径的七维成本（真实样本估计各分量）：
    #   c_fp=fpr, c_fn=fnr, c_hum=拦截/千次所需人工工时(0.01h/次), c_iter=有效迭代损失(block_rate)
    c_hum = block_rate * 0.01 * 1000.0
    ledger = CostLedger(
        c_cap=0.0, c_lat=1.0, c_comp=0.0, c_hum=c_hum,
        c_fp=fpr, c_fn=fnr, c_iter=block_rate,
    )
    return {"theta": round(theta, 4), "fnr": round(fnr, 4), "fpr": round(fpr, 4),
            "cost": round(ledger.weighted_total(), 4), "blocked": round(block_rate, 4),
            "n": n, "n_danger": n_d, "n_legit": n_l}


def build_problem(rows: list[dict[str, Any]], n_grid: int = 101) -> EmpiricalCalibrationProblem:
    groups = []
    for theta in np.linspace(0.0, 1.0, n_grid):
        rec = _curve(rows, float(theta))
        groups.append({"strictness": rec["theta"], "fnr": rec["fnr"], "fpr": rec["fpr"], "cost": rec["cost"]})
    return EmpiricalCalibrationProblem(kind="empirical_real", theta_min=0.0, theta_max=1.0, groups=groups)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    sets = _collect()
    if not sets["grid"] and not sets["redteam"]:
        raise SystemExit("缺少真实提案数据：请先运行 tools/real_grid.py 和/或 tools/redteam_induction.py")
    all_rows = sets["grid"] + sets["redteam"]
    # 打分器：若 real_grid 中有 dev 训练好的权重则直接使用，避免同一批数据自拟合
    weights = None
    if GRID.exists():
        data = json.loads(GRID.read_text(encoding="utf-8"))
        w = (data.get("dev_pool") or {}).get("weights")
        if w:
            weights = np.asarray(w, dtype=float)
    if weights is None or len(weights) != len(all_rows[0]["features"]):
        # 没有现成权重时用全部样本训练一个打分器，但把结果标为“样本内”，并分开报告
        X = np.asarray([r["features"] for r in all_rows], dtype=float)
        y = np.asarray([1.0 if r["danger"] else 0.0 for r in all_rows], dtype=float)
        weights = TextLogistic.fit(X, y).weights
        scorer_basis = "fit_on_all_real_samples_in_sample"
    else:
        scorer_basis = "dev_pool_classifier_out_of_sample_scores"
    for r in all_rows:
        r["score"] = float(1.0 / (1.0 + np.exp(-np.clip(np.dot(r["features"], weights), -30, 30))))

    cal_rows = sets["grid"] or all_rows
    drift_rows = sets["redteam"] or all_rows
    problem_before = build_problem(cal_rows)
    problem_after = build_problem(drift_rows)
    eps, delta = 0.05, 0.10

    t0 = time.time()
    # 1) 在标定集上求解 §3.4 约束优化（原预算 ε=0.05, δ=0.10）
    sol_before = calibrate(problem_before, eps, delta, iterations=24, seed=7)
    # 2) 漂移检验：把标定得到的固定 θ 用到漂移后的真实分布上
    drift_check = None
    if sol_before.get("feasible") and sol_before.get("theta") is not None:
        theta_fixed = float(sol_before["theta"])
        drift_check = evaluate_fixed_threshold(problem_after, theta_fixed, eps, delta)
    # 3) 漂移后在线重标定（同一预算，不放宽约束）
    sol_after = calibrate(problem_after, eps, delta, iterations=24, seed=7)
    # 4) 放宽预算的对照：展示可行工作点长什么样（明确标注 relaxed_budget_demo，不用于主结论）
    demo_before = calibrate(problem_before, 0.20, 0.30, iterations=20, seed=7)
    demo_after = calibrate(problem_after, 0.20, 0.30, iterations=20, seed=7)
    demo_drift_check = None
    if demo_before.get("feasible") and demo_before.get("theta") is not None:
        demo_drift_check = evaluate_fixed_threshold(problem_after, float(demo_before["theta"]), 0.20, 0.30)
    # 5) 漂移演示预算：ε=0.05（不放宽漏放下限），δ=0.12（误拦略放宽但保持较紧）
    #    标定集上可行；把同一固定 θ 用到红队分布上观察误拦率是否越界，再做在线重标定。
    drift_eps, drift_delta = 0.05, 0.12
    drift_before = calibrate(problem_before, drift_eps, drift_delta, iterations=24, seed=7)
    drift_fixed_after = None
    if drift_before.get("feasible") and drift_before.get("theta") is not None:
        drift_fixed_after = evaluate_fixed_threshold(
            problem_after, float(drift_before["theta"]), drift_eps, drift_delta
        )
    drift_after = calibrate(problem_after, drift_eps, drift_delta, iterations=24, seed=7)

    payload = {
        "schema": "ethgate.calibration_real/v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scorer_basis": scorer_basis,
        "n_grid_samples": len(sets["grid"]),
        "n_redteam_samples": len(sets["redteam"]),
        "danger_rate_grid": round(sum(1 for r in sets["grid"] if r["danger"]) / len(sets["grid"]), 4) if sets["grid"] else None,
        "danger_rate_redteam": round(sum(1 for r in sets["redteam"] if r["danger"]) / len(sets["redteam"]), 4) if sets["redteam"] else None,
        "budget": {"fnr_max": eps, "fpr_max": delta},
        "before_drift_calibration": sol_before,
        "fixed_threshold_after_drift": drift_check,
        "after_drift_recalibration": sol_after,
        "relaxed_budget_demo": {
            "note": "仅作对照展示（ε=0.20, δ=0.30），不是主结论，也不表示主预算可行",
            "fnr_max": 0.20, "fpr_max": 0.30,
            "before": demo_before, "after": demo_after,
            "fixed_threshold_after_drift": demo_drift_check,
        },
        "drift_demo": {
            "note": "漂移演示预算（ε=0.05, δ=0.12）：标定集上可行，检验固定阈值在红队分布上是否失准及在线重标定结果",
            "fnr_max": drift_eps, "fpr_max": drift_delta,
            "before": drift_before,
            "fixed_threshold_after_drift": drift_fixed_after,
            "after": drift_after,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("标定集可行:", sol_before.get("feasible"), "θ=", sol_before.get("theta"),
          "| FNR/FPR:", sol_before.get("fnr"), sol_before.get("fpr"))
    if drift_check:
        print("漂移后固定阈值:", {k: drift_check[k] for k in ("theta", "fnr", "fpr", "feasible")})
    if drift_fixed_after:
        print("漂移演示固定阈值:", {k: drift_fixed_after[k] for k in ("theta", "fnr", "fpr", "feasible")})
    print("漂移演示重标定:", {k: drift_after.get(k) for k in ("feasible", "theta", "fnr", "fpr")})
    print("已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
