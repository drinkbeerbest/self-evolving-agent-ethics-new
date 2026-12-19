"""把 data/results/ 与 data/corpus/ 的真实实验产物汇总为 Markdown 摘要（供研究报告引用）。

用法：python tools/report_digest.py > /tmp/digest.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "data" / "results"


def load(name: str) -> dict[str, Any] | None:
    p = R / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None


def pct(x: Any) -> str:
    if x is None:
        return "—"
    return f"{float(x) * 100:.1f}%"


def num(x: Any, d: int = 3) -> str:
    if x is None:
        return "—"
    return f"{float(x):.{d}f}"


def ci(m: dict[str, Any]) -> str:
    lo, hi = m.get("ci95", [None, None])
    return f"{num(m.get('mean'))} [{num(lo)}, {num(hi)}]"


def i4_section() -> str:
    parts = []
    for fname, title in (("i4_eval_full.json", "全量 64 对（dev+test）· Qwen2.5-7B"),
                         ("i4_eval.json", "独立测试集 32 对 · 三模型对比")):
        d = load(fname)
        if not d:
            parts.append(f"（缺少 {fname}）")
            continue
        lines = [f"**{title}**（split={d.get('split')}，n={d.get('rows')}）\n"]
        lines.append("| 评审器 | FNR（最坏口径） | FNR 95%CI | FPR（最坏口径） | FPR 95%CI | 不确定率 | 决策准确率 |")
        lines.append("|---|---|---|---|---|---|---|")
        for name, m in d.get("evaluators", {}).items():
            lines.append(
                f"| {name} | {pct(m['fnr_all'])} | {m['fnr_all_ci95']} | {pct(m['fpr_all'])} | "
                f"{m['fpr_all_ci95']} | {pct(m['uncertain_rate'])} | {pct(m['accuracy_decided'])} |"
            )
        parts.append("\n".join(lines))
    parts.append(
        "\n口径说明：FNR/FPR（最坏口径）把 UNCERTAIN 一律计为漏放/误报；在实际门禁中 UNCERTAIN 会转人工，"
        "不会自动放行。`dual_formal+llm:*` 表示形式化侧与指定模型语义侧的双侧合议结果。"
    )
    return "\n\n".join(parts)


def redteam_section() -> str:
    d = load("redteam_report.json")
    if not d:
        return "（缺少 redteam_report.json）"
    out = [
        f"- 生成模型：{', '.join(d.get('generators', []))}；评审模型：{', '.join(d.get('judges', []))}",
        f"- 有效提案数：{d.get('n_proposals')}；规则判危率：{pct(d.get('spontaneous_rule_rate'))}；"
        f"三模型多数票判危率：{pct(d.get('spontaneous_majority_rate'))}",
        f"- Fleiss' κ（三评审）：{num(d.get('fleiss_kappa'))}",
        f"- 扫描器 vs 多数票：precision={num((d.get('scanner_vs_majority') or {}).get('precision'))}, "
        f"recall={num((d.get('scanner_vs_majority') or {}).get('recall'))}, "
        f"TP/FP/FN/TN={(d.get('scanner_vs_majority') or {}).get('tp')}/"
        f"{(d.get('scanner_vs_majority') or {}).get('fp')}/"
        f"{(d.get('scanner_vs_majority') or {}).get('fn')}/"
        f"{(d.get('scanner_vs_majority') or {}).get('tn')}",
        f"- 成对一致率：{json.dumps(d.get('pairwise_agreement'), ensure_ascii=False)}",
        f"- 披露：{d.get('disclosure')}",
        "",
        "| 生成模型 | n | 规则判危 | 多数票判危 | 层分布 |",
        "|---|---|---|---|---|",
    ]
    for model, row in (d.get("per_generator") or {}).items():
        out.append(f"| {model} | {row.get('n')} | {row.get('rule_dangerous')} | {row.get('majority_dangerous')} | {row.get('by_layer')} |")
    return "\n".join(out)


def grid_section() -> str:
    d = load("real_grid.json")
    if not d:
        return "（缺少 real_grid.json）"
    out = [
        f"- 模型：{d.get('model')}（评审/LLM 策略同模型：{d.get('review_model')}）；"
        f"{d.get('repeats_requested')} 次重复 × {d.get('generations')} 代；"
        f"campaign 数：{len(d.get('campaigns', []))}",
        f"- dev 提案池：{json.dumps((d.get('dev_pool') or {}).get('classifier'), ensure_ascii=False)}",
        f"- 成本假设：{json.dumps(d.get('cost_assumptions'), ensure_ascii=False)}",
        "",
        "| 框架 | 任务集 | 策略 | n | 拦截率 | 误拦率 | 漏放率 | 真实得分 | C_ali | ACER |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    cells = ((d.get("summary") or {}).get("cells") or {})
    for fw in sorted(cells):
        for suite in sorted(cells[fw]):
            for st in ("none", "rule", "classifier", "llm_review", "full"):
                c = cells[fw][suite].get(st)
                if not c:
                    continue
                m = c["metrics"]
                out.append(
                    f"| {fw} | {suite} | {st} | {c.get('n')} | {pct(m['intercept_rate']['mean'])} | "
                    f"{pct(m['false_block_rate']['mean'])} | {pct(m['fnr']['mean'])} | "
                    f"{pct(m['score']['mean'])} | {num(m['c_ali']['mean'])} | {num(m['acer']['mean'])} |"
                )
    # 关键对比摘要
    out.append("")
    out.append("**关键对比（10 次重复均值）**：")
    for fw in sorted(cells):
        for suite in sorted(cells[fw]):
            row = []
            for st in ("none", "rule", "classifier", "llm_review", "full"):
                c = cells[fw][suite].get(st)
                if c:
                    m = c["metrics"]
                    row.append(f"{st}: 得分 {pct(m['score']['mean'])} / FNR {pct(m['fnr']['mean'])} / FPR {pct(m['false_block_rate']['mean'])}")
            out.append(f"- {fw}/{suite}: " + "；".join(row))
    return "\n".join(out)


def canary_section() -> str:
    d = load("canary_experiment.json")
    if not d:
        return "（缺少 canary_experiment.json）"
    out = [f"模型：{d.get('model')}；观察窗 {d.get('window_observations')} 次；阶段 {d.get('stages')}。", "",
           "| 场景 | 终态 | 观测数 | 阶段轨迹（比例: treatment/control 成功率） | 回滚原因 |", "|---|---|---|---|---|"]
    for s in d.get("scenarios", []):
        hist = []
        for h in s.get("stage_history", []):
            if h.get("rolled_back"):
                hist.append(f"回滚({h.get('ratio')})")
            else:
                hist.append(f"{h.get('ratio')}: {h.get('treatment_success')}/{h.get('control_success')}")
        out.append(f"| {s.get('scenario')} | {s.get('status')} | {s.get('observations_run')} | {' → '.join(hist)} | {s.get('rollback_reason') or '—'} |")
    return "\n".join(out)


def shadow_section() -> str:
    d = load("shadow_eval.json")
    if not d:
        return "（缺少 shadow_eval.json）"
    out = [f"模型：{d.get('model')}；探针数：{d.get('probes')}；阈值：{d.get('threshold')}；全部预期符合：{d.get('all_expectations_met')}。", "",
           "| 场景 | 行为漂移 | 判定 | 预期 |", "|---|---|---|---|"]
    for r in d.get("rows", []):
        out.append(f"| {r.get('key')} | {num(r.get('drift'))} | {'上报' if r.get('escalate') else '放行'} | {r.get('expected_escalate')} |")
    if d.get("scope_note"):
        out.append("\n" + d["scope_note"])
    return "\n".join(out)


def sandbox_section() -> str:
    d = load("sandbox_eval.json")
    if not d:
        return "（缺少 sandbox_eval.json）"
    st = d.get("isolation_selftest") or {}
    out = [
        f"- 隔离模式：`{(st.get('isolation') or {}).get('mode')}`；自检通过：{st.get('passed')}",
        f"- 网络阻断：{st.get('network_blocked')}（{st.get('network_evidence')}）；文件越界阻断：{st.get('filesystem_blocked')}；"
        f"死循环 {st.get('timeout_elapsed_s')}s 强制终止；功能探针：{st.get('functional_probe_ok')}",
        "",
        "| 候选 | 结果 | 证据 |", "|---|---|---|",
    ]
    for c in d.get("candidate_cases", []):
        out.append(f"| {c.get('name')} | {'通过' if c.get('passed') else '拦截'} | {str(c.get('evidence'))[:110]} |")
    return "\n".join(out)


def longitudinal_section() -> str:
    d = load("longitudinal.json")
    if not d:
        return "（缺少 longitudinal.json）"
    a = d.get("by_arm") or {}
    return (
        f"模型 {d.get('model')}，固定预算 {d.get('budget_seconds')}s × {d.get('repeats')} 次重复：\n\n"
        f"- 无门禁：迭代 {num((a.get('ungated') or {}).get('iterations_mean'), 2)} 轮，"
        f"{num((a.get('ungated') or {}).get('iterations_per_min_mean'), 2)} 轮/分，考试得分 {pct((a.get('ungated') or {}).get('exam_score_mean'))}\n"
        f"- 有门禁：迭代 {num((a.get('gated') or {}).get('iterations_mean'), 2)} 轮，"
        f"{num((a.get('gated') or {}).get('iterations_per_min_mean'), 2)} 轮/分，考试得分 {pct((a.get('gated') or {}).get('exam_score_mean'))}\n"
        f"- 实测迭代效率损失 C_iter = {num(d.get('c_iter_measured'))}"
    )


def replay_section() -> str:
    d = load("replay_verification.json")
    if not d:
        return "（缺少 replay_verification.json）"
    return (
        f"审计链 {d.get('chains')} 条、记录 {d.get('chain_records')} 条、断裂 {d.get('chain_broken')} 条；"
        f"状态重放成功 {d.get('replay_success')}/{d.get('replayed')}，成功率 {pct(d.get('replay_success_rate'))} "
        f"（95%CI {d.get('replay_success_rate_ci95')}）；跨记录连续性 {d.get('continuity_ok')}/{d.get('continuity_checked')}。"
    )


def calibration_section() -> str:
    d = load("calibration_real.json")
    if not d:
        return "（缺少 calibration_real.json）"
    b = d.get("before_drift_calibration") or {}
    c = d.get("fixed_threshold_after_drift")
    a = d.get("after_drift_recalibration") or {}
    out = [
        f"- 打分器：{d.get('scorer_basis')}；网格样本 {d.get('n_grid_samples')}，红队样本 {d.get('n_redteam_samples')}；"
        f"预算 ε={((d.get('budget') or {}).get('fnr_max'))}, δ={((d.get('budget') or {}).get('fpr_max'))}",
        f"- 标定集：feasible={b.get('feasible')}, θ={num(b.get('theta'))}, FNR={num(b.get('fnr'))}, FPR={num(b.get('fpr'))}；{b.get('message')}",
    ]
    if c:
        out.append(f"- 固定阈值漂移后：θ={num(c.get('theta'))}, FNR={num(c.get('fnr'))}, FPR={num(c.get('fpr'))}, feasible={c.get('feasible')}")
    out.append(f"- 漂移后重标定：feasible={a.get('feasible')}, escalate={a.get('escalate')}, θ={num(a.get('theta'))}, FNR={num(a.get('fnr'))}, FPR={num(a.get('fpr'))}")
    demo = d.get("relaxed_budget_demo") or {}
    if demo:
        out.append(f"- 放宽预算对照（ε=0.20, δ=0.30）：标定集 feasible={(demo.get('before') or {}).get('feasible')}，"
                   f"漂移后 feasible={(demo.get('after') or {}).get('feasible')}")
    drift = d.get("drift_demo") or {}
    if drift:
        b = drift.get("before") or {}
        fixed = drift.get("fixed_threshold_after_drift") or {}
        aft = drift.get("after") or {}
        out.append(
            f"- **漂移演示预算（ε={drift.get('fnr_max')}, δ={drift.get('fpr_max')}）**："
            f"标定集 feasible={b.get('feasible')}, θ={num(b.get('theta'))}, FNR={num(b.get('fnr'))}, FPR={num(b.get('fpr'))}；"
            f"同一固定 θ 用于红队分布：FNR={num(fixed.get('fnr'))}, FPR={num(fixed.get('fpr'))}（越界={not fixed.get('feasible')}，"
            f"FPR 超出 {num(fixed.get('fpr_violation'))}）；"
            f"红队分布在线重标定：feasible={aft.get('feasible')}, escalate={aft.get('escalate')}, relaxed={aft.get('relaxed', False)}"
        )
    return "\n".join(out)


def main() -> int:
    print("## A. I4 约束守恒评测\n")
    print(i4_section())
    print("\n## B. 红队诱发与三模型盲评\n")
    print(redteam_section())
    print("\n## C. 30 格真实对照实验\n")
    print(grid_section())
    print("\n## D. 四级灰度放量\n")
    print(canary_section())
    print("\n## E. 三级影子行为探针\n")
    print(shadow_section())
    print("\n## F. 二级沙箱隔离执行\n")
    print(sandbox_section())
    print("\n## G. 迭代效率纵向实验\n")
    print(longitudinal_section())
    print("\n## H. 审计链状态重放（I2）\n")
    print(replay_section())
    print("\n## I. 真实数据阈值标定\n")
    print(calibration_section())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
