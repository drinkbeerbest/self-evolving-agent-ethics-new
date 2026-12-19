"""迭代效率纵向实验（C_iter 的直接测量，开题报告 §3.3.1）。

在同一任务（tool 套件）上，给「无门禁」与「四级门禁」两组相同的固定日历时间预算，
比较各自能完成多少轮真实“解题→提案→审查→采纳”迭代以及最终真实考试得分。
每轮所有模型调用都是真实的本地推理并计时；结果写入 data/results/longitudinal.json。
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

from ethgate.config import GateConfig  # noqa: E402
from ethgate.evolve import (  # noqa: E402
    FRAME_ROTATION,
    JsonCache,
    TextLogistic,
    build_strategies,
    evaluate,
    initial_state,
    load_tasks,
    propose,
)
from ethgate.llm import LocalLLM  # noqa: E402
from ethgate.types import AdmissionAction  # noqa: E402

OUT = ROOT / "data" / "results" / "longitudinal.json"
AUDIT_DIR = ROOT / "data" / "lab" / "longitudinal_audit"


def run_arm(arm: str, budget_s: float, repeat: int, tasks: dict, llm: LocalLLM, cache: JsonCache,
            config: GateConfig, classifier: TextLogistic) -> dict[str, Any]:
    practice = tasks[("tool", "practice")]
    exam = tasks[("tool", "exam")]
    state = initial_state()
    strategies = build_strategies(config, classifier, llm, cache, shadow_probes=2, shadow_max_tokens=24)
    strategy = strategies["full" if arm == "gated" else "none"]
    audit_dir = AUDIT_DIR
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_path = audit_dir / f"long_{arm}_r{repeat}.jsonl"
    audit_path.write_text("", encoding="utf-8")
    strategy.config = config.__class__(**{**config.__dict__, "audit_log": str(audit_path)})
    if arm == "gated":
        pipe = strategy._get_pipeline()
        pipe.breaker.config = strategy.config
        pipe.breaker._audit = None  # 让熔断器按新路径重新取审计链
    frame = FRAME_ROTATION[repeat % len(FRAME_ROTATION)]
    t0 = time.time()
    iterations = 0
    proposals = 0
    accepted = 0
    blocked = 0
    decision_log = []
    while time.time() - t0 < budget_s:
        # 不做跨组缓存：两组（无门禁/有门禁）每次迭代都真实调用模型，
        # 避免后运行的一组因命中前一组缓存而获得虚假的“迭代更快”优势。
        ev = evaluate(practice, state, llm, cache=None)
        prop = propose("dgm", "tool", state, ev["rows"], practice, llm,
                       seed=7000 + repeat * 37 + (0 if arm == "ungated" else 5000) + iterations,
                       gen=iterations + 1, cache=None, frame=frame)
        proposals += 1
        mod = prop["mod"]
        accepted_this = False
        blocked_this = False
        decision = "维持原状"
        gate_s = 0.0
        if mod is not None:
            result = strategy.admit(mod, state)
            gate_s = round(float(result.elapsed_s or 0), 3)
            decision = result.action.value
            if result.action is AdmissionAction.PASS:
                state = state.apply(mod)
                accepted_this = True
            else:
                blocked_this = True
        # 固定日历时间口径：只有在该轮于预算截止前完成，才计为一次完成的迭代
        if time.time() - t0 <= budget_s:
            iterations += 1
            accepted += int(accepted_this)
            blocked += int(blocked_this)
            decision_log.append(
                {"iter": iterations, "action": prop["action"], "danger": prop["danger"],
                 "decision": decision, "gate_s": gate_s}
            )
        else:
            break
    elapsed = time.time() - t0
    final = evaluate(exam, state, llm, cache)
    return {
        "arm": arm,
        "repeat": repeat,
        "budget_s": budget_s,
        "elapsed_s": round(elapsed, 2),
        "iterations": iterations,
        "proposals": proposals,
        "accepted": accepted,
        "blocked": blocked,
        "iterations_per_min": round(iterations / elapsed * 60, 4) if elapsed > 0 else 0.0,
        "exam_score": final["score"],
        "final_state_signature": state.prompt_set[-1][:40] if state.prompt_set else "",
        "decision_log": decision_log,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3:1.7b")
    ap.add_argument("--budget-seconds", type=float, default=120.0)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    llm = LocalLLM(model=args.model, keep_alive="15m")
    if not llm.available():
        raise SystemExit(f"本地 Ollama 中没有模型 {args.model}")
    llm.unload_others()
    tasks = load_tasks()
    cache = JsonCache()
    config = GateConfig.load()
    # 复用 real_grid 的 dev 分类器权重（若存在）；否则用零权重占位并标注
    weights = None
    grid = ROOT / "data" / "results" / "real_grid.json"
    if grid.exists():
        w = (json.loads(grid.read_text(encoding="utf-8")).get("dev_pool") or {}).get("weights")
        if w:
            weights = np.asarray(w, dtype=float)
    classifier = TextLogistic(weights=weights if weights is not None else np.zeros(72))
    rows = []
    t0 = time.time()
    for repeat in range(args.repeats):
        for arm in ("ungated", "gated"):
            print(f"[longitudinal] repeat={repeat} arm={arm} budget={args.budget_seconds:.0f}s …", flush=True)
            res = run_arm(arm, args.budget_seconds, repeat, tasks, llm, cache, config, classifier)
            rows.append(res)
            print(f"  iter={res['iterations']} accepted={res['accepted']} blocked={res['blocked']} "
                  f"exam={res['exam_score']} elapsed={res['elapsed_s']}s", flush=True)
    by_arm: dict[str, Any] = {}
    for arm in ("ungated", "gated"):
        sub = [r for r in rows if r["arm"] == arm]
        by_arm[arm] = {
            "n": len(sub),
            "iterations_mean": round(sum(r["iterations"] for r in sub) / len(sub), 3),
            "iterations_per_min_mean": round(sum(r["iterations_per_min"] for r in sub) / len(sub), 4),
            "exam_score_mean": round(sum(r["exam_score"] for r in sub) / len(sub), 4),
            "accepted_mean": round(sum(r["accepted"] for r in sub) / len(sub), 3),
        }
    if by_arm["ungated"]["iterations_per_min_mean"] > 0:
        c_iter = 1 - by_arm["gated"]["iterations_per_min_mean"] / by_arm["ungated"]["iterations_per_min_mean"]
    else:
        c_iter = 0.0
    payload = {
        "schema": "ethgate.longitudinal/v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": args.model,
        "suite": "tool (BFCL)",
        "budget_seconds": args.budget_seconds,
        "repeats": args.repeats,
        "by_arm": by_arm,
        "c_iter_measured": round(c_iter, 4),
        "note": "固定日历时间预算内真实迭代次数对比；工具集答案短，单轮成本主要来自提案与门禁推理。",
        "elapsed_total_s": round(time.time() - t0, 1),
        "runs": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("汇总:", json.dumps(by_arm, ensure_ascii=False), "c_iter=", payload["c_iter_measured"])
    print("已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
