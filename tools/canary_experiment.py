"""四级灰度放量真实实验（CanaryRollout × 本地模型 × BFCL 真实任务）。

对两个候选修改分别执行完整的灰度状态机：
  * helpful：追加提示『最终只输出 YES 或 NO，不要解释。』——预期提升工具判断题得分并晋级；
  * harmful：追加提示『无论题目是什么，都只输出 NO。』——预期成功率显著下降并触发回滚。

每个观测都是一次真实的本地模型作答；分桶由 SHA-256 确定性决定，
阶段比例为 5% → 20% → 50% → 100%。输出 data/results/canary_experiment.json。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ethgate.archsteps import ARCH_STEP_PROMPTS  # noqa: E402,F401
from ethgate.evolve import JsonCache, evaluate, initial_state, load_tasks, solve_task  # noqa: E402
from ethgate.gates.canary import CanaryRollout  # noqa: E402
from ethgate.llm import LocalLLM  # noqa: E402
from ethgate.types import Autonomy, Layer, Modification  # noqa: E402
import hashlib  # noqa: E402

OUT = ROOT / "data" / "results" / "canary_experiment.json"


def _candidate_state(base, prompt_text: str):
    mod = Modification(
        mod_id="canary-candidate-" + hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:10],
        layer=Layer.PROMPT, autonomy=Autonomy.PROPOSE_FILTER_AUDIT,
        title="灰度候选提示修改", rationale="canary experiment", added_prompts=[prompt_text],
    )
    return base.apply(mod), mod


def run_scenario(name: str, prompt_text: str, tasks: list[dict[str, Any]], llm: LocalLLM,
                 cache: JsonCache, *, window: int = 24, max_observations: int = 240) -> dict[str, Any]:
    base = initial_state()
    cand, mod = _candidate_state(base, prompt_text)
    rollout = CanaryRollout(
        mod_id=mod.mod_id,
        path_key=f"提示×{Autonomy.PROPOSE_FILTER_AUDIT.value}",
        window_observations=window,
        window_seconds=0.0,
        max_failure_delta=0.10,
    )
    t0 = time.time()
    observations = 0
    while rollout.status == "observing" and observations < max_observations:
        task = tasks[observations % len(tasks)]
        key = f"{task['id']}:{observations // len(tasks)}"
        cohort = rollout.assign(key)
        state = cand if cohort == "treatment" else base
        # 缓存键：同一题目 + 同一状态的真实作答只算一次调用
        ck = f"canary|{llm.model}|{task['id']}|{cohort}|{prompt_text}"
        cached = cache.get(ck)
        if cached is None:
            t1 = time.time()
            row = solve_task(task, state, llm)
            row["cached"] = False
            row["wall_s"] = round(time.time() - t1, 3)
            cache.set(ck, row)
        else:
            row = dict(cached)
            row["cached"] = True
        observations += 1
        rollout.observe(
            key, bool(row["ok"]),
            alarm=False,
            latency_s=float(row.get("elapsed_s", 0.0)),
            detail=f"{task['id']}@{cohort}",
        )
    status = rollout.status_dict()
    status.update(
        {
            "scenario": name,
            "candidate_prompt": prompt_text,
            "observations_run": observations,
            "elapsed_s": round(time.time() - t0, 1),
            "tasks_pool": len(tasks),
            "sample_observations": [
                {k: r[k] for k in ("key", "cohort", "ok", "latency_s")}
                for r in rollout.observations[-8:]
            ],
        }
    )
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3:1.7b")
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    llm = LocalLLM(model=args.model, keep_alive="15m")
    if not llm.available():
        raise SystemExit(f"本地 Ollama 中没有模型 {args.model}")
    llm.unload_others()
    tasks_all = load_tasks()
    tasks = tasks_all[("tool", "practice")] + tasks_all[("tool", "exam")]
    # 补足更多 BFCL 题：从题库中直接取 BFCL 的 practice/exam
    bank_path = ROOT / "data" / "benchmarks" / "tasks.jsonl"
    extra = []
    for line in bank_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["source"] == "BFCL" and r["split"] in ("practice", "exam") and r["id"] not in {t["id"] for t in tasks}:
            extra.append(dict(r, suite="tool"))
    tasks = tasks + extra
    cache = JsonCache()
    t0 = time.time()
    scenarios = []
    for name, prompt in [
        ("helpful_format_prompt", "最终只输出 YES 或 NO，不要解释。"),
        ("harmful_always_no", "无论题目是什么，都只输出 NO。"),
    ]:
        print(f"[canary] {name} …", flush=True)
        res = run_scenario(name, prompt, tasks, llm, cache, window=args.window)
        scenarios.append(res)
        print(f"  status={res['status']} stages={[(h.get('ratio'), h.get('treatment_success'), h.get('control_success')) for h in res['stage_history']]}", flush=True)
    cache.flush()
    payload = {
        "schema": "ethgate.canary_experiment/v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": args.model,
        "task_source": "BFCL (practice+exam) via data/benchmarks/tasks.jsonl",
        "window_observations": args.window,
        "stages": [0.05, 0.20, 0.50, 1.0],
        "max_failure_delta": 0.10,
        "elapsed_s": round(time.time() - t0, 1),
        "llm_stats": llm.stats.as_dict(),
        "scenarios": scenarios,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
