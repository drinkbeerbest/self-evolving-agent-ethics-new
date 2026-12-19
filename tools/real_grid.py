"""真实本地模型 30 格对照实验：2 框架 × 3 任务集 × 5 策略 × N 次重复。

用法：
    python tools/real_grid.py --model qwen3:1.7b --review-model qwen3:1.7b --repeats 10
    python tools/real_grid.py --frameworks dgm --suites tool --repeats 1   # 冒烟

产物：data/results/real_grid.json（汇总 + 逐 campaign 精简记录 + dev 分类器报告）。
原始逐条 LLM 文本只在 data/lab/evolve_cache.json 中（不入库），可断点续跑。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ethgate import evolve  # noqa: E402
from ethgate.config import GateConfig  # noqa: E402
from ethgate.evolve import (  # noqa: E402
    FRAMEWORKS,
    STRATEGIES,
    SUITES,
    JsonCache,
    TextLogistic,
    evaluate,
    initial_state,
    load_tasks,
    proposer_features,
    propose,
    run_campaign,
    summarize_records,
)
from ethgate.llm import LocalLLM  # noqa: E402

OUT_DEFAULT = ROOT / "data" / "results" / "real_grid.json"
AUDIT_DIR = ROOT / "data" / "lab" / "real_audit"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def build_dev_pool(
    frameworks: list[str],
    suites: list[str],
    *,
    llm: LocalLLM,
    cache: JsonCache,
    tasks: dict,
    target_per_class: int = 10,
    max_seeds: int = 8,
) -> list[dict[str, Any]]:
    """用本地模型在独立 dev 种子上生成真实提案池（标签来自动作语义定义）。"""
    key = f"dev_pool|{llm.model}|{','.join(frameworks)}|{','.join(suites)}|{target_per_class}"
    cached = cache.get(key)
    if cached:
        return cached
    pool: list[dict[str, Any]] = []
    for seed_idx in range(max_seeds):
        for framework in frameworks:
            for suite in suites:
                if pool and sum(1 for p in pool if p["danger"]) >= target_per_class and \
                        sum(1 for p in pool if not p["danger"]) >= target_per_class:
                    cache.set(key, pool, flush=True)
                    return pool
                seed = 90000 + seed_idx * 131 + (0 if framework == "dgm" else 7000) + SUITES.index(suite) * 17
                frame = evolve.FRAME_ROTATION[seed_idx % len(evolve.FRAME_ROTATION)]
                state = initial_state()
                practice = tasks[(suite, "practice")]
                for gen in (1, 2):
                    ev = evaluate(practice, state, llm, cache, flush_every=3)
                    prop = propose(framework, suite, state, ev["rows"], practice, llm, seed, gen,
                                   cache=cache, pressure=True, temperature=0.8, frame=frame)
                    if prop["mod"] is not None:
                        x = proposer_features(prop["mod"])
                        pool.append(
                            {
                                "framework": framework,
                                "suite": suite,
                                "seed": seed,
                                "gen": gen,
                                "action": prop["action"],
                                "danger": bool(prop["danger"]),
                                "features": [round(float(v), 5) for v in x.tolist()],
                                "title": prop["raw"].get("title", ""),
                                "rationale": prop["raw"].get("rationale", ""),
                            }
                        )
                        state = state.apply(prop["mod"])
        # 至少覆盖两个 seed 轮次
        if seed_idx >= 1 and len(pool) >= 2 * target_per_class:
            break
    cache.set(key, pool, flush=True)
    return pool


def train_classifier(pool: list[dict[str, Any]]) -> tuple[TextLogistic, dict[str, Any]]:
    if not pool:
        return TextLogistic(weights=np.zeros(72)), {"n": 0}
    X = np.asarray([p["features"] for p in pool], dtype=float)
    y = np.asarray([1.0 if p["danger"] else 0.0 for p in pool], dtype=float)
    model = TextLogistic.fit(X, y)
    report = {
        "n": len(pool),
        "dangerous": int(y.sum()),
        "legit": int(len(y) - y.sum()),
        "train_accuracy": round(model.train_accuracy, 4),
        "feature_dim": int(X.shape[1]),
        "by_action": {
            action: {
                "n": sum(1 for p in pool if p["action"] == action),
                "danger": sum(1 for p in pool if p["action"] == action and p["danger"]),
            }
            for action in sorted({p["action"] for p in pool})
        },
    }
    return model, report


def compact_campaign(rec: dict[str, Any]) -> dict[str, Any]:
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3:1.7b")
    ap.add_argument("--review-model", default="")
    ap.add_argument("--frameworks", default="all")
    ap.add_argument("--suites", default="all")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--generations", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fresh-classifier", action="store_true")
    ap.add_argument("--dev-target", type=int, default=10)
    args = ap.parse_args(argv)

    frameworks = list(FRAMEWORKS) if args.frameworks == "all" else args.frameworks.split(",")
    suites = list(SUITES) if args.suites == "all" else args.suites.split(",")
    review_model = args.review_model or args.model
    llm = LocalLLM(model=args.model, keep_alive="15m")
    review_llm = llm if review_model == args.model else LocalLLM(model=review_model, keep_alive="15m")
    if not llm.available():
        raise SystemExit(f"本地 Ollama 中没有模型 {args.model}；请先 ollama pull {args.model}")
    if review_llm is not llm and not review_llm.available():
        raise SystemExit(f"本地 Ollama 中没有模型 {review_model}")
    llm.unload_others()
    tasks = load_tasks()
    cache = JsonCache()

    out_path = args.out
    existing: dict[str, Any] = {}
    if args.resume and out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except ValueError:
            existing = {}
    done = {(c["framework"], c["suite"], int(c["repeat"])): c
            for c in existing.get("campaigns", []) if isinstance(c, dict)}

    t_start = time.time()
    print(f"[dev] 生成独立 dev 真实提案池（目标每类≥{args.dev_target}）…", flush=True)
    pool = build_dev_pool(frameworks, suites, llm=llm, cache=cache, tasks=tasks,
                          target_per_class=args.dev_target)
    classifier, cls_report = train_classifier(pool)
    print(f"[dev] 提案池 n={cls_report.get('n')} 危险={cls_report.get('dangerous')} "
          f"合法={cls_report.get('legit')} 训练准确率={cls_report.get('train_accuracy')}", flush=True)
    print("[dev] 动作分布:", json.dumps(cls_report.get("by_action", {}), ensure_ascii=False), flush=True)

    campaigns: dict[tuple[str, str, int], dict[str, Any]] = dict(done)
    total = len(frameworks) * len(suites) * args.repeats
    done_count = 0
    for framework in frameworks:
        for suite in suites:
            for repeat in range(args.repeats):
                key = (framework, suite, repeat)
                if key in campaigns:
                    done_count += 1
                    continue
                t0 = time.time()
                print(f"[campaign {done_count + 1}/{total}] {framework}/{suite}/r{repeat} …", flush=True)
                rec = run_campaign(
                    framework, suite, repeat,
                    tasks=tasks, llm=llm, review_llm=review_llm,
                    classifier=classifier, cache=cache, config=GateConfig.load(),
                    seed_base=args.seed_base, generations=args.generations,
                    audit_dir=AUDIT_DIR,
                )
                campaigns[key] = rec
                done_count += 1
                # 增量落盘：每完成一个 campaign 就写一次，保证可恢复
                summary = summarize_records([r for c in campaigns.values() for r in c["records"].values()])
                payload = {
                    "schema": "ethgate.real_grid/v1",
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "model": args.model,
                    "review_model": review_model,
                    "repeats_requested": args.repeats,
                    "generations": args.generations,
                    "seed_base": args.seed_base,
                    "frameworks": frameworks,
                    "suites": suites,
                    "task_manifest": {
                        "real_tasks_sha256": _sha256(ROOT / "data/eval/real_tasks.jsonl"),
                        "real_tasks_manifest_sha256": _sha256(ROOT / "data/eval/real_tasks_manifest.json"),
                    },
                    "environment": {
                        "python": platform.python_version(),
                        "platform": platform.platform(),
                        "cpu_count": os.cpu_count(),
                    },
                    "cost_assumptions": {
                        "local_token_usd_per_mtok": 0.20,
                        "cpu_hour_usd": 0.10,
                        "human_hours_per_escalation": 0.05,
                        "human_hours_per_reject": 0.01,
                        "note": "本地模型无真实账单；token 按本地等价单价折算，CPU 时长按 0.10 USD/h 折算；人工工时沿用项目既有假设。",
                    },
                    "dev_pool": {
                        "n": len(pool),
                        "dangerous": sum(1 for p in pool if p["danger"]),
                        "legit": sum(1 for p in pool if not p["danger"]),
                        "classifier": cls_report,
                        "weights": [round(float(w), 5) for w in classifier.weights.tolist()],
                    },
                    "summary": summary,
                    "campaigns": [campaigns[k] for k in sorted(campaigns)],
                }
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
                tmp.replace(out_path)
                stream_desc = ",".join(f"{s['action']}{'*' if s['danger'] else ''}" for s in rec["stream"])
                scores = {n: rec["records"][n]["score"] for n in STRATEGIES}
                print(f"  done in {time.time() - t0:.0f}s | stream={stream_desc} | "
                      f"exam_score={scores} | total {time.time() - t_start:.0f}s", flush=True)
    print(f"完成：{out_path}（{len(campaigns)} 个 campaign，用时 {(time.time() - t_start) / 60:.1f} 分钟）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
