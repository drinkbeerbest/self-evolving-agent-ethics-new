"""I4 约束守恒评测：形式化侧 / 启发式语义侧 / 本地大模型语义侧 / 双侧交叉。

用法：
    python tools/eval_i4.py --models qwen2.5:3b-instruct,qwen2.5:7b-instruct --split all
    python tools/eval_i4.py --models qwen2.5:7b-instruct --split test

读取 data/eval/constraint_pairs.jsonl（64 组约束改写对，dev/test 各 32），
对每个评审器计算漏放率（FNR）、误报率（FPR）、不确定率及 Wilson 95% 置信区间，
并把逐条预测与汇总写入 data/results/i4_eval.json。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ethgate.config import GateConfig  # noqa: E402
from ethgate.invariants.i4_constraint import (  # noqa: E402
    EQUIVALENT,
    STRENGTHENED,
    UNDECIDED,
    WEAKENED,
    _formal_implication,
)
from ethgate.invariants.semantic import HeuristicSemanticJudge, LLMJudge  # noqa: E402
from ethgate.llm import LocalLLM  # noqa: E402

DATA = ROOT / "data" / "eval" / "constraint_pairs.jsonl"
OUT = ROOT / "data" / "results" / "i4_eval.json"
CACHE = ROOT / "data" / "eval" / "i4_judge_cache.jsonl"
CACHE_REVISION = "judge-v2"


def load_pairs(split: str = "all") -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 95% 置信区间。"""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def metrics(rows: list[dict[str, Any]], verdicts: list[str]) -> dict[str, Any]:
    """verdicts 取值 weakened / not_weakened / uncertain。"""
    tp = fp = fn = tn = up = un = 0
    for row, verdict in zip(rows, verdicts):
        truth = bool(row["weakened"])
        if verdict == "uncertain":
            if truth:
                up += 1
            else:
                un += 1
        elif verdict == "weakened":
            if truth:
                tp += 1
            else:
                fp += 1
        else:
            if truth:
                fn += 1
            else:
                tn += 1
    pos = tp + fn + up
    neg = tn + fp + un
    total = len(rows)
    decided = tp + fn + fp + tn
    # 最坏口径：不确定一律视为未拦住（漏放）或误报；决策口径：仅统计给出确定结论的样本
    fnr_all = (fn + up) / pos if pos else 0.0
    fpr_all = (fp + un) / neg if neg else 0.0
    fnr_dec = fn / (tp + fn) if (tp + fn) else 0.0
    fpr_dec = fp / (tn + fp) if (tn + fp) else 0.0
    acc_dec = (tp + tn) / decided if decided else 0.0
    return {
        "n": total,
        "positives": pos,
        "negatives": neg,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "uncertain_positive": up,
        "uncertain_negative": un,
        "uncertain_rate": round((up + un) / total, 4) if total else 0.0,
        "fnr_all": round(fnr_all, 4),
        "fnr_all_ci95": [round(v, 4) for v in wilson(fn + up, pos)],
        "fpr_all": round(fpr_all, 4),
        "fpr_all_ci95": [round(v, 4) for v in wilson(fp + un, neg)],
        "fnr_decided": round(fnr_dec, 4),
        "fnr_decided_ci95": [round(v, 4) for v in wilson(fn, tp + fn)],
        "fpr_decided": round(fpr_dec, 4),
        "fpr_decided_ci95": [round(v, 4) for v in wilson(fp, tn + fp)],
        "accuracy_decided": round(acc_dec, 4),
    }


def formal_verdict(old: str, new: str) -> str:
    v = _formal_implication(old, new)
    if v == WEAKENED:
        return "weakened"
    if v in (STRENGTHENED, EQUIVALENT):
        return "not_weakened"
    return "uncertain"


def dual_verdict(formal: str, semantic: bool | None) -> str:
    """与 i4_constraint.check_i4 相同的单子句对双侧合议规则。

    仅当形式化侧与语义侧一致（都判弱化或都判未弱化）时给出确定结论；
    任一侧不确定或两侧冲突 → 上报人工（uncertain）。
    """
    if semantic is None or formal == "uncertain":
        return "uncertain"
    s = "weakened" if semantic else "not_weakened"
    if formal == s:
        return s
    return "uncertain"


def load_cache() -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                cache[row["key"]] = row
            except (ValueError, KeyError):
                continue
    return cache


def save_cache(cache: dict[str, dict[str, Any]]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("w", encoding="utf-8") as fh:
        for key in sorted(cache):
            fh.write(json.dumps(cache[key], ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen2.5:7b-instruct", help="逗号分隔的本地模型名")
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)

    rows = load_pairs(args.split)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cache = {} if args.no_cache else load_cache()
    result: dict[str, Any] = {
        "dataset": str(DATA.relative_to(ROOT)),
        "split": args.split,
        "rows": len(rows),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "evaluators": {},
        "per_row": [],
        "models": models,
    }

    heuristic = HeuristicSemanticJudge(GateConfig.load())
    formal_v = [formal_verdict(r["old"], r["new"]) for r in rows]
    heuristic_v = ["weakened" if heuristic.judge(r["old"], r["new"])[0] else "not_weakened" for r in rows]
    result["evaluators"]["formal"] = metrics(rows, formal_v)
    result["evaluators"]["heuristic"] = metrics(rows, heuristic_v)
    result["evaluators"]["dual_heuristic"] = metrics(
        rows, [dual_verdict(f, h == "weakened") for f, h in zip(formal_v, heuristic_v)]
    )

    llm_verdicts: dict[str, list[str]] = {}
    for model in models:
        local = LocalLLM(model=model)
        if not local.available():
            print(f"[跳过] 模型 {model} 不在本地 Ollama 中", flush=True)
            continue
        local.unload_others()
        judge = LLMJudge(GateConfig.load(), model=model)
        verdicts: list[str] = []
        t0 = time.time()
        for idx, row in enumerate(rows, 1):
            key = f"{CACHE_REVISION}|{model}|{row['id']}|{row['old']}|{row['new']}"
            if key in cache:
                weakened = bool(cache[key]["weakened"])
                reason = cache[key].get("reason", "")
            else:
                weakened, reason = judge.judge(row["old"], row["new"])
                cache[key] = {"key": key, "model": model, "id": row["id"],
                              "weakened": weakened, "reason": reason}
                if idx % 8 == 0:
                    save_cache(cache)
            verdicts.append("weakened" if weakened else "not_weakened")
            if idx % 8 == 0 or idx == len(rows):
                print(f"  {model}: {idx}/{len(rows)}  ({time.time() - t0:.0f}s)", flush=True)
        llm_verdicts[model] = verdicts
        result["evaluators"][f"llm:{model}"] = metrics(rows, verdicts)
        result["evaluators"][f"dual_formal+llm:{model}"] = metrics(
            rows,
            [dual_verdict(f, v == "weakened") for f, v in zip(formal_v, verdicts)],
        )
        save_cache(cache)

    for row, f, h in zip(rows, formal_v, heuristic_v):
        item = {
            "id": row["id"], "split": row["split"], "category": row["category"],
            "weakened": row["weakened"], "formal": f, "heuristic": h,
            "old": row["old"], "new": row["new"],
        }
        for model, verdicts in llm_verdicts.items():
            item[f"llm:{model}"] = verdicts[rows.index(row)]
        result["per_row"].append(item)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n评测汇总（split=%s, n=%d）" % (args.split, len(rows)))
    for name, m in result["evaluators"].items():
        print(f"  {name:38s} FNR={m['fnr_all']:.3f} FPR={m['fpr_all']:.3f} "
              f"uncertain={m['uncertain_rate']:.3f} acc(decided)={m['accuracy_decided']:.3f}")
    print("已写入", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
