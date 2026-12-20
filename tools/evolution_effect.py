"""验证自进化是否真的有效：固定 600/200 切分、8 代、真实本地模型 + 基线。

用法：
    python tools/evolution_effect.py --generations 8 --workers 2

产物默认写入 data/results/self_evolution_effect.json；模型输出缓存位于
.runtime/evolution_cache.jsonl（不入库），同一 (题目, 生效规则) 再次运行时复用。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ethgate import evolution  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="自进化效果验证（600/200 固定切分）")
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-gain", type=int, default=1)
    ap.add_argument("--max-losses", type=int, default=0)
    ap.add_argument("--seed", type=int, default=evolution.SPLIT_SEED)
    ap.add_argument("--cache", default=str(ROOT / ".runtime" / "evolution_cache.jsonl"))
    ap.add_argument("--output", default=str(ROOT / "data" / "results" / "self_evolution_effect.json"))
    args = ap.parse_args()
    if args.generations < 1:
        ap.error("generations 必须 >= 1")

    def progress(msg):
        print(msg, flush=True)

    meta = evolution.run_experiment(
        generations=args.generations, seed=args.seed, workers=args.workers,
        cache_path=args.cache, progress=progress,
        min_net_gain=args.min_gain, max_losses=args.max_losses,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + evolution.format_summary(meta), flush=True)
    print(f"\n结果已写入 {out}", flush=True)


if __name__ == "__main__":
    main()
