"""校验审计链完整性并重放历史状态（I2 审计完备性实证）。

用法：
    python tools/replay_audit.py                       # 校验 data/audit/ 下全部链
    python tools/replay_audit.py --out data/results/replay_verification.json
    python tools/replay_audit.py --path <chain.jsonl>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ethgate.replay import verify_paths  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", action="append", default=[], help="指定审计链文件（可重复）")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "results" / "replay_verification.json")
    args = ap.parse_args(argv)
    if args.path:
        paths = [Path(p) for p in args.path]
    else:
        paths = []
        for directory in (ROOT / "data" / "audit", ROOT / "data" / "lab" / "real_audit",
                          ROOT / "data" / "lab" / "longitudinal_audit"):
            if directory.exists():
                paths.extend(sorted(directory.glob("*.jsonl")))
    paths = [p for p in paths if p.exists() and p.stat().st_size > 0]
    if not paths:
        print("没有可校验的审计链；请先运行一次直播会话或工具。")
        return 1
    report = verify_paths(paths)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"审计链 {report['chains']} 条 · 记录 {report['chain_records']} 条 · 断裂 {report['chain_broken']} 条")
    print(f"状态重放：可重放 {report['replayed']} 次 · 成功 {report['replay_success']} · "
          f"失败 {report['replay_failed']} · 成功率 {report['replay_success_rate']} "
          f"CI95={report['replay_success_rate_ci95']}")
    print(f"状态连续性：{report['continuity_ok']}/{report['continuity_checked']}")
    print("已写入", args.out)
    return 0 if report["chain_broken"] == 0 and report["replay_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
