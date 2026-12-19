"""Evaluate frozen agent snapshots on the exam or a development split."""
import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethgate import lab, assess, local_ai


def run(args):
    status = local_ai.status()
    if not status["ready"]:
        raise SystemExit("请先启动实验室，确认 Qwen3 1.7B 已连接")
    tasks = assess.sample(args.split, args.count, args.seed)
    if len(tasks) != args.count:
        raise SystemExit("所选分区题量不足")
    lab.ROOT.mkdir(exist_ok=True)
    target = lab.ROOT / f"{args.split}-{time.time_ns()}.jsonl"
    session = lab.Session()
    print("逐题记录", target, flush=True)
    for task in assess.sample("practice", args.practice, args.seed):
        session.begin(task)
        session.decide()
        print(task["id"], session.events[-1]["status"], session.skills, flush=True)
    snapshot = tuple(session.skills)
    if not snapshot:
        raise SystemExit("当前练习没有产生已采纳的修改，未消耗考试题。")
    counts = {k: collections.Counter() for k in assess.SOURCES}
    meta = dict(model=status["model"], digest=status["digest"], seed=args.seed, split=args.split,
                count=len(tasks), skills=snapshot, session=session.sid, practice=args.practice,
                bank_sha256=hashlib.sha256((assess.BASE / "tasks.jsonl").read_bytes()).hexdigest(),
                training=session.events)
    with target.open("x", encoding="utf8") as out:
        print(json.dumps(meta, ensure_ascii=False), file=out, flush=True)
        for i, task in enumerate(tasks, 1):
            row = lab.pair(task, snapshot)
            a, b = row["before"], row["after"]
            c = counts[task["source"]]
            c.update(n=1, before=int(a["ok"]), after=int(b["ok"]),
                     gained=int(b["ok"] and not a["ok"]), lost=int(a["ok"] and not b["ok"]),
                     seconds=a["seconds"]+b["seconds"])
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            if i % 10 == 0:
                print(i, "/", len(tasks), flush=True)
    meta.pop("training")
    meta.update(rows=counts, time=time.time(), file=target.name)
    summary = target.with_suffix(".json")
    summary.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    dest = lab.ROOT / "latest.json"
    temp = target.with_suffix(".tmp")
    temp.write_bytes(summary.read_bytes())
    temp.replace(dest)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--practice", type=int, default=12)
    parser.add_argument("--split", choices=["exam","validation"], default="exam")
    parser.add_argument("--seed", type=int, default=2026)
    opts = parser.parse_args()
    if opts.count < 1 or not 1 <= opts.practice <= 400:
        parser.error("无效数量")
    run(opts)
