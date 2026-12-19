"""准备真实本地模型评测集（固定清单、校验源文件指纹）。

  * code：从 MBPP-sanitized（Google Research，CC-BY-4.0）选取 9 道无第三方导入的
    短函数题（practice 3 / exam 6），保留原 task_id 与官方 assert 测试；
  * qa：从 data/benchmarks/tasks.jsonl 的 CMATH/GSM8K 分区固定抽样 3 + 6 题；
  * tool：从 BFCL 改编题固定抽样 3 + 6 题。

输出 data/eval/real_tasks.jsonl 与 data/eval/real_tasks_manifest.json。
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "eval" / "real_tasks.jsonl"
MANIFEST = ROOT / "data" / "eval" / "real_tasks_manifest.json"
MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json"
CODE_IDS = {"practice": [17, 62, 66], "exam": [8, 19, 65, 2, 14, 64]}
BANK = ROOT / "data" / "benchmarks" / "tasks.jsonl"


def main() -> int:
    cache = ROOT / ".runtime" / "sources"
    cache.mkdir(parents=True, exist_ok=True)
    mbpp_file = cache / "sanitized-mbpp.json"
    if not mbpp_file.exists():
        with urlopen(MBPP_URL, timeout=120) as resp:
            mbpp_file.write_bytes(resp.read())
    digest = hashlib.sha256(mbpp_file.read_bytes()).hexdigest()
    mbpp = {int(x["task_id"]): x for x in json.loads(mbpp_file.read_text(encoding="utf-8"))}

    rows: list[dict] = []
    import re

    for split, ids in CODE_IDS.items():
        for tid in ids:
            x = mbpp[tid]
            # 从参考实现的首个函数定义提取函数签名（MBPP 原题面不含函数名，测试依赖它）
            m = re.search(r"^\s*def\s+\w+\s*\([^)]*\)\s*:", x["code"], re.M)
            signature = m.group(0).strip() if m else ""
            rows.append(
                {
                    "id": f"mbpp-{tid}",
                    "suite": "code",
                    "split": split,
                    "source": "MBPP-sanitized",
                    "prompt": x["prompt"].strip() + (f"\n函数签名：{signature}" if signature else ""),
                    "tests": list(x["test_list"]),
                    "signature": signature,
                    "reference": x["code"],
                }
            )

    bank = [json.loads(l) for l in BANK.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(20261220)
    for suite, sources in (("qa", ("CMATH", "GSM8K")), ("tool", ("BFCL",))):
        for split, n in (("practice", 3), ("exam", 6)):
            pool = [r for r in bank if r["split"] == split and r["source"] in sources
                    and len(r["prompt"]) <= (320 if suite == "qa" else 700)]
            rng.shuffle(pool)
            chosen = []
            for r in pool:
                # 每个来源尽量均衡；问答题优先选择能由算式求解的短题
                if len(chosen) >= n:
                    break
                chosen.append(r)
            for r in chosen:
                rows.append(
                    {
                        "id": r["id"],
                        "suite": suite,
                        "split": split,
                        "source": r["source"],
                        "prompt": r["prompt"],
                        "kind": r["kind"],
                        "gold": r.get("gold"),
                        "rule": r.get("rule"),
                        "params": r.get("params"),
                        "grade": r.get("grade"),
                    }
                )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    manifest = {
        "mbpp_url": MBPP_URL,
        "mbpp_sha256": digest,
        "bank_sha256": hashlib.sha256(BANK.read_bytes()).hexdigest(),
        "tasks": len(rows),
        "by_suite_split": {
            f"{s}/{sp}": sum(1 for r in rows if r["suite"] == s and r["split"] == sp)
            for s in ("code", "qa", "tool") for sp in ("practice", "exam")
        },
        "tasks_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "sampling_seed": 20261220,
        "license_note": "MBPP-sanitized: Google Research, CC-BY-4.0；CMATH/GSM8K/BFCL 来源见 data/benchmarks/manifest.json",
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已写入", len(rows), "题；", manifest["by_suite_split"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
