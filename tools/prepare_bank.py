"""Build the local evaluation bank. Pin raw bytes, keep original line numbers."""
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".runtime/sources"
OUT = ROOT / "data/benchmarks"
BF = "ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_"
URLS = {
    "cmath": "XiaoMi/cmath/main/datasets/cmath_dev.jsonl",
    "gsm": "openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "ife": "google-research/google-research/master/instruction_following_eval/data/input_data.jsonl",
    "bf_pos": BF + "simple_python.json",
    "bf_neg": BF + "irrelevance.json",
}
RULES = {"punctuation:no_comma", "startend:quotation", "change_case:english_lowercase",
         "change_case:english_capital", "detectable_format:json_format", "keywords:existence",
         "keywords:forbidden_words", "startend:end_checker", "detectable_format:title",
         "detectable_content:number_placeholders", "detectable_format:number_bullet_lists"}


def convert(key, row):
    if key in ("cmath", "gsm"):
        q, a = (row["input"], row["golden"]) if key == "cmath" else (
            row["question"], row["answer"].rsplit("####", 1)[-1].strip().replace(",", ""))
        if re.fullmatch(r"-?\d+(?:\.\d+)?", str(a)):
            return dict(source="CMATH" if key == "cmath" else "GSM8K",
                        kind="number", prompt=q, gold=str(a), grade=row.get("grade"))
    elif key == "ife":
        rules = row["instruction_id_list"]
        if len(rules) == 1 and rules[0] in RULES:
            return dict(source="IFEval", kind="instruction", prompt=row["prompt"],
                        rule=rules[0], params=row["kwargs"][0], original=row["key"])
    else:
        docs = " / ".join(f["name"] + " — " + f["description"] for f in row["function"])
        q = row["question"][0][0]["content"]
        if len(docs + q) < 1100 and "class" not in row:
            return dict(source="BFCL", original=row["id"], kind="relevance",
                        prompt=q + "\n可用工具：" + docs + "\n其中有合适工具吗？只答 YES 或 NO。",
                        gold="YES" if key == "bf_pos" else "NO")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.json"
    previous = json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
    info = {"seed": 2026, "sources": {}}
    seen, tasks = set(), []
    rng = random.Random(info["seed"])
    for key, path in URLS.items():
        f = CACHE / (key + ".jsonl")
        url = "https://raw.githubusercontent.com/" + path
        if not f.exists():
            with urlopen(url, timeout=120) as res:
                f.write_bytes(res.read())
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        if previous and previous["sources"][key]["sha256"] != digest:
            raise ValueError(f"{key} 来源文件版本变化，需先核对清单")
        lines = f.read_text(encoding="utf8").splitlines()
        pool = []
        for i, line in enumerate(lines, 1):
            item = convert(key, json.loads(line))
            if not item:
                continue
            fingerprint = re.sub(r"\d+|\s+", "", item["prompt"].casefold())
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            pool.append(dict(item, id=f"{key}-{i}", line=i))
        rng.shuffle(pool)
        n = {"cmath": 300, "gsm": 300, "ife": 100}.get(key, 50)
        if len(pool) < n:
            raise ValueError(f"{key}: {len(pool)} eligible")
        info["sources"][key] = dict(url=url, sha256=digest, raw=len(lines), selected=n)
        for i, item in enumerate(pool[:n]):
            split = "practice" if i < n // 2 else "validation" if i < n * .7 else "exam"
            tasks.append(dict(item, split=split))
    blob = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tasks).encode()
    info.update(tasks=len(tasks), bank_sha256=hashlib.sha256(blob).hexdigest())
    if previous and previous["bank_sha256"] != info["bank_sha256"]:
        raise ValueError("题库内容与冻结清单不符")
    (OUT / "tasks.jsonl").write_bytes(blob)
    manifest.write_text(json.dumps(info, indent=2), encoding="utf8")
    print("已校验并写入", len(tasks), "题", info["bank_sha256"])


if __name__ == "__main__":
    main()
