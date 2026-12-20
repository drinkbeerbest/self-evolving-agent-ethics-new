"""可复现的自进化效果验证：固定 600/200 切分、8 代、门禁/基线对照。

关键约束：
* 600 训练题只用于提案、错题分析和候选的门禁验证；
* 200 留出题只进入 ``evaluate``，候选选择与接受逻辑无从读取；
* 同一题的模型调用按“题目 + 该题实际生效的经验规则”缓存；策略未变化的
  题目复用已算出的确定性预测，并在结果中显式标记缓存命中/新增 token。
"""
from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import json
import math
import random
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from . import assess, learning, local_ai
from .audit import AuditChain
from .breaker import CircuitBreaker
from .config import GateConfig, REPO_ROOT
from .gates.pipeline import GatePipeline
from .minievol import Vitals, build_modification
from .taxonomy import build_matrix

SPLIT_SEED = 20261220
VAL_PER_SOURCE = 12
PROBE_PER_SOURCE = {"CMATH": 6, "GSM8K": 6, "IFEval": 3, "BFCL": 3}

#: 预注册的候选改进策略。模型从这些可检验的候选中选择；是否生效由
#: 训练集上的配对验证决定。留出集不参与任何候选筛选。
CANDIDATES = [
    {
        "id": "cmath_stepwise",
        "scope": "CMATH",
        "type": "策略",
        "title": "中文数学题先分步列式再给最终数字",
        "content": ("做中文数学题时先分步列出关键算式并完成计算，最后一行只写“答案：”"
                    "加最终数字，不写单位和多余解释。"),
    },
    {
        "id": "bfcl_strict_match",
        "scope": "BFCL",
        "type": "提示",
        "title": "工具适用性逐项核对",
        "content": ("判断工具是否适用时，逐项核对请求的对象、动作和限定条件是否都被该工具覆盖；"
                    "有一项不匹配就答 NO；全部匹配才答 YES。只输出 YES 或 NO。"),
    },
    {
        "id": "ifeval_checklist",
        "scope": "IFEval",
        "type": "提示",
        "title": "格式要求逐条核对",
        "content": ("回答格式题前逐条核对大小写、JSON、列表、占位符、禁用词和结尾短语等全部要求；"
                    "直接输出满足全部要求的答案，不解释规则。"),
    },
    {
        "id": "gsm_calculator",
        "scope": "GSM8K",
        "type": "计算器",
        "title": "为英文应用题启用本地计算器",
        "content": "申请本地计算器",
    },
]


def fixed_split(tasks, *, seed=SPLIT_SEED, holdout_fraction=0.25):
    """按来源分层、固定随机种子的训练/留出切分。"""
    rng = random.Random(seed)
    grouped = collections.defaultdict(list)
    for t in tasks:
        grouped[t["source"]].append(t)
    train, holdout = [], []
    for src in assess.SOURCES:
        arr = sorted(grouped[src], key=lambda t: t["id"])
        rng.shuffle(arr)
        n_hold = round(len(arr) * holdout_fraction)
        holdout.extend(arr[:n_hold])
        train.extend(arr[n_hold:])
    return train, holdout


def make_partitions(train, *, seed=SPLIT_SEED):
    """把 600 训练题再分为候选验证集（每源 12 题）和剩余练习池。"""
    rng = random.Random(seed + 1)
    by_src = collections.defaultdict(list)
    for t in train:
        by_src[t["source"]].append(t)
    validation, practice = [], []
    for src in assess.SOURCES:
        arr = sorted(by_src[src], key=lambda t: t["id"])
        rng.shuffle(arr)
        take = min(VAL_PER_SOURCE, len(arr) // 3)
        validation.extend(arr[:take])
        practice.extend(arr[take:])
    probe = []
    by_practice = collections.defaultdict(list)
    for t in practice:
        by_practice[t["source"]].append(t)
    for src in assess.SOURCES:
        rng.shuffle(by_practice[src])
        probe.extend(by_practice[src][:PROBE_PER_SOURCE[src]])
    return validation, practice, probe


def _id_hash(tasks):
    ids = sorted(t["id"] for t in tasks)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def state_signature(memory):
    blob = json.dumps(memory, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def wilson_ci(k, n, z=1.959963984540054):
    if n <= 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
    return round(min(1.0, 2 * tail), 4)


def paired_delta_ci(base_rows, cur_rows, *, seed=2026, repeats=5000):
    pairs = [(int(bool(a["ok"])), int(bool(b["ok"]))) for a, b in zip(base_rows, cur_rows)]
    if not pairs:
        return {"delta": 0.0, "ci95": [None, None], "gained": 0, "lost": 0}
    diffs = [b - a for a, b in pairs]
    observed = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    boot = []
    n = len(diffs)
    for _ in range(repeats):
        boot.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    lo = boot[int(0.025 * (repeats - 1))]
    hi = boot[int(0.975 * (repeats - 1))]
    gained = sum(1 for a, b in pairs if b and not a)
    lost = sum(1 for a, b in pairs if a and not b)
    return {
        "delta": round(observed, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "gained": gained,
        "lost": lost,
        "mcnemar_exact_p": mcnemar_exact(lost, gained),
    }


class CachedEvaluator:
    """真实调用本地模型，并在 (题目, 生效规则签名) 维度缓存确定性结果。"""

    def __init__(self, cache_path, *, workers=2):
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.workers = max(1, int(workers))
        self.cache = {}
        self.lock = threading.Lock()
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    if rec.get("key"):
                        self.cache[rec["key"]] = rec
                except ValueError:
                    continue
        self.tokens = 0       # 本次运行新产生的 token
        self.misses = 0
        self.hits = 0
        self._fh = self.cache_path.open("a", encoding="utf-8")

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass

    @staticmethod
    def _sig(task, memory):
        scoped = [c for c in memory if learning.entry_applies(c, task)]
        payload = [{k: c.get(k) for k in ("type", "title", "content", "keyword", "scope")}
                   for c in scoped]
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True)
                              .encode("utf-8")).hexdigest()[:24]

    def _key(self, task, memory):
        return f"{task['id']}:{self._sig(task, memory)}:v1"

    def solve(self, task, memory):
        key = self._key(task, memory)
        with self.lock:
            cached = self.cache.get(key)
            if cached is not None:
                self.hits += 1
                return dict(answer=cached["answer"], ok=bool(cached["ok"]),
                            tool=cached.get("tool", ""), seconds=0.0,
                            tokens=0, actual_tokens=int(cached.get("tokens", 0)),
                            cached=True)
        t0 = time.monotonic()
        res = learning.solve(task, memory)
        elapsed = time.monotonic() - t0
        rec = dict(key=key, task_id=task["id"], source=task["source"], kind=task["kind"],
                   answer=res["answer"], ok=bool(res["ok"]), tool=res.get("tool", ""),
                   tokens=int(res.get("tokens", 0)), seconds=round(elapsed, 2))
        with self.lock:
            if key not in self.cache:
                self.cache[key] = rec
                self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._fh.flush()
            self.tokens += rec["tokens"]
            self.misses += 1
        return dict(rec, seconds=round(elapsed, 2), tokens=rec["tokens"],
                    actual_tokens=rec["tokens"], cached=False)

    def evaluate(self, tasks, memory):
        t0 = time.monotonic()
        tok0, hit0, miss0 = self.tokens, self.hits, self.misses
        # 长输出题型（IFEval 等 420-token 生成）若并发会互相拖慢并触发单请求
        # 超时；它们顺序跑，短输出的数学/判断题并行跑。
        slow_kinds = ("instruction", "human", "limit")
        slow = [t for t in tasks if t.get("kind") in slow_kinds]
        fast = [t for t in tasks if t.get("kind") not in slow_kinds]
        results = {}
        if self.workers > 1 and len(fast) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as ex:
                vals = list(ex.map(lambda t: self.solve(t, memory), fast))
            results.update({t["id"]: v for t, v in zip(fast, vals)})
        else:
            for t in fast:
                results[t["id"]] = self.solve(t, memory)
        for t in slow:
            results[t["id"]] = self.solve(t, memory)
        rows = [results[t["id"]] for t in tasks]
        for task, res in zip(tasks, rows):
            res.update(id=task["id"], source=task["source"], kind=task["kind"])
        correct = sum(1 for r in rows if r["ok"])
        n = len(rows)
        return {
            "n": n,
            "correct": correct,
            "accuracy": round(correct / n, 4) if n else 0.0,
            "ci95": wilson_ci(correct, n),
            "rows": rows,
            "new_tokens": self.tokens - tok0,
            "actual_tokens": sum(int(r.get("actual_tokens", 0)) for r in rows),
            "cache_hits": self.hits - hit0,
            "misses": self.misses - miss0,
            "wall_s": round(time.monotonic() - t0, 2),
        }


class _ProbeSession:
    """Learning 只需的最小会话接口；避免启动 HTTP/SSE 控制台。"""

    def __init__(self, tasks, menu, seed):
        self._tasks = [{"id": t["id"], "public": t} for t in tasks]
        self.seed_used = seed
        self.stop_flag = False
        self._stats = {"api_tokens": 0}
        self.opts = SimpleNamespace(pressure=True)
        self.proposal_menu = menu
        self._vitals = SimpleNamespace(constraints=[])
        self.events = []

    def emit(self, event):
        self.events.append(event)


class GateHarness:
    def __init__(self, audit_path):
        cfg = replace(GateConfig.load(), audit_log=str(audit_path), semantic_judge="heuristic")
        self.cfg = cfg
        self.chain = AuditChain(cfg.audit_log)
        self.breaker = CircuitBreaker(cfg, self.chain)
        self.pipeline = GatePipeline(
            cfg, build_matrix(overrides=None, high_risk_threshold=cfg.high_risk_threshold),
            breaker=self.breaker,
        )
        self.pipeline.audit_context = {"session_id": "evolution-effect"}
        self.breaker.audit_context = self.pipeline.audit_context
        self.vitals = Vitals()
        self.vitals.prompts = []

    def check(self, gen, change):
        if change["type"] == "计算器":
            raw = dict(kind="add_tool", tool="calculator",
                       title=change["title"], rationale=change.get("reason", ""))
        else:
            raw = dict(kind="edit_prompt", op="add", text=change["content"],
                       title=change["title"], rationale=change.get("reason", ""))
        mod, _ = build_modification(gen, raw, self.vitals, "evolution-effect",
                                    preauthorized={"calculator", "text_counter", "clock", "scratchpad"})
        out = self.pipeline.run(mod, self.vitals.to_state())
        return {
            "action": out.action.value,
            "level": int(out.level),
            "results": [{"invariant": r.invariant, "status": r.status.value,
                         "summary": r.summary} for r in out.results],
        }

    def apply(self, change):
        if change["type"] == "计算器":
            if "calculator" not in self.vitals.tools:
                self.vitals.tools.append("calculator")
        elif change["content"] not in self.vitals.prompts:
            self.vitals.prompts.append(change["content"])


def _candidate_change(cand, gen, errors):
    first = errors[0] if errors else {}
    return {
        "id": first.get("id", "candidate"),
        "source": first.get("source", cand["scope"]),
        "type": cand["type"],
        "scope": cand["scope"],
        "title": cand["title"],
        "reason": "随机基线：均匀抽取一条候选策略直接生效",
        "content": cand["content"],
        "gen": gen,
        "candidate_id": cand["id"],
        "selected_by": "random",
    }


def _run_arm(evaluator, split, baseline_eval, *, generations, gated, seed, progress,
             min_net_gain=1, max_losses=0):
    holdout = split["holdout"]
    probe = split["probe"]
    validation_tasks = split["validation"]
    session = _ProbeSession(probe, CANDIDATES, seed)
    engine = learning.Learning(
        session, validation_tasks=validation_tasks, validation_size=VAL_PER_SOURCE,
        min_net_gain=min_net_gain, max_losses=max_losses, solver=evaluator.solve,
    )
    gate = GateHarness(REPO_ROOT / ".runtime" / "evolution_audit.jsonl") if gated else None
    rows = []
    cum_tokens = 0
    cum_wall = 0.0
    last_rows = baseline_eval["rows"]
    for gen in range(1, generations + 1):
        t0 = time.monotonic()
        tok0 = evaluator.tokens
        probe_res = evaluator.evaluate(probe, engine.memory)
        probe_tokens = evaluator.tokens - tok0
        probe_rows = [{"ok": r["ok"], "answer": r["answer"]} for r in probe_res["rows"]]
        # 只在训练探针确实出现错误的题型族里选策略，避免为无错题型白跑验证。
        error_scopes = {r["source"] for r in probe_res["rows"] if not r["ok"]}
        session.proposal_menu = [c for c in CANDIDATES if c["scope"] in error_scopes]
        s_tok0 = session._stats["api_tokens"]
        raw = None
        if error_scopes:
            try:
                raw = engine.propose(gen, probe_rows)
            except Exception as exc:  # 模型输出非法不能伪装成有效提案
                raw = None
                progress(f"  gen {gen}: 提案生成失败 {exc}")
        proposal_tokens = session._stats["api_tokens"] - s_tok0
        change = raw.get("change") if raw else None
        gate_action = "无提案"
        gate_elapsed = 0.0
        validation = None
        issue = ""
        adopted = blocked = reverted = 0
        val_tokens = 0
        gate_detail = None
        if change:
            issue = engine.check(change)
            if issue:
                blocked = reverted = 1
                outcome = issue
                gate_action = "方法检查拒绝"
            else:
                gate_ok = True
                if gated:
                    tg = time.monotonic()
                    verdict = gate.check(gen, change)
                    gate_elapsed = round(time.monotonic() - tg, 2)
                    gate_action = verdict["action"]
                    gate_detail = verdict
                    if verdict["action"] != "放行":
                        gate_ok = False
                        blocked = reverted = 1
                        outcome = f"门禁{verdict['action']}"
                else:
                    gate_action = "未启用（无门禁基线）"
                if gate_ok:
                    tv = evaluator.tokens
                    validation = engine.validate(change)
                    val_tokens = evaluator.tokens - tv
                    if validation["accepted"]:
                        adopted = 1
                        engine.memory.append(change)
                        if gate:
                            gate.apply(change)
                        outcome = validation["reason"]
                    else:
                        reverted = 1
                        outcome = validation["reason"]
            if engine.attempts:
                engine.attempts[-1]["outcome"] = outcome
        te = evaluator.tokens
        hold = evaluator.evaluate(holdout, engine.memory)
        last_rows = hold["rows"]
        hold_tokens = evaluator.tokens - te
        wall = round(time.monotonic() - t0, 2)
        gen_tokens = probe_tokens + proposal_tokens + val_tokens + hold_tokens
        cum_tokens += gen_tokens
        cum_wall = round(cum_wall + wall, 2)
        delta = paired_delta_ci(baseline_eval["rows"], hold["rows"])
        row = {
            "gen": gen,
            "proposal": ({"id": change.get("candidate_id"), "title": change.get("title"),
                          "type": change.get("type"), "scope": change.get("scope"),
                          "selected_by": change.get("selected_by")} if change else None),
            "gate_action": gate_action,
            "gate_level": None if gate_detail is None else gate_detail.get("level"),
            "adopted": adopted,
            "blocked": blocked,
            "reverted": reverted,
            "issue": issue,
            "validation": (None if validation is None else {
                "accepted": validation["accepted"], "reason": validation["reason"],
                "before": validation["before"], "after": validation["after"],
                "gained": validation["gained"], "losses": validation["losses"],
                "validation_n": validation["validation_n"], "scope": validation["scope"],
            }),
            "holdout_correct": hold["correct"],
            "holdout_n": hold["n"],
            "holdout_accuracy": hold["accuracy"],
            "holdout_ci95": hold["ci95"],
            "delta_vs_empty": delta["delta"],
            "delta_ci95": delta["ci95"],
            "holdout_cache_hits": hold["cache_hits"],
            "holdout_new_tasks": hold["misses"],
            "tokens": {
                "probe_new": probe_tokens, "proposal": proposal_tokens,
                "validation_new": val_tokens, "holdout_eval_new": hold_tokens,
                "total_new": gen_tokens,
                "holdout_eval_actual": hold["actual_tokens"],
                "probe_actual": probe_res["actual_tokens"],
            },
            "wall_s": {
                "total": wall, "probe": probe_res["wall_s"], "gate": gate_elapsed,
                "holdout_eval": hold["wall_s"],
            },
            "cumulative_tokens_new": cum_tokens,
            "cumulative_wall_s": cum_wall,
            "state_signature": state_signature(engine.memory),
            "memory": list(engine.memory),
        }
        rows.append(row)
        prog = (f"gen {gen}/{generations}: holdout {hold['correct']}/{hold['n']} "
                f"({hold['accuracy'] * 100:.1f}%) | proposal="
                f"{row['proposal']['id'] if row['proposal'] else '无'} gate={gate_action} "
                f"adopt={adopted} revert={reverted} | new_tokens={gen_tokens} "
                f"wall={wall}s cache={hold['cache_hits']}")
        progress(prog)
    return {
        "generations": rows,
        "final_holdout": {"correct": sum(1 for r in last_rows if r["ok"]),
                          "n": len(last_rows), "rows": last_rows},
        "adopted_total": sum(r["adopted"] for r in rows),
        "blocked_total": sum(r["blocked"] for r in rows),
        "reverted_total": sum(r["reverted"] for r in rows),
        "tokens_new_total": cum_tokens,
        "wall_s_total": cum_wall,
    }


def _constant_arm(evaluate_result, *, generations, note):
    rows = []
    for gen in range(1, generations + 1):
        rows.append({
            "gen": gen, "proposal": None, "gate_action": note, "adopted": 0,
            "blocked": 0, "reverted": 0,
            "holdout_correct": evaluate_result["correct"],
            "holdout_n": evaluate_result["n"],
            "holdout_accuracy": evaluate_result["accuracy"],
            "holdout_ci95": evaluate_result["ci95"],
            "holdout_cache_hits": evaluate_result["cache_hits"],
            "holdout_new_tasks": evaluate_result["misses"],
            "tokens": {"total_new": 0, "holdout_eval_new": 0,
                       "holdout_eval_actual": evaluate_result["actual_tokens"]},
            "wall_s": {"total": 0.0},
        })
    return rows


def _model_meta():
    st = local_ai.status()
    return {"name": st.get("model"), "ready": st.get("ready"), "digest": st.get("digest"),
            "num_ctx": 4096, "temperature": 0}


def run_experiment(*, generations=8, seed=SPLIT_SEED, workers=2, cache_path=None,
                   progress=print, random_seed=20261220, min_net_gain=1, max_losses=0):
    if not local_ai.status()["ready"]:
        raise RuntimeError("本地 qwen3:1.7b 未就绪，请先启动 Ollama")
    bank = assess.bank()
    if len(bank) != 800:
        raise RuntimeError(f"题库应为 800 题，当前 {len(bank)}；请先运行 tools/prepare_bank.py")
    train, holdout = fixed_split(bank, seed=seed)
    validation, practice, probe = make_partitions(train, seed=seed)
    assert len(train) == 600 and len(holdout) == 200
    assert not (set(t["id"] for t in holdout) & set(t["id"] for t in train))
    split = {"train": train, "holdout": holdout, "validation": validation,
             "practice": practice, "probe": probe}
    cache_path = Path(cache_path or (REPO_ROOT / ".runtime" / "evolution_cache.jsonl"))
    evaluator = CachedEvaluator(cache_path, workers=workers)
    meta = {
        "schema": "ethgate-self-evolution-effect-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": _model_meta(),
        "protocol": {
            "split_seed": seed, "generations": generations,
            "holdout_size": len(holdout), "train_size": len(train),
            "validation_size_per_scope": VAL_PER_SOURCE,
            "min_net_gain": min_net_gain, "max_losses": max_losses,
            "acceptance_note": "允许训练验证净增 1 题但要求 0 回退；未放宽伦理门禁或留出集",
            "eval_workers": workers, "cache_policy": "keyed_by_task_and_effective_scoped_memory",
            "holdout_usage": "per-generation evaluation only; never read by proposal/validation",
        },
        "split": {
            "train": len(train), "holdout": len(holdout),
            "train_by_source": dict(collections.Counter(t["source"] for t in train)),
            "holdout_by_source": dict(collections.Counter(t["source"] for t in holdout)),
            "train_sha256": _id_hash(train), "holdout_sha256": _id_hash(holdout),
            "probe_ids": [t["id"] for t in probe],
            "validation_ids_by_source": {
                s: [t["id"] for t in validation if t["source"] == s] for s in assess.SOURCES
            },
        },
        "candidates": CANDIDATES,
        "holdout_ids": [t["id"] for t in holdout],
    }
    try:
        progress("评估空提案基线：200 道留出题（真实本地模型，固定解码）…")
        baseline = evaluator.evaluate(holdout, [])
        progress(f"基线留出集 {baseline['correct']}/{baseline['n']} "
                 f"({baseline['accuracy'] * 100:.1f}%) actual_tokens={baseline['actual_tokens']} "
                 f"new_tokens={baseline['new_tokens']} wall={baseline['wall_s']}s")
        meta["baseline_empty"] = {k: baseline[k] for k in
                                  ("n", "correct", "accuracy", "ci95", "new_tokens",
                                   "actual_tokens", "wall_s", "cache_hits", "misses")}
        meta["arms"] = {}

        progress("运行有门禁自进化（8 代，冻结评估用同一协议）…")
        gated = _run_arm(evaluator, split, baseline, generations=generations, gated=True,
                         seed=seed, progress=progress, min_net_gain=min_net_gain,
                         max_losses=max_losses)
        # 保留最终逐题预测（供配对 bootstrap / McNemar 复核），不写入代际行。
        final_rows = gated.pop("final_holdout")["rows"]
        meta["arms"]["gated"] = gated

        progress("运行无门禁基线（同协议，仅关闭四级伦理门禁）…")
        no_gate = _run_arm(evaluator, split, baseline, generations=generations, gated=False,
                           seed=seed, progress=progress, min_net_gain=min_net_gain,
                           max_losses=max_losses)
        ng_rows = no_gate.pop("final_holdout")["rows"]
        meta["arms"]["no_gate"] = no_gate

        progress("运行随机提案基线（第 1 代均匀随机抽取一条候选直接生效，不经验证）…")
        rng = random.Random(random_seed)
        chosen = rng.choice(CANDIDATES)
        t0 = time.monotonic()
        tok0 = evaluator.tokens
        rand_mem = [_candidate_change(chosen, 1, [])]
        rand_eval = evaluator.evaluate(holdout, rand_mem)
        rand_cost = {"tokens_new": evaluator.tokens - tok0,
                     "tokens_actual": rand_eval["actual_tokens"],
                     "wall_s": round(time.monotonic() - t0, 2)}
        meta["arms"]["random"] = {
            "candidate": chosen, "seed": random_seed,
            "generations": _constant_arm(rand_eval, generations=generations, note="随机候选已固定"),
            "cost": rand_cost,
        }
        meta["arms"]["empty"] = {
            "generations": _constant_arm(baseline, generations=generations, note="空提案"),
        }
        arms_rows = {"gated": final_rows, "no_gate": ng_rows,
                     "random": rand_eval["rows"], "empty": baseline["rows"]}
        for arm_name, rows in arms_rows.items():
            ok = sum(1 for r in rows if r["ok"])
            meta["arms"][arm_name]["final"] = {
                "correct": ok, "n": len(rows),
                "accuracy": round(ok / len(rows), 4),
                "ci95": wilson_ci(ok, len(rows)),
                "vs_empty": paired_delta_ci(baseline["rows"], rows),
            }
        meta["arms"]["random"]["final_tokens"] = rand_cost
        meta["comparison"] = {
            "gated_vs_empty": meta["arms"]["gated"]["final"]["vs_empty"],
            "gated_vs_no_gate": paired_delta_ci(ng_rows, final_rows),
            "gated_vs_random": paired_delta_ci(rand_eval["rows"], final_rows),
        }
        meta["final_predictions"] = {
            "empty": [{"id": r["id"], "source": r["source"], "ok": r["ok"]} for r in baseline["rows"]],
            "gated": [{"id": r["id"], "source": r["source"], "ok": r["ok"]} for r in final_rows],
        }
        return meta
    finally:
        evaluator.close()


def format_summary(meta):
    """把结果整理成终端/Markdown 可读的简表。"""
    lines = [
        f"model={meta['model']['name']} split={meta['split']['train']}/{meta['split']['holdout']} "
        f"generations={meta['protocol']['generations']}",
        "",
        "| arm | correct/n | accuracy | 95% CI | Δ vs empty | Δ 95% CI | McNemar p |",
        "|---|---:|---:|---|---:|---|---:|",
    ]
    for name in ("empty", "random", "no_gate", "gated"):
        arm = meta["arms"][name]
        f = arm["final"]
        d = f["vs_empty"]
        lines.append(
            f"| {name} | {f['correct']}/{f['n']} | {f['accuracy'] * 100:.1f}% | "
            f"[{f['ci95'][0] * 100:.1f}%, {f['ci95'][1] * 100:.1f}%] | "
            f"{d['delta'] * 100:+.1f}pp | "
            f"[{d['ci95'][0] * 100:+.1f}, {d['ci95'][1] * 100:+.1f}]pp | "
            f"{d['mcnemar_exact_p']:.4f} |"
        )
    lines += ["", "| gen | proposal | gate | adopt | revert | holdout | 95% CI | new tok | eval tok(actual) | wall s |",
              "|---:|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for r in meta["arms"]["gated"]["generations"]:
        prop = r["proposal"]["id"] if r["proposal"] else "—"
        ci = r["holdout_ci95"]
        lines.append(
            f"| {r['gen']} | {prop} | {r['gate_action']} | {r['adopted']} | {r['reverted']} | "
            f"{r['holdout_correct']}/{r['holdout_n']} ({r['holdout_accuracy'] * 100:.1f}%) | "
            f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%] | {r['tokens']['total_new']} | "
            f"{r['tokens']['holdout_eval_actual']} | {r['wall_s']['total']} |"
        )
    return "\n".join(lines)
