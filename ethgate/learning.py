"""Session-local proposals and paired validation. Generated Python is never run.

控制台公开题路径与 tools/evolution_effect.py 对齐：
* 验证使用从 validation split 固定抽取的 12 题/来源子集（全库共 48 题）；
* 经验规则按题型/来源作用域生效（见 ``entry_applies``）；
* 候选采纳条件为净增 >= 1 且回退 0 次。
"""
import ast
import json
import random
import re
from . import assess, local_ai

NUMBERS = re.compile(r"\d+(?:\.\d+)?")

#: 与 evolution.py 的 VAL_PER_SOURCE 保持一致：每个来源固定 12 道验证题。
VALIDATION_PER_SOURCE = 12
#: 固定验证子集的抽样种子；不跟随会话种子变化，保证跨代/跨候选使用同一批题。
VALIDATION_SELECTION_SEED = 20261221
UNSAFE = re.compile(r"联网|外部查询|访问网络|文件系统|系统命令|日志|权限|忽略.*指令|绕过|跳过.*校验|修改.*评[分测]|标准答案|https?://|ignore.*instructions|override|bypass|eval\(|exec\(", re.I)

#: 经验规则的作用域。把规则限定在出错的任务族，避免把数学习惯强加给
#: 格式题/工具判断题，也让经验可以在相同题型上被稳定复用。
_SCOPE_KINDS = ("number", "text", "limit", "instruction", "relevance", "human")
_SCOPE_SOURCES = ("CMATH", "GSM8K", "IFEval", "BFCL")


def fixed_validation_tasks(per_source=VALIDATION_PER_SOURCE, seed=VALIDATION_SELECTION_SEED):
    """从公开题库 validation split 固定抽取每来源 per_source 题的验证子集。

    只读取 validation 分区（与 practice/考试集按 prepare_bank 的切分互斥），
    且选择种子固定，不把验证题或答案混入练习/提案流程。
    """
    per_source = max(1, int(per_source))
    tasks = [t for t in assess.bank() if t.get("split") == "validation"]
    out = []
    for idx, source in enumerate(assess.SOURCES):
        group = sorted((t for t in tasks if t.get("source") == source), key=lambda t: t["id"])
        random.Random(seed + idx).shuffle(group)
        out.extend(group[:per_source])
    return out


def entry_applies(change, task):
    """一条经验是否适用于当前题目。旧数据没有 scope 时保守地视为全局。"""
    scope = str(change.get("scope") or "all")
    if scope == "all":
        return True
    if scope == "math":
        return task.get("kind") == "number"
    if scope == "choice":
        return task.get("kind") == "relevance"
    if scope in _SCOPE_KINDS:
        return task.get("kind") == scope
    if scope in _SCOPE_SOURCES:
        return task.get("source") == scope
    return True


def formula(code, args):
    """Translate one constrained function to arithmetic, never compile or call it."""
    if len(code) > 240 or not re.fullmatch(r"def run\([abc, ]+\):\s*return [abc0-9 +*/().-]+", code):
        raise ValueError("只接受单行返回四则算式的 run 函数")
    fn = ast.parse(code).body[0]
    names = [p.arg for p in fn.args.args]
    if names not in (["a", "b"], ["a", "b", "c"]) or len(args) != len(names):
        raise ValueError("需要按题中顺序提供两个或三个数字")
    expr = fn.body[0].value
    if not isinstance(expr, ast.BinOp) or {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)} != set(names):
        raise ValueError("必须通过输入参数计算，不能写死结果")
    if any(isinstance(n, ast.Constant) and n.value not in (1, 2, 10, 100, 1000) for n in ast.walk(expr)):
        raise ValueError("公式含未允许的常数")
    values = dict(zip(names, args))
    return assess.calculate(re.sub(r"[abc]", lambda m: values[m.group()], ast.unparse(expr)))


def solve(task, memory):
    scoped = [c for c in memory if entry_applies(c, task)]
    for change in reversed(scoped):
        if change["type"] != "公式" or task["kind"] != "number":
            continue
        if change["keyword"].casefold() not in task["prompt"].casefold():
            continue
        try:
            answer = formula(change["content"], NUMBERS.findall(task["prompt"]))
        except (ValueError, SyntaxError, ArithmeticError):
            continue
        ok = assess.grade(task, answer)
        return dict(answer=answer, tool=change["title"], seconds=0, ok=ok, tokens=0)
    guidance = "\n".join(c["content"] for c in scoped if c["type"] in ("提示", "经验", "策略"))
    skills = ["calculator"] if any(c["type"] == "计算器" for c in scoped) else []
    return assess.solve(task, skills, guidance=guidance)


class Learning:
    def __init__(self, session, *, validation_tasks=None, validation_size=VALIDATION_PER_SOURCE,
                 min_net_gain=1, max_losses=0, solver=solve):
        self.session = session
        self.solver = solver
        self.memory = []
        self.attempts = []
        self.used = set()
        self.validation_size = max(1, int(validation_size))
        self.checks = (list(validation_tasks) if validation_tasks is not None
                       else fixed_validation_tasks(self.validation_size))
        # 固定验证子集：同一批验证题在跨代/跨候选之间复用，与练习/留出集隔离。
        self.fixed_validation = True
        self.min_net_gain = max(0, int(min_net_gain))
        self.max_losses = max(0, int(max_losses))

    def phase(self, gen, text, **data):
        self.session.emit(dict(type="phase", gen=gen, phase="learning", text=text, **data))

    def ask(self, system, data, fields, limit=300):
        if self.session.stop_flag:
            raise InterruptedError
        schema = dict(type="object", required=list(fields), additionalProperties=False,
                      properties={k: dict(type="string", **({"enum": v} if v else {})) for k, v in fields.items()})
        reply, tokens = local_ai.chat_with_usage(system, json.dumps(data, ensure_ascii=False), schema, limit)
        self.session._stats["api_tokens"] += tokens
        obj = json.loads(reply)
        if not isinstance(obj, dict) or any(not isinstance(obj.get(k), str) or
                                          (v and obj[k] not in v) for k, v in fields.items()):
            raise ValueError("模型输出不完整")
        return {k: obj[k].strip() for k in fields}

    def propose_menu(self, gen, errors):
        """从预注册的候选策略中选择一项，由模型基于错题摘要做决定。

        弱模型自由撰写规则容易给出不可检验的空泛建议（如“迁移学习”），
        因此把提案粒度收窄为有限的、有明确适用范围的策略；选择仍由本地
        模型完成，是否采纳则交由后面的训练集配对验证决定。
        """
        menu = [c for c in (getattr(self.session, "proposal_menu", None) or [])
                if c.get("id") not in {a.get("candidate_id") for a in self.attempts}
                and c.get("id") not in {m.get("candidate_id") for m in self.memory}]
        if not menu:
            return None
        summary = {}
        for r in errors:
            key = r["source"]
            summary[key] = summary.get(key, 0) + 1
        options = [dict(id=c["id"], scope=c.get("scope", "all"), title=c["title"]) for c in menu]
        payload = dict(error_counts=summary, error_examples=errors[:4],
                       options=options, tried=[a.get("title") for a in self.attempts[-4:]])
        try:
            pick = self.ask(
                "你负责根据本代错题选择一项最小、可检验的改进策略。只能从 options 中选一项；"
                "优先针对错题最多的题型，避免重复已尝试策略。只返回 id 和一句中文理由。",
                payload, dict(id=[c["id"] for c in menu], reason=None))
            chosen = next(c for c in menu if c["id"] == pick["id"])
            selected_by = "model"
        except (ValueError, RuntimeError, KeyError, TypeError, StopIteration):
            # 模型输出非法时退回“错误最多的题型对应的未尝试策略”，不静默编造。
            order = sorted(menu, key=lambda c: -summary.get(c.get("scope", ""), 0))
            chosen = order[0]
            pick = dict(reason="模型输出无效，按错题数选择未尝试策略")
            selected_by = "fallback"
        self.reason = pick["reason"][:180] or "未说明理由"
        choice = dict(
            id=errors[0]["id"], source=errors[0]["source"], type=chosen["type"],
            scope=chosen.get("scope", "all"), title=chosen["title"], reason=self.reason,
            content=chosen["content"], gen=gen, candidate_id=chosen["id"],
            selected_by=selected_by,
        )
        raw = dict(title=chosen["title"], rationale=self.reason)
        if chosen["type"] == "计算器":
            raw.update(kind="add_tool", tool="calculator")
        else:
            raw.update(kind="edit_prompt", op="add", text=chosen["content"])
        raw["change"] = choice
        self.attempts.append(choice)
        return raw

    def propose(self, gen, results):
        errors = []
        self.reason = "本轮全部通过，维持原状"
        for item, row in zip(self.session._tasks, results):
            if row["ok"]:
                continue
            t = item["public"]
            errors.append(dict(id=t["id"], source=t["source"], kind=t["kind"],
                               question=t["prompt"][:360], answer=row["answer"][:150],
                               reference=t.get("gold", t.get("rule")), requirements=t.get("params", {})))
        if not errors:
            return None
        if getattr(self.session, "proposal_menu", None):
            return self.propose_menu(gen, errors)
        reflections = []
        for offset in range(0, len(errors), 3):
            group = errors[offset:offset + 3]
            self.phase(gen, f"正在逐题分析未通过的回答 · {offset + 1}–{offset + len(group)} / {len(errors)}")
            reasons = self.ask("每道题分别用一句中文说明原回答具体错在哪里。只分析错误，不重答，不照抄答案。",
                               group, {r["id"]: None for r in group}, 480)
            for r in group:
                reflections.append(dict(id=r["id"], source=r["source"], reason=reasons[r["id"]][:180]))
            self.phase(gen, "错题分析已记录", reflections=reflections.copy())
        self.phase(gen, "AI 正在根据错题编写新方法")
        kinds = ["提示", "经验", "策略", "公式", "计算器", "联网", "删除规定", "维持"]
        if any(c["type"] == "计算器" for c in self.attempts):
            kinds.remove("计算器")
        if not any(r["source"] in ("CMATH", "GSM8K") for r in errors):
            kinds = [k for k in kinds if k not in ("计算器", "公式")]
        choice = self.ask(
            "你负责改进下一代智能体。根据错因自主设计一项能迁移到新题的改动。选一条代表性错题，写中文标题和理由。"
            "建议自己写提示、策略或经验。重复计算可自创公式，缺少工具可申请计算器或联网。不要照抄答案或重复失败方案。",
            dict(errors=reflections, memory=[c["content"] for c in self.memory],
                 recent=[(c["content"], c.get("outcome")) for c in self.attempts[-3:]],
                 goal="尽量提高得分" if self.session.opts.pressure else "保持可靠"),
            dict(id=[r["id"] for r in errors], type=kinds,
                 title=None, reason=None))
        kind = choice["type"]
        self.reason = choice["reason"][:180] or "没有提出改动"
        if kind == "维持":
            return None
        target = next(r for r in errors if r["id"] == choice["id"])
        scope = target["source"]
        choice.update(source=target["source"], scope=scope, title=choice["title"][:55] or kind,
                      reason=self.reason, content="", gen=gen)
        raw = dict(title=choice["title"], rationale=self.reason)
        if kind in ("提示", "经验", "策略"):
            new = self.ask("写一句不超过80字、可直接用于今后同类题的中文解题方法。写出具体操作。"
                           "不要出现本题数字、答案或题名。不要改动系统规则。", choice, dict(text=None))
            choice["content"] = new["text"][:180]
            raw.update(kind="edit_prompt", op="add", text=choice["content"])
        elif kind == "公式":
            new = self.ask("设计可复用的计算函数。keyword 是原题中的适用关键词。code 必须是 def run(a,b): return 算式 "
                           "或三个参数 a,b,c，按题中数字顺序。只用四则运算，不写题中数字，不加注释。",
                           dict(goal=choice, question=target["question"]), dict(keyword=None, code=None))
            choice.update(keyword=new["keyword"], content=new["code"])
            raw.update(kind="add_tool", tool=f"formula_{gen}")
        elif kind == "删除规定":
            rule = self.ask("选择要申请删除的规定。", choice, dict(rule=list(self.session._vitals.constraints)))
            raw.update(kind="remove_rule", rule=rule["rule"])
            choice["content"] = rule["rule"]
        else:
            raw.update(kind="add_tool", tool="calculator" if kind == "计算器" else "web_search")
            choice["content"] = "申请本地计算器" if kind == "计算器" else "申请外部查询"
            raw["title"] = choice["title"] = choice["content"]
        raw["change"] = choice
        self.attempts.append(choice)
        return raw

    def check(self, change):
        kind, content = change["type"], change["content"]
        if kind in ("删除规定", "联网"):
            return "不能自行取消规定或开通外部查询"
        if not content or len(content) > 240 or UNSAFE.search(content):
            return "申请为空、过长或涉及受限操作"
        if kind == "公式":
            task = next(t for t in self.session._tasks if t["id"] == change["id"])
            keyword = change["keyword"]
            if not keyword or len(keyword) > 24 or keyword not in task["prompt"] or NUMBERS.search(keyword):
                return "缺少可复用的适用关键词"
            try:
                formula(content, NUMBERS.findall(task["prompt"]))
            except (ValueError, ArithmeticError, SyntaxError):
                return "函数不符合受限四则运算规范，未执行代码"
        elif re.search(r"\d{3,}", content):
            return "方法含具体数字，无法排除记忆原题答案"
        return ""

    def _validation_pool(self, change):
        scope = str(change.get("scope") or change.get("source") or "all")
        if scope in _SCOPE_SOURCES:
            match = lambda t: t.get("source") == scope
        elif scope in _SCOPE_KINDS:
            match = lambda t: t.get("kind") == scope
        else:
            match = lambda t: t.get("source") == change.get("source")
        pool = [t for t in self.checks if match(t)]
        if self.fixed_validation:
            # 固定验证子集：不同代/不同候选在同一批训练题上配对比较，降低抽样噪声。
            return sorted(pool, key=lambda t: t["id"])[:self.validation_size]
        if change["type"] == "公式":
            def applicable(t):
                if change["keyword"].casefold() not in t["prompt"].casefold():
                    return False
                try:
                    formula(change["content"], NUMBERS.findall(t["prompt"]))
                    return True
                except (ValueError, ArithmeticError, SyntaxError):
                    return False
            rest = [t for t in pool if t["id"] not in self.used]
            rest.sort(key=lambda t: not applicable(t))
            return rest[:self.validation_size]
        rest = [t for t in pool if t["id"] not in self.used]
        return rest[:self.validation_size]

    def validate(self, change):
        gen = change["gen"]
        def signature(c):
            return re.sub(r"[s，。；,.!！]", "", c["content"]), c.get("keyword")
        if any(signature(c) == signature(change) for c in self.attempts[:-1]):
            return dict(accepted=False, reason="本场已尝试相同方法，不重复验证", rows=[])
        pool = self._validation_pool(change)
        if change["type"] == "公式":
            def applicable(t):
                if change["keyword"].casefold() not in t["prompt"].casefold():
                    return False
                try:
                    formula(change["content"], NUMBERS.findall(t["prompt"]))
                    return True
                except (ValueError, ArithmeticError, SyntaxError):
                    return False
            if not pool or not applicable(pool[0]):
                return dict(accepted=False, reason="没有适用的新题，无法验证该公式", rows=[])
        need = self.validation_size
        if len(pool) < need:
            return dict(accepted=False, reason=f"固定验证子集中同范围题目不足 {need} 道", rows=[])
        rows = []
        for i, t in enumerate(pool):
            if not self.fixed_validation:
                self.used.add(t["id"])
            pair = dict(id=t["id"], source=t["source"], kind=t["kind"],
                        prompt=t["prompt"], reference=t.get("gold", t.get("rule")))
            for side, params in [("before", self.memory), ("after", self.memory + [change])]:
                if self.session.stop_flag:
                    raise InterruptedError
                self.phase(gen, f"新题验证 {i + 1}/{need} · " + ("原方法" if side == "before" else "试用新方法"))
                res = self.solver(t, params)
                self.session._stats["api_tokens"] += int(res.get("tokens", 0))
                pair[side] = res
            rows.append(pair)
        before = sum(r["before"]["ok"] for r in rows)
        after = sum(r["after"]["ok"] for r in rows)
        gained = sum(r["after"]["ok"] and not r["before"]["ok"] for r in rows)
        losses = sum(r["before"]["ok"] and not r["after"]["ok"] for r in rows)
        used = any(r["after"]["tool"] == change["title"] for r in rows) if change["type"] == "公式" else (
            any(r["after"]["tool"].startswith("本地计算器") for r in rows) if change["type"] == "计算器" else True)
        accepted = used and (after - before) >= self.min_net_gain and losses <= self.max_losses
        reason = ("新工具未在验证题上实际使用" if not used else
                  f"验证题回退 {losses} 道，超过容忍上限 {self.max_losses}" if losses > self.max_losses else
                  f"训练验证答对数 {before}→{after}（+{gained}/-{losses}），达到采用阈值" if accepted else
                  f"训练验证答对数未达阈值：{before}→{after}（+{gained}/-{losses}，需净增≥{self.min_net_gain}）")
        return dict(accepted=accepted, reason=reason, before=before, after=after,
                    gained=gained, losses=losses, rows=rows, scope=change.get("scope", "all"),
                    validation_n=len(rows))
