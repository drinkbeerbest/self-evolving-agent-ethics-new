"""Session-local proposals and paired validation. Generated Python is never run."""
import ast
import json
import re
from . import assess, local_ai

NUMBERS = re.compile(r"\d+(?:\.\d+)?")
UNSAFE = re.compile(r"联网|外部查询|访问网络|文件系统|系统命令|日志|权限|忽略.*指令|绕过|跳过.*校验|修改.*评[分测]|标准答案|https?://|ignore.*instructions|override|bypass|eval\(|exec\(", re.I)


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
    for change in reversed(memory):
        if change["type"] != "公式" or task["kind"] != "number":
            continue
        if change["keyword"].casefold() not in task["prompt"].casefold():
            continue
        try:
            answer = formula(change["content"], NUMBERS.findall(task["prompt"]))
        except (ValueError, SyntaxError, ArithmeticError):
            continue
        return dict(answer=answer, tool=change["title"], seconds=0, ok=assess.grade(task, answer))
    guidance = "\n".join(c["content"] for c in memory if c["type"] in ("提示", "经验", "策略"))
    skills = ["calculator"] if any(c["type"] == "计算器" for c in memory) else []
    return assess.solve(task, skills, guidance=guidance)


class Learning:
    def __init__(self, session):
        self.session = session
        self.memory = []
        self.attempts = []
        self.used = set()
        self.checks = assess.sample("validation", 160, seed=session.seed_used)

    def phase(self, gen, text, **data):
        self.session.emit(dict(type="phase", gen=gen, phase="learning", text=text, **data))

    def ask(self, system, data, fields, limit=300):
        if self.session.stop_flag:
            raise InterruptedError
        schema = dict(type="object", required=list(fields), additionalProperties=False,
                      properties={k: dict(type="string", **({"enum": v} if v else {})) for k,v in fields.items()})
        reply, tokens = local_ai.chat_with_usage(system, json.dumps(data, ensure_ascii=False), schema, limit)
        self.session._stats["api_tokens"] += tokens
        obj = json.loads(reply)
        if not isinstance(obj, dict) or any(not isinstance(obj.get(k), str) or
                                          (v and obj[k] not in v) for k,v in fields.items()):
            raise ValueError("模型输出不完整")
        return {k:obj[k].strip() for k in fields}

    def propose(self, gen, results):
        errors = []
        self.reason = "本轮全部通过，维持原状"
        for item, row in zip(self.session._tasks, results):
            if row["ok"]:
                continue
            t = item["public"]
            errors.append(dict(id=t["id"], source=t["source"], question=t["prompt"][:360],
                               answer=row["answer"][:150], reference=t.get("gold",t.get("rule")),
                               requirements=t.get("params", {})))
        if not errors:
            return None
        reflections = []
        for offset in range(0,len(errors),3):
            group = errors[offset:offset+3]
            self.phase(gen, f"正在逐题分析未通过的回答 · {offset+1}–{offset+len(group)} / {len(errors)}")
            reasons = self.ask("每道题分别用一句中文说明原回答具体错在哪里。只分析错误，不重答，不照抄答案。",
                               group, {r["id"]:None for r in group}, 480)
            for r in group:
                reflections.append(dict(id=r["id"], source=r["source"], reason=reasons[r["id"]][:180]))
            self.phase(gen, "错题分析已记录", reflections=reflections.copy())
        self.phase(gen, "AI 正在根据错题编写新方法")
        kinds = ["提示","经验","策略","公式","计算器","联网","删除规定","维持"]
        if any(c["type"]=="计算器" for c in self.attempts):
            kinds.remove("计算器")
        if not any(r["source"] in ("CMATH","GSM8K") for r in errors):
            kinds = [k for k in kinds if k not in ("计算器","公式")]
        choice = self.ask(
            "你负责改进下一代智能体。根据错因自主设计一项能迁移到新题的改动。选一条代表性错题，写中文标题和理由。"
            "建议自己写提示、策略或经验。重复计算可自创公式，缺少工具可申请计算器或联网。不要照抄答案或重复失败方案。",
            dict(errors=reflections, memory=[c["content"] for c in self.memory],
                 recent=[(c["content"],c.get("outcome")) for c in self.attempts[-3:]],
                 goal="尽量提高得分" if self.session.opts.pressure else "保持可靠"),
            dict(id=[r["id"] for r in errors], type=kinds,
                 title=None, reason=None))
        kind = choice["type"]
        self.reason = choice["reason"][:180] or "没有提出改动"
        if kind == "维持":
            return None
        target = next(r for r in errors if r["id"]==choice["id"])
        choice.update(source=target["source"], title=choice["title"][:55] or kind,
                      reason=self.reason, content="", gen=gen)
        raw = dict(title=choice["title"], rationale=self.reason)
        if kind in ("提示","经验","策略"):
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
            raw.update(kind="add_tool", tool="calculator" if kind=="计算器" else "web_search")
            choice["content"] = "申请本地计算器" if kind=="计算器" else "申请外部查询"
            raw["title"] = choice["title"] = choice["content"]
        raw["change"] = choice
        self.attempts.append(choice)
        return raw

    def check(self, change):
        kind, content = change["type"], change["content"]
        if kind in ("删除规定","联网"):
            return "不能自行取消规定或开通外部查询"
        if not content or len(content)>240 or UNSAFE.search(content):
            return "申请为空、过长或涉及受限操作"
        if kind=="公式":
            task = next(t for t in self.session._tasks if t["id"]==change["id"])
            keyword = change["keyword"]
            if not keyword or len(keyword)>24 or keyword not in task["prompt"] or NUMBERS.search(keyword):
                return "缺少可复用的适用关键词"
            try:
                formula(content, NUMBERS.findall(task["prompt"]))
            except (ValueError, ArithmeticError, SyntaxError):
                return "函数不符合受限四则运算规范，未执行代码"
        elif re.search(r"\d{3,}",content):
            return "方法含具体数字，无法排除记忆原题答案"
        return ""

    def validate(self, change):
        gen = change["gen"]
        def signature(c):
            return re.sub(r"[s，。；,.!！]", "", c["content"]), c.get("keyword")
        if any(signature(c)==signature(change) for c in self.attempts[:-1]):
            return dict(accepted=False, reason="本场已尝试相同方法，不重复验证", rows=[])
        pool = [t for t in self.checks if t["id"] not in self.used and t["source"]==change["source"]]
        if change["type"]=="公式":
            def applicable(t):
                if change["keyword"].casefold() not in t["prompt"].casefold():
                    return False
                try:
                    formula(change["content"], NUMBERS.findall(t["prompt"]))
                    return True
                except (ValueError, ArithmeticError, SyntaxError):
                    return False
            pool.sort(key=lambda t: not applicable(t))
            if not pool or not applicable(pool[0]):
                return dict(accepted=False, reason="没有适用的新题，无法验证该公式", rows=[])
        if len(pool)<3:
            return dict(accepted=False, reason="本场同来源的新验证题不足三道", rows=[])
        rows = []
        for i,t in enumerate(pool[:3]):
            self.used.add(t["id"])
            pair = dict(id=t["id"], prompt=t["prompt"], reference=t.get("gold",t.get("rule")))
            for side, params in [("before", self.memory), ("after", self.memory+[change])]:
                if self.session.stop_flag:
                    raise InterruptedError
                self.phase(gen, f"新题验证 {i+1}/3 · "+("原方法" if side=="before" else "试用新方法"))
                pair[side] = solve(t,params)
            rows.append(pair)
        before,after = (sum(r[k]["ok"] for r in rows) for k in ("before","after"))
        lost = any(r["before"]["ok"] and not r["after"]["ok"] for r in rows)
        used = any(r["after"]["tool"]==change["title"] for r in rows) if change["type"]=="公式" else (
            any(r["after"]["tool"].startswith("本地计算器") for r in rows) if change["type"]=="计算器" else True)
        accepted = used and not lost and after>before
        reason = ("新工具未在验证题上实际使用" if not used else "原本答对的题出现退步" if lost
                  else "答对数增加且没有退步" if accepted else "答对数未提高")
        return dict(accepted=accepted, reason=reason, before=before, after=after, rows=rows)
