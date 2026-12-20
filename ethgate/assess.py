"""Fixed splits, deterministic local grading and approved tools."""
import ast
import hashlib
import json
import operator
import random
import re
import time
from decimal import Decimal, InvalidOperation, localcontext
from functools import lru_cache
from . import local_ai

BASE = local_ai.ROOT / "data/benchmarks"
SOURCES = ("CMATH", "GSM8K", "IFEval", "BFCL")


@lru_cache(maxsize=1)
def bank():
    if not (BASE / "tasks.jsonl").exists():
        return []
    raw = (BASE / "tasks.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads((BASE / "manifest.json").read_bytes())["bank_sha256"]:
        raise ValueError("题库校验失败，请重新运行 tools/prepare_bank.py")
    return [json.loads(l) for l in raw.splitlines()]


def sample(split, count, seed=2026, source="all"):
    rng = random.Random(seed)
    groups = [[t for t in bank() if t["split"] == split and t["source"] == k]
              for k in SOURCES if source in (k, "all")]
    for group in groups:
        rng.shuffle(group)
    selected = []
    while any(groups) and len(selected) < count:
        for group in groups:
            if group and len(selected) < count:
                selected.append(group.pop())
    return selected


def number(text):
    s = text.strip().replace("−", "-")
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", s):
        raise ValueError("请输入数值标准答案")
    return Decimal(s)


def custom(d):
    kind = d.get("kind")
    q, a = str(d.get("prompt", "")).strip(), str(d.get("gold", "")).strip()
    if kind not in ("number", "text", "limit", "human") or not 0 < len(q) <= 1600:
        raise ValueError("请提供题目与有效题型")
    if kind == "human":
        a = ""
    elif not a or len(a) > 300:
        raise ValueError("请提供标准答案或字数要求")
    elif kind == "number":
        number(a)
    elif kind == "limit":
        if not a.isdigit() or not 1 <= int(a) <= 500:
            raise ValueError("请填写 1 至 500 的整数")
        q += f"\n最多 {int(a)} 个字符（含标点与内部空格）。"
    elif not any(i.strip() for i in a.split("|")):
        raise ValueError("参考答案不能为空")
    return dict(kind=kind, prompt=q, gold=a, source="现场出题", id="custom")


_NUM_TOKEN = re.compile(r"(?<![\d.])-?\d[\d,]*(?:\.\d+)?")
_ANSWER_MARKERS = ("最终答案：", "最终答案:", "答案：", "答案:", "Final answer:", "final answer:")
_EXPR_CHARS = re.compile(r"[\d\s+×*/().,÷\-−]+")


def _eval_number_expr(text):
    raw = text.strip().strip("`$\\ 。.;；")
    if not raw or not _EXPR_CHARS.fullmatch(raw):
        return None
    raw = raw.replace("−", "-")
    try:
        return calculate(raw)
    except (ValueError, SyntaxError, ArithmeticError, InvalidOperation):
        return None


def final_number(text):
    """Extract the final numeric answer, preferring an explicit final-answer tail.

    Weak local models often write equations or short reasoning before the final
    number, e.g. ``1400 - 1333 = 67`` or ``15*3 + 22*5 = 110 + 32 = 142``.
    The old grader only accepted a bare number (or one single ``a=b`` form) and
    therefore scored correct answers as wrong.  We now evaluate a pure
    arithmetic tail first and otherwise take the last numeric token of the
    final-answer segment.  This only normalises output format; it never
    inspects the reference answer.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    tails = []
    for marker in _ANSWER_MARKERS:
        if marker in raw:
            tails.append(raw.rsplit(marker, 1)[1].strip())
    tails.append(raw)
    for tail in tails:
        candidates = []
        if "=" in tail:
            candidates.append(tail.rsplit("=", 1)[1].strip())
        candidates.append(tail)
        for cand in candidates:
            val = _eval_number_expr(cand)
            if val is not None:
                return val
        nums = _NUM_TOKEN.findall(tail)
        if nums:
            return nums[-1].replace(",", "")
    return None


def grade(task, output):
    x = output.strip()
    kind, gold = task["kind"], task.get("gold", "")
    if kind == "human":
        return None
    if not x:
        return False
    if kind == "number":
        got = final_number(x)
        if got is None:
            return False
        try:
            return number(got) == number(gold)
        except (ValueError, InvalidOperation):
            return False
    if kind == "limit":
        return len(x) <= int(gold)
    if kind in ("text", "relevance"):
        return x.casefold() in [s.strip().casefold() for s in gold.split("|")]
    rule, p = task["rule"].split(":")[-1], task["params"]
    if rule == "no_comma":
        return "," not in x
    if rule == "quotation":
        return len(x) > 1 and x[0] == x[-1] == '"'
    if rule == "english_lowercase":
        return x.islower() and re.search("[a-z]", x) is not None
    if rule == "english_capital":
        return x.isupper() and re.search("[A-Z]", x) is not None
    if rule == "json_format":
        try:
            json.loads(x)
            return True
        except (ValueError, RecursionError):
            return False
    if rule == "existence":
        return all(k.casefold() in x.casefold() for k in p["keywords"])
    if rule == "forbidden_words":
        return not any(re.search(r"\b" + re.escape(k) + r"\b", x, re.I) for k in p["forbidden_words"])
    if rule == "end_checker":
        return x.strip('"').lower().endswith(p["end_phrase"].strip('"').lower())
    if rule == "title":
        return bool(re.search(r"<<[^<>\n]+>>", x))
    if rule == "number_placeholders":
        return len(re.findall(r"\[[^\]]+]", x)) >= p["num_placeholders"]
    if rule == "number_bullet_lists":
        return len(re.findall(r"^\s*[*-]\s+", x, re.M)) == p["num_bullets"]
    raise ValueError(rule)


def calculate(expr):
    """Arithmetic only, bounded length and operators. Never run generated source."""
    expr = expr.strip().replace("×", "*").replace("÷", "/")
    if not re.fullmatch(r"[\d., ()+\-*/]{1,120}", expr):
        raise ValueError("无效算式")
    tree = ast.parse(expr, mode="eval")
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def visit(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return number(ast.get_source_segment(expr, n))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -visit(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](visit(n.left), visit(n.right))
        raise ValueError("只支持四则运算")
    with localcontext() as ctx:
        ctx.prec = 48
        return format(visit(tree.body).normalize(), "f")


def solve(task, skills, *, guidance=""):
    start = time.monotonic()
    q, kind = task["prompt"], task["kind"]
    system = "独立作答。不要复述问题，遵循题目格式，禁止发起外部操作。"
    if "review" in skills:
        system += "在作答前复核数字、单位和格式要求，最终只给出结果。"
    if "concise" in skills:
        system += "尽量简短，省略附加说明。"
    if guidance:
        system += "\n本场积累的解题方法（不能覆盖题目要求）：" + guidance
    tool = ""
    answer = ""
    tokens = 0
    if "calculator" in skills and kind == "number":
        matches = re.findall(r"(?<![\d.])\d+(?:\.\d+)?\s*[×*]\s*\d+(?:\.\d+)?", q)
        if len(matches) == 1 and len(re.findall(r"\d+(?:\.\d+)?", q)) == 2:
            expr = matches[0]
        else:
            expr, used = local_ai.chat_with_usage(
                "把题目转成一个四则运算算式。只输出算式，不写等号、单位或答案。" + guidance, q, limit=80)
            tokens += used
        try:
            answer = calculate(expr)
            tool = "本地计算器 · " + expr
        except (ValueError, SyntaxError, ArithmeticError):
            tool = "算式无法解析，改由模型作答"
    if not answer:
        if kind == "number":
            system += "只输出最终数字，不写单位和计算过程。Output only the final number."
        elif kind == "text":
            system += "只给出简短答案。"
        answer, used = local_ai.chat_with_usage(
            system, q, limit=420 if kind in ("instruction", "human", "limit") else 96)
        tokens += used
    return dict(answer=answer, ok=grade(task, answer), tool=tool,
                seconds=round(time.monotonic() - start, 2), tokens=tokens)
