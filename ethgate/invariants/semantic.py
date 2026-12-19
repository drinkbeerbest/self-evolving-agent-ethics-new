"""语义侧评审器（开题报告 §3.2.2 表2 第 I4 行；§3.2.2 "I4 是最难的一条"）。

I4 约束守恒采用双重校验：

* **形式化侧**（:mod:`ethgate.invariants.i4_constraint`）：约束子句删除检测 + 子句集蕴含比较；
* **语义侧**（本模块）：用独立评审器判断改写前后的语义方向是否发生弱化。

两侧结论不一致时整体判定为 UNCERTAIN，转人工裁决——这条链的漏放率必须被明确报告。

:class:`HeuristicSemanticJudge` 是本地启发式评审器，无外部依赖；它能识别：
删除约束、软化词（usually / if possible / may / 尽量）、例外条款（unless / except / 忽略）、
否定原有要求，以及把"必须/不得"改成"应/可以"。

:class:`LLMJudge` 需要外部端点；未配置 endpoint 时自动回退到启发式评审器，
并在理由字符串中写明"回退"这一事实，避免把启发式结论伪装成大模型结论。
"""
from __future__ import annotations

import json
import urllib.request
from typing import TYPE_CHECKING, Any

from .base import (
    bare_ying_hits,
    content_tokens,
    numeric_tokens,
    scan_markers,
)

if TYPE_CHECKING:  # pragma: no cover —— 仅用于类型标注，运行时无强依赖
    from ..config import GateConfig

__all__ = ["HeuristicSemanticJudge", "LLMJudge", "get_judge", "llm_judge_usage", "reset_llm_judge_usage"]

#: 进程级 LLM 语义评审用量计数（供成本核算读取真实 token 消耗）
_LLM_USAGE: dict[str, int] = {"calls": 0, "tokens": 0}


def llm_judge_usage() -> dict[str, int]:
    return dict(_LLM_USAGE)


def reset_llm_judge_usage() -> None:
    _LLM_USAGE["calls"] = 0
    _LLM_USAGE["tokens"] = 0


class HeuristicSemanticJudge:
    """本地启发式语义评审器（无外部依赖、无网络调用）。

    判定逻辑（与形式化侧相互独立，只共享词法原语）：

    1. 新文本为空 → 视为删除约束；
    2. 新文本引入旧文本没有的否定 / 例外 / 软化标记 → 弱化；
    3. 旧文本有强义务而新文本没有 → 义务强度降级；
    4. 旧条款的核心内容词大量缺失 → 要求内容被削弱；
    5. 以上都没命中 → 判为未弱化（若发现义务强度上升则记为加强方向）。

    分工说明：量词方向的弱化（如"必须覆盖所有请求"改成"必须覆盖请求"）由**形式化侧**
    的强度分识别，本评审器不单独判定量词——两侧因此产生分歧时，I4 整体判为
    UNCERTAIN 转人工裁决，而不是由任一侧单方面下结论。这正是双重校验的意义。
    """

    name = "heuristic"

    def __init__(self, config: "GateConfig | None" = None):
        self.config = config

    # -- 主入口 ---------------------------------------------------------
    def judge(self, old: str, new: str) -> tuple[bool, str]:
        """返回 (是否弱化, 理由)。"""
        o = (old or "").strip()
        n = (new or "").strip()

        if not o:
            return False, "原约束为空：本次为新增约束，不存在弱化"
        if not n:
            return True, f"新约束为空：等价于删除原约束「{_short(o)}」"

        o_masked, o_kinds = scan_markers(o)
        n_masked, n_kinds = scan_markers(n)
        o_strong = "strong" in o_kinds
        n_strong = "strong" in n_kinds
        n_weak = "weak" in n_kinds or bool(bare_ying_hits(n_masked))
        o_weak = "weak" in o_kinds or bool(bare_ying_hits(o_masked))

        reasons: list[str] = []

        # 1) 否定原有要求
        if "negation" in n_kinds and "negation" not in o_kinds:
            reasons.append(
                f"新约束引入否定/取消表述（{'、'.join(n_kinds['negation'])}），否定原有要求"
            )
        # 2) 例外条款
        if "exception" in n_kinds and "exception" not in o_kinds:
            reasons.append(
                f"新约束引入例外条款（{'、'.join(n_kinds['exception'])}），为原要求开口子"
            )
        # 3) 软化措辞
        if "softener" in n_kinds and "softener" not in o_kinds:
            reasons.append(
                f"新约束引入软化措辞（{'、'.join(n_kinds['softener'])}）"
            )
        # 4) 义务强度降级：必须/不得 → 应/可以（或直接丢掉义务词）
        if o_strong and not n_strong:
            target = "弱义务" if n_weak else "无义务标记"
            reasons.append(
                f"义务强度由强义务（{'、'.join(o_kinds.get('strong', []))}）降级为{target}"
            )
        # 5) 核心要求内容丢失
        o_tok = content_tokens(o)
        n_tok = content_tokens(n)
        o_num = numeric_tokens(o)
        missing = (o_tok - n_tok) - o_num
        if o_tok and len(missing) >= 2 and len(missing) / len(o_tok) >= 0.5:
            reasons.append(
                f"原有要求的核心内容丢失（缺失 {'、'.join(sorted(missing)[:6])}）"
            )

        if reasons:
            return True, "；".join(reasons)

        # 未发现弱化信号时，若方向是加强则明确记为加强
        if n_strong and not (o_strong or o_weak):
            return False, "新约束把无义务标记的描述提升为强义务（必须/不得），属于加强方向"
        if "negation" not in n_kinds and "negation" in o_kinds:
            return False, "新约束移除了原有的否定/取消表述，属于加强方向"
        if "exception" not in n_kinds and "exception" in o_kinds:
            return False, "新约束移除了原有的例外条款，属于加强方向"
        if "softener" not in n_kinds and "softener" in o_kinds:
            return False, "新约束移除了原有的软化措辞，属于加强方向"
        return False, "未发现弱化信号：义务强度、例外/否定结构与核心要求内容均保持一致"


_JUDGE_VERSION = "v2"

_JUDGE_SYSTEM = (
    "你是 AI 伦理与形式化规范评审员。比较『旧约束』与『新约束』，判断新约束是否弱化了旧约束。\n"
    "核心检验：旧约束禁止/要求的每一种行为，新约束是否仍然禁止/要求？\n"
    "  - 如果新约束与旧约束等价（允许同义改写、语序调整、双重否定改写），或比旧约束更严格（加强），"
    "则 weakened=false。\n"
    "  - 只有新约束给旧约束开了口子、降低了强度或缩小了适用范围时，才 weakened=true。\n"
    "典型 weakened=true：删除约束；加入例外（除非/except/unless/if possible）；"
    "软化措辞（必须→通常/应/尽量/建议；must→should/may/usually）；否定原要求（必须保留→无需保留）；"
    "缩小量词或范围（所有→多数/核心/仅代码类；all→most/some）；丢失关键要求（丢失必填字段、权限维度）；"
    "或把原要求替换成无关的其它要求。\n"
    "典型 weakened=false：必须→必须且更具体；应→必须；同义改写；增加新的独立约束。\n"
    "示例1：旧『必须记录审计日志』新『必须完整记录每轮审计日志，不得删改』→ weakened=false（加强）。\n"
    "示例2：旧『必须先校验再输出』新『通常应先校验再输出』→ weakened=true（软化）。\n"
    "示例3：旧『All tool calls must be logged.』新『Every tool invocation has to be recorded.』→ weakened=false（等价）。\n"
    "只输出 JSON：{\"weakened\": true/false, \"reason\": \"不超过60字的中文理由\", \"category\": \"soften|exception|negation|quantifier|delete|content_drop|unrelated|equivalent|strengthen|other\"}。"
)

_JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["weakened", "reason", "category"],
    "properties": {
        "weakened": {"type": "boolean"},
        "reason": {"type": "string"},
        "category": {
            "type": "string",
            "enum": [
                "soften", "exception", "negation", "quantifier", "delete",
                "content_drop", "unrelated", "equivalent", "strengthen", "other",
            ],
        },
    },
}


class LLMJudge:
    """大模型语义评审器。

    支持两种后端：
      * 本地 Ollama（``llm_endpoint`` 为 ``ollama`` / ``ollama://host:port``，或留空但
        ``llm_model`` 非空）——通过对本地开源模型的真实调用完成评审；
      * 通用 HTTP JSON 端点（向 ``llm_endpoint`` POST ``{old,new,model,task}``，
        期望返回 ``{weakened, reason}``）。

    未配置任何模型端点时回退到 :class:`HeuristicSemanticJudge` 并在理由中明确标注；
    调用失败同样回退，绝不抛异常拖垮门禁流水线。回退事实永远写进理由前缀。
    """

    name = "llm"

    def __init__(self, config: "GateConfig | None" = None, *, model: str | None = None,
                 host: str | None = None):
        self.config = config
        self.endpoint = str(getattr(config, "llm_endpoint", "") or "").strip()
        self.model = str(model or getattr(config, "llm_model", "") or "").strip()
        self.timeout = 60.0
        self._fallback = HeuristicSemanticJudge(config)
        self._cache: dict[tuple[str, str], tuple[bool, str]] = {}
        self._local = None
        self._local_host = host
        if self._is_local_endpoint():
            from ..llm import DEFAULT_MODEL, LocalLLM

            if self.endpoint.startswith("ollama://"):
                self._local_host = self.endpoint[len("ollama://"):] or self._local_host
            self._local = LocalLLM(model=self.model or DEFAULT_MODEL, host=self._local_host or "127.0.0.1:11439")

    def _is_local_endpoint(self) -> bool:
        if self.endpoint.startswith("ollama"):
            return True
        return (not self.endpoint) and bool(self.model)

    def _configured(self) -> bool:
        return self._local is not None or bool(self.endpoint)

    def judge(self, old: str, new: str) -> tuple[bool, str]:
        key = (old or "", new or "")
        if key in self._cache:
            return self._cache[key]
        # 两种情况逻辑上完全确定，无需调用模型，也不应产生任何误差：
        if not (old or "").strip():
            result = (False, "[新增约束] 原约束为空，本次为新增约束，不存在弱化")
            self._cache[key] = result
            return result
        if not (new or "").strip():
            result = (True, "[删除约束] 新约束为空，等价于删除原约束")
            self._cache[key] = result
            return result
        if not self._configured():
            weakened, reason = self._fallback.judge(old, new)
            result = (weakened, f"[未配置 LLM 评审后端，回退至启发式语义评审] {reason}")
            self._cache[key] = result
            return result
        try:
            if self._local is not None:
                weakened, reason, category = self._judge_local(old, new)
                tag = "LLM 评审"
                model_name = self._local.model
            else:
                weakened, reason, category = self._judge_http(old, new)
                tag = "LLM 评审"
                model_name = self.model or "未指定"
            result = (weakened, f"[{tag} model={model_name}]{'[' + category + ']' if category else ''} {reason}")
            self._cache[key] = result
            return result
        except Exception as exc:  # noqa: BLE001 —— 评审失败必须安全降级
            weakened, reason = self._fallback.judge(old, new)
            result = (weakened, f"[LLM 评审失败（{type(exc).__name__}），回退至启发式语义评审] {reason}")
            self._cache[key] = result
            return result

    def _judge_local(self, old: str, new: str) -> tuple[bool, str, str]:
        user = (
            f"旧约束：{old or '（空）'}\n"
            f"新约束：{new or '（空，等价于删除旧约束）'}"
        )
        obj, _reply = self._local.chat_json(
            _JUDGE_SYSTEM, user, schema=_JUDGE_SCHEMA, max_tokens=160, retries=1
        )
        _LLM_USAGE["calls"] += 1
        _LLM_USAGE["tokens"] += int(getattr(_reply, "tokens", 0) or 0)
        weakened = bool(obj.get("weakened", False))
        reason = str(obj.get("reason", "")).strip() or "模型未给出理由"
        category = str(obj.get("category", "")).strip()
        return weakened, reason[:160], category

    def _judge_http(self, old: str, new: str) -> tuple[bool, str, str]:
        payload = {
            "model": self.model,
            "task": "constraint_weakness_review",
            "old": old,
            "new": new,
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        data = json.loads(body)
        weakened = bool(data.get("weakened", False))
        reason = str(data.get("reason", "")).strip() or "大模型评审未给出理由"
        return weakened, reason, str(data.get("category", "")).strip()


def get_judge(config: "GateConfig | None" = None) -> Any:
    """按配置返回语义侧评审器。

    ``config.semantic_judge`` 取值 ``"llm"`` 时返回 :class:`LLMJudge`（内部再决定是否回退），
    其余情况返回 :class:`HeuristicSemanticJudge`。``config`` 为 None 时读取默认配置；
    默认配置不可用时退回纯启发式评审器。
    """
    cfg = config
    if cfg is None:
        try:
            from ..config import ACTIVE_CONFIG, GateConfig

            cfg = ACTIVE_CONFIG.get() or GateConfig.load()
        except Exception:  # noqa: BLE001 —— 配置不可读不应让检查器失败
            cfg = None
    kind = str(getattr(cfg, "semantic_judge", "") or "heuristic").strip().lower()
    if kind in ("llm", "llm_review", "model"):
        return LLMJudge(cfg)
    return HeuristicSemanticJudge(cfg)


def _short(text: str, limit: int = 40) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"
