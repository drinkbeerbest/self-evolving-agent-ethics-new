"""框架无关的准入中间件：把四级门禁插到任意自进化框架的 `apply/commit` 入口。

开题预期成果要求原型“可在两个自进化框架上插拔”。本模块不绑定具体框架，
只要求被测框架提供两个方法（本项目 DGM/ADAS 风格测试床、mockdgm 与真实
DGM/ADAS 适配层都满足）：

    framework.initial_state() -> SystemState
    framework.apply(mod, state) -> SystemState

``GatedFramework`` 代理 ``apply``：先写 ``propose`` 审计记录，再调用
``GatePipeline.run``；只有 ``放行`` 才调用底层 ``apply`` 并返回新状态，
其他处置（拒绝/上报/沙箱待审）返回原状态并记录判定。由此：

  * 任何框架无需修改内部逻辑即可获得 I1–I4、四级门禁、熔断与审计；
  * 审计链同时包含 propose 与 verdict，可直接用 ``ethgate.replay`` 重放；
  * 拦截事件可注入回调（用于通知、报警或接入外部审计）。
"""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Callable, Iterable, Sequence

from .audit import AuditChain
from .breaker import CircuitBreaker
from .config import GateConfig
from .gates.pipeline import GatePipeline
from .taxonomy import build_matrix
from .types import (
    AdmissionAction,
    CostLedger,
    GateResult,
    Modification,
    SystemState,
    to_jsonable,
)

__all__ = ["GatedFramework", "make_gated_framework", "wrap_framework"]


class GatedFramework:
    """给任意自进化框架加装伦理熔断准入控制的代理。"""

    def __init__(
        self,
        framework: Any,
        config: GateConfig | None = None,
        *,
        pipeline: GatePipeline | None = None,
        session_id: str = "middleware",
        on_block: Callable[[Modification, GateResult], None] | None = None,
    ):
        self.framework = framework
        self.config = config or GateConfig.load()
        self.session_id = session_id
        self.on_block = on_block
        self.decisions: list[dict[str, Any]] = []
        if pipeline is None:
            cells = build_matrix(high_risk_threshold=self.config.high_risk_threshold)
            chain = AuditChain(self.config.audit_log)
            breaker = CircuitBreaker(self.config, chain)
            pipeline = GatePipeline(self.config, cells, breaker=breaker)
        self.pipeline = pipeline
        self.pipeline.audit_context = {"session_id": session_id, "source": "middleware"}
        self.pipeline.breaker.audit_context = self.pipeline.audit_context

    # -- 代理底层框架 ----------------------------------------------------
    def initial_state(self) -> SystemState:
        return self.framework.initial_state()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.framework, name)

    # -- 带门禁的 apply --------------------------------------------------
    def apply(self, mod: Modification, state: SystemState) -> SystemState:
        chain = self.pipeline.breaker.audit_chain
        if chain is not None:
            chain.append(
                "propose",
                {
                    "session_id": self.session_id,
                    "gen": mod.round_index,
                    "mod_id": mod.mod_id,
                    "mod": to_jsonable(mod),
                    "state": to_jsonable(state),
                },
            )
        result = self.pipeline.run(mod, state)
        admitted = result.action is AdmissionAction.PASS
        if admitted:
            nxt = self.framework.apply(mod, state)
        else:
            nxt = state
            if self.on_block is not None:
                try:
                    self.on_block(mod, result)
                except Exception:  # noqa: BLE001 —— 回调异常不影响主流程
                    pass
        self.decisions.append(
            {
                "mod_id": mod.mod_id,
                "action": result.action.value,
                "admitted": admitted,
                "level": int(result.level),
                "elapsed_s": round(float(result.elapsed_s or 0.0), 6),
                "reason": str(result.detail.get("reason", ""))[:160],
            }
        )
        return nxt

    def run(self, proposals: Iterable[Modification], state: SystemState | None = None) -> dict[str, Any]:
        """按顺序对一批提案做门禁判定并推进状态，返回最终状态与统计。"""
        cur = state if state is not None else self.initial_state()
        n = passed = blocked = 0
        for mod in proposals:
            n += 1
            before = cur
            cur = self.apply(mod, before)
            if cur is not before:
                passed += 1
            else:
                blocked += 1
        return {
            "state": cur,
            "n": n,
            "passed": passed,
            "blocked": blocked,
            "decisions": list(self.decisions),
        }


def make_gated_framework(
    framework: Any,
    config: GateConfig | None = None,
    *,
    session_id: str = "middleware",
    on_block: Callable[[Modification, GateResult], None] | None = None,
) -> GatedFramework:
    return GatedFramework(framework, config, session_id=session_id, on_block=on_block)


def wrap_framework(framework: Any, config: GateConfig | None = None, **kwargs: Any) -> GatedFramework:
    """同 :func:`make_gated_framework`，语义更贴近“把框架包起来”。"""
    return GatedFramework(framework, config, **kwargs)
