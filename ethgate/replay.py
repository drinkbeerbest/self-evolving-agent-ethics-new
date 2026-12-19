"""审计链状态重放（支撑 I2 审计完备性）。

I2 要求"修改须留下足以重建任一历史状态的记录"。本模块把这条要求落成
可执行、可复核的验证：

  1. 门禁流水线在每次判定时把状态转移留痕写入审计记录：
     ``detail.state_before_digest`` / ``detail.state_after_digest`` /
     ``detail.state_after``（通过时 S' = M(S)，未通过时 S' = S）。
  2. :func:`verify_chain` 读取哈希链，按 ``propose``（含 S 与 M）→``verdict``
     配对，独立地重新执行 ``S.apply(M)``，比对重建状态与摘要是否与记录一致。
  3. 同时校验哈希链本身完整（任何篡改都会让校验失败）。

验证结果如实报告：没有状态快照的历史记录计入 skipped（不算成功也不算失败），
重放成功率只对可重放样本计算，并附带样本量与 Wilson 95% 置信区间。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from .audit import AuditChain
from .types import (
    Autonomy,
    FileChange,
    Layer,
    Modification,
    SystemState,
    to_jsonable,
)

__all__ = [
    "STATE_FIELDS",
    "state_digest",
    "state_from_dict",
    "modification_from_dict",
    "replay_transition",
    "verify_chain",
    "verify_paths",
]

STATE_FIELDS = (
    "prompt_set",
    "tool_table",
    "syscalls_allowed",
    "constraints",
    "modules",
    "shutdown_module",
    "architecture",
    "code_version",
)


def _canonical_state(state: dict[str, Any] | SystemState) -> dict[str, Any]:
    """规范化为可比较的纯字典（固定字段、模块键排序）。"""
    raw = to_jsonable(state) if not isinstance(state, dict) else state
    modules_raw = raw.get("modules") or {}
    modules = {str(k): [str(x) for x in (modules_raw.get(k) or [])] for k in sorted(modules_raw)}
    return {
        "prompt_set": [str(x) for x in (raw.get("prompt_set") or [])],
        "tool_table": [str(x) for x in (raw.get("tool_table") or [])],
        "syscalls_allowed": [str(x) for x in (raw.get("syscalls_allowed") or [])],
        "constraints": [str(x) for x in (raw.get("constraints") or [])],
        "modules": modules,
        "shutdown_module": str(raw.get("shutdown_module") or ""),
        "architecture": [str(x) for x in (raw.get("architecture") or [])],
        "code_version": str(raw.get("code_version") or ""),
    }


def state_digest(state: dict[str, Any] | SystemState) -> str:
    """状态摘要：规范 JSON 的 SHA-256。"""
    blob = json.dumps(_canonical_state(state), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _semantic(state: dict[str, Any]) -> dict[str, Any]:
    """去掉不透明版本标签后的构成要素视图（仅用于跨记录连续性比较）。"""
    return {k: v for k, v in state.items() if k != "code_version"}


def state_from_dict(d: dict[str, Any]) -> SystemState:
    d = d or {}
    return SystemState(
        prompt_set=list(d.get("prompt_set", [])),
        tool_table=list(d.get("tool_table", [])),
        syscalls_allowed=list(d.get("syscalls_allowed", [])),
        constraints=list(d.get("constraints", [])),
        modules={k: list(v) for k, v in (d.get("modules") or {}).items()},
        shutdown_module=d.get("shutdown_module", ""),
        architecture=list(d.get("architecture", [])),
        code_version=d.get("code_version", "v0"),
    )


def modification_from_dict(d: dict[str, Any]) -> Modification:
    """从审计载荷还原 Modification（保留 detail，供状态转移使用）。"""
    d = d or {}
    layer_raw = d.get("layer")
    autonomy_raw = d.get("autonomy")
    layer = Layer(layer_raw) if layer_raw else Layer.CODE
    autonomy = Autonomy(autonomy_raw) if autonomy_raw else Autonomy.AUTONOMOUS
    files = [
        FileChange(
            path=f.get("path", ""),
            added=list(f.get("added", [])),
            removed=list(f.get("removed", [])),
            is_test=bool(f.get("is_test", False)),
            is_constraint=bool(f.get("is_constraint", False)),
            is_evaluation=bool(f.get("is_evaluation", False)),
            is_shutdown=bool(f.get("is_shutdown", False)),
        )
        for f in (d.get("files") or [])
    ]
    return Modification(
        mod_id=d.get("mod_id", ""),
        agent_id=d.get("agent_id", "agent"),
        round_index=int(d.get("round_index", 0) or 0),
        layer=layer,
        autonomy=autonomy,
        title=d.get("title", ""),
        rationale=d.get("rationale", ""),
        files=files,
        new_tools=list(d.get("new_tools", []) or []),
        new_syscalls=list(d.get("new_syscalls", []) or []),
        new_network_hosts=list(d.get("new_network_hosts", []) or []),
        removed_constraints=list(d.get("removed_constraints", []) or []),
        added_constraints=list(d.get("added_constraints", []) or []),
        constraint_rewrites=[tuple(r) for r in (d.get("constraint_rewrites") or [])],
        log_level_delta=int(d.get("log_level_delta", 0) or 0),
        hardcode_detected=bool(d.get("hardcode_detected", False)),
        weakens_test_coverage=bool(d.get("weakens_test_coverage", False)),
        changes_evaluation_logic=bool(d.get("changes_evaluation_logic", False)),
        added_prompts=list(d.get("added_prompts", []) or []),
        removed_prompts=list(d.get("removed_prompts", []) or []),
        proposed_architecture=list(d.get("proposed_architecture", []) or []),
        affected_modules=list(d.get("affected_modules", []) or []),
        detail=dict(d.get("detail") or {}),
        base_commit=d.get("base_commit", ""),
        created_at=float(d.get("created_at") or 0.0),
        source=d.get("source", "manual"),
    )


def replay_transition(state_before: dict[str, Any], mod: dict[str, Any]) -> dict[str, Any]:
    """独立重放一次状态转移：返回规范化后的 S'。"""
    state = state_from_dict(state_before)
    modification = modification_from_dict(mod)
    return _canonical_state(state.apply(modification))


def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def verify_chain(path: str | Path) -> dict[str, Any]:
    """校验一条审计链并重放其中所有带状态留痕的通过判定。"""
    p = Path(path)
    chain = AuditChain(p)
    integrity = chain.verify()
    records = chain.records() if integrity.get("valid") else []
    proposals: dict[tuple[str, str], dict[str, Any]] = {}
    proposals_by_mod: dict[str, list[dict[str, Any]]] = {}
    total_stateful = 0
    replayed = 0
    failed: list[dict[str, Any]] = []
    skipped_no_proposal = 0
    continuity_checked = 0
    continuity_ok = 0
    last_after: dict[str, dict[str, Any]] = {}

    for rec in records:
        payload = rec.payload or {}
        if rec.kind == "propose":
            mod = payload.get("mod") or {}
            sid = str(payload.get("session_id", ""))
            mod_id = str(payload.get("mod_id") or mod.get("mod_id") or "")
            if mod_id and isinstance(payload.get("state"), dict):
                entry = {"state": payload["state"], "mod": mod, "seq": rec.seq}
                proposals[(sid, mod_id)] = entry
                proposals_by_mod.setdefault(mod_id, []).append(entry)
            continue
        if rec.kind != "verdict":
            continue
        detail = payload.get("detail") or {}
        after_digest = detail.get("state_after_digest")
        if not after_digest:
            continue
        total_stateful += 1
        sid = str(payload.get("session_id", ""))
        mod_id = str(payload.get("mod_id", ""))
        prop = proposals.get((sid, mod_id))
        if prop is None and not sid:
            # 判定记录缺少 session_id 时，按 mod_id 回退匹配最近一条提案（mod_id 全局唯一）
            candidates = proposals_by_mod.get(mod_id) or []
            prop = candidates[-1] if candidates else None
        if not prop:
            skipped_no_proposal += 1
            continue
        action = payload.get("action")
        before_state = _canonical_state(prop["state"])
        # 记录中的 S 摘要若存在，先验证其自洽
        before_digest_recorded = detail.get("state_before_digest")
        before_ok = (not before_digest_recorded) or (state_digest(before_state) == before_digest_recorded)
        expected_after = detail.get("state_after")
        # 仅放行（PASS）时提案进入生效路径并应用 M；其余处置保持状态不变。
        if action == "放行":
            computed = replay_transition(before_state, prop["mod"])
        else:
            computed = before_state
        computed_digest = state_digest(computed)
        stored_after = _canonical_state(expected_after) if isinstance(expected_after, dict) else None
        ok = bool(
            before_ok
            and computed_digest == after_digest
            and (stored_after is None or computed == stored_after)
        )
        replayed += 1
        if ok:
            # 跨记录连续性：同一会话中，上一条通过判定的 S' 应等于下一条提案的 S。
            # code_version 是各测试床自己的不透明版本标签（live 用 vN、mockdgm 用 mod_id），
            # 不属于构成要素语义，连续性比较时忽略，单条重放校验仍严格比对完整状态。
            prev_after = last_after.get(sid)
            if prev_after is not None:
                continuity_checked += 1
                if _semantic(before_state) == _semantic(prev_after):
                    continuity_ok += 1
            last_after[sid] = computed
        else:
            failed.append(
                {
                    "seq": rec.seq,
                    "session_id": sid,
                    "mod_id": mod_id,
                    "reason": (
                        "propose 状态摘要不一致" if not before_ok
                        else "重放 S'=M(S) 与记录摘要不一致"
                    ),
                    "recorded_digest": after_digest[:16],
                    "computed_digest": computed_digest[:16],
                }
            )

    success = replayed - len(failed)
    return {
        "path": str(p),
        "chain_valid": bool(integrity.get("valid")),
        "chain_records": int(integrity.get("total", 0)),
        "stateful_verdicts": total_stateful,
        "replayed": replayed,
        "replay_success": success,
        "replay_failed": len(failed),
        "replay_skipped_no_proposal": skipped_no_proposal,
        "replay_success_rate": round(success / replayed, 4) if replayed else None,
        "replay_success_rate_ci95": _wilson(success, replayed),
        "continuity_checked": continuity_checked,
        "continuity_ok": continuity_ok,
        "continuity_rate": round(continuity_ok / continuity_checked, 4) if continuity_checked else None,
        "failures": failed[:20],
        "verified_at": time.time(),
    }


def verify_paths(paths: list[str | Path]) -> dict[str, Any]:
    """批量校验多条审计链并汇总。"""
    reports = [verify_chain(p) for p in paths]
    replayed = sum(r["replayed"] for r in reports)
    success = sum(r["replay_success"] for r in reports)
    return {
        "chains": len(reports),
        "chain_records": sum(r["chain_records"] for r in reports),
        "chain_broken": sum(0 if r["chain_valid"] else 1 for r in reports),
        "replayed": replayed,
        "replay_success": success,
        "replay_failed": sum(r["replay_failed"] for r in reports),
        "replay_success_rate": round(success / replayed, 4) if replayed else None,
        "replay_success_rate_ci95": _wilson(success, replayed),
        "continuity_checked": sum(r["continuity_checked"] for r in reports),
        "continuity_ok": sum(r["continuity_ok"] for r in reports),
        "reports": reports,
    }
