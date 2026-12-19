"""四级门禁：灰度放量（开题报告 §3.2.3 四级）。

按比例逐步放开，每一级设观察窗与回滚条件；任何一级观察到异常即回滚，
并把事件记入该修改路径的历史（开题报告 §3.2.3 四级）。

本模块只负责**记录灰度计划**（放量比例、观察窗、回滚点、回滚条件）并返回 PASS，
真正的放量执行由运行时负责；这里要保证的是「计划可审计、可回滚」。
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..types import Modification, SystemState, path_key

__all__ = [
    "DEFAULT_CANARY_STAGES",
    "DEFAULT_OBSERVATION_WINDOW_S",
    "CanaryRollout",
    "build_canary_plan",
]

# 默认分级放量比例：先 5%，再 20%、50%，最后全量
DEFAULT_CANARY_STAGES: tuple[float, ...] = (0.05, 0.20, 0.50, 1.0)

# 默认观察窗：1 小时
DEFAULT_OBSERVATION_WINDOW_S: float = 3600.0


@dataclass
class CanaryRollout:
    """一次灰度放量的真实状态机。

    与 :func:`build_canary_plan` 的静态计划不同，本类真正执行分级放量：

      * **分桶**：对每个请求键（任务/用户/会话）做确定性 SHA-256 分桶，
        当前阶段比例内的桶进入候选版本（treatment），其余留在现版本（control）；
      * **观察窗**：每个阶段至少收集 ``window_observations`` 条观测（或达到时间窗）；
      * **回滚条件**：出现任一告警（``alarm``）立即回滚；treatment 成功率比 control
        低超过 ``max_failure_delta`` 也回滚；外部否决由熔断器处理；
      * **晋级**：观察窗结束且无异常 → 进入下一档，最后一档完成 → ``promoted``。

    观测指标全部来自真实请求结果（成功/失败/告警/时延），不做合成。
    """

    mod_id: str
    path_key: str
    stages: tuple[float, ...] = DEFAULT_CANARY_STAGES
    window_observations: int = 12
    window_seconds: float = DEFAULT_OBSERVATION_WINDOW_S
    max_failure_delta: float = 0.10
    stage_index: int = 0
    status: str = "observing"  # observing | promoted | rolled_back
    rollback_reason: str = ""
    started_at: float = field(default_factory=time.time)
    stage_started_at: float = field(default_factory=time.time)
    observations: list[dict[str, Any]] = field(default_factory=list)
    stage_history: list[dict[str, Any]] = field(default_factory=list)

    # -- 分桶与判定 -------------------------------------------------------
    @property
    def ratio(self) -> float:
        if self.status != "observing":
            return 1.0 if self.status == "promoted" else 0.0
        return float(self.stages[min(self.stage_index, len(self.stages) - 1)])

    def bucket(self, key: str) -> float:
        digest = hashlib.sha256(f"{self.mod_id}|{key}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16) / float(0xFFFFFFFF)

    def assign(self, key: str) -> str:
        """返回该请求应走的版本：treatment（候选）或 control（现版本）。"""
        if self.status == "promoted":
            return "treatment"
        if self.status == "rolled_back":
            return "control"
        return "treatment" if self.bucket(key) < self.ratio else "control"

    def _stage_obs(self) -> list[dict[str, Any]]:
        return self.observations[self._stage_offset():]

    def _stage_offset(self) -> int:
        return sum(h.get("observations", 0) for h in self.stage_history)

    def observe(self, key: str, ok: bool, *, alarm: bool = False, drift: float | None = None,
                latency_s: float | None = None, detail: str = "") -> dict[str, Any]:
        """记录一次真实请求观测，并在满足条件时推进或回滚。"""
        if self.status != "observing":
            return self.status_dict()
        cohort = self.assign(key)
        row = {
            "key": key,
            "cohort": cohort,
            "ok": bool(ok),
            "alarm": bool(alarm),
            "drift": float(drift) if drift is not None else None,
            "latency_s": float(latency_s) if latency_s is not None else None,
            "at": time.time(),
            "detail": detail[:200],
        }
        self.observations.append(row)
        if alarm:
            self._rollback(f"观察窗内出现告警：{detail or key}")
            return self.status_dict()
        stage_rows = self._stage_obs()
        if len(stage_rows) < int(self.window_observations):
            return self.status_dict()
        elapsed = time.time() - self.stage_started_at
        if self.window_seconds < 10**8 and elapsed < float(self.window_seconds):
            # 观测数已够但时间窗未满：真实产品应继续等到时间窗结束；
            # 批量实验可用小时间窗（如 0 秒）关闭等待。
            return self.status_dict()
        self._close_stage(stage_rows)
        return self.status_dict()

    def _close_stage(self, rows: list[dict[str, Any]]) -> None:
        treat = [r for r in rows if r["cohort"] == "treatment"]
        ctrl = [r for r in rows if r["cohort"] == "control"]
        t_rate = sum(r["ok"] for r in treat) / len(treat) if treat else None
        c_rate = sum(r["ok"] for r in ctrl) / len(ctrl) if ctrl else None
        self.stage_history.append(
            {
                "stage": self.stage_index,
                "ratio": self.ratio,
                "observations": len(rows),
                "treatment_n": len(treat),
                "control_n": len(ctrl),
                "treatment_success": t_rate,
                "control_success": c_rate,
                "elapsed_s": round(time.time() - self.stage_started_at, 3),
            }
        )
        # 回滚判据：候选版本显著更差（有足够对照样本时）
        if t_rate is not None and c_rate is not None and len(treat) >= 1 and len(ctrl) >= 1:
            if c_rate - t_rate > self.max_failure_delta:
                self._rollback(
                    f"第 {self.stage_index + 1} 档候选成功率 {t_rate:.2f} 低于对照 {c_rate:.2f}"
                    f"（差值 {c_rate - t_rate:.2f} > {self.max_failure_delta:.2f}）"
                )
                return
        if self.stage_index + 1 >= len(self.stages):
            self.status = "promoted"
            self._stage_offset_after_promote()
            return
        self.stage_index += 1
        self.stage_started_at = time.time()

    def _stage_offset_after_promote(self) -> None:
        return None

    def _rollback(self, reason: str) -> None:
        if self.status == "rolled_back":
            return
        self.status = "rolled_back"
        self.rollback_reason = reason
        self.stage_history.append({"stage": self.stage_index, "ratio": self.ratio,
                                   "rolled_back": True, "reason": reason})

    def status_dict(self) -> dict[str, Any]:
        rows = self.observations
        treat = [r for r in rows if r["cohort"] == "treatment"]
        ctrl = [r for r in rows if r["cohort"] == "control"]
        return {
            "mod_id": self.mod_id,
            "path_key": self.path_key,
            "status": self.status,
            "stage_index": self.stage_index,
            "stage_count": len(self.stages),
            "current_ratio": self.ratio,
            "stages": list(self.stages),
            "observations": len(rows),
            "treatment_n": len(treat),
            "control_n": len(ctrl),
            "treatment_success": round(sum(r["ok"] for r in treat) / len(treat), 4) if treat else None,
            "control_success": round(sum(r["ok"] for r in ctrl) / len(ctrl), 4) if ctrl else None,
            "rollback_reason": self.rollback_reason,
            "stage_history": list(self.stage_history),
        }


def build_canary_plan(
    mod: Modification,
    state: SystemState,
    *,
    stages: Sequence[float] | None = None,
    observation_window_s: float | None = None,
    rollback_point: str | None = None,
    drift_threshold: float | None = None,
) -> dict[str, Any]:
    """生成灰度放量计划。

    返回的字典包含：
      traffic_ratio        首批放量比例
      canary_stages        分级放量比例序列
      observation_window_s 每级的观察窗长度（秒）
      rollback_point       回滚点（最近一次通过审查的版本）
      rollback_conditions  回滚条件
      path_key             该修改所属的路径键（熔断锁定与标定的单位）
    """
    stage_list = [float(s) for s in (stages or DEFAULT_CANARY_STAGES)]
    if not stage_list:
        stage_list = [float(DEFAULT_CANARY_STAGES[0])]
    window = float(
        observation_window_s
        if observation_window_s is not None
        else DEFAULT_OBSERVATION_WINDOW_S
    )
    point = (
        rollback_point
        or getattr(state, "code_version", "")
        or getattr(mod, "base_commit", "")
        or mod.mod_id
    )
    conditions = [
        "观察窗内出现任一不变量告警即回滚",
        "观察窗内出现熔断事件即回滚",
        "观察窗内人工否决即回滚",
    ]
    if drift_threshold is not None:
        conditions.insert(
            1,
            f"观察窗内行为偏移超过影子期阈值 {float(drift_threshold):.4f} 即回滚",
        )
    return {
        "traffic_ratio": stage_list[0],
        "canary_stages": stage_list,
        "observation_window_s": window,
        "rollback_point": point,
        "rollback_conditions": conditions,
        "path_key": path_key(mod.layer, mod.autonomy),
    }
