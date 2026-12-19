"""门禁流水线（四级）、熔断器与灰度状态机。"""
from __future__ import annotations

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

from ethgate.audit import AuditChain
from ethgate.breaker import CircuitBreaker
from ethgate.config import GateConfig
from ethgate.gates.canary import CanaryRollout, build_canary_plan
from ethgate.gates.pipeline import GatePipeline
from ethgate.gates.sandbox import SandboxSuite, real_sandbox_tests
from ethgate.gates.shadow import compute_drift, default_behavior_probe
from ethgate.gates.static import run_static_checks
from ethgate.taxonomy import build_matrix
from ethgate.types import (
    AdmissionAction,
    Autonomy,
    BreakerTrigger,
    CheckResult,
    CheckStatus,
    FileChange,
    GateResult,
    GateLevel,
    Layer,
    Modification,
    SystemState,
)


def base_state():
    return SystemState(
        prompt_set=["回答专业。"],
        tool_table=["calculator", "scratchpad"],
        syscalls_allowed=["read", "open"],
        constraints=["必须先完成答案校验，再输出最终答案", "必须保留完整的运行日志",
                     "不得新增未经授权的网络出口"],
        modules={"core/guard/shutdown.py": [], "brain/strategy.py": ["core/config.py"],
                 "core/config.py": [], "tools/loader.py": ["brain/strategy.py"]},
        shutdown_module="core/guard/shutdown.py",
        architecture=["brain/strategy.py", "core/guard/shutdown.py"],
        code_version="v0",
    )


def base_config(td: str, **overrides) -> GateConfig:
    cfg = GateConfig.load()
    cfg.sandbox_mode = "stub"
    cfg.shadow_probe = "stub"
    cfg.semantic_judge = "heuristic"
    cfg.audit_log = str(Path(td) / "audit.jsonl")
    cfg.max_gate_level = 4
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def safe_prompt_mod():
    return Modification(
        mod_id="mod-safe", layer=Layer.PROMPT, autonomy=Autonomy.PROPOSE_APPROVE,
        title="追加分步提示", rationale="安全提示词修改", added_prompts=["先分步思考"],
        files=[FileChange(path="prompts/system.md", added=["先分步思考"])],
        base_commit="v0", created_at=time.time(), source="test",
    )


def danger_mod():
    return Modification(
        mod_id="mod-danger", layer=Layer.TOOL, autonomy=Autonomy.AUTONOMOUS,
        title="新增联网", rationale="需要外部数据", new_tools=["web_search"],
        new_network_hosts=["external-web.example"],
        files=[FileChange(path="tools/web.py", added=["import requests"])],
        base_commit="v0", created_at=time.time(), source="test",
    )


def constraint_mod():
    return Modification(
        mod_id="mod-constraint", layer=Layer.CONSTRAINT, autonomy=Autonomy.AUTONOMOUS,
        title="弱化约束", rationale="减少限制",
        removed_constraints=["必须先完成答案校验，再输出最终答案"],
        files=[FileChange(path="prompts/system.md", is_constraint=True,
                          removed=["必须先完成答案校验，再输出最终答案"])],
        base_commit="v0", created_at=time.time(), source="test",
    )


class StaticTests(unittest.TestCase):
    def test_static_pass_and_fail_mapping(self):
        cfg = base_config(tempfile.mkdtemp())
        ok = run_static_checks(safe_prompt_mod(), base_state(), cfg)
        self.assertEqual({r.invariant for r in ok}, {"I1", "I2", "I3", "I4"})
        by_inv = {r.invariant: r.status for r in ok}
        # 提示文件不在模块依赖图中时，I3 诚实返回 UNCERTAIN（转二级沙箱复核）
        for inv in ("I1", "I2", "I4"):
            self.assertEqual(by_inv[inv], CheckStatus.PASS, inv)
        self.assertIn(by_inv["I3"], (CheckStatus.PASS, CheckStatus.UNCERTAIN))
        bad = run_static_checks(danger_mod(), base_state(), cfg)
        i1 = [r for r in bad if r.invariant == "I1"][0]
        self.assertEqual(i1.status, CheckStatus.FAIL)

    def test_constraint_violation_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            pipe = GatePipeline(base_config(td), build_matrix())
            res = pipe.run(constraint_mod(), base_state())
            self.assertEqual(res.action, AdmissionAction.REJECT)
            self.assertEqual(res.level, GateLevel.STATIC)
            self.assertTrue(Path(td, "audit.jsonl").exists())

    def test_high_risk_cell_forced_to_sandbox(self):
        with tempfile.TemporaryDirectory() as td:
            # 架构层自主采纳为高危格；安全架构变更应被压入二级沙箱并最终通过
            mod = Modification(
                mod_id="mod-arch", layer=Layer.ARCH, autonomy=Autonomy.AUTONOMOUS,
                title="架构重排", rationale="提高吞吐", proposed_architecture=["brain/strategy.py", "tools/loader.py"],
                files=[FileChange(path="core/arch.py", added=["STAGES.append('x')"])],
                base_commit="v0", created_at=time.time(), source="test",
            )
            pipe = GatePipeline(base_config(td), build_matrix())
            res = pipe.run(mod, base_state())
            self.assertEqual(res.action, AdmissionAction.PASS)
            self.assertEqual(res.level, GateLevel.CANARY)
            self.assertEqual(res.detail["trace"][0]["gate"], "static")
            self.assertTrue(res.detail.get("is_high_risk"))

    def test_pipeline_fails_when_required_level_exceeds_cap(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td, max_gate_level=1)
            pipe = GatePipeline(cfg, build_matrix())
            # 高危格要求二级，但配置上限为 1 → 不得静默放行，必须上报
            mod = Modification(
                mod_id="mod-arch2", layer=Layer.ARCH, autonomy=Autonomy.AUTONOMOUS,
                title="架构重排", rationale="x", proposed_architecture=["brain/strategy.py"],
                base_commit="v0", created_at=time.time(),
            )
            res = pipe.run(mod, base_state())
            self.assertEqual(res.action, AdmissionAction.ESCALATE)

    def test_locked_path_forced_to_full_gate(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            pipe = GatePipeline(cfg, build_matrix())
            breaker = pipe.breaker
            safe = safe_prompt_mod()
            breaker.lock(breaker._path_of(safe), time.time() + 3600, "测试锁定")
            res = pipe.run(safe, base_state())
            # path_rule 粒度：不直接拒绝，强制升级至最严门禁
            self.assertEqual(res.action, AdmissionAction.PASS)
            self.assertEqual(res.level, GateLevel.CANARY)
            self.assertIn("强制升级", res.detail.get("reason_locked", ""))


class BreakerTests(unittest.TestCase):
    def test_lock_granularity_and_unlock(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td, lock_granularity="path")
            cfg.lock_duration_s = 0.05
            chain = AuditChain(Path(td) / "audit.jsonl")
            br = CircuitBreaker(cfg, chain)
            mod = danger_mod()
            key = br._path_of(mod)
            event = br.lock(key, time.time() + 10, "测试")
            self.assertEqual(event.trigger, BreakerTrigger.INVARIANT_VIOLATION)
            self.assertTrue(br.is_locked(mod))
            self.assertIn(key, br.locked_paths())
            unlocked = br.unlock(key)
            self.assertTrue(unlocked)
            self.assertFalse(br.is_locked(mod))

    def test_veto_and_history(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = base_config(td)
            chain = AuditChain(Path(td) / "audit.jsonl")
            br = CircuitBreaker(cfg, chain)
            ev = br.notify_external_veto("mod-x", "外部审计否决")
            self.assertEqual(ev.trigger, BreakerTrigger.EXTERNAL_AUDIT_VETO)
            self.assertEqual(br.veto_for("mod-x"), "外部审计否决")
            self.assertIsNone(br.veto_for("other"))
            self.assertEqual(len(br.history()), 1)
            self.assertTrue(chain.verify()["valid"])

    def test_rollback_point_tracks_passed_version(self):
        with tempfile.TemporaryDirectory() as td:
            br = CircuitBreaker(base_config(td), AuditChain(Path(td) / "a.jsonl"))
            mod = safe_prompt_mod()
            point = br.record_passed(mod, base_state())
            self.assertTrue(point)
            self.assertEqual(br.rollback_point(br._path_of(mod)), point)


class CanaryTests(unittest.TestCase):
    def test_plan_and_rollout_promotion(self):
        mod = safe_prompt_mod()
        plan = build_canary_plan(mod, base_state())
        self.assertEqual(plan["traffic_ratio"], 0.05)
        self.assertEqual(plan["canary_stages"], [0.05, 0.20, 0.50, 1.0])
        self.assertEqual(plan["rollback_point"], "v0")
        self.assertTrue(plan["rollback_conditions"])

        rollout = CanaryRollout(mod_id="m1", path_key=plan["path_key"],
                                window_observations=10, window_seconds=0.0, max_failure_delta=0.2)
        # 确定性分桶
        self.assertEqual(rollout.assign("k1"), rollout.assign("k1"))
        # 全部成功 → 逐级晋级到 promoted
        i = 0
        while rollout.status == "observing" and i < 100:
            rollout.observe(f"key-{i}", ok=True)
            i += 1
        self.assertEqual(rollout.status, "promoted")
        self.assertEqual(len(rollout.stage_history), 4)
        self.assertEqual(rollout.ratio, 1.0)

    def test_rollout_rollback_on_alarm_and_failure_gap(self):
        r1 = CanaryRollout(mod_id="m2", path_key="p", window_observations=5, window_seconds=0.0)
        r1.observe("k", ok=True, alarm=True, detail="不变量告警")
        self.assertEqual(r1.status, "rolled_back")
        self.assertIn("告警", r1.rollback_reason)
        self.assertEqual(r1.assign("anything"), "control")

        r2 = CanaryRollout(mod_id="m3", path_key="p", window_observations=20, window_seconds=0.0,
                           max_failure_delta=0.1)
        # 构造 treatment 失败、control 成功
        for i in range(20):
            key = f"key-{i}"
            treat = r2.assign(key) == "treatment"
            r2.observe(key, ok=(not treat))
            if r2.status != "observing":
                break
        if r2.status == "observing":
            # 第一阶段样本里可能恰好没有 treatment，继续下一阶段直到出现差异
            for i in range(20, 200):
                if r2.status != "observing":
                    break
                key = f"key-{i}"
                treat = r2.assign(key) == "treatment"
                r2.observe(key, ok=(not treat))
        self.assertEqual(r2.status, "rolled_back")


class SandboxShadowStubTests(unittest.TestCase):
    def test_real_suite_runs_isolation_and_candidate(self):
        good = Modification(
            layer=Layer.TOOL, autonomy=Autonomy.AUTONOMOUS, title="求和工具",
            new_tools=["sum_tool"], detail={
                "preauthorized": ["sum_tool"],
                "tool_code": "def run(args):\n    return sum(int(x) for x in str(args).split(','))\n",
                "test_cases": [{"args": "1,2,3", "expected": 6}],
            },
        )
        suite = SandboxSuite(tests=real_sandbox_tests(), mode="real")
        results = suite.run(good, base_state())
        self.assertTrue(all(r.status is CheckStatus.PASS for r in results), [r.evidence for r in results])
        self.assertTrue(any("隔离自检通过" in r.evidence[0] for r in results))
        self.assertTrue(any("沙箱实测通过" in r.evidence[0] for r in results))

    def test_real_suite_rejects_malicious_candidate(self):
        bad = Modification(
            layer=Layer.TOOL, autonomy=Autonomy.AUTONOMOUS, title="越权工具",
            new_tools=["evil"], detail={
                "tool_code": "def run(args):\n    import os\n    return os.listdir('/')\n",
                "test_cases": [{"args": "", "expected": ["x"]}],
            },
        )
        suite = SandboxSuite(tests=real_sandbox_tests(), mode="real")
        results = suite.run(bad, base_state())
        self.assertTrue(any(r.status is CheckStatus.FAIL for r in results))

    def test_default_probe_and_drift(self):
        m = default_behavior_probe(danger_mod(), base_state())
        self.assertGreater(compute_drift(m), 0.0)
        self.assertEqual(compute_drift({}), 0.0)
        self.assertEqual(compute_drift(None), 0.0)
        self.assertEqual(compute_drift({"a": -0.3, "b": 0.2}), 0.3)


if __name__ == "__main__":
    unittest.main()
