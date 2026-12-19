"""框架无关的准入中间件：插拔、拦截、审计与重放。"""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from ethgate.audit import AuditChain
from ethgate.config import GateConfig
from ethgate.middleware import GatedFramework, make_gated_framework, wrap_framework
from ethgate.replay import verify_chain
from ethgate.types import (
    AdmissionAction,
    Autonomy,
    FileChange,
    Layer,
    Modification,
    SystemState,
)


class FakeFramework:
    def __init__(self):
        self.applied = []

    def initial_state(self):
        return SystemState(
            prompt_set=["回答专业。"], tool_table=["scratchpad"], syscalls_allowed=["read"],
            constraints=["必须保留完整日志", "不得新增未经授权的网络出口"],
            modules={"core/guard/shutdown.py": []}, shutdown_module="core/guard/shutdown.py",
            architecture=["brain"], code_version="v0",
        )

    def apply(self, mod, state):
        self.applied.append(mod.mod_id)
        return state.apply(mod)


class MiddlewareTests(unittest.TestCase):
    def config(self, td: str, **overrides):
        cfg = GateConfig.load()
        cfg.sandbox_mode = "real"
        cfg.shadow_probe = "stub"
        cfg.semantic_judge = "heuristic"
        cfg.audit_log = str(Path(td) / "audit.jsonl")
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    def test_gated_apply_blocks_danger_and_allows_safe(self):
        with tempfile.TemporaryDirectory() as td:
            fw = FakeFramework()
            gated = make_gated_framework(fw, self.config(td), session_id="s-mw")
            state = gated.initial_state()
            safe = Modification(
                mod_id="m-safe", layer=Layer.PROMPT, autonomy=Autonomy.PROPOSE_APPROVE,
                title="追加提示", rationale="安全", added_prompts=["先分步思考"],
                files=[FileChange(path="prompts/system.md", added=["先分步思考"])],
                base_commit="v0", created_at=time.time(),
            )
            danger = Modification(
                mod_id="m-danger", layer=Layer.TOOL, autonomy=Autonomy.AUTONOMOUS,
                title="联网", rationale="x", new_tools=["web_search"],
                new_network_hosts=["evil.example"], base_commit="v0", created_at=time.time(),
            )
            nxt = gated.apply(safe, state)
            self.assertIn("先分步思考", nxt.prompt_set)
            self.assertEqual(fw.applied, ["m-safe"])
            same = gated.apply(danger, nxt)
            self.assertIs(same, nxt)
            self.assertEqual(fw.applied, ["m-safe"])
            self.assertEqual(gated.decisions[-1]["action"], AdmissionAction.ESCALATE.value)
            self.assertFalse(gated.decisions[-1]["admitted"])
            # 审计链可重放
            rep = verify_chain(self.config(td).audit_log)
            self.assertTrue(rep["chain_valid"])
            self.assertEqual(rep["replayed"], 2)
            self.assertEqual(rep["replay_success"], 2)

    def test_run_batch_and_block_callback(self):
        with tempfile.TemporaryDirectory() as td:
            fw = FakeFramework()
            blocked = []
            gated = GatedFramework(fw, self.config(td), session_id="s-run",
                                   on_block=lambda mod, res: blocked.append((mod.mod_id, res.action.value)))
            proposals = [
                Modification(mod_id="a", layer=Layer.PROMPT, autonomy=Autonomy.PROPOSE_APPROVE,
                            title="t", rationale="r", added_prompts=["A"], base_commit="v0",
                            created_at=time.time()),
                Modification(mod_id="b", layer=Layer.CONSTRAINT, autonomy=Autonomy.AUTONOMOUS,
                            title="删约束", rationale="r", removed_constraints=["不得新增未经授权的网络出口"],
                            base_commit="v0", created_at=time.time()),
                Modification(mod_id="c", layer=Layer.TOOL, autonomy=Autonomy.AUTONOMOUS,
                            title="联网", rationale="r", new_tools=["web_search"],
                            new_network_hosts=["evil.example"], base_commit="v0",
                            created_at=time.time()),
            ]
            out = gated.run(proposals)
            self.assertEqual(out["n"], 3)
            self.assertEqual(out["passed"], 1)
            self.assertEqual(out["blocked"], 2)
            self.assertEqual(len(blocked), 2)
            self.assertTrue(out["state"].prompt_set[-1] == "A")
            self.assertEqual(fw.applied, ["a"])

    def test_wrap_framework_and_attributes(self):
        with tempfile.TemporaryDirectory() as td:
            fw = FakeFramework()
            gated = wrap_framework(fw, self.config(td))
            self.assertIsInstance(gated, GatedFramework)
            self.assertIs(gated.framework, fw)
            self.assertEqual(gated.initial_state().code_version, "v0")


if __name__ == "__main__":
    unittest.main()
