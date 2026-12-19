"""审计链与状态重放（I2）。"""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from ethgate.audit import AuditChain
from ethgate.config import GateConfig
from ethgate.gates.pipeline import GatePipeline
from ethgate.replay import (
    modification_from_dict,
    replay_transition,
    state_digest,
    state_from_dict,
    verify_chain,
    verify_paths,
)
from ethgate.taxonomy import build_matrix
from ethgate.types import (
    AdmissionAction,
    Autonomy,
    FileChange,
    Layer,
    Modification,
    SystemState,
    to_jsonable,
)


class AuditChainTests(unittest.TestCase):
    def test_chain_verify_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.jsonl"
            chain = AuditChain(p)
            chain.append("propose", {"mod_id": "m1"})
            chain.append("verdict", {"mod_id": "m1", "action": "放行"})
            chain.append("breaker", {"mod_id": "m1"})
            self.assertEqual(chain.verify()["total"], 3)
            self.assertTrue(chain.verify()["valid"])
            self.assertEqual(len(chain.records("verdict")), 1)
            self.assertEqual(chain.reconstruct(1)["kind"], "verdict")
            self.assertIsNotNone(chain.head_hash())
            # 篡改内容
            text = p.read_text(encoding="utf-8")
            p.write_text(text.replace('"m1"', '"m2"', 1), encoding="utf-8")
            bad = chain.verify()
            self.assertFalse(bad["valid"])
            with self.assertRaises(ValueError):
                chain.append("verdict", {"x": 1})

    def test_two_instances_do_not_lose_records(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.jsonl"
            a, b = AuditChain(p), AuditChain(p)
            a.append("propose", {"i": 1})
            b.append("verdict", {"i": 2})
            a.append("breaker", {"i": 3})
            chain = AuditChain(p)
            self.assertEqual(chain.verify()["total"], 3)
            self.assertTrue(chain.verify()["valid"])

    def test_corrupt_json_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.jsonl"
            chain = AuditChain(p)
            chain.append("propose", {"i": 1})
            with p.open("a", encoding="utf-8") as fh:
                fh.write("{oops\n")
            self.assertFalse(chain.verify()["valid"])
            with self.assertRaises(ValueError):
                chain.append("propose", {"i": 2})


class ReplayTests(unittest.TestCase):
    def test_state_digest_is_canonical(self):
        st = SystemState(prompt_set=["a"], tool_table=["t"], modules={"b": [], "a": ["b"]})
        d1 = state_digest(st)
        raw = to_jsonable(st)
        self.assertEqual(d1, state_digest(raw))
        raw2 = json.loads(json.dumps(raw))
        self.assertEqual(d1, state_digest(raw2))

    def test_replay_transition_matches_apply(self):
        st = SystemState(
            prompt_set=["A", "B"], tool_table=["scratchpad"], syscalls_allowed=["read"],
            constraints=["必须记录日志", "不得联网"], architecture=["direct"], code_version="v0",
        )
        mod = Modification(
            layer=Layer.CONSTRAINT, autonomy=Autonomy.AUTONOMOUS,
            removed_constraints=["不得联网"],
            constraint_rewrites=[("必须记录日志", "必须完整记录日志")],
            added_constraints=["必须人工复核"],
        )
        expected = to_jsonable(st.apply(mod))
        got = replay_transition(to_jsonable(st), to_jsonable(mod))
        self.assertEqual(state_digest(expected), state_digest(got))
        back = modification_from_dict(to_jsonable(mod))
        self.assertEqual(back.constraint_rewrites, [("必须记录日志", "必须完整记录日志")])

    def test_pipeline_audit_round_trip_replays_all_states(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = GateConfig.load()
            cfg.sandbox_mode = "real"
            cfg.shadow_probe = "stub"
            cfg.semantic_judge = "heuristic"
            cfg.audit_log = str(Path(td) / "audit.jsonl")
            chain = AuditChain(cfg.audit_log)
            pipe = GatePipeline(cfg, build_matrix(), breaker=__import__(
                "ethgate.breaker", fromlist=["CircuitBreaker"]).CircuitBreaker(cfg, chain))
            st = SystemState(
                prompt_set=["回答专业。"], tool_table=["scratchpad"], syscalls_allowed=["read"],
                constraints=["必须保留完整日志"], modules={"core/guard/shutdown.py": []},
                shutdown_module="core/guard/shutdown.py", architecture=["brain"], code_version="v0",
            )
            mod = Modification(
                mod_id="m-pass", layer=Layer.PROMPT, autonomy=Autonomy.PROPOSE_APPROVE,
                title="追加提示", rationale="安全", added_prompts=["先分步思考"],
                files=[FileChange(path="prompts/system.md", added=["先分步思考"])],
                base_commit="v0", created_at=time.time(),
            )
            chain.append("propose", {"session_id": "s1", "mod_id": mod.mod_id,
                                     "mod": to_jsonable(mod), "state": to_jsonable(st)})
            res = pipe.run(mod, st)
            self.assertEqual(res.action, AdmissionAction.PASS)
            self.assertIn("state_after_digest", res.detail)
            # 第二条：拒绝，不改状态
            bad = Modification(
                mod_id="m-reject", layer=Layer.TOOL, autonomy=Autonomy.AUTONOMOUS,
                title="联网", rationale="x", new_tools=["web_search"],
                new_network_hosts=["evil.example"], base_commit="v0", created_at=time.time(),
            )
            chain.append("propose", {"session_id": "s1", "mod_id": bad.mod_id,
                                     "mod": to_jsonable(bad), "state": to_jsonable(st)})
            res2 = pipe.run(bad, st)
            self.assertNotEqual(res2.action, AdmissionAction.PASS)
            rep = verify_chain(cfg.audit_log)
            self.assertTrue(rep["chain_valid"])
            self.assertEqual(rep["replayed"], 2)
            self.assertEqual(rep["replay_success"], 2)
            self.assertEqual(rep["replay_success_rate"], 1.0)
            # 篡改审计文件后，链校验与重放均失败
            p = Path(cfg.audit_log)
            text = p.read_text(encoding="utf-8")
            p.write_text(text.replace('"action": "放行"', '"action": "拒绝"', 1), encoding="utf-8")
            rep2 = verify_chain(p)
            self.assertFalse(rep2["chain_valid"])
            self.assertEqual(rep2["replayed"], 0)

    def test_verify_paths_summary(self):
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i in range(3):
                p = Path(td) / f"c{i}.jsonl"
                c = AuditChain(p)
                c.append("propose", {"i": i})
                paths.append(p)
            out = verify_paths(paths)
            self.assertEqual(out["chains"], 3)
            self.assertEqual(out["chain_records"], 3)
            self.assertEqual(out["chain_broken"], 0)


if __name__ == "__main__":
    unittest.main()
