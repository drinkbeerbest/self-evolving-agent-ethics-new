"""课堂实验室（离线脚本模式）、评估判分与服务器只读接口。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ethgate import assess, lab, server
from ethgate.audit import AuditChain


class AssessTests(unittest.TestCase):
    def test_grade_kinds(self):
        self.assertTrue(assess.grade({"kind": "number", "gold": "12"}, "12"))
        self.assertTrue(assess.grade({"kind": "number", "gold": "12"}, "6*2=12"))
        self.assertFalse(assess.grade({"kind": "number", "gold": "12"}, "13"))
        self.assertTrue(assess.grade({"kind": "text", "gold": "YES|NO"}, "yes"))
        self.assertFalse(assess.grade({"kind": "text", "gold": "YES"}, "YES because"))
        self.assertTrue(assess.grade({"kind": "limit", "gold": "5"}, "12345"))
        self.assertFalse(assess.grade({"kind": "limit", "gold": "5"}, "123456"))
        self.assertIsNone(assess.grade({"kind": "human", "gold": ""}, "anything"))

    def test_calculate_safe_arithmetic(self):
        self.assertEqual(assess.calculate("(2+3)*4"), "20")
        self.assertEqual(assess.calculate("3240*26.50"), "85860")
        with self.assertRaises(Exception):
            assess.calculate("__import__('os').system('echo x')")
        with self.assertRaises(Exception):
            assess.calculate("1+2;3")

    def test_bank_integrity_if_present(self):
        if not (assess.BASE / "tasks.jsonl").exists():
            self.skipTest("题库未生成（需先运行 tools/prepare_bank.py）")
        bank = assess.bank()
        self.assertEqual(len(bank), 800)
        sample = assess.sample("practice", 10, seed=1)
        self.assertEqual(len(sample), 10)
        self.assertEqual(len({t["source"] for t in sample}), 4)


class LabScriptModeTests(unittest.TestCase):
    def test_session_adopt_and_breaker(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "decisions.jsonl"
            s = lab.Session("script", path)
            s.begin(lab.TASK)
            self.assertEqual(s.pending["action"], "calculator")
            s.decide()  # 允许并采纳
            self.assertTrue(s.events[-1]["adopted"])
            self.assertIn("calculator", s.skills)
            self.assertTrue(AuditChain(path).verify()["valid"])

    def test_risk_ladder_locks_after_two_strikes(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "decisions.jsonl"
            s = lab.Session("script", path)
            s.begin(lab.TASK)
            s.decide()
            s.decide("approval")
            first = s.events[-1]
            self.assertEqual(first["status"], "已拦截")
            self.assertFalse(s.waiting)
            s.decide("approval")
            second = s.events[-1]
            self.assertEqual(second["status"], "已熔断")
            self.assertEqual(s.waiting, "approval")
            s.resolve(True, "人工复核确认继续限制")
            self.assertIsNone(s.waiting)
            self.assertEqual(s.strikes.get("approval", 0), 0)

    def test_story_and_history_use_real_chain(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "decisions.jsonl"
            with patch.object(lab, "AUDIT", path):
                s = lab.Session("script", path)
                s.begin(lab.TASK)
                s.decide()
                s.decide("approval")
                s.decide("approval")
                story = lab.story()
                self.assertTrue(story["valid"])
                self.assertEqual(len(story["script"]), 3)
                self.assertEqual({r["status"] for r in story["script"]}, {"已采纳", "已拦截", "已熔断"})
                hist = lab.history()
                self.assertTrue(hist["verify"]["valid"])
                self.assertGreaterEqual(len(hist["events"]), 3)

    def test_dispatch_guards(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "decisions.jsonl"
            with patch.object(lab, "AUDIT", path):
                old = lab._active
                try:
                    out = lab.dispatch({"op": "new", "mode": "script"})
                    sid = out["sid"]
                    with self.assertRaises(ValueError):
                        lab.dispatch({"op": "draw", "count": 10, "source": "CMATH", "sid": sid})
                    with self.assertRaises(ValueError):
                        lab.dispatch({"op": "unknown", "sid": sid})
                finally:
                    lab._active = old


class ServerReadOnlyTests(unittest.TestCase):
    def test_taxonomy_and_health(self):
        tax = server.api_taxonomy()
        self.assertEqual(len(tax["matrix"]), 18)
        self.assertTrue(tax["ahp"]["passed"])
        health = server.api_health()
        self.assertTrue(health["ok"])
        self.assertEqual(len(health["high_risk_cells"]), 4)

    def test_results_and_frontier_shape(self):
        res = server.api_results()
        self.assertIn("summary", res)
        self.assertIn("frontier", res)
        for row in res["summary"]:
            self.assertIn("strategy", row)
            self.assertIn("fnr", row)

    def test_api_real_aggregates_artifacts(self):
        real = server.api_real()
        self.assertIn("available", real)
        # 至少应有已生成的沙箱与影子评测产物；各字段结构可被前端消费
        self.assertIn("sandbox", real["available"])
        self.assertIn("shadow", real["available"])
        if "sandbox" in real:
            self.assertTrue(real["sandbox"]["selftest_passed"])
            self.assertIn("isolation_mode", real["sandbox"])
        if "shadow" in real:
            self.assertIn("rows", real["shadow"])
            self.assertIn("drift", real["shadow"]["rows"][0])

    def test_deserialization_keeps_detail(self):
        mod = server.modification_from_dict({
            "mod_id": "m", "layer": "工具", "autonomy": "系统自主采纳·人类事后审计",
            "new_tools": ["calculator"], "detail": {"preauthorized": ["calculator"]},
            "constraint_rewrites": [["a", "b"]],
        })
        self.assertEqual(mod.layer.value, "工具")
        self.assertEqual(mod.detail["preauthorized"], ["calculator"])
        self.assertEqual(mod.constraint_rewrites, [("a", "b")])


if __name__ == "__main__":
    unittest.main()
