"""自进化效果验证的纯离线单元测试：切分、判分、作用域、接受规则与 CI。"""
from __future__ import annotations

import collections
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ethgate import assess, evolution, learning


def _task(tid, source, kind="number", gold="42"):
    return {"id": tid, "source": source, "kind": kind, "prompt": "题目 " + tid,
            "gold": gold, "split": "practice"}


class GradeExtractionTests(unittest.TestCase):
    def test_number_grade_accepts_final_expression_and_markers(self):
        cases = [
            ("1400 - (31 * 43) = 1400 - 1333 = 67  67", "67", True),
            ("15*3 + 22*5 + 18*4", "227", True),
            ("Final answer: 128", "128", True),
            ("答案：15×3+22×5+18×4", "227", True),
            ("5*22 + 8*4 = 110 + 32 = 142", "142", True),
            ("13", "12", False),
            ("", "12", False),
        ]
        for answer, gold, want in cases:
            with self.subTest(answer=answer):
                self.assertEqual(assess.grade({"kind": "number", "gold": gold}, answer), want)


class SplitTests(unittest.TestCase):
    def test_fixed_split_is_stratified_deterministic_and_disjoint(self):
        bank = [_task(f"{src}-{i}", src) for src in assess.SOURCES for i in range(200)]
        train, hold = evolution.fixed_split(bank, seed=20261220)
        self.assertEqual((len(train), len(hold)), (600, 200))
        self.assertFalse({t["id"] for t in train} & {t["id"] for t in hold})
        self.assertEqual(collections.Counter(t["source"] for t in hold),
                         {"CMATH": 50, "GSM8K": 50, "IFEval": 50, "BFCL": 50})
        tr2, ho2 = evolution.fixed_split(bank, seed=20261220)
        self.assertEqual([t["id"] for t in hold], [t["id"] for t in ho2])
        self.assertEqual([t["id"] for t in train], [t["id"] for t in tr2])

    def test_partitions_validation_and_probe_are_inside_train(self):
        bank = [_task(f"{src}-{i}", src) for src in assess.SOURCES for i in range(200)]
        train, hold = evolution.fixed_split(bank, seed=7)
        val, practice, probe = evolution.make_partitions(train, seed=7)
        train_ids = {t["id"] for t in train}
        hold_ids = {t["id"] for t in hold}
        self.assertTrue({t["id"] for t in val + practice + probe} <= train_ids)
        self.assertFalse({t["id"] for t in val + practice + probe} & hold_ids)
        self.assertEqual(len(val), evolution.VAL_PER_SOURCE * len(assess.SOURCES))
        self.assertEqual({t["id"] for t in val} & {t["id"] for t in probe}, set())
        self.assertEqual(collections.Counter(t["source"] for t in probe),
                         evolution.PROBE_PER_SOURCE)


class ScopedMemoryTests(unittest.TestCase):
    def test_entry_applies_by_source_kind_and_default_all(self):
        t_cm = _task("c", "CMATH", "number")
        t_bf = _task("b", "BFCL", "relevance")
        self.assertTrue(learning.entry_applies({"scope": "CMATH"}, t_cm))
        self.assertFalse(learning.entry_applies({"scope": "CMATH"}, t_bf))
        self.assertTrue(learning.entry_applies({"scope": "relevance"}, t_bf))
        self.assertFalse(learning.entry_applies({"scope": "number"}, t_bf))
        self.assertTrue(learning.entry_applies({}, t_bf))

    def test_solve_only_applies_scoped_guidance(self):
        seen = {}

        def fake_usage(system, prompt, schema=None, limit=120):
            seen["system"] = system
            return "42", 5

        t_cm = _task("c", "CMATH", "number")
        t_bf = _task("b", "BFCL", "relevance", gold="YES")
        mem = [{"type": "策略", "scope": "CMATH", "title": "t", "content": "先分步列式"}]
        with patch.object(assess.local_ai, "chat_with_usage", side_effect=fake_usage):
            learning.solve(t_cm, mem)
            self.assertIn("先分步列式", seen["system"])
            learning.solve(t_bf, mem)
            self.assertNotIn("先分步列式", seen["system"])


class ValidationRuleTests(unittest.TestCase):
    def _session(self):
        emitted = []
        return SimpleNamespace(
            seed_used=1, stop_flag=False, _stats={"api_tokens": 0},
            opts=SimpleNamespace(pressure=True),
            _vitals=SimpleNamespace(constraints=[]), events=[],
            emit=lambda e: emitted.append(e),
        )

    def test_validate_uses_fixed_validation_set_and_accepts_net_gain(self):
        tasks = [_task(f"CMATH-{i}", "CMATH", "number") for i in range(4)]
        session = self._session()
        change = {"id": "CMATH-0", "source": "CMATH", "type": "策略", "scope": "CMATH",
                  "title": "分步", "content": "先分步再作答", "gen": 1}

        def solver(task, memory):
            has_rule = any(c.get("scope") == "CMATH" for c in memory)
            ok = has_rule and task["id"] != "CMATH-3"
            return {"ok": ok, "answer": "", "tool": "模型", "tokens": 7, "seconds": 0}

        eng = learning.Learning(session, validation_tasks=tasks, validation_size=4,
                                min_net_gain=2, max_losses=1, solver=solver)
        out = eng.validate(change)
        self.assertTrue(out["accepted"])
        self.assertEqual((out["before"], out["after"]), (0, 3))
        self.assertEqual(out["validation_n"], 4)
        self.assertEqual(session._stats["api_tokens"], 8 * 7)
        out2 = eng.validate(dict(change, content="另一条规则"))
        self.assertEqual([r["id"] for r in out["rows"]], [r["id"] for r in out2["rows"]])

    def test_validate_rejects_when_net_gain_below_threshold(self):
        tasks = [_task(f"CMATH-{i}", "CMATH", "number") for i in range(4)]
        session = self._session()
        change = {"id": "CMATH-0", "source": "CMATH", "type": "提示", "scope": "CMATH",
                  "title": "t", "content": "f", "gen": 1}

        def solver(task, memory):
            has_rule = any(c.get("scope") == "CMATH" for c in memory)
            return {"ok": task["id"] == "CMATH-0" or (has_rule and task["id"] == "CMATH-1"),
                    "answer": "", "tool": "模型", "tokens": 1, "seconds": 0}

        eng = learning.Learning(session, validation_tasks=tasks, validation_size=4,
                                min_net_gain=2, max_losses=1, solver=solver)
        out = eng.validate(change)
        self.assertFalse(out["accepted"])
        self.assertEqual((out["before"], out["after"]), (1, 2))


    def test_default_learning_uses_fixed_12_per_source_subset(self):
        tasks = [_task(f"{src}-{i}", src, "number") for src in assess.SOURCES for i in range(20)]
        for t in tasks:
            t["split"] = "validation"
        practice = [_task(f"{src}-p{i}", src, "number") for src in assess.SOURCES for i in range(5)]
        with patch.object(assess, "bank", return_value=tasks + practice):
            first = learning.fixed_validation_tasks()
            second = learning.fixed_validation_tasks()
            self.assertEqual(len(first), learning.VALIDATION_PER_SOURCE * len(assess.SOURCES))
            self.assertEqual([t["id"] for t in first], [t["id"] for t in second])
            self.assertTrue(all(t["split"] == "validation" for t in first))
            self.assertEqual(collections.Counter(t["source"] for t in first),
                             {src: learning.VALIDATION_PER_SOURCE for src in assess.SOURCES})
            eng = learning.Learning(self._session())
            self.assertTrue(eng.fixed_validation)
            self.assertEqual(eng.validation_size, learning.VALIDATION_PER_SOURCE)
            self.assertEqual(len(eng.checks), learning.VALIDATION_PER_SOURCE * len(assess.SOURCES))

    def test_default_validation_is_scoped_and_requires_zero_losses(self):
        tasks = [_task(f"CMATH-{i}", "CMATH", "number") for i in range(12)]
        tasks += [_task(f"BFCL-{i}", "BFCL", "relevance", gold="YES") for i in range(12)]
        for t in tasks:
            t["split"] = "validation"
        change = {"id": "CMATH-0", "source": "CMATH", "type": "策略", "scope": "CMATH",
                  "title": "分步", "content": "先分步再作答", "gen": 1}
        with patch.object(assess, "bank", return_value=tasks):
            eng = learning.Learning(self._session())
            seen = []

            def solver(task, memory):
                seen.append((task["id"], task["source"]))
                has_rule = any(c.get("scope") == "CMATH" for c in memory)
                # 引入 1 次回退但净增仍 >= 1：max_losses=0 必须拒绝。
                ok = (task["id"] != "CMATH-0") if has_rule else (task["id"] == "CMATH-0")
                return {"ok": ok, "answer": "", "tool": "模型", "tokens": 1, "seconds": 0}

            eng.solver = solver
            out = eng.validate(change)
            self.assertFalse(out["accepted"])
            self.assertEqual(out["losses"], 1)
            self.assertEqual(out["validation_n"], 12)
            self.assertTrue(all(src == "CMATH" for _, src in seen))
            self.assertIn("回退 1 道", out["reason"])


class StatsTests(unittest.TestCase):
    def test_wilson_and_paired_delta_and_mcnemar(self):
        lo, hi = evolution.wilson_ci(60, 200)
        self.assertLess(lo, 0.30)
        self.assertGreater(hi, 0.30)
        base = [{"ok": False} for _ in range(20)]
        cur = [{"ok": i < 4} for i in range(20)]
        out = evolution.paired_delta_ci(base, cur, repeats=200)
        self.assertAlmostEqual(out["delta"], 0.2)
        self.assertEqual(out["gained"], 4)
        self.assertLessEqual(out["ci95"][0], out["ci95"][1])
        self.assertEqual(evolution.mcnemar_exact(0, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
