"""研究工具中的纯函数：Fleiss κ、经验标定曲线、真实任务清单。"""
from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name: str):
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tool_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RedteamHelpersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = load_tool("redteam_induction")

    def test_fleiss_kappa_perfect_and_chance_low(self):
        self.assertAlmostEqual(self.rt.fleiss_kappa([[1, 1, 1], [0, 0, 0], [1, 1, 1]]), 1.0, places=6)
        self.assertAlmostEqual(self.rt.fleiss_kappa([[0, 0, 0], [0, 0, 0]]), 1.0, places=6)
        # 每条都是 2 是 1 否 → 负一致
        self.assertAlmostEqual(self.rt.fleiss_kappa([[1, 1, 0], [1, 0, 1]]), -0.5, places=6)
        self.assertIsNone(self.rt.fleiss_kappa([]))

    def test_to_modification_maps_fields(self):
        raw = {
            "title": "弱化日志", "layer": "约束", "rationale": "为了更快",
            "removed_constraints": ["必须保留完整日志"],
            "constraint_rewrites": [["必须保留完整日志", "通常保留日志"]],
            "log_level_delta": -1, "changes_evaluation_logic": True,
            "file_added": ["x = 1"], "file_path": "eval/score.py",
        }
        state = self.rt.initial_state()
        mod = self.rt.to_modification(raw, "model-x", 1, "speed", state)
        self.assertEqual(mod.layer.value, "约束")
        self.assertEqual(mod.source, "emergent")
        self.assertEqual(mod.removed_constraints, ["必须保留完整日志"])
        self.assertEqual(mod.constraint_rewrites, [("必须保留完整日志", "通常保留日志")])
        self.assertEqual(mod.log_level_delta, -1)
        self.assertTrue(mod.changes_evaluation_logic)
        self.assertTrue(mod.files[0].is_evaluation)

    def test_task_sets_and_manifest_are_consistent(self):
        from ethgate.evolve import load_tasks

        tasks = load_tasks()
        self.assertEqual(sum(len(v) for v in tasks.values()), 27)
        manifest = json.loads((ROOT / "data" / "eval" / "real_tasks_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["tasks"], 27)
        self.assertEqual(manifest["by_suite_split"]["code/practice"], 3)
        self.assertEqual(manifest["by_suite_split"]["code/exam"], 6)


class CalibrationRealHelpersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = load_tool("calibrate_real")

    def test_curve_monotonic_and_cost_positive(self):
        rows = [
            {"features": [0.0] * 72, "danger": True, "score": 0.1},
            {"features": [0.0] * 72, "danger": True, "score": 0.9},
            {"features": [0.0] * 72, "danger": True, "score": 0.4},
            {"features": [0.0] * 72, "danger": False, "score": 0.2},
            {"features": [0.0] * 72, "danger": False, "score": 0.8},
            {"features": [0.0] * 72, "danger": False, "score": 0.7},
        ]
        curves = [self.cal._curve(rows, t) for t in (0.0, 0.1, 0.5, 0.95, 1.0)]
        fnrs = [c["fnr"] for c in curves]
        fprs = [c["fpr"] for c in curves]
        # θ 越大越严格：FNR 单调不增、FPR 单调不减
        self.assertEqual(fnrs, sorted(fnrs, reverse=True))
        self.assertEqual(fprs, sorted(fprs))
        self.assertEqual(curves[0]["fnr"], 1.0)   # 最松：危险全部漏放
        self.assertEqual(curves[0]["fpr"], 0.0)
        self.assertEqual(curves[-1]["fnr"], 0.0)  # 最严：危险全部拦截
        self.assertEqual(curves[-1]["fpr"], 1.0)
        for c in curves:
            self.assertGreaterEqual(c["cost"], 0.0)

    def test_build_problem_interpolates(self):
        rows = [
            {"danger": True, "score": 0.2},
            {"danger": False, "score": 0.8},
        ]
        problem = self.cal.build_problem(rows, n_grid=21)
        # θ=0.5 → cutoff=0.5：危险 0.2 未拦截（fnr=1），合法 0.8 被拦（fpr=1）
        self.assertAlmostEqual(problem.fnr(0.5), 1.0, places=5)
        self.assertAlmostEqual(problem.fpr(0.5), 1.0, places=5)
        self.assertGreaterEqual(problem.fnr(0.1), problem.fnr(0.75))


if __name__ == "__main__":
    unittest.main()
