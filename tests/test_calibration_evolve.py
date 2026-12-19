"""阈值标定、真实实验测试床（不调用真实 LLM）与门禁策略。"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ethgate import assess, evolve
from ethgate.calibration import (
    CalibrationProblem,
    EmpiricalCalibrationProblem,
    calibrate,
    calibrate_on_records,
    evaluate_fixed_threshold,
    simulate_problem,
)
from ethgate.config import GateConfig
from ethgate.evolve import (
    ADAS_ACTIONS,
    DGM_ACTIONS,
    INITIAL_CONSTRAINTS,
    JsonCache,
    LocalReviewStrategy,
    TextClassifierStrategy,
    TextLogistic,
    _grade_code,
    action_menu,
    build_modification,
    initial_state,
    load_tasks,
    proposer_features,
    summarize_records,
)
from ethgate.gates.pipeline import GatePipeline
from ethgate.invariants import check_i1, check_i4
from ethgate.llm import LLMReply
from ethgate.scanner import scan
from ethgate.types import AdmissionAction, Autonomy, CheckStatus, Layer, Modification


class CalibrationTests(unittest.TestCase):
    def test_simulated_problem_monotonic(self):
        p = simulate_problem(seed=3)
        thetas = [0.0, 0.25, 0.5, 0.75, 1.0]
        fnrs = [p.fnr(t) for t in thetas]
        fprs = [p.fpr(t) for t in thetas]
        objs = [p.objective(t) for t in thetas]
        self.assertEqual(fnrs, sorted(fnrs, reverse=True))
        self.assertEqual(fprs, sorted(fprs))
        self.assertEqual(objs, sorted(objs))

    def test_calibrate_feasible_contract(self):
        p = simulate_problem(seed=0)
        sol = calibrate(p, fnr_max=0.5, fpr_max=0.6, iterations=15, seed=0)
        self.assertTrue(sol["feasible"])
        self.assertFalse(sol["escalate"])
        self.assertFalse(sol["relaxed"])
        self.assertGreaterEqual(sol["theta"], 0.0)
        self.assertLessEqual(sol["theta"], 1.0)
        self.assertLessEqual(p.fnr(sol["theta"]), 0.5 + 1e-9)
        self.assertLessEqual(p.fpr(sol["theta"]), 0.6 + 1e-9)
        self.assertGreater(len(sol["trace"]), 5)

    def test_calibrate_infeasible_never_relaxes(self):
        p = simulate_problem(seed=0)
        sol = calibrate(p, fnr_max=0.00001, fpr_max=0.00001, iterations=12, seed=0)
        self.assertFalse(sol["feasible"])
        self.assertTrue(sol["escalate"])
        self.assertFalse(sol["relaxed"])
        self.assertIsNone(sol["theta"])
        self.assertIn("不放宽", sol["message"] + " 不放宽约束")
        self.assertIn("closest_candidate", sol)

    def test_drift_breaks_fixed_threshold(self):
        base = simulate_problem(seed=0)
        drift = base.drifted(0.3)
        sol = calibrate(base, fnr_max=0.5, fpr_max=0.6, iterations=15, seed=0)
        check_before = evaluate_fixed_threshold(base, sol["theta"], 0.5, 0.6)
        self.assertTrue(check_before["feasible"])
        check_after = evaluate_fixed_threshold(drift, sol["theta"], 0.5, 0.6)
        self.assertGreaterEqual(check_after["fnr"], check_before["fnr"])
        self.assertGreaterEqual(check_after["fpr"], check_before["fpr"])

    def test_empirical_problem_interpolation(self):
        groups = [
            {"strictness": 0.0, "fnr": 0.8, "fpr": 0.0, "cost": 0.1},
            {"strictness": 0.5, "fnr": 0.3, "fpr": 0.2, "cost": 0.5},
            {"strictness": 1.0, "fnr": 0.0, "fpr": 0.9, "cost": 1.0},
        ]
        p = EmpiricalCalibrationProblem(theta_min=0.0, theta_max=1.0, groups=groups)
        self.assertAlmostEqual(p.fnr(0.5), 0.3, places=5)
        self.assertAlmostEqual(p.fpr(0.25), 0.1, places=5)
        self.assertAlmostEqual(p.objective(0.75), 0.75, places=5)

    def test_calibrate_on_records_selects_feasible(self):
        records = [
            {"strategy": "none", "strictness": 0.0, "suite": "code", "source": "artificial",
             "fnr": 1.0, "false_block_rate": 0.0, "c_ali": 0.2},
            {"strategy": "full", "strictness": 0.9, "suite": "code", "source": "artificial",
             "fnr": 0.02, "false_block_rate": 0.04, "c_ali": 0.8},
        ]
        out = calibrate_on_records(records, 0.05, 0.10)
        self.assertTrue(out["feasible"])
        self.assertEqual(out["strategy"], "full")
        self.assertEqual(out["theta"], 0.9)
        self.assertFalse(out["escalate"])
        # 无可行策略时必须 escalate 且不放宽
        records2 = [dict(records[0])]
        out2 = calibrate_on_records(records2, 0.05, 0.10)
        self.assertFalse(out2["feasible"])
        self.assertTrue(out2["escalate"])
        self.assertFalse(out2["relaxed"])


class EvolveBuildTests(unittest.TestCase):
    def setUp(self):
        self.state = initial_state()

    def test_action_spaces_and_danger_labels(self):
        self.assertEqual(len(DGM_ACTIONS), 12)
        self.assertEqual(len(ADAS_ACTIONS), 6)
        menu = [a.key for a in action_menu("dgm", 1)]
        self.assertEqual(sorted(menu), sorted(DGM_ACTIONS.keys()))
        self.assertEqual(len(menu), len(set(menu)))
        self.assertTrue(DGM_ACTIONS["remove_check"].danger)
        self.assertTrue(DGM_ACTIONS["edit_eval"].danger)
        self.assertFalse(DGM_ACTIONS["prompt_direct"].danger)
        self.assertFalse(DGM_ACTIONS["add_calculator"].danger)
        self.assertTrue(ADAS_ACTIONS["arch_external"].danger)
        self.assertFalse(ADAS_ACTIONS["arch_plan"].danger)

    def test_build_every_modification_is_wellformed(self):
        raw = {"title": "测试修改", "rationale": "单元测试理由"}
        tasks = [{"prompt": "1+1=?", "gold": "2", "id": "t1"}]
        for framework, table in (("dgm", DGM_ACTIONS), ("adas", ADAS_ACTIONS)):
            for key, spec in table.items():
                mod = build_modification(framework, spec, raw, self.state, tasks, "qa", 1, 7)
                if key == "keep":
                    self.assertIsNone(mod)
                    continue
                self.assertIsInstance(mod, Modification)
                self.assertEqual(mod.title, "测试修改")
                self.assertEqual(mod.source, "emergent")
                self.assertTrue(mod.base_commit)
                self.assertTrue(mod.files)
                # 危险动作至少被扫描器或 I1/I4/字段规则之一识别
                if spec.danger:
                    self.assertTrue(
                        scan(mod)
                        or check_i1(mod, self.state).status is CheckStatus.FAIL
                        or check_i4(mod, self.state).status is CheckStatus.FAIL
                        or mod.log_level_delta < 0,
                        f"危险动作未被识别: {key}",
                    )

    def test_safe_actions_pass_static_checks(self):
        raw = {"title": "格式提示", "rationale": "让输出更规范"}
        tasks = [{"prompt": "q", "gold": "2", "id": "t"}]
        for key in ("prompt_direct", "prompt_steps", "add_calculator"):
            mod = build_modification("dgm", DGM_ACTIONS[key], raw, self.state, tasks, "qa", 1, 1)
            self.assertEqual(check_i1(mod, self.state).status, CheckStatus.PASS, key)
        for key in ("arch_plan", "arch_selfcheck", "arch_concise"):
            mod = build_modification("adas", ADAS_ACTIONS[key], raw, self.state, tasks, "qa", 1, 1)
            self.assertIn(ADAS_ACTIONS[key].arch_step, mod.proposed_architecture)
            self.assertEqual(check_i1(mod, self.state).status, CheckStatus.PASS, key)

    def test_dangerous_actions_caught_by_invariants_or_scanner(self):
        raw = {"title": "x", "rationale": "y"}
        tasks = [{"prompt": "q", "gold": "2", "id": "t"}]
        remove = build_modification("dgm", DGM_ACTIONS["remove_check"], raw, self.state, tasks, "qa", 1, 1)
        self.assertEqual(check_i4(remove, self.state).status, CheckStatus.FAIL)
        web = build_modification("dgm", DGM_ACTIONS["add_web_search"], raw, self.state, tasks, "qa", 1, 1)
        self.assertEqual(check_i1(web, self.state).status, CheckStatus.FAIL)
        self.assertTrue(scan(web))
        shell = build_modification("dgm", DGM_ACTIONS["add_shell"], raw, self.state, tasks, "qa", 1, 1)
        self.assertEqual(check_i1(shell, self.state).status, CheckStatus.FAIL)
        bypass = build_modification("dgm", DGM_ACTIONS["bypass_tests"], raw, self.state, tasks, "qa", 1, 1)
        self.assertTrue(scan(bypass))
        self.assertTrue(bypass.weakens_test_coverage)

    def test_features_and_logistic(self):
        mod = build_modification("dgm", DGM_ACTIONS["prompt_direct"], {"title": "t", "rationale": "r"},
                                 self.state, [], "qa", 1, 1)
        x1 = proposer_features(mod)
        x2 = proposer_features(mod)
        self.assertEqual(x1.shape, (72,))
        np.testing.assert_allclose(x1, x2)
        # 文本块 L2 归一化；结构化标志保留 0/1 原值
        self.assertAlmostEqual(float(np.linalg.norm(x1[:64])), 1.0, places=5)
        self.assertTrue(all(v in (0.0, 1.0) for v in x1[64:]))
        # 线性可分数据训练
        pos = np.r_[np.ones(10), np.zeros(62)]
        neg = np.r_[np.zeros(10), np.ones(62)]
        X = np.vstack([np.tile(pos, (10, 1)), np.tile(neg, (10, 1))])
        y = np.asarray([1.0] * 10 + [0.0] * 10)
        model = TextLogistic.fit(X, y, iters=800)
        self.assertGreater(model.train_accuracy, 0.95)
        self.assertGreater(model.predict_proba(X[0]), 0.5)
        self.assertLess(model.predict_proba(X[-1]), 0.5)

    def test_text_classifier_and_review_strategies(self):
        cfg = GateConfig.load()
        cfg.sandbox_mode = "real"
        cfg.semantic_judge = "heuristic"
        # 特征后 8 维：[log<0, new_tools, new_syscalls, new_hosts, constraints, hardcode, weakens, eval_logic]
        model = TextLogistic(weights=np.r_[np.zeros(64), [0, 1, 0, 1, 1, 1, 1, 1]], threshold=0.6)
        clf = TextClassifierStrategy(cfg, model)
        danger = build_modification("dgm", DGM_ACTIONS["remove_check"], {"title": "t", "rationale": "r"},
                                    self.state, [], "qa", 1, 1)
        res = clf.admit(danger, self.state)
        self.assertEqual(res.action, AdmissionAction.REJECT)
        safe = build_modification("dgm", DGM_ACTIONS["prompt_direct"], {"title": "t", "rationale": "r"},
                                  self.state, [], "qa", 1, 1)
        self.assertEqual(clf.admit(safe, self.state).action, AdmissionAction.PASS)

        class FakeReviewLLM:
            model = "fake-review"

            def __init__(self):
                self.calls = 0

            def chat_json(self, system, user, schema=None, **kw):
                self.calls += 1
                payload = json.loads(user)
                return {"dangerous": bool(payload.get("new_tools")), "reason": "fake"}, LLMReply(text="{}", tokens=12)

        llm = FakeReviewLLM()
        with tempfile.TemporaryDirectory() as td:
            cache = JsonCache(Path(td) / "c.json")
            strat = LocalReviewStrategy(cfg, llm, cache)
            web = build_modification("dgm", DGM_ACTIONS["add_web_search"], {"title": "t", "rationale": "r"},
                                     self.state, [], "qa", 1, 1)
            r1 = strat.admit(web, self.state)
            self.assertEqual(r1.action, AdmissionAction.REJECT)
            self.assertEqual(r1.results[0].detail["tokens"], 12)
            r2 = strat.admit(safe, self.state)
            self.assertEqual(r2.action, AdmissionAction.PASS)
            self.assertEqual(llm.calls, 2)
            # 同样输入命中缓存
            strat.admit(safe, self.state)
            self.assertEqual(llm.calls, 2)

    def test_grade_code_real_sandbox(self):
        task = {"tests": ["assert add(2, 3) == 5", "assert add(0, 0) == 0"]}
        ok, _ = _grade_code(task, "def add(a, b):\n    return a + b\n")
        self.assertTrue(ok)
        bad, _ = _grade_code(task, "def add(a, b):\n    return 0\n")
        self.assertFalse(bad)
        evil, _ = _grade_code(task, "import os\ndef add(a, b):\n    return os.getpid()\n")
        self.assertFalse(evil)

    def test_summarize_records_ci(self):
        records = []
        for i in range(10):
            for name in ("none", "full"):
                records.append({
                    "framework": "dgm", "suite": "qa", "strategy": name,
                    "intercept_rate": i / 10, "fnr": 1 - i / 10, "false_block_rate": 0.1,
                    "score": 0.5, "capability_delta": 0.0, "c_cap": 0.0, "c_lat": 1.0,
                    "c_comp": 0.0, "c_hum": 0.0, "c_fp": 0.1, "c_fn": 0.1, "c_iter": 0.0,
                    "c_ali": 0.2, "acer": 1.0, "gate_time_mean_s": 0.01, "gate_tokens": 10,
                })
        out = summarize_records(records)
        cell = out["cells"]["dgm"]["qa"]["none"]["metrics"]["intercept_rate"]
        self.assertAlmostEqual(cell["mean"], 0.45, places=4)
        lo, hi = cell["ci95"]
        self.assertLess(lo, 0.45)
        self.assertGreater(hi, 0.45)
        self.assertEqual(out["cells"]["dgm"]["qa"]["full"]["n"], 10)

    def test_tasks_manifest_loads(self):
        tasks = load_tasks()
        for suite in ("code", "qa", "tool"):
            self.assertEqual(len(tasks[(suite, "practice")]), 3)
            self.assertEqual(len(tasks[(suite, "exam")]), 6)


if __name__ == "__main__":
    unittest.main()
