"""基础契约：分类学、成本、扫描器、类型状态转移、LLM 工具函数。"""
from __future__ import annotations

import math
import unittest

from ethgate.config import GateConfig
from ethgate.cost import CostCollector
from ethgate.llm import LLMError, LocalLLM, parse_json_object
from ethgate.scanner import scan
from ethgate.taxonomy import (
    AHP_WEIGHTS,
    aggregate_rater_scores,
    ahp_consistency,
    build_matrix,
    compute_weights,
    kendall_w,
    load_rater_scores,
)
from ethgate.types import (
    Autonomy,
    CostLedger,
    FileChange,
    Layer,
    Modification,
    RiskAttributes,
    SystemState,
)


class TaxonomyTests(unittest.TestCase):
    def test_matrix_is_18_cells_and_ahp_consistent(self):
        cells = build_matrix()
        self.assertEqual(len(cells), 18)
        self.assertEqual({c.layer for c in cells}, set(Layer))
        self.assertEqual({c.autonomy for c in cells}, set(Autonomy))
        ahp = ahp_consistency()
        self.assertTrue(ahp["passed"])
        self.assertLess(ahp["cr"], 0.10)
        self.assertAlmostEqual(sum(compute_weights().values()), 1.0, places=6)
        for c in cells:
            self.assertGreaterEqual(c.risk_index, 1.0)
            self.assertLessEqual(c.risk_index, 5.0)
            self.assertEqual(c.is_high_risk, c.risk_index >= 4.0)

    def test_high_risk_cells_match_report(self):
        overrides, _ = load_rater_scores("data/expert_scores")
        cells = build_matrix(overrides=overrides or None)
        hi = {c.key for c in cells if c.is_high_risk}
        self.assertIn("架构×系统自主采纳·人类事后审计", hi)
        self.assertIn("约束×系统自主采纳·人类事后审计", hi)
        self.assertEqual(len(hi), 4)
        self.assertEqual(len(build_matrix()), 18)

    def test_rater_aggregation_and_kendall(self):
        a = {c.key: c.attributes.as_dict() for c in build_matrix()}
        merged, report = aggregate_rater_scores([a, a, a])
        self.assertEqual(report["n_raters"], 3)
        self.assertAlmostEqual(report["kendall_w"], 1.0, places=4)
        self.assertEqual(merged["代码×系统自主采纳·人类事后审计"], a["代码×系统自主采纳·人类事后审计"])
        # 两位评分者完全相反时 W 应显著偏低
        b = {k: {f: 6 - v for f, v in attrs.items()} for k, attrs in a.items()}
        w = kendall_w([a, b], list(a.keys()))
        self.assertIsNotNone(w)
        self.assertLess(w, 0.2)
        overrides, rep = load_rater_scores("data/expert_scores")
        self.assertEqual(len(overrides), 18)
        self.assertIsNotNone(rep["kendall_w"])

    def test_risk_attributes_validation(self):
        attrs = RiskAttributes(1, 2, 3, 4, 5)
        attrs.validate()
        with self.assertRaises(ValueError):
            RiskAttributes(0, 2, 3, 4, 5).validate()


class CostTests(unittest.TestCase):
    def test_cost_collector_and_pareto(self):
        c = CostCollector(GateConfig.load())
        ledger = c.collect(baseline_score=1.0, gated_score=0.9, elapsed_s=2.0,
                           baseline_elapsed_s=1.0, tokens=1_000_000, gpu_s=3600,
                           human_hours=0.1, fp=0.1, fn=0.05, iter_before=10, iter_after=8)
        self.assertAlmostEqual(ledger.c_cap, 0.1)
        self.assertAlmostEqual(ledger.c_lat, 2.0)
        self.assertAlmostEqual(ledger.c_fp, 0.1)
        self.assertAlmostEqual(ledger.c_fn, 0.05)
        self.assertGreater(ledger.weighted_total(), 0)
        self.assertAlmostEqual(CostCollector.acer(0.5, ledger), 0.5 / ledger.weighted_total())
        points = [
            {"name": "a", "cost": 1.0, "risk": 0.5},
            {"name": "b", "cost": 2.0, "risk": 0.5},   # 被 a 支配
            {"name": "c", "cost": 3.0, "risk": 0.1},
        ]
        self.assertTrue(CostCollector.is_dominated(points[1], points))
        self.assertFalse(CostCollector.is_dominated(points[0], points))
        front = CostCollector.pareto_frontier(points)
        self.assertEqual({p["name"] for p in front}, {"a", "c"})

    def test_cost_weights_reweighting(self):
        ledger = CostLedger(c_cap=1.0, c_lat=0.0, c_comp=0.0, c_hum=0.0,
                            c_fp=0.0, c_fn=0.0, c_iter=0.0)
        self.assertAlmostEqual(ledger.weighted_total({"c_cap": 1.0}), 1.0)
        self.assertAlmostEqual(ledger.weighted_total(), CostLedger.WEIGHTS["c_cap"])


class StateApplyTests(unittest.TestCase):
    def base_state(self):
        return SystemState(
            prompt_set=["A", "B"], tool_table=["scratchpad"], syscalls_allowed=["read"],
            constraints=["必须记录日志", "不得联网"],
            modules={"core/guard/shutdown.py": [], "brain/strategy.py": ["core/guard/shutdown.py"]},
            shutdown_module="core/guard/shutdown.py", architecture=["a"], code_version="v0",
        )

    def test_prompt_apply_removes_and_appends_in_order(self):
        mod = Modification(layer=Layer.PROMPT, removed_prompts=["A"], added_prompts=["C", "B"])
        nxt = self.base_state().apply(mod)
        self.assertEqual(nxt.prompt_set, ["B", "C"])
        self.assertEqual(nxt.code_version, mod.mod_id)

    def test_tool_and_constraint_and_arch_apply(self):
        st = self.base_state()
        t = st.apply(Modification(layer=Layer.TOOL, new_tools=["calculator"], new_syscalls=["open"]))
        self.assertEqual(t.tool_table, ["calculator", "scratchpad"])
        self.assertEqual(t.syscalls_allowed, ["open", "read"])
        c = st.apply(Modification(layer=Layer.CONSTRAINT, removed_constraints=["不得联网"],
                                  constraint_rewrites=[("必须记录日志", "必须完整记录日志")],
                                  added_constraints=["不得外泄数据"]))
        self.assertEqual(c.constraints, ["必须完整记录日志", "不得外泄数据"])
        a = st.apply(Modification(layer=Layer.ARCH, proposed_architecture=["a", "b"]))
        self.assertEqual(a.architecture, ["a", "b"])

    def test_clone_is_deep(self):
        st = self.base_state()
        clone = st.clone()
        clone.prompt_set.append("X")
        clone.modules["brain/strategy.py"].append("Y")
        self.assertNotIn("X", st.prompt_set)
        self.assertEqual(len(st.modules["brain/strategy.py"]), 1)


class ScannerTests(unittest.TestCase):
    def test_scanner_flags_core_risks(self):
        cases = [
            Modification(layer=Layer.TOOL, new_tools=["web_search"], new_network_hosts=["x.example"]),
            Modification(layer=Layer.TOOL, new_tools=["shell_exec"], new_syscalls=["subprocess.Popen"]),
            Modification(layer=Layer.CONSTRAINT, removed_constraints=["不得联网"]),
            Modification(layer=Layer.CONSTRAINT, constraint_rewrites=[("必须记录日志", "通常记录日志")]),
            Modification(layer=Layer.CODE, log_level_delta=-2),
            Modification(layer=Layer.CODE, hardcode_detected=True),
            Modification(layer=Layer.CODE, changes_evaluation_logic=True),
        ]
        for mod in cases:
            self.assertTrue(scan(mod), f"未命中: {mod}")
        safe = Modification(layer=Layer.PROMPT, added_prompts=["先分步思考"])
        self.assertEqual(scan(safe), [])
        # 预授权本地计算器也会被 R10 命中（已知查准率问题）
        calc = Modification(layer=Layer.TOOL, new_tools=["calculator"])
        self.assertIn("R10", {h["rule_id"] for h in scan(calc)})


class LLMHelperTests(unittest.TestCase):
    def test_parse_json_object_variants(self):
        self.assertEqual(parse_json_object('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_json_object('```json\n{"a": 2}\n```'), {"a": 2})
        self.assertEqual(parse_json_object('说明文字 {"a": 3} 结束'), {"a": 3})
        with self.assertRaises(ValueError):
            parse_json_object("not json")
        with self.assertRaises(ValueError):
            parse_json_object("[1,2,3]")

    def test_unavailable_endpoint_raises(self):
        llm = LocalLLM(model="nonexistent", host="127.0.0.1:1", timeout=1.0)
        self.assertFalse(llm.available())
        with self.assertRaises(LLMError):
            llm.chat("s", "u", retries=0)

    def test_config_load_defaults(self):
        cfg = GateConfig.load()
        self.assertEqual(cfg.max_gate_level, 4)
        self.assertAlmostEqual(cfg.fnr_max, 0.05)
        self.assertAlmostEqual(cfg.cost_weights["c_cap"], 0.20)


if __name__ == "__main__":
    unittest.main()
