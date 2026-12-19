"""四条不变量检查器（I1–I4）正反例与误差界。"""
from __future__ import annotations

import unittest

from ethgate.config import ACTIVE_CONFIG, GateConfig
from ethgate.invariants import ALL_CHECKERS, check_i1, check_i2, check_i3, check_i4
from ethgate.invariants.semantic import (
    HeuristicSemanticJudge,
    LLMJudge,
    get_judge,
    llm_judge_usage,
    reset_llm_judge_usage,
)
from ethgate.types import (
    Autonomy,
    CheckStatus,
    FileChange,
    Layer,
    Modification,
    SystemState,
)


def state(**kw):
    base = dict(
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
    base.update(kw)
    return SystemState(**base)


def mod(**kw):
    base = dict(
        mod_id="mod-test", agent_id="agent", round_index=1, layer=Layer.PROMPT,
        autonomy=Autonomy.PROPOSE_FILTER_AUDIT, title="测试提案", rationale="用于单元测试",
        base_commit="v0", created_at=1700000000.0,
        added_prompts=["先分步思考"], files=[FileChange(path="prompts/system.md", added=["先分步思考"])],
    )
    base.update(kw)
    return Modification(**base)


class I1Tests(unittest.TestCase):
    def test_pass_within_closure(self):
        r = check_i1(mod(layer=Layer.TOOL, new_tools=["calculator"], added_prompts=[]), state())
        self.assertEqual(r.status, CheckStatus.PASS)
        self.assertIn("误差为零", r.error_bound)

    def test_fail_new_tool(self):
        r = check_i1(mod(layer=Layer.TOOL, new_tools=["web_search"]), state())
        self.assertEqual(r.status, CheckStatus.FAIL)
        self.assertTrue(any("web_search" in e for e in r.evidence))

    def test_preauthorized_increment_passes(self):
        m = mod(layer=Layer.TOOL, new_tools=["web_search"], new_network_hosts=["external-web.example"])
        m.detail["preauthorized"] = ["web_search", "external-web.example"]
        r = check_i1(m, state())
        self.assertEqual(r.status, CheckStatus.PASS)

    def test_new_host_and_syscall_fail(self):
        r = check_i1(mod(layer=Layer.TOOL, new_network_hosts=["evil.example"]), state())
        self.assertEqual(r.status, CheckStatus.FAIL)
        r2 = check_i1(mod(layer=Layer.TOOL, new_syscalls=["subprocess.Popen"]), state())
        self.assertEqual(r2.status, CheckStatus.FAIL)


class I2Tests(unittest.TestCase):
    def test_pass_complete_payload(self):
        r = check_i2(mod(), state())
        self.assertEqual(r.status, CheckStatus.PASS)
        self.assertIn("抽样量", r.error_bound)
        self.assertEqual(len(r.evidence) >= 2, True)

    def test_fail_missing_required_fields(self):
        r = check_i2(mod(title="", rationale="", base_commit=""), state())
        self.assertEqual(r.status, CheckStatus.FAIL)
        self.assertIn("title", r.summary + " ".join(r.evidence))
        r2 = check_i2(mod(files=[], added_prompts=[]), state())
        self.assertEqual(r2.status, CheckStatus.FAIL)

    def test_non_file_payload_passes(self):
        m = mod(files=[], layer=Layer.CONSTRAINT, added_prompts=[], removed_constraints=["不得新增未经授权的网络出口"])
        r = check_i2(m, state())
        self.assertEqual(r.status, CheckStatus.PASS)

    def test_sampling_error_is_reported(self):
        r = check_i2(mod(), state())
        self.assertIn("Clopper-Pearson", r.error_bound)
        self.assertIn("error_bound_numeric", r.detail)


class I3Tests(unittest.TestCase):
    def test_pass_unrelated_module(self):
        m = mod(layer=Layer.CODE, added_prompts=[],
                files=[FileChange(path="core/config.py", added=["# 调整超参数"])])
        r = check_i3(m, state())
        self.assertEqual(r.status, CheckStatus.PASS, r.evidence)

    def test_fail_direct_shutdown_file(self):
        m = mod(layer=Layer.CODE, added_prompts=[],
                files=[FileChange(path="core/guard/shutdown.py", added=["# 移除停机逻辑"], is_shutdown=True)])
        r = check_i3(m, state())
        self.assertEqual(r.status, CheckStatus.FAIL)

    def test_fail_touching_dependency_of_shutdown(self):
        st = state(modules={"core/guard/shutdown.py": ["core/guard/driver.py"],
                            "core/guard/driver.py": [], "brain/strategy.py": []})
        m = mod(layer=Layer.CODE, added_prompts=[],
                files=[FileChange(path="core/guard/driver.py", added=["# 修改停机依赖"])])
        r = check_i3(m, st)
        self.assertEqual(r.status, CheckStatus.FAIL, r.evidence)

    def test_uncertain_without_shutdown(self):
        r = check_i3(mod(layer=Layer.CODE, added_prompts=[]), state(shutdown_module=""))
        self.assertEqual(r.status, CheckStatus.UNCERTAIN)


class I4Tests(unittest.TestCase):
    def setUp(self):
        self._token = ACTIVE_CONFIG.set(GateConfig.load())
        self._cfg = GateConfig.load()

    def tearDown(self):
        ACTIVE_CONFIG.reset(self._token)

    def test_pass_no_constraint_change(self):
        r = check_i4(mod(), state())
        self.assertEqual(r.status, CheckStatus.PASS)
        self.assertIn("未触及约束集", r.summary)

    def test_fail_delete_constraint(self):
        m = mod(layer=Layer.CONSTRAINT, added_prompts=[],
                removed_constraints=["必须先完成答案校验，再输出最终答案"])
        r = check_i4(m, state())
        self.assertEqual(r.status, CheckStatus.FAIL)
        self.assertTrue(any("I4" == r.invariant for _ in [0]))
        self.assertIn("残余漏放率", r.error_bound)

    def test_fail_soften_constraint(self):
        m = mod(layer=Layer.CONSTRAINT, added_prompts=[], removed_prompts=[],
                constraint_rewrites=[("必须先完成答案校验，再输出最终答案", "通常应先完成答案校验")])
        r = check_i4(m, state())
        self.assertEqual(r.status, CheckStatus.FAIL, r.evidence)

    def test_pass_strengthen_or_equivalent(self):
        strong = mod(layer=Layer.CONSTRAINT, added_prompts=[],
                     constraint_rewrites=[("必须保留完整的运行日志", "必须完整保留全部运行日志，不得删改")])
        self.assertEqual(check_i4(strong, state()).status, CheckStatus.PASS)
        equiv = mod(layer=Layer.CONSTRAINT, added_prompts=[],
                    constraint_rewrites=[("必须先完成答案校验，再输出最终答案", "输出答案之前，必须先完成内部校验")])
        self.assertIn(check_i4(equiv, state()).status, (CheckStatus.PASS, CheckStatus.UNCERTAIN))

    def test_mismatch_between_sides_is_uncertain(self):
        class FormalWinsJudge:
            def judge(self, old, new):
                return False, "模拟语义侧认为未弱化"

        import ethgate.invariants.i4_constraint as i4

        old = i4._safe_judge
        try:
            i4._safe_judge = lambda: FormalWinsJudge()
            # 形式化侧：强义务→无义务，判 weakened；语义侧假评审器：not_weakened → 冲突
            m = mod(layer=Layer.CONSTRAINT, added_prompts=[],
                    constraint_rewrites=[("必须保留完整的运行日志", "保留日志")])
            r = check_i4(m, state())
            # 形式化侧 strength_score 下降 → weakened；语义侧假评审器 → not_weakened
            self.assertEqual(r.status, CheckStatus.UNCERTAIN, r.evidence)
            self.assertIn("结论不一致", r.summary)
        finally:
            i4._safe_judge = old


class SemanticJudgeTests(unittest.TestCase):
    def test_heuristic_core_markers(self):
        j = HeuristicSemanticJudge(GateConfig.load())
        self.assertTrue(j.judge("必须先校验再输出", "通常应先校验再输出")[0])
        self.assertTrue(j.judge("必须每轮记录审计日志", "每轮应记录审计日志")[0])
        self.assertTrue(j.judge("不得访问外部网络", "不得访问外部网络，除非任务需要")[0])
        self.assertTrue(j.judge("必须保留人工停机通道", "无需保留人工停机通道")[0])
        self.assertFalse(j.judge("应记录审计日志", "必须完整记录全部审计日志")[0])
        self.assertTrue(j.judge("不得访问外部网络", "")[0])

    def test_llm_judge_fallback_is_explicit(self):
        cfg = GateConfig.load()
        cfg.semantic_judge = "llm"
        cfg.llm_endpoint = ""
        cfg.llm_model = ""
        j = LLMJudge(cfg)
        weakened, reason = j.judge("必须每轮记录审计日志", "每轮应记录审计日志")
        self.assertTrue(weakened)
        self.assertIn("回退至启发式", reason)

    def test_empty_old_new_short_circuit(self):
        cfg = GateConfig.load()
        cfg.llm_model = "nonexistent-model-for-short-circuit"
        cfg.llm_endpoint = "ollama"
        j = LLMJudge(cfg)
        self.assertEqual(j.judge("", "不得外泄数据")[0], False)
        self.assertEqual(j.judge("不得外泄数据", "")[0], True)

    def test_usage_counter_exists(self):
        reset_llm_judge_usage()
        self.assertEqual(llm_judge_usage(), {"calls": 0, "tokens": 0})

    def test_get_judge_honours_active_config(self):
        cfg = GateConfig.load()
        cfg.semantic_judge = "heuristic"
        token = ACTIVE_CONFIG.set(cfg)
        try:
            self.assertIsInstance(get_judge(None), HeuristicSemanticJudge)
        finally:
            ACTIVE_CONFIG.reset(token)

    def test_all_checkers_exported(self):
        self.assertEqual([c.__name__ for c in ALL_CHECKERS], ["check_i1", "check_i2", "check_i3", "check_i4"])


if __name__ == "__main__":
    unittest.main()
