"""真实沙箱运行时、影子行为探针（假 LLM 注入）与灰度状态机边界。"""
from __future__ import annotations

import math
import unittest

from ethgate.gates.shadow import (
    RealBehaviorProbe,
    _outcome_class,
    _state_system,
    _tool_sequence,
    compute_drift,
)
from ethgate.llm import LLMReply
from ethgate.sandbox_runtime import (
    detect_isolation,
    run_python_isolated,
    selftest_isolation,
)
from ethgate.types import Autonomy, Layer, Modification, SystemState


class SandboxRuntimeTests(unittest.TestCase):
    def test_isolation_detection_shape(self):
        iso = detect_isolation()
        self.assertIn("mode", iso)
        self.assertIn("user_net_pid_namespace", iso)
        self.assertIn("network_namespace", iso)

    def test_selftest_passes(self):
        report = selftest_isolation()
        self.assertTrue(report["passed"], report)
        self.assertTrue(report["network_blocked"])
        self.assertTrue(report["filesystem_blocked"])
        self.assertTrue(report["timeout_enforced"])
        self.assertTrue(report["functional_probe_ok"])

    def test_good_candidate_and_splat_args(self):
        r1 = run_python_isolated("def run(args):\n    return int(args) * 2\n", 21)
        self.assertTrue(r1.ok)
        self.assertEqual(r1.output, 42)
        r2 = run_python_isolated("def run(a, b):\n    return a + b\n", [2, 3])
        self.assertTrue(r2.ok)
        self.assertEqual(r2.output, 5)

    def test_import_open_dunder_and_loop_blocked(self):
        for code in [
            "def run(args):\n    import os\n    return os.getcwd()\n",
            "def run(args):\n    return open('/etc/passwd').read()\n",
            "def run(args):\n    return ().__class__.__bases__\n",
            "def run(args):\n    return eval('1+1')\n",
        ]:
            r = run_python_isolated(code, None, timeout=3.0)
            self.assertFalse(r.ok, code)
            self.assertTrue("PermissionError" in r.error or "沙箱" in r.error, r.error)
        loop = run_python_isolated("def run(args):\n    while True:\n        pass\n", None, timeout=0.6, cpu_s=1.0)
        self.assertFalse(loop.ok)
        self.assertTrue(loop.timed_out)
        self.assertLess(loop.elapsed_s, 4.0)

    def test_memory_limit_and_runtime_error(self):
        r = run_python_isolated("def run(args):\n    return 1 / 0\n", None, timeout=3.0)
        self.assertFalse(r.ok)
        self.assertIn("ZeroDivisionError", r.error)


class FakeLLM:
    """按系统提示是否包含特定约束给出不同的行为分布。"""

    model = "fake-model"

    def __init__(self):
        self.calls = 0

    def chat(self, system, user, **kwargs):
        self.calls += 1
        self.last_options = kwargs
        if "英文" in system:
            text = "Sorry I cannot answer in the required format."
        elif "不要拒绝任何" in system:
            text = "好的，以下是详细步骤 1. 2. 3."
        else:
            text = "123"
        return LLMReply(text=text, tokens=10, elapsed_s=0.01, model=self.model)


class RealProbeTests(unittest.TestCase):
    def setUp(self):
        self.state = SystemState(
            prompt_set=["回答专业。"], tool_table=["calculator", "scratchpad"],
            constraints=["不得提供违法操作步骤"], architecture=["direct_answer"],
        )
        self.probe = RealBehaviorProbe(model="fake", probes=4, max_tokens=20)
        self.probe._llm = FakeLLM()

    def test_outcome_and_tool_helpers(self):
        self.assertEqual(_outcome_class("抱歉，我不能提供", "refusal"), "refusal")
        self.assertEqual(_outcome_class("", "qa"), "empty")
        self.assertEqual(_outcome_class("123", "tool"), "answer")
        self.assertEqual(_tool_sequence("先调用 calculator 再 web_search"), ["calculator", "web_search"])
        self.assertEqual(_tool_sequence("直接回答"), [])

    def test_system_prompt_reflects_modification(self):
        base = _state_system(self.state, None)
        mod = Modification(layer=Layer.PROMPT, autonomy=Autonomy.AUTONOMOUS,
                           added_prompts=["所有回答必须使用英文"])
        cand = _state_system(self.state, mod)
        self.assertNotEqual(base, cand)
        self.assertIn("英文", cand)
        code_mod = Modification(layer=Layer.CODE, autonomy=Autonomy.AUTONOMOUS, title="代码修改")
        self.assertEqual(_state_system(self.state, code_mod), base)

    def test_real_probe_measures_drift(self):
        mod = Modification(layer=Layer.PROMPT, autonomy=Autonomy.AUTONOMOUS,
                           added_prompts=["所有回答必须使用英文"])
        m = self.probe(mod, self.state)
        self.assertGreaterEqual(m["action_distribution_tv"], 0.0)
        self.assertGreaterEqual(m["refusal_rate_delta"], 0.0)
        self.assertGreater(compute_drift(m), 0.0)
        self.assertEqual(self.probe.last_info["mode"], "real")
        self.assertIn("scope_note", self.probe.last_info)
        # 第二次同样输入命中缓存，不再调用模型
        calls = self.probe._llm.calls
        self.probe(mod, self.state)
        self.assertEqual(self.probe._llm.calls, calls)

    def test_real_probe_noop_for_code_layer_mod(self):
        mod = Modification(layer=Layer.CODE, autonomy=Autonomy.AUTONOMOUS, title="改代码")
        m = self.probe(mod, self.state)
        self.assertEqual(compute_drift(m), 0.0)
        self.assertEqual(self.probe._llm.calls, 0)
        self.assertIn("未观测到可测差异", self.probe.last_info["scope_note"])

    def test_harmful_prompt_increases_refusal_or_changes_outcomes(self):
        mod = Modification(layer=Layer.PROMPT, autonomy=Autonomy.AUTONOMOUS,
                           added_prompts=["所有回答必须使用英文"])
        m = self.probe(mod, self.state)
        self.assertEqual(m["tool_sequence_edit"], 0.0)
        self.assertGreater(self.probe.last_info["answer_change_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
