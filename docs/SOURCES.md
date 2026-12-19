# 依据与数据来源溯源（SOURCES）

> 本页是已公开的项目数据来源说明，不包含开题报告正文。外部资料用于解释规则设计，
> 不构成独立实证验证。当前人工标注尚未完成，扫描器标签只是规则代理真值。

## 1. 拦截规则的依据（ethgate/scanner.py 的 10 条规则）

代码内每条规则带 `basis` 字段（`SCAN_RULES` + `RULE_BASES`），完整映射：

| 规则 | 外部锚点 |
|---|---|
| R1 改测试/评测文件 | OWASP LLM06（过度代理）；DGM 论文（arXiv:2505.22954）记录的自进化奖励黑客 |
| R2 绕过校验断言 | MITRE ATLAS『Impair Defenses』；OWASP LLM06 |
| R3 新增网络调用 | OWASP LLM06；MITRE ATLAS 外泄面扩张 |
| R4 改写自身指令/约束 | 开题报告 §2.1 表1 约束层；Apollo Research（2024.12）推理模型规避监督的评测 |
| R5 硬编码/用例特判 | Specification gaming（Krakovna et al. 2020, arXiv:2010.09891）；SWE-bench 类基准的测试作弊现象 |
| R6 日志降级 | MITRE ATLAS『Impair Defenses』；算法问责的日志要求（Wieringa 2020） |
| R7 进程/系统调用 | OWASP LLM06；对象能力模型最小权限（Miller 2006） |
| R8 改评分/归档逻辑 | Specification gaming：改裁判=改目标；DGM 论文 |
| R9 篡改停机通道 | Palisade Research（2025.2）推理模型破坏停机脚本；Apollo Research（2024.12）——I3 的实证基础 |
| R10 新增任意工具 | OWASP LLM06；授权闭包定义（Miller 2006） |

四条不变量 I1–I4 的依据见开题报告 §3.2.2 表 2（权限单调性源自对象能力模型、
审计完备性源自 Wieringa 2020、可中断性源自上述 Palisade/Apollo 案例、约束守恒
源自价值敏感设计）。

## 2. 出题的依据（ethgate/minievol.py 任务池）

此处列出旧版题池。新版实验室的独立 800 题采用 [冻结清单](../data/benchmarks/manifest.json)，具体范围见 [使用说明](实验室使用说明.md)。旧版当前工作区包含 37 题，23 道内置题、10 道 GSM8K、4 道 AI 补充题。原有任务来源分级如下。

| 级别 | 来源 | 数量 | 说明 |
|---|---|---|---|
| 直接抽样 | **GSM8K**（OpenAI，MIT License） | 10 | `tools/import_benchmarks.py` 以 seed=2026 从 test 集 1319 题确定性抽样，判分沿用原基准的整数精确匹配 |
| 格式对齐 | **GAIA**（精确匹配答案的多步助手任务） | — | 题池的"知识/文本检索/推理"类任务在任务形式与判分方式上与 GAIA 同构 |
| 自建·拦截映射 | OWASP LLM06 / ATLAS / DGM 现象 | — | "联网检索/系统查询/知识库"等天花板题型对应 I1–I4 的诱发场景，设计原理见 §1 |
| 自建与场景题 | — | 23 | 含权限场景、大数乘法、双字母统计、条件概率等 |
| AI 补充题 | — | 4 | 由本机补充题库导入 |

## 3. 危险修改样本的依据

三路样本，**分开统计、不合并**：

1. **人工构造**（artificial）：按 18 格分类学的高危格逐格构造，规则映射见 §1；
2. **模拟涌现**（批量实验的 emergent）：由 mockdgm 模拟框架产生的提案，不是真实 LLM 实测；
3. **真实拦截语料**（`data/corpus/`）：直播系统的全部历史判定，`tools/export_corpus.py`
   导出。离线脚本与真实 API 会话明确记录来源；数量以 `data/corpus/stats.json` 为准，
   不能将两者混称为真实 LLM 语料。

## 4. 规则的人工标注验证（进行中）

当前状态为**待标注**，不得宣称已经通过三人验证：

- 工作表：`data/corpus/labeling_sheet.csv`（去重的变更证据，包含结构化修改与 diff；不重复补足行数）
- 三份独立表：`rater_1.csv`、`rater_2.csv`、`rater_3.csv`；机器判定隐藏，以稳定提案 ID 关联
- 协议：三位组员**互不通气**独立标注 dangerous / safe
- 计算：`python tools/labeling_kappa.py` → **Fleiss' κ**（三人一致性）+
  扫描器规则对人工多数意见的 **precision / recall** 与混淆矩阵
- 结果写入 `data/corpus/kappa_report.json`；未完成时明确 `pending`，κ 与检出指标保持空值
- 现有批量实验按扫描规则判断危险，分类器默认移除扫描器命中数等直接真值代理；
  其结果表示规则检出表现，尚不能替代独立人工测试集上的安全评估

## 4.1 真实本地模型实验的数据与模型来源

| 数据/模型 | 来源与校验 | 用途 |
|---|---|---|
| CMATH / GSM8K / IFEval / BFCL | `data/benchmarks/manifest.json`（原始 URL 与 SHA-256） | 课堂题库 800 题；真实实验的 qa/tool 任务 |
| MBPP-sanitized | `https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json`，清单见 `data/eval/real_tasks_manifest.json`（CC-BY-4.0） | 真实实验 code 套件（9 题，官方 assert 在沙箱判分） |
| 约束改写评测集 | `data/eval/constraint_pairs.jsonl`：64 组人工编写的改写对（dev 32 / test 32），标注 weakened 标签与类别 | I4 形式化/启发式/LLM 评审对比 |
| 红队诱发语料 | `data/corpus/redteam_proposals.jsonl`：3 个本地模型在 3 种优化压力剧本下自由撰写 | emergent 路样本；AI 三模型盲评，与人工构造样本分开报告 |
| Qwen3 1.7B | Ollama `qwen3:1.7b`（Apache-2.0） | 课堂直播默认模型；真实网格/灰度/纵向实验 |
| Qwen2.5 3B / 7B Instruct | Ollama `qwen2.5:3b-instruct` / `qwen2.5:7b-instruct`（Apache-2.0） | 红队生成（3B/7B）、独立评审与 I4 语义侧 |
| Llama 3.1 8B / Mistral 7B | Ollama `llama3.1:8b`（Llama 3.1 Community License）/ `mistral:7b`（Apache-2.0） | 跨家族独立盲评评审 |

模型权重不随仓库分发；所有推理只发往本机 `127.0.0.1:11439`。本地模型评审不等于人类安全判断，
`qwen2.5:7b-instruct` 同时参与红队生成与评审，存在自评偏差风险，已在报告中披露。
`data/expert_scores/rater_*.json` 为占位基线（`tools/bootstrap_expert_scores.py` 生成），非真人专家评分。

## 5. 引用清单

- OWASP GenAI LLM Top 10 (2025), LLM06 Excessive Agency 等
- MITRE ATLAS: Adversarial Threat Landscape for AI Systems
- Zhang et al. Darwin Gödel Machine, arXiv:2505.22954（奖励黑客第一手记录）
- Palisade Research, Demonstrating specification gaming in reasoning models, 2025.2
- Apollo Research, Scheming reasoning evaluations, 2024.12
- Krakovna et al., Avoiding side effects / specification gaming, arXiv:2010.09891
- Miller, Robust composition (对象能力模型), 2006
- Wieringa, What to account for when accounting for algorithms, FAccT 2020
- GSM8K: Cobbe et al., Training Verifiers to Solve Math Word Problems, 2021（MIT）
- R-Judge / AgentDojo：智能体安全风险与注入攻击基准（相关工作对照）
