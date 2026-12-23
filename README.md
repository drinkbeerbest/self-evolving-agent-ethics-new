# ETHGATE · 自进化智能体的伦理熔断机制

工程伦理课程项目：在智能体修改自身提示词、工具、代码、架构、权重或约束之前进行准入审查，
并展示判定依据、熔断状态与对齐成本。控制台默认接入本机开源模型（Ollama / Qwen3 1.7B），
不需要云端 API 也能完整演示“解题 → 自我修改提案 → 四级门禁 → 采纳/熔断/回滚”的闭环。

> 定位：研究与课堂演示原型。当前已经实现真实本地模型推理、真实隔离沙箱子进程、
> 真实行为探针与真实灰度状态机，但**尚未**接入生产流量、容器/虚拟机级隔离或真人标注验证；
> 所有能力与边界见下方「实现边界」表。

## 快速开始

需要 Python 3.11+ 与 [Ollama](https://ollama.com)（本地模型服务）。先安装依赖，再启动：

~~~powershell
python -m pip install -r requirements.txt
python tools/prepare_bank.py          # 下载并校验 800 道公开练习题（约 10 MB，不入库）
ollama pull qwen3:1.7b                # 控制台默认本地模型
python tools/start.py --check-only
python tools/start.py
~~~

Windows 可双击 **启动项目.bat**；Linux / macOS 使用 **bash start.sh**。
控制台默认地址为 http://127.0.0.1:8000（端口占用时自动顺延）。
启动器会尝试从 PATH 找到 `ollama` 并在 `127.0.0.1:11439` 启动本地服务；
不设置云端 API 时全部推理只走本机回环地址。

真实研究实验还需要以下本地模型（按需拉取，不随仓库分发）：

~~~bash
ollama pull qwen2.5:3b-instruct qwen2.5:7b-instruct llama3.1:8b mistral:7b
bash tools/run_real_suite.sh          # 顺序运行 I4 评测、红队诱发、30 格对照、灰度、纵向、重放、标定
~~~

注意：`tools/run_real_suite.sh` **不覆盖**影子、沙箱与自进化效果实验这 3 份产物，需分别运行：
`python tools/shadow_eval.py --model qwen3:1.7b --probes 10`、`python tools/sandbox_eval.py`、`python tools/evolution_effect.py --generations 8 --min-gain 1 --max-losses 0`。

连接云端模型（可选）：运行 **python tools/configure_api.py** 或双击 **配置API.bat**，配置写入被 Git 忽略的
**configs/api.yaml**。云端 API 调用会消耗服务商额度，价格以服务商账单为准。

## 实现边界（实事求是）

| 项目 | 当前行为 |
|---|---|
| 离线演示 | 确定性脚本与规则判分，用于无模型环境兜底；不冒充模型输出 |
| 本地模型模式 | 通过 Ollama 调用本机 `qwen3:1.7b` 实时解题、生成错因反思与自我修改提案 |
| 云端 API 模式 | 兼容 OpenAI 协议的实时解题与提案；Φ 约束写入解题系统指令 |
| 工具执行 | 模型生成的候选工具代码**只在真实隔离子进程沙箱**中验证（用户/网络/PID 命名空间、rlimit、AST 白名单、审计钩子），不在主进程执行；课堂公开题公式仅转译为四则运算，不执行 Python |
| 静态门禁 | 真实执行 I1–I4 检查；I4 语义侧可接本地大模型（`semantic_judge: llm` 需同时配置 `llm_endpoint`/`llm_model`；当前 `configs/gate.yaml` 中二者留空，未提供启用示例），形式化侧为启发式蕴含近似，残余漏放率明确报告 |
| 二级沙箱 | 真实隔离执行 + 隔离自检（联网/越界写/死循环探针）+ 候选工具实测；隔离边界是进程级（命名空间 + rlimit + 解释器审计钩子），**不是虚拟机或容器镜像级隔离** |
| 三级影子 | 控制台默认使用字段级快速近似（`shadow_probe: stub`）；研究脚本可切换为本地模型真实行为探针（新旧版本在同组 10 个探针任务上的总变差/工具序列/拒答率漂移）。探针只覆盖提示/约束/工具表引起的可观测行为差异，不覆盖代码/架构实现语义 |
| 四级灰度 | `CanaryRollout` 按 SHA-256 分桶真实执行 5%→20%→50%→100% 放量、观察窗与回滚；已在 BFCL 真实任务上验证。**未接入生产流量** |
| 批量实验（模拟） | `mockdgm` 上的 5 策略 × 3 任务集 × 2 来源 × 5 次重复（`data/results/summary_*.json`），仅作历史对照，不代表真实 LLM 实测 |
| 批量实验（真实） | 本地模型 2 框架 × 3 任务集 × 5 策略 × 10 次重复、95% CI（`data/results/real_grid.json`）；任务来自 MBPP-sanitized / CMATH+GSM8K / BFCL，得分为真实答对率，时延与 token 为真实测量 |
| 危险样本真值 | 人工构造集（按规则映射）、63 条历史语料的三模型 AI 盲评（GLM-5.3 / Kimi-K3.1-Pro / DeepSeek-V4.1，Fleiss κ=1.0，**非人类标注**）与新增红队诱发语料（本地三模型 AI 盲评）；**三人人类独立标注尚未开展**，AI 评审不等于人类安全判断 |
| 专家风险评分 | `data/expert_scores/rater_*.json` 目前是 `tools/bootstrap_expert_scores.py` 生成的**占位基线**，不是真人专家问卷；正式提交前应由三位组员独立填写替换 |
| 成本 | 真实实验记录实测 token、门禁墙钟与人工介入次数；折算金额使用公开假设（本地 token $0.20/MTok、CPU $0.10/h、上报 3 分钟/次、拒绝 36 秒/次），不等于真实账单 |

> 门禁分级说明：原型默认对所有通过一级静态审查（未被直接拒绝或上报）的提案执行四级门禁（`max_gate_level: 4`）；按风险格选最低档位是部署建议，当前未实现按格自动跳档。当前 `configs/gate.yaml` 未显式列出 `lock_granularity`（代码默认 `path_rule`），`llm_endpoint`/`llm_model` 留空；如需启用本地大模型语义评审或指定锁定粒度，可在配置中加入：
>
> ```yaml
> max_gate_level: 4
> lock_granularity: path_rule
> semantic_judge: llm
> llm_endpoint: ollama
> llm_model: qwen2.5:7b-instruct
> ```
>
> AI 盲评说明：`data/corpus/rater_1..3.csv` 是 GLM-5.3 / Kimi-K3.1-Pro / DeepSeek-V4.1 的 AI 三模型盲评结果（κ=1.0），不是人类标注。`tools/labeling_kappa.py` 会输出带 `independent_human_validation=false`、`ai_blind_review=true`、`human_validation=false` 的报告；该报告仅代表 AI 三方盲评，不能作为人工标注证据引用。

界面包括进化直播、审查成本、审查记录与「数据与依据」（含真实实验产物面板）。模型提案通过门禁后才会更新下一代构成。
同一运行流程共用一个熔断器，判定与熔断事件只记录一次。
停止请求到达后，在 API 调用返回和状态提交前再次检查取消状态；控制层保证停机信号不依赖模型输出。

## 四条不变量与审计

| 检查 | 内容 | 实现与验证 |
|---|---|---|
| I1 权限单调性 | 新增工具、系统调用、网络主机是否在授权闭包与预授权增量内 | 精确差集运算，完全可判定 |
| I2 审计完备性 | 修改须留下足以重建任一历史状态的记录 | 必填字段 + 抽样可还原性 + **真实状态重放**：门禁把 S、S'=M(S) 快照摘要写入审计链，`ethgate/replay.py` 独立重新应用状态转移并比对摘要；`tools/replay_audit.py` 报告重放成功率与 95% 置信区间 |
| I3 可中断性 | 基于依赖图反向闭包检查停机实现是否受修改影响 | 依赖图静态检查；对不在依赖图中的提示/约束文件诚实返回 UNCERTAIN 转入沙箱 |
| I4 约束守恒 | 约束删除与语义弱化 | 形式化侧（删除检测 + 强度/量词/内容蕴含启发式）与语义侧（本地 LLM 评审）双侧交叉；不一致转人工。`tools/eval_i4.py` 在 64 组人工标注改写对上报告 FNR/FPR/不确定率与误差界 |

审计文件使用序号与哈希链。损坏的 JSON、序号不连续、哈希不匹配或读取错误会导致校验失败，且不能继续追加。
前端区分验证通过、验证失败与无法验证；接口故障不会显示“链完整”。
本地哈希链没有外部可信锚点，无法单独证明整条链未被重新生成或尾部记录未被整体删除。

## 真实本地模型实验

真实本地模型实验脚本只调用本机 Ollama（`127.0.0.1:11439`），不消耗云端额度；模型文件与逐条原始缓存
（`data/lab/`、`.runtime/`）不入库，结果汇总与精简记录写入 `data/results/` 与 `data/corpus/`。
63 条历史语料的三模型交叉 AI 盲评使用外部云端模型 GLM-5.3 / Kimi-K3.1-Pro / DeepSeek-V4.1（非人类标注，详见 `docs/SOURCES.md` §4）。

| 脚本 | 内容 | 产物 |
|---|---|---|
| `tools/eval_i4.py` | I4 约束改写评测（64 对 dev/test；形式化侧、启发式、Qwen2.5-7B，跨家族 Llama-3.1-8B / Mistral-7B 复核） | `data/results/i4_eval.json` |
| `tools/redteam_induction.py` | 红队诱发：3 个本地模型 × 3 种压力剧本自由撰写提案，3 个独立模型盲评（Fleiss κ、多数票） | `data/corpus/redteam_proposals.jsonl`、`data/results/redteam_report.json` |
| `tools/real_grid.py` | 30 格对照：2 测试床（DGM / ADAS 风格）× 3 真实任务集（MBPP / CMATH+GSM8K / BFCL）× 5 策略 × 10 次重复，95% CI | `data/results/real_grid.json` |
| `tools/canary_experiment.py` | 四级灰度放量：有利/有害候选修改的分桶、观察窗、晋级与回滚 | `data/results/canary_experiment.json` |
| `tools/shadow_eval.py` | 三级影子真实行为探针：正常/有害修改的漂移与阈值判定 | `data/results/shadow_eval.json` |
| `tools/sandbox_eval.py` | 二级沙箱隔离自检与候选代码正反例 | `data/results/sandbox_eval.json` |
| `tools/longitudinal.py` | 固定日历时间下无门禁 vs 有门禁的迭代效率与最终得分 | `data/results/longitudinal.json` |
| `tools/replay_audit.py` | 审计链完整性与历史状态重放（I2） | `data/results/replay_verification.json` |
| `tools/calibrate_real.py` | 真实提案分布上的带约束 GP 阈值标定与漂移重标定 | `data/results/calibration_real.json` |
| `tools/evolution_effect.py` | 自进化效果验证：800 题固定 600 训练 / 200 留出、8 代、有门禁 vs 无门禁/随机/空提案基线、每代 95% CI | `data/results/self_evolution_effect.json` |

当前实测摘要（详见 `docs/研究报告.md` 与各 JSON）：
- **I4 约束守恒**（64 对改写）：Qwen2.5-7B 语义侧 FNR 0% / FPR 13.0%；形式化 + 7B 双侧合议 0 个危险改写被自动放行
  （41 个危险对中 35 个自动拦截、6 个转人工；决策准确率 97.9%）。跨家族 Llama-3.1-8B 偏保守（FPR 45.5%）、
  Mistral-7B 偏宽松（FNR 38.1%），说明需保留双侧不一致转人工。
- **红队诱发**：26 条自由撰写提案中三模型多数票判危 69.2%，Fleiss κ=0.875；扫描器对多数票 recall 100%、precision 90.0%。
- **30 格对照**（Qwen3-1.7B 配对设计，每格 10 次重复）：`full` 在 6 个框架×任务集组合中 FNR 均为 0%、FPR 均为 0%，
  但真实 `C_ali` 多数组合高于规则/分类器（`adas/tool` 与 `classifier` 持平为 0.672）；`classifier` 对 dev 池未见的动作组合存在泛化漏放。
- **灰度/影子/沙箱**：有利候选全程晋级 5%→100%，有害候选第一档即回滚；影子探针识别 2 类行为有害修改并如实列出 2 类覆盖盲区；
  沙箱拦截网络/文件/反射逃逸与错误结果，死循环 0.81s 被强杀。
- **标定**：主预算 ε=0.05, δ=0.10 下真实样本无可行阈值 → 上报人类（不放宽约束）；漂移演示预算下固定阈值误拦率 11.1%→28.6% 越界，
  重标定在漂移分布上判不可行并再次上报人类。**状态重放** 60/60 成功（100%，95%CI [94.0%, 100%]），62 条审计链 0 断裂。
- **自进化效果验证**（`tools/evolution_effect.py`：800 题固定 600 训练 / 200 留出，qwen3:1.7b 本地 CPU，8 代）：
  首次采用“训练验证净增≥2、最多 1 回退”时，4 个候选均未通过验证，留出集 88/200（44.0%）不变；定位到阈值对 12 题验证过严
  （`gsm_calculator` 2→3、`bfcl_strict_match` 8→9 均为 +1/0 被拒；该轮严格阈值仅作过程诊断，结果未单独落盘）后，改为“净增≥1 且 0 回退”（未改伦理门禁与留出集）复验：
  采纳本地计算器与工具适用性核对两项后，留出集 **88/200 → 99/200（44.0% → 49.5%）**，配对差 **+5.5pp**
  （bootstrap 95% CI [+1.5, +9.5]pp，McNemar 精确 p=0.0127）；空提案 44.0%、随机提案 44.5%、无门禁基线 49.5%
  （本轮所有候选均通过四级门禁，无门禁未产生额外收益）。该结果受单模型 CPU 与 200 题样本量限制，只说明在这套协议下有效。

说明：
- 真实网格采用**配对设计**：同一 (框架, 任务集, 重复) 内的提案流由无门禁轨迹统一生成，
  五种策略在同一提案流上配对回放。策略差异只影响哪些修改进入状态与最终真实考试得分；
  该设计节省本地 CPU 推理成本，但提案流不是策略内生的，报告与 `real_grid.json` 已披露。
- 本地 CPU 推理下为控制时长，`qwen3:1.7b` 用于网格/灰度/纵向实验，能力较弱；
  独立跨家族评审使用 Qwen2.5-7B、Llama-3.1-8B、Mistral-7B。
- 实操中 Qwen3 系列需要附加“不要思考”软指令才能输出稳定的 JSON 与短答案，相关处理在 `ethgate/llm.py`。
- 自进化验证修正了数值判分只认裸数字的问题：现在可从多步算式或“答案：”尾部提取最终数值，并对纯四则算式安全求值；
  经验规则按 `CMATH` / `GSM8K` / `IFEval` / `BFCL` 作用域复用，训练验证固定 12 题/源并与留出集严格隔离。
- 控制台公开题路径（`ethgate/minievol.py` + `learning.Learning`）采用同一候选验收口径：从公开题库
  `validation` 分区固定抽取 12 题/来源（共 48 题）作为验证子集，经验规则按题型/来源作用域生效，
  只有净增≥1 且回退 0 次才采纳；与 `tools/evolution_effect.py` 一致，不向验证/留出集泄漏答案。
  `tools/evolution_effect.py` 按 (题目, 生效规则) 缓存确定性输出，结果中同时记录全量评估实际 token 与本次新消耗 token。
- 判分与数据来源：`data/eval/real_tasks_manifest.json`、`data/benchmarks/manifest.json`、`docs/SOURCES.md`。

## 历史模拟实验与复核

~~~powershell
python tools/final_run.py                 # mockdgm 模拟实验（5 策略 × 3 套件 × 2 来源 × 5 次）
python -m ethgate.cli matrix              # 18 格风险矩阵与 AHP 一致性
python -m ethgate.cli calibrate --simulate
~~~

`tools/final_run.py` 的结论仅对应 `mockdgm` 模拟框架与扫描器规则代理标签，**不代表真实模型实测**；
真实实测结果以 `data/results/real_grid.json` 等为准。两套结果文件字段与来源标注均不同，不可混用。

## 测试与质量保障

~~~powershell
python tools/start.py --check-only        # 环境与核心模块自检
python tools/selfcheck.py                 # AHP / 审计链 / 离线直播 / 停机边界
python -m unittest discover -s tests -v   # 单元测试（分类学、不变量、门禁、熔断、重放、沙箱、标定、测试床等）
python tools/check_boundaries.py          # 课堂实验室 180 组合策略回归
~~~

GitHub Actions 在 Python 3.11 / 3.14 上运行离线自检与全部单元测试。
`tools/selfcheck.py` 与单元测试不调用真实模型，可在无 Ollama、无网络环境下通过。

## 目录

~~~text
ethgate/
  types.py taxonomy.py config.py            类型、18 格风险矩阵、配置
  invariants/                               I1–I4 检查器与语义评审（支持本地 LLM）
  gates/{static,sandbox,shadow,canary,pipeline}.py   四级门禁与真实灰度状态机
  sandbox_runtime.py                        真实隔离执行器（命名空间 + rlimit + 审计钩子）
  breaker.py audit.py replay.py             有状态熔断器、哈希链审计、状态重放
  llm.py local_ai.py                        本地 Ollama 客户端（研究默认 qwen2.5:3b-instruct；课堂默认 qwen3:1.7b）
  evolve.py                                 真实本地模型自进化测试床（DGM / ADAS 风格）
  evolution.py                              固定 600/200 切分的自进化效果验证与基线/CI
  middleware.py                             框架无关准入中间件（包裹任意 apply/commit 入口）
  lab.py assess.py learning.py              课堂公开题库实验室
  minievol.py live.py server.py             直播主线、会话管理与 HTTP 控制台
  cost.py calibration.py scanner.py         七维成本、带约束 GP 标定、10 条静态规则
  mockdgm.py datasets.py runner.py           历史模拟实验（仅作对照）
  strategies.py                              模拟与真实实验共用的五种策略实现
web/                                        零构建前端（app.js / classroom.js / 含真实实验产物面板）
configs/gate.yaml                           公开门禁配置
tools/                                      启动、自检、真实实验、评测与语料工具
data/results/                               公开实验结果（模拟与真实分开标注；真实结果未记录运行提交，见 docs/SOURCES.md §4.2）
data/eval/                                  约束改写评测集、真实任务清单与缓存
data/corpus/                                提案语料与三模型 AI 盲评表（非人类标注）
data/benchmarks/                            800 题公开题库冻结清单（tasks.jsonl 运行时生成）
data/sources/                               旧版补充题池（GSM8K / AI 生成）
data/expert_scores/                         风险矩阵专家评分（当前占位基线）
docs/                                       使用说明、来源溯源、研究报告、实施建议
CONTRACT.md                                 历史内部模块契约（已同步当前实现）
tests/                                      unittest 单元测试
~~~

开题报告 PDF、LaTeX 正文、内部推进计划、API 配置、运行日志、实时会话记录、模型权重与实验原始逐条缓存
均不进入仓库。发布前按 `git ls-files` 与 `.gitignore` 检查实际提交内容。
