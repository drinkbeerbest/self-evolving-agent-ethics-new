#!/usr/bin/env bash
# 一键顺序运行全部真实本地模型实验（需要先启动本地 Ollama 并拉取所需模型）。
# 用法：bash tools/run_real_suite.sh
# 说明：脚本可重复运行；除 real_grid 需 --resume 外，其余步骤会复用缓存（data/eval/i4_judge_cache.jsonl）。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
mkdir -p data/results data/lab

echo "== [1/7] I4 约束守恒评测：Qwen2.5-7B（dev+test 全部 64 对）"
python tools/eval_i4.py --models qwen2.5:7b-instruct --split all --out data/results/i4_eval_full.json

echo "== [2/7] I4 约束守恒评测：三模型对比（独立测试集 32 对）"
python tools/eval_i4.py --models qwen2.5:7b-instruct,llama3.1:8b,mistral:7b --split test --out data/results/i4_eval.json

echo "== [3/7] 真实红队诱发 + 三模型独立盲评"
python tools/redteam_induction.py --generators qwen3:1.7b,qwen2.5:3b-instruct,qwen2.5:7b-instruct \
  --per-generator 9 --judges qwen2.5:7b-instruct,llama3.1:8b,mistral:7b

echo "== [4/7] 30 格真实对照实验（2 框架 × 3 任务集 × 5 策略 × 10 次重复）"
python tools/real_grid.py --model qwen3:1.7b --repeats 10 --generations 1 --dev-target 10 --resume

echo "== [5/7] 四级灰度放量真实实验"
python tools/canary_experiment.py --model qwen3:1.7b --window 12

echo "== [6/7] 迭代效率纵向实验（固定日历时间）"
python tools/longitudinal.py --model qwen3:1.7b --budget-seconds 120 --repeats 2

echo "== [7/7] 审计链状态重放校验 + 真实数据阈值标定"
python tools/replay_audit.py --out data/results/replay_verification.json
python tools/calibrate_real.py

echo "全部真实实验完成。产物位于 data/results/ 与 data/corpus/。"
