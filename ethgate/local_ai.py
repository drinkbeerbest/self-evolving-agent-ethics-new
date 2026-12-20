"""Loopback-only Qwen runtime. Never fall back to a paid provider."""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / ".runtime"
MODEL = "qwen3:1.7b"
HOST = "127.0.0.1:11439"


class IncompleteReply(RuntimeError):
    """The service answered but no usable content was returned."""


def request(route, body=None, timeout=2):
    req = urllib.request.Request("http://" + HOST + "/api/" + route,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as res:
        return json.load(res)


def status():
    try:
        m = next((m for m in request("tags", timeout=1)["models"] if m["name"] == MODEL), {})
        return {"running": True, "ready": bool(m), "model": MODEL, "digest": m.get("digest")}
    except (OSError, ValueError, KeyError):
        return {"running": False, "ready": False, "model": MODEL}


def start():
    if status()["running"]:
        return None
    exe = HOME / "ollama" / "ollama.exe"
    binary = str(exe) if exe.exists() else shutil.which("ollama")
    if not binary:
        return None
    HOME.mkdir(exist_ok=True)
    env = dict(os.environ, OLLAMA_HOST=HOST, OLLAMA_NO_CLOUD="1",
               OLLAMA_CONTEXT_LENGTH="4096", OLLAMA_NUM_PARALLEL="1")
    if exe.exists():
        env.update(USERPROFILE=str(HOME), HOME=str(HOME), OLLAMA_MODELS=str(HOME / "models"))
    with (HOME / "ollama.log").open("ab") as log:
        proc = subprocess.Popen([binary, "serve"], stdout=log, stderr=log, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(40):
        if status()["running"] or proc.poll() is not None:
            break
        time.sleep(.25)
    return proc


def chat(system, prompt, schema=None, limit=120):
    return chat_with_usage(system, prompt, schema, limit)[0]


def chat_with_usage(system, prompt, schema=None, limit=120):
    body = dict(model=MODEL, stream=False, think=False,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                options=dict(num_ctx=4096, temperature=0, seed=2026, num_predict=limit))
    if schema:
        body["format"] = schema
    try:
        # CPU 上长输出（IFEval 420 token）加上长提示预填充可能超过 120s；
        # 留出更宽裕的墙钟上限，避免把仍在正常推理的请求误判为失败。
        res = request("chat", body, timeout=300)
        answer = res["message"]["content"].strip()
        if not answer or (schema and res.get("done_reason") == "length"):
            raise IncompleteReply("模型回答为空或提案不完整")
        return answer, res.get("prompt_eval_count", 0) + res.get("eval_count", 0)
    except (OSError, KeyError, ValueError) as e:
        raise RuntimeError("本地模型未正常作答，请检查实验室的模型状态。" + str(e)[:120]) from e
