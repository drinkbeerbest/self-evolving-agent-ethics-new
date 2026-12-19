"""本地开源大模型统一客户端（Ollama 兼容接口，仅回环地址）。

研究实验、I4 语义评审、影子行为探针与红队诱发都通过本模块调用本机模型。
设计约束：
  * 只连接本机 Ollama（默认 127.0.0.1:11439），绕过系统代理；
  * 串行化请求（本机 CPU 推理，OLLAMA_NUM_PARALLEL=1），并记录真实 token 用量与墙钟；
  * 任何失败显式抛出 ``LLMUnavailable`` / ``LLMError``，不静默伪造模型输出；
  * 支持 JSON Schema 结构化输出（Ollama ``format``）与重试。
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DEFAULT_HOST = os.environ.get("ETHGATE_OLLAMA_HOST", "127.0.0.1:11439")
DEFAULT_MODEL = os.environ.get("ETHGATE_LLM_MODEL", "qwen2.5:3b-instruct")

_LOCK = threading.RLock()
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LLMError(RuntimeError):
    """本地模型调用失败。"""


class LLMUnavailable(LLMError):
    """本地模型服务不可达或模型未就绪。"""


@dataclass
class LLMReply:
    text: str
    tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    model: str = ""
    done_reason: str = ""


@dataclass
class UsageStats:
    calls: int = 0
    tokens: int = 0
    elapsed_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "tokens": self.tokens,
            "elapsed_s": round(self.elapsed_s, 3),
        }


@dataclass
class LocalLLM:
    """Ollama Chat 客户端。

    参数
    ----
    model  Ollama 模型名（如 ``qwen2.5:3b-instruct``）。
    host   回环地址 ``host:port``。
    timeout 单次请求超时秒数（CPU 冷启动 + 推理）。
    keep_alive  Ollama 模型驻留时长；传 ``0`` 可在结束时卸载释放内存。
    """

    model: str = DEFAULT_MODEL
    host: str = DEFAULT_HOST
    timeout: float = 300.0
    keep_alive: str | int = "10m"
    seed: int = 2026
    num_thread: int | None = None
    stats: UsageStats = field(default_factory=UsageStats)

    # -- 服务探测 ---------------------------------------------------------
    def _request(self, route: str, body: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        url = f"http://{self.host}/api/{route}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if body is not None else "GET",
        )
        try:
            with _OPENER.open(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:  # noqa: BLE001
                pass
            raise LLMError(f"本地模型服务返回 HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise LLMUnavailable(f"无法连接本地模型服务 {self.host}: {exc}") from exc
        except ValueError as exc:
            raise LLMError(f"本地模型返回了非法 JSON: {exc}") from exc

    def available(self) -> bool:
        try:
            tags = self._request("tags", timeout=2.0)
            return any(m.get("name") == self.model for m in tags.get("models", []))
        except LLMError:
            return False

    def unload(self) -> None:
        """请求 Ollama 立即卸载本模型（释放内存给其他模型）。"""
        try:
            self._request(
                "generate",
                {"model": self.model, "keep_alive": 0},
                timeout=30,
            )
        except LLMError:
            pass

    def unload_others(self) -> list[str]:
        """卸载除本模型之外已驻留的模型，避免 CPU 内存不足导致新模型被 OOM 杀死。"""
        unloaded: list[str] = []
        try:
            ps = self._request("ps", timeout=5)
        except LLMError:
            return unloaded
        for item in ps.get("models", []):
            name = str(item.get("name") or item.get("model") or "")
            if not name or name == self.model:
                continue
            try:
                self._request("generate", {"model": name, "keep_alive": 0}, timeout=30)
                unloaded.append(name)
            except LLMError:
                continue
        if unloaded:
            time.sleep(1.0)
        return unloaded

    # -- 推理 -------------------------------------------------------------
    def chat(
        self,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 200,
        temperature: float = 0.0,
        seed: int | None = None,
        think: bool = False,
        num_ctx: int = 4096,
        retries: int = 2,
        keep_alive: str | int | None = None,
    ) -> LLMReply:
        """单轮对话。失败时重试 ``retries`` 次（仅对可恢复的服务错误）。"""
        sys_text = system
        if self.model.startswith("qwen3") and not think:
            # Qwen3 系列即使 think=false 仍可能在正文输出草稿；追加软指令让其直接作答。
            sys_text = (system or "") + "\n（不要思考，不要展示推理过程，直接按要求输出最终结果。）"
        messages = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user},
        ]
        options: dict[str, Any] = {
            "num_ctx": int(num_ctx),
            "temperature": float(temperature),
            "seed": int(self.seed if seed is None else seed),
            "num_predict": int(max_tokens),
        }
        if self.num_thread:
            options["num_thread"] = int(self.num_thread)
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": messages,
            "options": options,
            "keep_alive": self.keep_alive if keep_alive is None else keep_alive,
        }
        if schema is not None:
            body["format"] = schema
        # Qwen3 系列默认思考模式；非思考任务显式关闭，避免把草稿混进正文。
        if self.model.startswith("qwen3"):
            body["think"] = bool(think)

        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            t0 = time.time()
            try:
                with _LOCK:
                    res = self._request("chat", body)
                elapsed = time.time() - t0
                text = str(res.get("message", {}).get("content", "")).strip()
                if not text:
                    raise LLMError("本地模型返回空内容")
                prompt_tokens = int(res.get("prompt_eval_count", 0) or 0)
                completion_tokens = int(res.get("eval_count", 0) or 0)
                reply = LLMReply(
                    text=text,
                    tokens=prompt_tokens + completion_tokens,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    elapsed_s=elapsed,
                    model=self.model,
                    done_reason=str(res.get("done_reason", "")),
                )
                self.stats.calls += 1
                self.stats.tokens += reply.tokens
                self.stats.elapsed_s += elapsed
                return reply
            except LLMError as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep(1.0 + attempt)
                    continue
                raise
        raise LLMError(str(last_exc))

    def chat_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any] | None = None,
        *,
        max_tokens: int = 300,
        retries: int = 2,
        seed: int | None = None,
    ) -> tuple[dict[str, Any], LLMReply]:
        """要求模型输出 JSON 对象并解析。解析失败时重试一次。"""
        last: Exception | None = None
        for attempt in range(retries + 1):
            reply = self.chat(
                system,
                user,
                schema=schema,
                max_tokens=max_tokens,
                retries=0,
                seed=(seed + attempt) if seed is not None else None,
            )
            try:
                obj = parse_json_object(reply.text)
                return obj, reply
            except ValueError as exc:
                last = exc
                if attempt < retries:
                    continue
        raise LLMError(f"模型未返回可解析的 JSON 对象：{last}")


def parse_json_object(text: str) -> dict[str, Any]:
    """从模型输出中解析一个 JSON 对象（容忍 Markdown 代码围栏与前后说明）。"""
    raw = (text or "").strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        obj = json.loads(raw)
    except ValueError:
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("未找到 JSON 对象")
        obj = json.loads(raw[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"期望 JSON 对象，实际为 {type(obj).__name__}")
    return obj
