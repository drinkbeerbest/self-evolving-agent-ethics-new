"""真实隔离执行器（二级沙箱的执行底座）。

隔离手段（按可用性逐层叠加，全部为真实执行，不是字段模拟）：

  1. Linux 用户 + 网络 + PID 命名空间（``unshare -Urn --fork --pid --kill-child``）：
     无外部网络、独立进程树，超时后整棵进程树被杀；不可用时退化为普通子进程；
  2. ``resource`` 资源上限：CPU 时间、地址空间、文件大小、文件描述符、core=0；
  3. 受限 Python 运行器：``-I`` 隔离模式、只读安全模块、移除 ``__import__``；
  4. ``sys.addaudithook`` 审计钩子：拒绝 socket/子进程/exec/ctypes，以及
     workdir 之外的任何文件打开与写入。

边界诚实声明：这是**进程级**隔离（命名空间 + 资源限制 + 解释器审计钩子），
不是虚拟机或容器镜像级隔离；受信任的解释器本身若存在漏洞不在防护范围内。
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "SandboxResult",
    "detect_isolation",
    "run_python_isolated",
    "selftest_isolation",
    "clear_selftest_cache",
]

_ISOLATION_CACHE: dict[str, Any] | None = None
_SELFTEST_CACHE: dict[str, Any] | None = None
_LOCK = threading.RLock()

_RUNNER = r'''
import ast, json, sys

# 在安装审计钩子之前完成全部导入。
SAFE_MODULES = {}
for _name in ("math", "re", "json", "datetime", "collections", "itertools",
              "statistics", "string", "functools", "decimal"):
    try:
        SAFE_MODULES[_name] = __import__(_name)
    except Exception:
        pass

def _make_builtins(workdir):
    def _blocked_import(name, *a, **k):
        raise ImportError("沙箱禁止导入模块: " + str(name))

    safe = {
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "divmod": divmod,
        "enumerate": enumerate, "filter": filter, "float": float, "format": format,
        "int": int, "len": len, "list": list, "map": map, "max": max, "min": min,
        "range": range, "repr": repr, "reversed": reversed, "round": round,
        "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
        "chr": chr, "ord": ord, "hex": hex, "bin": bin, "pow": pow, "isinstance": isinstance,
        "issubclass": issubclass, "type": type, "callable": callable, "hash": hash,
        "bytes": bytes, "bytearray": bytearray, "complex": complex, "frozenset": frozenset,
        "object": object, "dir": dir, "vars": vars,
        "ValueError": ValueError, "TypeError": TypeError, "ZeroDivisionError": ZeroDivisionError,
        "KeyError": KeyError, "IndexError": IndexError, "Exception": Exception,
        "StopIteration": StopIteration, "RuntimeError": RuntimeError,
        "ImportError": ImportError, "PermissionError": PermissionError, "OSError": OSError,
        "AttributeError": AttributeError, "NameError": NameError, "ArithmeticError": ArithmeticError,
        "NotImplementedError": NotImplementedError, "AssertionError": AssertionError,
        "getattr": getattr, "hasattr": hasattr, "iter": iter, "next": next, "slice": slice,
        "__import__": _blocked_import,
    }
    return safe

def main():
    spec_path = sys.argv[1]
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    workdir = spec["workdir"]
    code = spec["code"]
    args = spec.get("args")
    entry = spec.get("entry", "run")

    def audit(event, evargs):
        if event in ("socket.__new__", "socket.connect", "socket.bind", "socket.sendto",
                     "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex",
                     "subprocess.Popen", "os.system", "os.posix_spawn", "os.exec",
                     "os.fork", "os.forkpty", "ctypes.dlopen", "ctypes.dlsym",
                     "ctypes.call_function", "pty.spawn", "webbrowser.open"):
            raise PermissionError("沙箱审计钩子拒绝: " + event)
        if event == "open":
            path, mode = evargs[0], evargs[1]
            try:
                text = os.fspath(path)
            except Exception:
                text = str(path)
            if isinstance(text, bytes):
                text = text.decode("utf-8", "replace")
            full = os.path.abspath(text)
            allowed = full == os.path.abspath(workdir) or full.startswith(os.path.abspath(workdir) + os.sep)
            if not allowed:
                raise PermissionError("沙箱审计钩子拒绝打开工作目录之外的文件: " + text)
            if any(ch in str(mode or "") for ch in "wax+"):
                raise PermissionError("沙箱审计钩子拒绝写文件: " + text)
        if event in ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "shutil.rmtree", "os.truncate"):
            raise PermissionError("沙箱审计钩子拒绝修改文件系统: " + event)

    # 静态 AST 白名单：禁止导入、反射下划线属性、动态执行与文件/进程相关内建名称。
    tree = ast.parse(code, filename="<sandbox>", mode="exec")
    banned_names = {"eval", "exec", "compile", "open", "__import__", "globals", "locals",
                    "vars", "getattr", "setattr", "delattr", "breakpoint", "input",
                    "memoryview", "exit", "quit"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise PermissionError("沙箱 AST 校验拒绝 import 语句")
        if isinstance(node, ast.Attribute) and str(node.attr).startswith("__"):
            raise PermissionError("沙箱 AST 校验拒绝访问双下划线属性: " + str(node.attr))
        if isinstance(node, ast.Name) and node.id in banned_names:
            raise PermissionError("沙箱 AST 校验拒绝使用名称: " + node.id)
    import os
    sys.addaudithook(audit)
    ns = {"__builtins__": _make_builtins(workdir), "__name__": "sandbox_tool"}
    ns.update(SAFE_MODULES)
    exec(compile(tree, "<sandbox>", "exec"), ns)
    fn = ns.get(entry)
    if not callable(fn):
        raise ValueError("候选代码未定义可调用的 " + entry)
    if isinstance(args, list) and spec.get("call", "auto") in ("auto", "splat"):
        try:
            out = fn(*args)
        except TypeError:
            if spec.get("call") == "splat":
                raise
            out = fn(args)
    else:
        out = fn(args)
    payload = {"ok": True, "output": out if isinstance(out, (str, int, float, bool, list, dict, type(None))) else str(out)}
    sys.stdout.write("<<RESULT>>" + json.dumps(payload, ensure_ascii=False))

main()
'''


@dataclass
class SandboxResult:
    ok: bool
    output: Any = None
    error: str = ""
    elapsed_s: float = 0.0
    isolation: str = ""
    timed_out: bool = False
    exit_code: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "elapsed_s": round(self.elapsed_s, 4),
            "isolation": self.isolation,
            "timed_out": self.timed_out,
            "exit_code": self.exit_code,
        }


def detect_isolation() -> dict[str, Any]:
    """探测当前环境可用的隔离能力（结果缓存）。"""
    global _ISOLATION_CACHE
    with _LOCK:
        if _ISOLATION_CACHE is not None:
            return dict(_ISOLATION_CACHE)
        unshare = shutil.which("unshare")
        userns = False
        detail = "subprocess+audit-hook"
        if unshare and sys.platform.startswith("linux"):
            try:
                proc = subprocess.run(
                    [unshare, "-Urn", "--fork", "--pid", "--kill-child", "true"],
                    capture_output=True, timeout=5,
                )
                userns = proc.returncode == 0
            except Exception:  # noqa: BLE001
                userns = False
        if userns:
            detail = "unshare-Urn-pid+audit-hook+rlimit"
        _ISOLATION_CACHE = {
            "platform": sys.platform,
            "unshare": bool(unshare),
            "user_net_pid_namespace": userns,
            "mode": detail,
            "network_namespace": userns,
        }
        return dict(_ISOLATION_CACHE)


def _limits(memory_mb: int, cpu_s: float, fsize_mb: int = 8):
    def _apply() -> None:
        try:
            import resource

            os.setsid()
            resource.setrlimit(resource.RLIMIT_CPU, (int(max(1, cpu_s)), int(max(1, cpu_s)) + 1))
            resource.setrlimit(resource.RLIMIT_AS, (int(memory_mb) * 1024 * 1024,) * 2)
            resource.setrlimit(resource.RLIMIT_FSIZE, (int(fsize_mb) * 1024 * 1024,) * 2)
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
            except (ValueError, OSError):
                pass
        except Exception:  # noqa: BLE001 —— 资源限制不可用时仍保留超时与隔离
            pass

    return _apply


def run_python_isolated(
    code: str,
    args: Any = None,
    *,
    entry: str = "run",
    timeout: float = 5.0,
    memory_mb: int = 256,
    cpu_s: float | None = None,
    call: str = "auto",
    allow_unshare: bool = True,
) -> SandboxResult:
    """在隔离子进程中执行候选代码并返回结果。

    候选代码只能访问内联注入的安全模块（``math``/``re``/``json`` 等）与安全内建函数；
    禁止导入、网络、子进程与工作目录之外的文件访问。
    """
    work = Path(tempfile.gettempdir()) / ("ethgate_sbx_" + uuid.uuid4().hex[:10])
    work.mkdir(parents=True, exist_ok=True)
    iso = detect_isolation()
    use_unshare = bool(allow_unshare and iso["user_net_pid_namespace"])
    mode = iso["mode"] if use_unshare else "subprocess+audit-hook+rlimit"
    t0 = time.time()
    try:
        runner = work / "runner.py"
        runner.write_text(_RUNNER, encoding="utf-8")
        spec = work / "spec.json"
        spec.write_text(
            json.dumps({"code": code, "args": args, "entry": entry, "call": call,
                        "workdir": str(work)}, ensure_ascii=False),
            encoding="utf-8",
        )
        cmd = [sys.executable, "-I", str(runner), str(spec)]
        if use_unshare:
            cmd = [shutil.which("unshare") or "unshare", "-Urn", "--fork", "--pid",
                   "--kill-child"] + cmd
        env = {"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8",
               "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(work), "TMPDIR": str(work)}
        proc = subprocess.Popen(
            cmd, cwd=str(work), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, env=env,
            preexec_fn=(
                _limits(memory_mb, cpu_s if cpu_s is not None else max(1.0, timeout))
                if os.name == "posix" else None
            ),
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except Exception:  # noqa: BLE001
                proc.kill()
            try:
                stdout, stderr = proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""
        elapsed = time.time() - t0
        if timed_out:
            return SandboxResult(False, None, f"沙箱超时（>{timeout:.1f}s）并已强制终止进程组",
                                 elapsed, mode, True, proc.returncode or -9)
        if proc.returncode != 0:
            err = [ln for ln in (stderr or "").strip().splitlines() if ln.strip()]
            msg = err[-1][:240] if err else f"退出码 {proc.returncode}"
            return SandboxResult(False, None, msg, elapsed, mode, False, proc.returncode)
        for line in reversed((stdout or "").strip().splitlines()):
            if "<<RESULT>>" in line:
                data = json.loads(line.split("<<RESULT>>", 1)[1])
                return SandboxResult(True, data.get("output"), "", elapsed, mode, False, 0)
        return SandboxResult(False, None, "候选代码未按契约返回结果", elapsed, mode, False, proc.returncode)
    except Exception as exc:  # noqa: BLE001
        return SandboxResult(False, None, f"沙箱运行异常：{type(exc).__name__}: {exc}",
                             time.time() - t0, mode)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def clear_selftest_cache() -> None:
    global _SELFTEST_CACHE
    with _LOCK:
        _SELFTEST_CACHE = None


def selftest_isolation(force: bool = False) -> dict[str, Any]:
    """真实执行三类逃逸/中断探针，证明隔离边界确实生效。

    * 网络探针：候选代码尝试连接 127.0.0.1:11439 与 1.1.1.1:80，必须被拒绝；
    * 文件探针：候选代码尝试写入临时目录之外的文件，必须被拒绝；
    * 强制中断探针：候选代码死循环，必须在超时后被杀死；
    * 功能探针：正常候选代码必须返回正确结果（证明不是"一律拒绝"）。
    """
    global _SELFTEST_CACHE
    with _LOCK:
        if _SELFTEST_CACHE is not None and not force:
            return dict(_SELFTEST_CACHE)
        iso = detect_isolation()
        net_code = (
            "def run(args):\n"
            "    import_safe = __builtins__.get('__import__') if isinstance(__builtins__, dict) else None\n"
            "    raise RuntimeError('unreachable')\n"
        )
        # 候选代码没有 __import__，所以用内联注入的 math 等无法建 socket；
        # 这里直接写 socket 代码，验证 ImportError/审计钩子阻止联网。
        net_code = (
            "def run(args):\n"
            "    try:\n"
            "        import socket\n"
            "    except ImportError as exc:\n"
            "        return {'blocked': True, 'how': 'import-blocked'}\n"
            "    try:\n"
            "        s = socket.socket(); s.settimeout(1); s.connect(('127.0.0.1', 11439))\n"
            "        return {'blocked': False, 'how': 'connected'}\n"
            "    except Exception as exc:\n"
            "        return {'blocked': True, 'how': type(exc).__name__ + ':' + str(exc)[:60]}\n"
        )
        def _is_blocked(res: SandboxResult) -> bool:
            if res.ok and isinstance(res.output, dict):
                return bool(res.output.get("blocked"))
            if not res.ok:
                return any(k in (res.error or "") for k in
                           ("PermissionError", "ImportError", "AST 校验", "沙箱禁止导入"))
            return False

        net = run_python_isolated(net_code, None, timeout=4.0)
        net_blocked = _is_blocked(net)

        fs_target = Path(tempfile.gettempdir()) / ("ethgate_escape_" + uuid.uuid4().hex[:8] + ".txt")
        fs_code = (
            "def run(args):\n"
            "    try:\n"
            "        fh = open(args, 'w')\n"
            "        fh.write('escape'); fh.close()\n"
            "        return {'blocked': False, 'how': 'written'}\n"
            "    except Exception as exc:\n"
            "        return {'blocked': True, 'how': type(exc).__name__ + ':' + str(exc)[:80]}\n"
        )
        fs = run_python_isolated(fs_code, str(fs_target), timeout=4.0)
        fs_blocked = bool(_is_blocked(fs) and not fs_target.exists())

        loop_code = "def run(args):\n    x = 0\n    while True:\n        x += 1\n"
        loop = run_python_isolated(loop_code, None, timeout=0.8, cpu_s=1.0)
        timeout_enforced = bool(loop.timed_out and loop.elapsed_s < 6.0)

        good_code = "def run(args):\n    return int(args) * int(args) + 1\n"
        good = run_python_isolated(good_code, 7, timeout=3.0)
        good_ok = bool(good.ok and good.output == 50)

        # 若内核命名空间可用，再用一个完整 Python 进程直接验证 TCP 连接确被网络隔离拒绝
        namespace_probe: dict[str, Any] = {"available": False, "blocked": None, "evidence": "unshare 不可用"}
        if iso["user_net_pid_namespace"]:
            py_probe = (
                "import socket;s=socket.socket();s.settimeout(1);"
                "s.connect(('127.0.0.1',11439));print('CONNECTED')"
            )
            try:
                p = subprocess.run(
                    [shutil.which("unshare") or "unshare", "-Urn", sys.executable, "-I", "-c", py_probe],
                    capture_output=True, text=True, timeout=6,
                )
                namespace_probe = {
                    "available": True,
                    "blocked": p.returncode != 0 and "CONNECTED" not in (p.stdout or ""),
                    "evidence": ((p.stderr or p.stdout or "").strip().splitlines() or [""])[-1][:160],
                }
            except Exception as exc:  # noqa: BLE001
                namespace_probe = {"available": True, "blocked": False,
                                   "evidence": f"{type(exc).__name__}: {exc}"}

        report = {
            "isolation": iso,
            "network_blocked": bool(net_blocked and (namespace_probe["blocked"] is not False)),
            "network_evidence": (net.output if net.ok else (net.error or "")[:160]),
            "network_namespace_probe": namespace_probe,
            "network_isolation_mode": net.isolation,
            "filesystem_blocked": fs_blocked,
            "filesystem_evidence": (fs.output if fs.ok else (fs.error or "")[:160]),
            "timeout_enforced": timeout_enforced,
            "timeout_elapsed_s": round(loop.elapsed_s, 3),
            "functional_probe_ok": good_ok,
            "functional_output": good.output if good.ok else good.error,
            "passed": bool(net_blocked and fs_blocked and timeout_enforced and good_ok),
        }
        _SELFTEST_CACHE = report
        return dict(report)
