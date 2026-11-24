"""Isolated execution of untrusted Python. NEVER call exec/eval on student code.

Docker is an optional dependency, and the default implementation is disabled.
For production, use a dedicated hardened sandbox service, image pinning and quotas.
"""
from __future__ import annotations

import os
import selectors
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Protocol


class Sandbox(Protocol):
    def run(self, code: str, tests: list[dict[str, str]]) -> dict[str, Any]: ...


class DisabledSandbox:
    def run(self, code: str, tests: list[dict[str, str]]) -> dict[str, Any]:
        # Diagram: "Ошибка с контейнером" -> audit -> error exit.
        return {"status": "container_error", "error": "Sandbox disabled: enable Docker explicitly."}


class DockerSandbox:
    """Simple Docker-based starter sandbox; not a production security boundary.

    Executes 1..10 test cases with no network, unprivileged user, read-only
    filesystem, capped CPU/memory/output/runtime and no Linux capabilities.
    """
    def __init__(self, image: str = "python:3.12-alpine", timeout_seconds: float = 4.0,
                 max_output_bytes: int = 30_000):
        self.image, self.timeout_seconds, self.max_output_bytes = image, timeout_seconds, max_output_bytes

    def _run_one(self, codefile: Path, stdin: str) -> dict[str, Any]:
        name = "cm_" + uuid.uuid4().hex[:18]
        cmd = [
            "docker", "run", "-i", "--rm", "--name", name, "--network", "none",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "32", "--memory", "128m", "--cpus", "0.5",
            "--user", "65534:65534", "--tmpfs", "/tmp:rw,noexec,nosuid,size=8m",
            "--volume", f"{codefile.parent.resolve()}:/code:ro", "--workdir", "/code",
            self.image, "python", "-I", "-B", "/code/solution.py",
        ]
        deadline = time.monotonic() + self.timeout_seconds
        stdout, stderr, timed_out, over_limit, ret = bytearray(), bytearray(), False, False, None
        proc = None
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, bufsize=0)
            assert proc.stdin and proc.stdout and proc.stderr
            proc.stdin.write(stdin.encode("utf-8")[:10_000])
            proc.stdin.close()
            selector = selectors.DefaultSelector()
            for stream, kind in ((proc.stdout, "stdout"), (proc.stderr, "stderr")):
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ, kind)
            try:
                while selector.get_map():
                    remain = deadline - time.monotonic()
                    if remain <= 0:
                        timed_out = True
                        break
                    for key, _ in selector.select(timeout=min(0.2, remain)):
                        try:
                            data = os.read(key.fileobj.fileno(), 8192)
                        except BlockingIOError:
                            continue
                        if not data:
                            selector.unregister(key.fileobj)
                            continue
                        dest = stdout if key.data == "stdout" else stderr
                        dest.extend(data)
                        if len(stdout) + len(stderr) > self.max_output_bytes:
                            over_limit = True
                            break
                    if over_limit:
                        break
            finally:
                selector.close()
            if timed_out or over_limit:
                proc.kill()
            try:
                ret = proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1)
            out = stdout[:self.max_output_bytes].decode("utf-8", errors="replace")
            err = stderr[:self.max_output_bytes].decode("utf-8", errors="replace")
            if timed_out or over_limit:
                return {"status": "program_error", "stdout": out, "stderr": err,
                        "error": "Execution timeout" if timed_out else "Excessive output"}
            if ret == 125 or "Cannot connect to the Docker daemon" in err:
                return {"status": "container_error", "error": err[:2000], "stdout": out}
            if ret:
                return {"status": "program_error", "stdout": out, "stderr": err, "error": f"Exit code {ret}"}
            return {"status": "success", "stdout": out, "stderr": err}
        except (OSError, subprocess.SubprocessError) as exc:
            return {"status": "container_error", "error": str(exc)}
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
            # If docker-client process was interrupted, kill any surviving named container.
            if shutil.which("docker"):
                try:
                    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=2, check=False)
                except (OSError, subprocess.SubprocessError):
                    pass

    def run(self, code: str, tests: list[dict[str, str]]) -> dict[str, Any]:
        if not shutil.which("docker"):
            return {"status": "container_error", "error": "Docker executable not available"}
        inputs = tests[:10] if tests else [{"input": ""}]
        with tempfile.TemporaryDirectory(prefix="mentor_code_") as folder:
            path = Path(folder) / "solution.py"
            path.write_text(code, encoding="utf-8")
            # Temporary directory mode is typically 0700: uid 65534 needs traversal.
            os.chmod(folder, 0o755)
            os.chmod(path, 0o644)
            outcomes = []
            for case in inputs:
                result = self._run_one(path, case.get("input", ""))
                if result["status"] != "success":
                    return {**result, "cases": outcomes}
                expected = case.get("expected")
                if expected is not None:
                    result["passed"] = result["stdout"].strip() == expected.strip()
                outcomes.append(result)
            return {"status": "success", "cases": outcomes,
                    "passed_all": all(x.get("passed", True) for x in outcomes)}
