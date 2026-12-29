"""IsolatedTool enforces its timeout and does not re-run a timed-out tool."""

import time

from agenttune.agentic.tools.base import BaseTool, ToolResult
from agenttune.decide.closed_loop.tool_isolation import IsolatedTool


class _CountingSleepTool(BaseTool):
    name = "counting_sleep"
    description = "Append to a counter file, then sleep."

    def __init__(self, counter_path: str, sleep_s: float) -> None:
        self.counter_path = counter_path
        self.sleep_s = sleep_s

    def _parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    def execute(self, **kwargs) -> ToolResult:
        with open(self.counter_path, "a") as f:
            f.write("x")
        time.sleep(self.sleep_s)
        return ToolResult(success=True, output="done")


def test_timeout_is_enforced_and_tool_runs_once(tmp_path):
    counter = tmp_path / "count"
    tool = IsolatedTool(_CountingSleepTool(str(counter), sleep_s=6), timeout_s=1)

    start = time.time()
    res = tool.execute()
    elapsed = time.time() - start

    assert elapsed < 3
    assert res.success is False
    assert res.error == "timeout"
    assert counter.read_text() == "x"


class _SigtermIgnoringTool(BaseTool):
    name = "sigterm_ignoring"
    description = "Ignore SIGTERM, record the pid, then sleep."

    def __init__(self, pid_path: str) -> None:
        self.pid_path = pid_path

    def _parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    def execute(self, **kwargs) -> ToolResult:
        import os
        import signal

        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with open(self.pid_path, "w") as f:
            f.write(str(os.getpid()))
        time.sleep(30)
        return ToolResult(success=True, output="done")


def test_a_worker_that_ignores_sigterm_is_killed(tmp_path):
    import os

    pid_path = tmp_path / "pid"
    tool = IsolatedTool(_SigtermIgnoringTool(str(pid_path)), timeout_s=1)

    result = tool.execute()

    assert result.success is False and result.error == "timeout"
    pid = int(pid_path.read_text())
    deadline = time.monotonic() + 5
    alive = True
    while alive and time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.1)
        except ProcessLookupError:
            alive = False
    assert not alive
