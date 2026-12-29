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
