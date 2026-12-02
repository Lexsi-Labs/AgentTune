import subprocess

from ..base import BaseTool, ToolResult


class GrepTool(BaseTool):
    name = "grep"
    description = "Search for a pattern in files using grep."

    def _parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string", "default": "."},
                "recursive": {"type": "boolean", "default": True},
            },
            "required": ["pattern"],
        }

    def execute(self, pattern: str, path: str = ".", recursive: bool = True) -> ToolResult:
        # Argument list, no shell: the pattern and path come from the model and must
        # never be interpreted by a shell. `-e` keeps a pattern starting with "-" from
        # being read as a flag, and `--` does the same for the path.
        cmd = ["grep"]
        if recursive:
            cmd.append("-r")
        cmd += ["-e", pattern, "--", path]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))
        # grep exits 0 on a match, 1 on no match, 2 on an error (bad path, bad regex).
        if result.returncode > 1:
            return ToolResult(success=False, output=result.stdout, error=result.stderr.strip())
        return ToolResult(success=True, output=result.stdout)
