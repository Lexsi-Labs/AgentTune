"""Defaults and config paths that must not run untrusted code or switch backends silently."""

import inspect

import pytest

from agenttune.core.backend_factory import create_agentic_trainer
from agenttune.decide.trainer_config_bridge import _make_router


def test_default_backend_is_trl():
    default = inspect.signature(create_agentic_trainer).parameters["backend"].default
    assert default == "trl"


def test_router_expression_still_routes():
    router = _make_router("'code_agent' if '```' in prompts[0] else 'tool_agent'")
    assert router(["```python\nprint(1)\n```"]) == "code_agent"
    assert router(["plain question"]) == "tool_agent"


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo pwned')",
        "().__class__.__base__.__subclasses__()",
        "open('/etc/hosts').read()",
        "import os",
    ],
)
def test_router_expression_cannot_run_code(expr):
    with pytest.raises(Exception):  # noqa: B017 — any refusal is fine; running is not
        _make_router(expr)(["x"])


def test_router_must_return_a_node_name():
    with pytest.raises(ValueError, match="node name"):
        _make_router("len(prompts)")(["x"])


def test_trust_remote_code_is_opt_in():
    from agenttune.core.sft.config import ModelConfig
    from agenttune.eval.runner import EvalConfig

    assert ModelConfig.__dataclass_fields__["trust_remote_code"].default is False
    assert EvalConfig.__dataclass_fields__["trust_remote_code"].default is False
