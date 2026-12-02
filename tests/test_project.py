import pytest

from agenttune.agentic.events import EventKind
from agenttune.agentic.harness import DictToolHarness
from agenttune.agentic.project import (
    LifecycleEvent,
    Project,
    answer_match,
    final_answer,
    final_answer_match,
)
from agenttune.agentic.strategy import ReActStrategy


def _finish_policy(answer):
    return lambda state: {"name": "finish", "arguments": {"answer": answer}}


def _project(answer="42"):
    return Project(
        strategy=ReActStrategy(policy=_finish_policy(answer)),
        harness=DictToolHarness({"echo": lambda text="": text}),
    )


# ---------- Task 1 ----------


def test_infer_requires_strategy_and_harness():
    with pytest.raises(ValueError):
        Project().infer("t")


def test_infer_runs_episode_and_records():
    p = _project()
    log = p.infer("what is 6x7")
    assert any(e.kind is EventKind.TOOL_RESULT for e in log)
    assert len(p.trajectories) == 1
    stages = [ev.stage for ev in p.events()]
    assert "infer" in stages


# ---------- Task 2 ----------


def test_collect_runs_all_tasks():
    p = _project()
    logs = p.collect(["a", "b", "c"])
    assert len(logs) == 3 and len(p.trajectories) == 3
    kinds = [(ev.stage, ev.kind) for ev in p.events()]
    assert ("collect", "done") in kinds


# ---------- Task 3 ----------


def test_answer_match_scorer():
    p = _project(answer="the answer is 42")
    log = p.infer("q")
    assert answer_match(log, "42") == 1.0
    assert answer_match(log, "99") == 0.0


def _tool_then_answer(final, a=2, b=3, done_tool="finish", max_steps=4):
    """Calls add(a, b) first, then ends with ``final`` as its answer."""

    def policy(state):
        if state.step == 0:
            return {"name": "add", "arguments": {"a": a, "b": b}}
        return {"name": done_tool, "arguments": {"answer": final}}

    return Project(
        strategy=ReActStrategy(policy=policy),
        harness=DictToolHarness(
            {"add": lambda a, b: a + b}, max_steps=max_steps, done_tool=done_tool
        ),
    )


@pytest.mark.parametrize("final", ["7", "I don't know", ""])
def test_evaluate_ignores_correct_tool_output_when_final_answer_is_wrong(final):
    # The tool returns 5, but the agent answers something else: that's wrong.
    p = _tool_then_answer(final)
    assert p.evaluate([{"task": "what is 2+3?", "expected": "5"}])["mean_score"] == 0.0


def test_evaluate_does_not_match_substrings():
    p = _tool_then_answer("15", a=7, b=8)
    assert p.evaluate([{"task": "q", "expected": "5"}])["mean_score"] == 0.0


@pytest.mark.parametrize("final", ["5", "5.0", " 5. ", "5!"])
def test_evaluate_accepts_equivalent_final_answers(final):
    p = _tool_then_answer(final)
    assert p.evaluate([{"task": "q", "expected": "5"}])["mean_score"] == 1.0


def test_final_answer_match_normalises_text_and_numbers():
    assert final_answer_match(_project("  Paris. ").infer("q"), "paris") == 1.0
    assert final_answer_match(_project("1,234").infer("q"), 1234) == 1.0
    assert final_answer_match(_project("Paris").infer("q"), "London") == 0.0
    assert final_answer_match(_project("42").infer("q"), None) == 0.0


def test_no_final_answer_scores_zero():
    # Hits the step limit while still calling tools: there is no final answer.
    p = Project(
        strategy=ReActStrategy(policy=lambda s: {"name": "add", "arguments": {"a": 2, "b": 3}}),
        harness=DictToolHarness({"add": lambda a, b: a + b}, max_steps=2),
    )
    log = p.infer("q")
    assert final_answer(log) is None
    assert p.evaluate([{"task": "q", "expected": "5"}])["mean_score"] == 0.0


def test_evaluate_uses_the_harness_done_tool():
    p = _tool_then_answer("5", done_tool="submit")
    assert p.evaluate([{"task": "q", "expected": "5"}])["mean_score"] == 1.0


def test_evaluate_can_still_use_the_loose_scorer():
    p = _tool_then_answer("7")
    report = p.evaluate([{"task": "q", "expected": "5"}], scorer=answer_match)
    assert report["mean_score"] == 1.0  # old behaviour: the tool's "5" counts


def test_evaluate_reports_mean_and_emits_event():
    p = _project(answer="42")
    report = p.evaluate([{"task": "q1", "expected": "42"}, {"task": "q2", "expected": "99"}])
    assert report["n"] == 2
    assert report["mean_score"] == 0.5
    eval_events = [ev for ev in p.events() if ev.kind == "eval_done"]
    assert eval_events and eval_events[0].data["mean_score"] == 0.5


# ---------- Task 4 ----------


def test_heal_on_empty_project_finds_nothing():
    p = _project()
    assert p.heal() == []


def test_exports():
    from agenttune.agentic import LifecycleEvent as L
    from agenttune.agentic import Project as P

    assert P is Project and L is LifecycleEvent
