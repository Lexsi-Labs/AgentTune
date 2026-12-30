"""
Tests for Path B DeploymentGate.

Week 1: test-set builder from a realistic fixture audit log (APPROVE/COMPLETE/
PASS successes, DENY failure, incomplete-with-error).
Week 2: score_model pass-rate + compare_models A/B scoring (model-agnostic via
an injected runner fn — no GPU needed).
"""

from pathlib import Path

import pytest

from agenttune.decide.closed_loop.deployment_gate import ABComparison, DeploymentGate

FIXTURE = Path(__file__).parent / "deployment_gate_audit.jsonl"


def test_build_test_set_from_successful_runs():
    gate = DeploymentGate(seed=0)
    # 3 successful runs in the fixture: pipe_001 (APPROVE), pipe_002 (COMPLETE),
    # pipe_005 (PASS). pipe_003 (DENY) and pipe_004 (error/incomplete) excluded.
    test_set = gate.build_test_set(str(FIXTURE), min_samples=1, max_samples=200)
    pids = {tc["pipeline_id"] for tc in test_set}
    assert pids == {"pipe_001", "pipe_002", "pipe_005"}
    verdicts = {tc["expected_verdict"] for tc in test_set}
    assert verdicts == {"APPROVE", "COMPLETE", "PASS"}


def test_build_test_set_correlates_stages():
    gate = DeploymentGate(seed=0)
    test_set = gate.build_test_set(str(FIXTURE), min_samples=1, max_samples=200)
    by_pid = {tc["pipeline_id"]: tc for tc in test_set}

    case = by_pid["pipe_001"]
    assert case["input_text"] == "Review KYC for Alice"
    assert case["template_id"] == "bfsi/kyc_triage"
    assert case["episode_reward"] == pytest.approx(0.95)
    # Both stages of the pipeline are recovered.
    assert set(case["expected_stage_outputs"].keys()) == {"extract", "decide"}
    assert case["expected_stage_outputs"]["decide"] == {"verdict": "APPROVE"}


def test_build_test_set_min_samples():
    gate = DeploymentGate(seed=0)
    # Only 3 successful runs exist; requiring 10 yields an empty set.
    test_set = gate.build_test_set(str(FIXTURE), min_samples=10, max_samples=200)
    assert test_set == []


def test_build_test_set_max_samples():
    gate = DeploymentGate(seed=0)
    test_set = gate.build_test_set(str(FIXTURE), min_samples=1, max_samples=2)
    assert len(test_set) == 2  # capped


def test_build_test_set_missing_file():
    gate = DeploymentGate(seed=0)
    assert gate.build_test_set("/nonexistent/audit.jsonl") == []


def test_build_test_set_reads_audit_writer_log(tmp_path):
    from agenttune.decide.audit import AuditWriter
    from agenttune.decide.state import PipelineState

    audit_path = tmp_path / "audit.jsonl"
    state = PipelineState(
        pipeline_id="pipe_real",
        template_id="bfsi/kyc_triage",
        template_version="1.0.0",
        input_text="Review KYC for Alice",
        input_hash="abc123",
        config={},
    )
    writer = AuditWriter(str(audit_path))
    writer.log_stage(
        state,
        {"id": "extract", "type": "llm_call"},
        {"output": {"entities": ["Alice"]}},
    )
    state.stage_outputs = {"extract": {"entities": ["Alice"]}}
    state.stage_iterations = {"extract": 1}
    state.step_count = 1
    state.verdict = "APPROVE"
    state.is_complete = True
    writer.write(state)

    test_set = DeploymentGate(seed=0).build_test_set(str(audit_path), min_samples=1)
    assert len(test_set) == 1
    case = test_set[0]
    assert case["pipeline_id"] == "pipe_real"
    assert case["input_text"] == "Review KYC for Alice"
    assert case["expected_verdict"] == "APPROVE"
    assert case["expected_stage_outputs"] == {"extract": {"entities": ["Alice"]}}


def test_full_loop_deploys_using_a_test_set_built_from_a_real_audit_log(tmp_path):
    from agenttune.decide.audit import AuditWriter
    from agenttune.decide.closed_loop import (
        FullClosedLoop,
        GateConfig,
        PathAConfig,
        RetrainingTrigger,
        TriggerConfig,
    )
    from agenttune.decide.closed_loop.contracts import TrainingExample
    from agenttune.decide.state import PipelineState

    audit_path = tmp_path / "audit.jsonl"
    writer = AuditWriter(str(audit_path))
    runs = [("ok_1", "APPROVE", None), ("denied", "DENY", None), ("broken", None, "boom")]
    for pid, verdict, error in runs:
        state = PipelineState(
            pipeline_id=pid,
            template_id="bfsi/kyc_triage",
            template_version="1.0.0",
            input_text=f"input for {pid}",
            input_hash="h",
            config={},
        )
        writer.log_stage(state, {"id": "extract", "type": "llm_call"}, {"output": {"k": pid}})
        state.verdict, state.error, state.is_complete = verdict, error, error is None
        writer.write(state)

    deployed = []
    loop = FullClosedLoop(
        path_a=PathAConfig(
            audit_log_path=str(audit_path),
            classifier_model="stub/model",
            generator_model="stub/model",
        ),
        retrain_job=lambda examples: {"path": "/models/new"},
        build_model_runner=lambda path: lambda text: "APPROVE",
        old_model_runner=lambda text: "DENY",
        trigger=RetrainingTrigger(
            TriggerConfig(
                total_failures_threshold=1,
                dominance_ratio=1.0,
                min_examples_ready=1,
                max_buffer_size=100,
            )
        ),
        gate_cfg=GateConfig(config_path="cfg.yaml", min_test_samples=1),
        deploy_fn=lambda config_path, trained_path: deployed.append(trained_path),
        rollback_fn=lambda config_path: None,
    )

    # Only the one successful run is a test case; the denied and errored runs are not.
    assert [tc["pipeline_id"] for tc in loop.test_set] == ["ok_1"]

    loop.runner.submit(
        TrainingExample(
            trajectory_id="t1",
            original_failure_type="tool_crash",
            root_cause="wrong_tool",
            prompt=[{"role": "user", "content": "x"}],
            chosen=[{"role": "assistant", "content": "right"}],
            rejected=[{"role": "assistant", "content": "wrong"}],
        )
    )
    assert loop.tick().retrain_started
    loop.wait_for_retrain(timeout=5)

    assert loop.last_decision.approved
    assert deployed == ["/models/new"]


# ---------------------------------------------------------------------------
# Week 2 — score_model pass rate + compare_models A/B
# ---------------------------------------------------------------------------


def _perfect_runner(test_set):
    """A runner that returns the exact expected verdict for each input."""
    lookup = {tc["input_text"]: tc["expected_verdict"] for tc in test_set}
    return lambda input_text: lookup.get(input_text)


def test_score_model_perfect():
    gate = DeploymentGate(seed=0)
    ts = gate.build_test_set(str(FIXTURE), min_samples=1)
    score = gate.score_model(ts, _perfect_runner(ts))
    assert score == 1.0


def test_score_model_all_wrong():
    gate = DeploymentGate(seed=0)
    ts = gate.build_test_set(str(FIXTURE), min_samples=1)
    score = gate.score_model(ts, lambda _i: "DENY")  # never matches a passing verdict
    assert score == 0.0


def test_score_model_partial_and_runner_crash():
    gate = DeploymentGate(seed=0)
    ts = gate.build_test_set(str(FIXTURE), min_samples=1)  # 3 cases

    # Correct on the first case, crash on the rest → 1/3.
    correct_input = ts[0]["input_text"]
    correct_verdict = ts[0]["expected_verdict"]

    def flaky(input_text):
        if input_text == correct_input:
            return correct_verdict
        raise RuntimeError("model crashed")

    score = gate.score_model(ts, flaky)
    assert score == pytest.approx(1 / 3, abs=1e-3)


def test_score_model_empty_returns_none():
    gate = DeploymentGate(seed=0)
    assert gate.score_model([], lambda _i: "APPROVE") is None


def test_empty_test_set_blocks():
    """With nothing to score, the gate must not approve a model it never tested."""
    gate = DeploymentGate(seed=0)
    decision = gate.evaluate_decision([], lambda _i: "DENY", lambda _i: "APPROVE")
    assert decision.approved is False
    assert "empty test set" in decision.reason
    assert decision.num_cases == 0


def test_apply_decision_default_deploy_fn_uses_bridge_argument_names(monkeypatch):
    """The default deploy path must call the bridge with ``trained_model_path``."""
    import agenttune.decide.model_deployment as model_deployment

    calls = {}

    def fake_deploy(trained_model_path, config_path, backend="transformers"):
        calls.update(trained_model_path=trained_model_path, config_path=config_path)

    monkeypatch.setattr(model_deployment, "deploy_trained_model", fake_deploy)
    gate = DeploymentGate(seed=0)
    ts = gate.build_test_set(str(FIXTURE), min_samples=1)
    decision = gate.evaluate_decision(ts, _perfect_runner(ts), _perfect_runner(ts))
    assert decision.approved is True
    assert gate.apply_decision(decision, "cfg.yaml", trained_path="/models/new") == "deployed"
    assert calls == {"trained_model_path": "/models/new", "config_path": "cfg.yaml"}


def test_compare_models_new_better():
    gate = DeploymentGate(seed=0)
    ts = gate.build_test_set(str(FIXTURE), min_samples=1)

    def old_fn(_i):
        return "DENY"  # 0.0

    new_fn = _perfect_runner(ts)  # 1.0
    cmp = gate.compare_models(ts, old_fn, new_fn)
    assert isinstance(cmp, ABComparison)
    assert cmp.old_score == 0.0
    assert cmp.new_score == 1.0
    assert cmp.delta == 1.0
    assert cmp.new_is_better is True
    assert cmp.recommendation == "deploy"


def test_compare_models_new_worse_keeps_old():
    gate = DeploymentGate(seed=0)
    ts = gate.build_test_set(str(FIXTURE), min_samples=1)
    old_fn = _perfect_runner(ts)  # 1.0

    def new_fn(_i):
        return "DENY"  # 0.0

    cmp = gate.compare_models(ts, old_fn, new_fn)
    assert cmp.new_is_better is False
    assert cmp.recommendation == "keep_old"
    assert cmp.delta == -1.0


def test_compare_models_tie_keeps_old():
    gate = DeploymentGate(seed=0)
    ts = gate.build_test_set(str(FIXTURE), min_samples=1)
    runner = _perfect_runner(ts)
    cmp = gate.compare_models(ts, runner, runner)  # identical → tie
    assert cmp.delta == 0.0
    assert cmp.new_is_better is False
    assert cmp.recommendation == "keep_old"
