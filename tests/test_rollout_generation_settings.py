"""Tests verifying transformers rollout generation settings across GRPO, RLOO, BCO, and DPO."""

from __future__ import annotations

import logging
import types
from unittest.mock import MagicMock

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import GenerationConfig, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer
from trl.experimental.bco.bco_config import BCOConfig

from agenttune.agentic.rollout_engines.rollout_factory import create_rollout_fn
from agenttune.backends.trl.agentic.bco.agentic_bco import TrlAgenticBCO
from agenttune.backends.trl.agentic.dpo.agentic_dpo import TrlAgenticDPO
from agenttune.backends.trl.agentic.grpo.agentic_grpo import TrlAgenticGrpo
from agenttune.backends.trl.agentic.rloo.agentic_rloo import TrlAgenticRloo


def _dummy_tool(x: str) -> str:
    """Return input unchanged for tool-enabled rollout construction."""
    return x


def _dummy_reward(completions, **kwargs) -> list[float]:
    return [1.0 if i % 2 == 0 else -1.0 for i, _ in enumerate(completions)]


def _bco_or_dpo_reward(responses, prompts=None, **kwargs) -> list[float]:
    return [1.0 if i % 2 == 0 else -1.0 for i, _ in enumerate(responses)]


def _tiny_model_and_tokenizer(
    tmp_path,
    name: str = "tiny_gpt2",
    instruct_gen_config: bool = False,
) -> tuple[GPT2LMHeadModel, PreTrainedTokenizerFast]:
    model_dir = tmp_path / name
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: idx for idx, ch in enumerate(alphabet)}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()

    pad_tok, eos_tok = "<|pad|>", "<|endoftext|>"
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        eos_token=eos_tok,
        pad_token=pad_tok,
    )
    tok.add_special_tokens({"eos_token": eos_tok, "pad_token": pad_tok})
    tok.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    cfg = GPT2Config(
        vocab_size=len(tok),
        n_positions=128,
        n_embd=32,
        n_layer=1,
        n_head=2,
        bos_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = GPT2LMHeadModel(cfg).eval()
    if instruct_gen_config:
        model.generation_config = GenerationConfig(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            min_p=0.05,
            do_sample=True,
            bos_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    loaded_model = GPT2LMHeadModel.from_pretrained(model_dir).eval()
    loaded_tok = PreTrainedTokenizerFast.from_pretrained(model_dir)
    return loaded_model, loaded_tok


def _spy_generate(model: GPT2LMHeadModel) -> list[dict]:
    recorded: list[dict] = []
    orig_generate = model.generate

    def wrapped_generate(*args, **kwargs):
        recorded.append(dict(kwargs))
        return orig_generate(*args, **kwargs)

    model.generate = wrapped_generate  # type: ignore[method-assign]
    return recorded


def _gen_param(recorded_call: dict, key: str):
    if key in recorded_call:
        return recorded_call[key]
    gc = recorded_call.get("generation_config")
    return getattr(gc, key, None) if gc is not None else None


# ── Unit tests for generation parameter resolution & generate_kwargs ────────


def test_resolve_precedence_and_defaults():
    from agenttune.agentic.rollout_engines.rollout_factory import _resolve_trainer_generation_params

    assert _resolve_trainer_generation_params(object()) == (256, 0.7)

    # Mock attributes must not be treated as real numeric settings.
    mock_trainer = MagicMock()
    assert _resolve_trainer_generation_params(mock_trainer) == (256, 0.7)

    # Booleans and None values must be ignored in favour of real values below them.
    gc_trainer = types.SimpleNamespace(
        _max_new_tokens=True,
        _temperature=False,
        args=types.SimpleNamespace(
            max_completion_length=None, response_length=48, temperature=0.35
        ),
        generation_config=GenerationConfig(max_new_tokens=99, temperature=0.9),
    )
    assert _resolve_trainer_generation_params(gc_trainer) == (48, 0.35)

    # Private AgentTune overrides beat trainer.args (needed by PPO epsilon-temp & DPO/BCO).
    override_trainer = types.SimpleNamespace(
        _max_new_tokens=20,
        _temperature=1e-7,
        args=types.SimpleNamespace(max_completion_length=128, temperature=0.0),
    )
    assert _resolve_trainer_generation_params(override_trainer) == (20, pytest.approx(1e-7))

    # Per-call gen_kwargs wins over everything.
    assert _resolve_trainer_generation_params(
        override_trainer, {"max_completion_length": 12, "temperature": 0.2}
    ) == (12, 0.2)


def test_resolve_validation_rejects_invalid_values():
    from agenttune.agentic.rollout_engines.rollout_factory import (
        _build_trainer_generate_kwargs,
        _resolve_trainer_generation_params,
    )

    with pytest.raises(ValueError, match="max_new_tokens"):
        _resolve_trainer_generation_params(types.SimpleNamespace(_max_new_tokens=0))
    with pytest.raises(ValueError, match="temperature"):
        _resolve_trainer_generation_params(types.SimpleNamespace(_temperature=-0.1))
    with pytest.raises(ValueError, match="finite"):
        _resolve_trainer_generation_params(types.SimpleNamespace(_temperature=float("nan")))
    with pytest.raises(ValueError, match="finite"):
        _resolve_trainer_generation_params(types.SimpleNamespace(_max_new_tokens=float("inf")))

    tok = types.SimpleNamespace(pad_token_id=0, eos_token_id=2)
    enc = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}
    with pytest.raises(ValueError, match="do_sample=True requires temperature > 0"):
        _build_trainer_generate_kwargs(
            enc,
            types.SimpleNamespace(_temperature=0.0),
            tok,
            {"do_sample": True},
        )


def test_build_generate_kwargs_greedy_clears_copied_generation_config():
    from agenttune.agentic.rollout_engines.rollout_factory import _build_trainer_generate_kwargs

    orig_gc = GenerationConfig(
        max_new_tokens=256,
        temperature=0.0,
        top_p=0.95,
        top_k=50,
        min_p=0.05,
        do_sample=True,
    )
    trainer = types.SimpleNamespace(
        args=types.SimpleNamespace(max_completion_length=16, temperature=0.0),
        generation_config=orig_gc,
    )
    tok = types.SimpleNamespace(pad_token_id=0, eos_token_id=2)
    enc = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

    gen_kw = _build_trainer_generate_kwargs(enc, trainer, tok, None)

    # Real GenerationConfig is passed alone to avoid transformers deprecation warnings.
    assert set(gen_kw.keys()) == {"input_ids", "attention_mask", "generation_config"}
    copied_gc = gen_kw["generation_config"]
    assert copied_gc is not orig_gc
    assert copied_gc.max_new_tokens == 16
    assert copied_gc.do_sample is False
    assert copied_gc.pad_token_id == 0
    assert copied_gc.disable_compile is True
    assert copied_gc.temperature == 1.0
    assert copied_gc.top_p == 1.0
    assert copied_gc.top_k == 50
    assert copied_gc.min_p is None

    # Original trainer.generation_config was not mutated.
    assert orig_gc.max_new_tokens == 256
    assert orig_gc.temperature == 0.0
    assert orig_gc.top_p == 0.95
    assert orig_gc.do_sample is True


def test_build_generate_kwargs_forwards_gen_kwargs_and_preserves_ppo_epsilon():
    from agenttune.agentic.rollout_engines.rollout_factory import _build_trainer_generate_kwargs

    tok = types.SimpleNamespace(pad_token_id=1, eos_token_id=2)
    enc = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

    # PPO sets _temperature = ppo_config.temperature + 1e-7 so logprobs match.
    ppo_trainer = types.SimpleNamespace(_max_new_tokens=11, _temperature=1e-7)
    ppo_kw = _build_trainer_generate_kwargs(enc, ppo_trainer, tok, None)
    assert ppo_kw["max_new_tokens"] == 11
    assert ppo_kw["do_sample"] is True
    assert ppo_kw["temperature"] == pytest.approx(1e-7)

    # Path A honours explicit do_sample=False, sampling extras, and stop_strings.
    gc_trainer = types.SimpleNamespace(generation_config=GenerationConfig())
    sampled_kw = _build_trainer_generate_kwargs(
        enc,
        gc_trainer,
        tok,
        {"temperature": 0.4, "top_p": 0.9, "repetition_penalty": 1.15, "stop_strings": ["DONE"]},
    )
    assert sampled_kw["tokenizer"] is tok
    assert sampled_kw["generation_config"].temperature == 0.4
    assert sampled_kw["generation_config"].top_p == 0.9
    assert sampled_kw["generation_config"].repetition_penalty == 1.15
    assert sampled_kw["generation_config"].stop_strings == ["DONE"]

    greedy_kw = _build_trainer_generate_kwargs(
        enc,
        gc_trainer,
        tok,
        {"temperature": 0.7, "do_sample": False, "top_p": 0.8},
    )
    assert greedy_kw["generation_config"].do_sample is False
    assert greedy_kw["generation_config"].top_p == 1.0


def test_configure_trainer_rollout_generation_skips_none_values():
    from agenttune.agentic.rollout_engines.rollout_factory import (
        configure_trainer_rollout_generation,
    )

    trainer = types.SimpleNamespace(args=None)
    configure_trainer_rollout_generation(
        trainer,
        {"max_completion_length": None, "max_new_tokens": 37, "temperature": None},
    )
    assert trainer._max_new_tokens == 37
    assert trainer._temperature == 0.7


# ── End-to-end trainer + create_rollout_fn tests on real tiny GPT2 CPU ──────


@pytest.mark.parametrize(
    "extra_kwargs,expected_len,expected_temp,expected_sample",
    [
        ({"max_completion_length": 7, "temperature": 0.35}, 7, 0.35, True),
        ({"max_new_tokens": 9, "temperature": 0.0}, 9, 1.0, False),
        ({"max_completion_length": None, "max_new_tokens": 6, "temperature": None}, 6, 0.7, True),
    ],
)
def test_grpo_rollout_honours_max_completion_length_and_temperature(
    tmp_path, extra_kwargs, expected_len, expected_temp, expected_sample
):
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    recorded = _spy_generate(model)
    ds = Dataset.from_dict({"prompt": ["solve 2+2", "solve 3+3"]})

    agent = TrlAgenticGrpo(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_dummy_reward,
        tools=[_dummy_tool],
        num_generations=2,
        per_device_train_batch_size=2,
        output_dir=str(tmp_path / "grpo"),
        report_to="none",
        **extra_kwargs,
    )
    agent.setup_data()
    agent.setup_trainer()

    # Exercise GRPOTrainer's patched _generate_single_turn path directly.
    prompt_ids, completion_ids, *_ = agent.trainer._generate_single_turn(["solve 2+2"])
    assert len(prompt_ids) == 1
    assert len(recorded) >= 1
    assert _gen_param(recorded[0], "max_new_tokens") == expected_len
    assert _gen_param(recorded[0], "do_sample") is expected_sample
    assert _gen_param(recorded[0], "temperature") == expected_temp
    assert 1 <= len(completion_ids[0]) <= expected_len


def test_grpo_multiturn_rollout_consistent_across_turns(tmp_path):
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    recorded: list[dict] = []
    orig_generate = model.generate
    call_idx = 0

    def two_turn_generate(*args, **kwargs):
        nonlocal call_idx
        recorded.append(dict(kwargs))
        out = orig_generate(*args, **kwargs)
        if call_idx == 0:
            # Emit a Qwen/XML-style tool call on turn 0 so turn 1 runs too.
            tc = tok.encode(
                '<tool_call>{"name": "_dummy_tool", "arguments": {"x": "ok"}}</tool_call>',
                add_special_tokens=False,
            )
            prompt_len = kwargs["input_ids"].shape[1]
            out = torch.cat(
                [out[:, :prompt_len], torch.tensor([tc], dtype=out.dtype, device=out.device)],
                dim=1,
            )
        call_idx += 1
        return out

    model.generate = two_turn_generate  # type: ignore[method-assign]
    ds = Dataset.from_dict({"prompt": ["use tool", "use tool 2"]})

    agent = TrlAgenticGrpo(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_dummy_reward,
        tools=[_dummy_tool],
        max_completion_length=9,
        temperature=0.35,
        max_steps_per_turn=3,
        num_generations=2,
        per_device_train_batch_size=2,
        output_dir=str(tmp_path / "grpo_mt"),
        report_to="none",
    )
    agent.setup_data()
    agent.setup_trainer()
    orig_gc = agent.trainer.generation_config

    out = agent.trainer.rollout_func(["use tool"], agent.trainer)
    assert len(recorded) == 2
    for turn_call in recorded:
        assert _gen_param(turn_call, "max_new_tokens") == 9
        assert _gen_param(turn_call, "temperature") == 0.35
        assert _gen_param(turn_call, "do_sample") is True
    assert len(out["trajectories"][0].steps) >= 2
    assert agent.trainer.generation_config is orig_gc


def test_grpo_raw_trl_trainer_with_create_rollout_fn(tmp_path):
    model, tok = _tiny_model_and_tokenizer(tmp_path, instruct_gen_config=True)
    recorded = _spy_generate(model)
    ds = Dataset.from_dict({"prompt": ["hi", "hello"]})
    rollout_fn = create_rollout_fn(tools=[_dummy_tool], max_steps=1)

    trainer = GRPOTrainer(
        model=model,
        args=GRPOConfig(
            output_dir=str(tmp_path / "raw_grpo"),
            max_completion_length=6,
            temperature=0.25,
            num_generations=2,
            per_device_train_batch_size=2,
            report_to="none",
        ),
        reward_funcs=_dummy_reward,
        train_dataset=ds,
        processing_class=tok,
    )

    out = rollout_fn(["hi"], trainer=trainer)
    assert len(recorded) == 1
    assert _gen_param(recorded[0], "max_new_tokens") == 6
    assert _gen_param(recorded[0], "temperature") == 0.25
    assert _gen_param(recorded[0], "do_sample") is True
    assert 1 <= len(out["completion_ids"][0]) <= 6

    # Runtime override via gen_kwargs does not mutate trainer.generation_config.
    out2 = rollout_fn(["hi"], trainer=trainer, max_new_tokens=4, temperature=0.0)
    assert _gen_param(recorded[1], "max_new_tokens") == 4
    assert _gen_param(recorded[1], "do_sample") is False
    assert 1 <= len(out2["completion_ids"][0]) <= 4
    assert trainer.generation_config.max_new_tokens == 6
    assert trainer.generation_config.temperature == 0.25


def test_wrappers_honour_explicit_trl_config_args(tmp_path):
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    recorded = _spy_generate(model)
    ds = Dataset.from_dict({"prompt": ["p1", "p2"]})

    grpo = TrlAgenticGrpo(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_dummy_reward,
        tools=[_dummy_tool],
        args=GRPOConfig(
            output_dir=str(tmp_path / "grpo_args"),
            max_completion_length=5,
            temperature=0.15,
            num_generations=2,
            per_device_train_batch_size=2,
            report_to="none",
        ),
    )
    grpo.setup_data()
    grpo.setup_trainer()
    grpo.trainer.rollout_func(["p1"], grpo.trainer)
    assert _gen_param(recorded[-1], "max_new_tokens") == 5
    assert _gen_param(recorded[-1], "temperature") == 0.15

    rloo = TrlAgenticRloo(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_dummy_reward,
        tools=[_dummy_tool],
        args=RLOOConfig(
            output_dir=str(tmp_path / "rloo_args"),
            max_completion_length=7,
            temperature=0.4,
            num_generations=2,
            per_device_train_batch_size=2,
            report_to="none",
        ),
    )
    rloo.setup_data()
    rloo.setup_trainer()
    rloo.trainer.rollout_func(["p1"], rloo.trainer)
    assert _gen_param(recorded[-1], "max_new_tokens") == 7
    assert _gen_param(recorded[-1], "temperature") == 0.4

    bco = TrlAgenticBCO(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_bco_or_dpo_reward,
        use_rollouts=True,
        num_generations=1,
        prompts_per_epoch=2,
        args=BCOConfig(
            output_dir=str(tmp_path / "bco_args"),
            max_completion_length=6,
            per_device_train_batch_size=2,
            report_to="none",
        ),
        temperature=0.5,
    )
    bco.setup_data()
    bco.setup_trainer()
    bco.trainer._rollout_fn(prompts=["p1"], trainer=bco.trainer)
    assert _gen_param(recorded[-1], "max_new_tokens") == 6
    assert _gen_param(recorded[-1], "temperature") == 0.5


@pytest.mark.parametrize(
    "extra_kwargs,expected_len,expected_temp,expected_sample",
    [
        ({"max_completion_length": 8, "temperature": 0.25}, 8, 0.25, True),
        ({"max_new_tokens": 5, "temperature": 0.0}, 5, 1.0, False),
    ],
)
def test_rloo_rollout_honours_max_completion_length_and_temperature(
    tmp_path, extra_kwargs, expected_len, expected_temp, expected_sample
):
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    recorded = _spy_generate(model)
    ds = Dataset.from_dict({"prompt": ["p1", "p2"]})

    agent = TrlAgenticRloo(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_dummy_reward,
        tools=[_dummy_tool],
        num_generations=2,
        per_device_train_batch_size=2,
        output_dir=str(tmp_path / "rloo"),
        report_to="none",
        **extra_kwargs,
    )
    agent.setup_data()
    agent.setup_trainer()

    completion_ids = agent.trainer._generate_single_turn(["p1"])
    assert len(completion_ids) == 1
    assert len(recorded) >= 1
    assert _gen_param(recorded[0], "max_new_tokens") == expected_len
    assert _gen_param(recorded[0], "do_sample") is expected_sample
    assert _gen_param(recorded[0], "temperature") == expected_temp
    assert 1 <= len(completion_ids[0]) <= expected_len


def test_rloo_raw_trl_trainer_with_create_rollout_fn(tmp_path):
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    recorded = _spy_generate(model)
    ds = Dataset.from_dict({"prompt": ["p1", "p2"]})
    rollout_fn = create_rollout_fn(tools=[_dummy_tool], max_steps=1)

    trainer = RLOOTrainer(
        model=model,
        args=RLOOConfig(
            output_dir=str(tmp_path / "raw_rloo"),
            max_completion_length=10,
            temperature=0.45,
            num_generations=2,
            per_device_train_batch_size=2,
            report_to="none",
        ),
        reward_funcs=_dummy_reward,
        train_dataset=ds,
        processing_class=tok,
    )

    out = rollout_fn(["p1"], trainer=trainer)
    assert len(recorded) == 1
    assert _gen_param(recorded[0], "max_new_tokens") == 10
    assert _gen_param(recorded[0], "temperature") == 0.45
    assert 1 <= len(out["completion_ids"][0]) <= 10


@pytest.mark.parametrize(
    "extra_kwargs,expected_len,expected_temp,expected_sample",
    [
        ({"max_completion_length": 8, "temperature": 0.4}, 8, 0.4, True),
        ({"max_new_tokens": 6, "temperature": 0.0}, 6, None, False),
    ],
)
def test_bco_rollout_honours_max_completion_length_and_temperature(
    tmp_path, extra_kwargs, expected_len, expected_temp, expected_sample
):
    model, tok = _tiny_model_and_tokenizer(tmp_path, instruct_gen_config=True)
    recorded = _spy_generate(model)
    ds = Dataset.from_dict({"prompt": ["p1", "p2"]})

    agent = TrlAgenticBCO(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_bco_or_dpo_reward,
        use_rollouts=True,
        num_generations=1,
        prompts_per_epoch=2,
        per_device_train_batch_size=2,
        max_steps=1,
        output_dir=str(tmp_path / "bco"),
        report_to="none",
        **extra_kwargs,
    )
    agent.setup_data()
    agent.setup_trainer()

    out = agent.trainer._rollout_fn(prompts=["p1"], trainer=agent.trainer)
    assert len(recorded) >= 1
    assert recorded[0]["max_new_tokens"] == expected_len
    assert recorded[0]["do_sample"] is expected_sample
    assert recorded[0].get("temperature") == expected_temp
    assert 1 <= len(out["completion_ids"][0]) <= expected_len

    # Verify _OnlineBCOTrainer._generate_bco_dataset() propagates settings too.
    recorded.clear()
    agent.trainer._generate_bco_dataset()
    assert len(recorded) >= 1
    assert all(call["max_new_tokens"] == expected_len for call in recorded)
    assert all(call["do_sample"] is expected_sample for call in recorded)
    assert all(call.get("temperature") == expected_temp for call in recorded)


def test_bco_greedy_is_deterministic_without_transformers_flag_warnings(tmp_path, caplog):
    model, tok = _tiny_model_and_tokenizer(tmp_path, instruct_gen_config=True)
    ds = Dataset.from_dict({"prompt": ["deterministic test", "other"]})

    agent = TrlAgenticBCO(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_bco_or_dpo_reward,
        use_rollouts=True,
        max_completion_length=6,
        temperature=0.0,
        num_generations=1,
        prompts_per_epoch=2,
        per_device_train_batch_size=2,
        max_steps=1,
        output_dir=str(tmp_path / "bco_det"),
        report_to="none",
    )
    agent.setup_data()
    agent.setup_trainer()

    with caplog.at_level(logging.WARNING, logger="transformers"):
        r1 = agent.trainer._rollout_fn(prompts=["deterministic test"], trainer=agent.trainer)
        r2 = agent.trainer._rollout_fn(prompts=["deterministic test"], trainer=agent.trainer)

    assert r1["completion_ids"] == r2["completion_ids"]
    assert "generation flags are not valid" not in caplog.text


@pytest.mark.parametrize(
    "extra_kwargs,expected_len,expected_temp,expected_sample",
    [
        ({"max_completion_length": 7, "temperature": 0.3}, 7, 0.3, True),
        ({"max_new_tokens": 9, "temperature": 0.0}, 9, None, False),
    ],
)
def test_dpo_rollout_honours_max_completion_length_and_temperature(
    tmp_path, extra_kwargs, expected_len, expected_temp, expected_sample
):
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    recorded = _spy_generate(model)
    ds = Dataset.from_dict({"prompt": ["p1", "p2"]})

    agent = TrlAgenticDPO(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_bco_or_dpo_reward,
        use_rollouts=True,
        num_generations=2,
        per_device_train_batch_size=1,
        max_steps=1,
        output_dir=str(tmp_path / "dpo"),
        report_to="none",
        **extra_kwargs,
    )
    agent.setup_data()
    agent.setup_trainer()

    # Exercise DPOTrainer's patched training_step rollout path end-to-end.
    agent.trainer.train()
    assert len(recorded) >= 2
    assert recorded[0]["max_new_tokens"] == expected_len
    assert recorded[0]["do_sample"] is expected_sample
    assert recorded[0].get("temperature") == expected_temp

    # Verify non-empty paired batch length bounds directly when rewards differ.
    dpo_batch = agent.trainer.rollout_func(["p1"], trainer=agent.trainer)
    assert len(dpo_batch["chosen_ids"]) == 1
    assert 1 <= len(dpo_batch["chosen_ids"][0]) <= expected_len
    assert 1 <= len(dpo_batch["rejected_ids"][0]) <= expected_len
