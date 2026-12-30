"""The transformers rollout generates with the configured length and temperature (GRPO, RLOO, BCO, DPO)."""

from __future__ import annotations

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
        n_positions=4096,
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


# ── End-to-end trainer + create_rollout_fn tests on real tiny GPT2 CPU ──────


@pytest.mark.parametrize(
    "extra_kwargs,expected_len,expected_temp,expected_sample",
    [
        ({"max_completion_length": 7, "temperature": 0.35}, 7, 0.35, True),
        ({"max_new_tokens": 9, "temperature": 0.0}, 9, 0.0, False),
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
        bf16=False,
        use_cpu=True,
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
        bf16=False,
        use_cpu=True,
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
            bf16=False,
            use_cpu=True,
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
        use_cpu=True,
        bf16=False,
        args=GRPOConfig(
            output_dir=str(tmp_path / "grpo_args"),
            max_completion_length=5,
            temperature=0.15,
            num_generations=2,
            per_device_train_batch_size=2,
            report_to="none",
            bf16=False,
            use_cpu=True,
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
        use_cpu=True,
        bf16=False,
        args=RLOOConfig(
            output_dir=str(tmp_path / "rloo_args"),
            max_completion_length=7,
            temperature=0.4,
            num_generations=2,
            per_device_train_batch_size=2,
            report_to="none",
            bf16=False,
            use_cpu=True,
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
        use_cpu=True,
        bf16=False,
        args=BCOConfig(
            output_dir=str(tmp_path / "bco_args"),
            max_completion_length=6,
            per_device_train_batch_size=2,
            report_to="none",
            bf16=False,
            use_cpu=True,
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
        ({"max_new_tokens": 5, "temperature": 0.0}, 5, 0.0, False),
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
        bf16=False,
        use_cpu=True,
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
            bf16=False,
            use_cpu=True,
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
        bf16=False,
        use_cpu=True,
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


@pytest.mark.parametrize(
    "extra_kwargs,expected_len,expected_temp,expected_sample",
    [
        ({"max_new_tokens": 7, "temperature": 0.3}, 7, 0.3, True),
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
        bf16=False,
        use_cpu=True,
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


def test_generation_kwargs_override_max_completion_length_and_temperature(tmp_path):
    # TRL applies `generation_kwargs` on top of the config fields, so the rollout
    # must use the generation config's values and not the config fields.
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    recorded = _spy_generate(model)
    ds = Dataset.from_dict({"prompt": ["p1", "p2"]})

    agent = TrlAgenticGrpo(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=_dummy_reward,
        tools=[_dummy_tool],
        max_completion_length=9,
        temperature=0.35,
        generation_kwargs={"max_new_tokens": 5, "temperature": 0.1},
        num_generations=2,
        per_device_train_batch_size=2,
        output_dir=str(tmp_path / "grpo_gk"),
        report_to="none",
        bf16=False,
        use_cpu=True,
    )
    agent.setup_data()
    agent.setup_trainer()
    agent.trainer.rollout_func(["p1"], agent.trainer)
    assert _gen_param(recorded[0], "max_new_tokens") == 5
    assert _gen_param(recorded[0], "temperature") == 0.1


def _bco_agent(tmp_path, model, tok, **kwargs):
    agent = TrlAgenticBCO(
        model=model,
        processing_class=tok,
        train_dataset=Dataset.from_dict({"prompt": ["p1", "p2"]}),
        reward_funcs=_bco_or_dpo_reward,
        use_rollouts=True,
        num_generations=1,
        prompts_per_epoch=2,
        per_device_train_batch_size=2,
        output_dir=str(tmp_path / "bco_str"),
        report_to="none",
        bf16=False,
        use_cpu=True,
        **kwargs,
    )
    agent.setup_data()
    agent.setup_trainer()
    return agent


def test_numeric_strings_are_converted_not_ignored(tmp_path):
    # Values read from a CLI or a YAML file arrive as strings.
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    recorded = _spy_generate(model)
    agent = _bco_agent(tmp_path, model, tok, max_new_tokens="6", temperature="0.4")
    agent.trainer._rollout_fn(prompts=["p1"], trainer=agent.trainer)
    assert recorded[0]["max_new_tokens"] == 6
    assert recorded[0]["temperature"] == 0.4
    assert recorded[0]["do_sample"] is True


def test_string_zero_temperature_is_greedy(tmp_path):
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    recorded = _spy_generate(model)
    agent = _bco_agent(tmp_path, model, tok, max_new_tokens="6", temperature="0")
    agent.trainer._rollout_fn(prompts=["p1"], trainer=agent.trainer)
    assert recorded[0]["max_new_tokens"] == 6
    assert recorded[0]["do_sample"] is False


@pytest.mark.parametrize(
    "attr,bad",
    [
        ("_max_new_tokens", "many"),
        ("_max_new_tokens", 6.5),
        ("_max_new_tokens", True),
        ("_temperature", "hot"),
        ("_temperature", True),
        ("_temperature", -0.5),
    ],
)
def test_non_numeric_settings_raise_a_clear_error(tmp_path, attr, bad):
    model, tok = _tiny_model_and_tokenizer(tmp_path)
    agent = TrlAgenticDPO(
        model=model,
        processing_class=tok,
        train_dataset=Dataset.from_dict({"prompt": ["p1", "p2"]}),
        reward_funcs=_bco_or_dpo_reward,
        use_rollouts=True,
        num_generations=2,
        per_device_train_batch_size=1,
        max_steps=1,
        output_dir=str(tmp_path / "dpo_bad"),
        report_to="none",
        bf16=False,
        use_cpu=True,
    )
    agent.setup_data()
    agent.setup_trainer()
    setattr(agent.trainer, attr, bad)
    with pytest.raises(ValueError, match="must be"):
        agent.trainer.rollout_func(["p1"], trainer=agent.trainer)
