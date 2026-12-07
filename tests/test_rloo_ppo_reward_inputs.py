"""RLOO and PPO pass reward functions the rollout's fields and the dataset columns.

In agentic GRPO, TRL hands the reward functions every dataset column (`answer`) and every
field of the rollout's output except the token ids, log-probs and `env_mask`
(`conversations`, `trajectories`, `tool_call_counts`, `sql_tools`, ...). RLOO passed none
of the rollout's fields. PPO passed no dataset column and, of the rollout's fields, only
`tool_call_counts` (and only when a batch was scored in one slice). Its RewardFnWrapper
also put the reward at a position TRL's get_reward() does not read: with tools, every
non-empty response scored 0.0.
"""

import functools
import gc
import logging
import types
import weakref

import pytest
import torch
from trl.experimental.utils import get_reward

from agenttune.agentic.rewards.builtin_rewards import sql
from agenttune.agentic.rewards.composite import combine_rewards
from agenttune.backends.trl.agentic.ppo import agentic_ppo as ppo
from agenttune.backends.trl.agentic.rloo import agentic_rloo as rloo

TOOL_OUTPUT = "SKU A-7: on_hand=42 units, reorder_point=1000, last_audit=2023"
CALL = '<tool_call>{"name": "lookup", "arguments": {"sku": "A-7"}}</tool_call>'


def _conversation(final_reply, tool_output=TOOL_OUTPUT):
    return [
        {"role": "user", "content": "How many units of SKU A-7 are on hand?"},
        {"role": "assistant", "content": CALL},
        {"role": "tool", "content": tool_output},
        {"role": "assistant", "content": final_reply},
    ]


def _rollout_output(final_replies, prompt_ids, tool_output=TOOL_OUTPUT):
    """What create_rollout_fn returns, for one completion per final reply."""
    n = len(final_replies)
    texts = [f"{CALL}{tool_output}{r}" for r in final_replies]
    return {
        "prompt_ids": prompt_ids,
        "completion_ids": [[ord(c) for c in t] for t in texts],
        "logprobs": [[0.0] * len(t) for t in texts],
        "env_mask": [None] * n,
        "responses": list(final_replies),
        "trajectories": [object()] * n,
        "conversations": [_conversation(r, tool_output) for r in final_replies],
        "tool_call_counts": [1] * n,
        "sql_tools": [None] * n,
        "tools_used": True,
    }


class _CharTokenizer:
    """Token id = character code. Id 1 is padding; id 0 decodes to "!", as in Qwen2.5."""

    pad_token_id = 1

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        ids = ids.tolist() if isinstance(ids, torch.Tensor) else ids
        return "".join("!" if i == 0 else chr(i) for i in ids if i != self.pad_token_id)

    def batch_decode(self, rows, skip_special_tokens=True):
        return [self.decode(r, skip_special_tokens) for r in rows]

    def __call__(self, text, truncation=True, max_length=32, padding="max_length"):
        ids = self.encode(text)[:max_length]
        pad = [self.pad_token_id] * (max_length - len(ids))
        return {"input_ids": ids + pad, "attention_mask": [1] * len(ids) + [0] * len(pad)}


# ── shared: which rollout fields reach the reward functions ───────────────────


def test_reward_fields_are_what_grpo_passes():
    from agenttune.backends.trl.agentic._rollout_fields import reward_fields

    out = _rollout_output(["42", "41"], [[1], [2]])
    fields = reward_fields(out, 2)
    # TRL's GRPOTrainer keeps prompt_ids/completion_ids/logprobs and pops env_mask.
    assert not {"prompt_ids", "completion_ids", "logprobs", "env_mask"} & set(fields)
    assert fields["conversations"] == out["conversations"]
    assert fields["tool_call_counts"] == [1, 1]
    assert fields["tools_used"] == [True, True]  # a non-list value is the same for every row


def test_reward_fields_leave_out_a_list_of_another_length(caplog):
    from agenttune.backends.trl.agentic._rollout_fields import reward_fields

    with caplog.at_level(logging.WARNING):
        fields = reward_fields({"completion_ids": [[1], [2]], "a": [1, 2], "b": [1], "c": []}, 2)
    assert fields == {"a": [1, 2]}
    assert "['b']" in caplog.text


# ── RLOO ──────────────────────────────────────────────────────────────────────


class _RlooTrainer:
    """The parts of RLOOTrainer the two patches touch."""

    def __init__(self):
        self.processing_class = _CharTokenizer()
        self.use_vllm = False

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        return inputs


def _patch_rloo(trainer, final_replies, tool_output=TOOL_OUTPUT):
    def rollout_func(prompts, trainer=None):
        return _rollout_output(final_replies, [[ord(c) for c in p] for p in prompts], tool_output)

    rloo._patch_generate_single_turn(trainer, rollout_func)
    rloo._patch_calculate_rewards(trainer)
    return trainer


def _rloo_step(trainer, inputs):
    """One _generate_and_score_completions: generate, then score the same inputs."""
    prompt_ids = [[ord(c) for c in row["prompt"]] for row in inputs]
    completion_ids = trainer._generate_single_turn(prompt_ids, None, None)
    # RLOOTrainer._generate: decoded completion_ids, one assistant message each.
    completions = [
        [{"role": "assistant", "content": text}]
        for text in trainer.processing_class.batch_decode(completion_ids)
    ]
    prompts = [r["prompt"] for r in inputs]
    return trainer._calculate_rewards(inputs, prompts, completions, completion_ids)


def test_rloo_reward_inputs_carry_the_rollout_fields():
    trainer = _patch_rloo(_RlooTrainer(), ["42", "I could not find that SKU."])
    inputs = [{"prompt": "q0", "answer": "42"}, {"prompt": "q1", "answer": "1000"}]
    rows = _rloo_step(trainer, inputs)
    assert [r["conversations"][-1]["content"] for r in rows] == ["42", "I could not find that SKU."]
    assert [r["tool_call_counts"] for r in rows] == [1, 1]
    assert all("trajectories" in r for r in rows)
    assert [r["answer"] for r in rows] == ["42", "1000"]  # dataset columns stay
    assert "conversations" not in inputs[0]  # the caller's rows are not changed


def test_rloo_rollout_field_replaces_a_dataset_column_of_that_name():
    trainer = _patch_rloo(_RlooTrainer(), ["42"])
    rows = _rloo_step(trainer, [{"prompt": "q", "conversations": [{"role": "user"}]}])
    assert rows[0]["conversations"][-1]["content"] == "42"


def test_rloo_rollout_fields_are_used_for_one_batch_only():
    trainer = _patch_rloo(_RlooTrainer(), ["42"])
    _rloo_step(trainer, [{"prompt": "q"}])
    rows = trainer._calculate_rewards([{"prompt": "q"}], ["q"], ["x"], [])
    assert "conversations" not in rows[0]


def test_rloo_rollout_fields_of_another_length_are_not_merged(caplog):
    trainer = _patch_rloo(_RlooTrainer(), ["42", "43"])
    trainer._generate_single_turn([[113], [114]], None, None)
    with caplog.at_level(logging.WARNING):
        rows = trainer._calculate_rewards([{"prompt": "q"}] * 3, ["q"] * 3, ["x"] * 3, [])
    assert all("conversations" not in r for r in rows)
    assert "2 rollout results for 3 inputs" in caplog.text


def _trl_rloo_trainer(reward_funcs):
    """Enough of an RLOOTrainer to run TRL's own _calculate_rewards."""
    from trl import RLOOTrainer

    trainer = _RlooTrainer()
    trainer.reward_funcs = reward_funcs
    trainer.reward_processing_classes = [None] * len(reward_funcs)
    trainer.reward_func_names = [f.__name__ for f in reward_funcs]
    trainer.state = types.SimpleNamespace(global_step=0)
    trainer.args = types.SimpleNamespace(report_to=[])
    trainer.accelerator = types.SimpleNamespace(device=torch.device("cpu"), is_main_process=True)
    trainer._log_completion_extra = trainer._log_metric = lambda *a, **k: None
    trainer._calculate_rewards = types.MethodType(RLOOTrainer._calculate_rewards, trainer)
    return trainer


def test_rloo_answer_reward_reads_the_final_reply_through_trls_calculate_rewards():
    """The tool output ends in the gold 42; the final reply has no number."""
    tool_output = "SKU A-7: reorder_point=1000, on_hand=42"
    reply = "I could not find that SKU."
    inputs = [{"prompt": "q", "answer": "42"}]

    # main: TRL gets only the decoded rollout, so the tool output's 42 is read as the answer.
    unpatched = _trl_rloo_trainer([sql.reward_correct_answer])
    decoded = [[{"role": "assistant", "content": f"{CALL}{tool_output}{reply}"}]]
    assert unpatched._calculate_rewards(inputs, ["q"], decoded, [[0]]).tolist() == [[1.5]]

    patched = _patch_rloo(_trl_rloo_trainer([sql.reward_correct_answer]), [reply], tool_output)
    assert _rloo_step(patched, inputs).tolist() == [[0.0]]


# ── PPO: RewardFnWrapper under TRL's get_reward() ────────────────────────────

PROMPTS = ["What is 6*7?", "Capital of France?", "2+2?"]


def _ppo_batch(responses, ctx=20):
    tok = _CharTokenizer()
    pad = tok.pad_token_id
    queries = [tok.encode(p) + [pad] * (ctx - len(p)) for p in PROMPTS[: len(responses)]]
    longest = max(len(r) for r in responses) + 1
    resp = [tok.encode(r) + [pad] * (longest - len(r)) for r in responses]
    q = torch.tensor(queries)
    return q, torch.tensor([a + b for a, b in zip(queries, resp, strict=True)])


def _score(wrapper, query_responses, ctx, slice_size=None):
    """Score as PPOTrainer.train() does: get_reward() on slices of the batch."""
    pad = _CharTokenizer.pad_token_id
    size = slice_size or query_responses.shape[0]
    out = []
    for i in range(0, query_responses.shape[0], size):
        _, score, _ = get_reward(wrapper, query_responses[i : i + size], pad, ctx)
        out += score.tolist()
    return out


def test_ppo_trl_reads_the_reward_the_function_returned():
    calls = []

    def reward_fn(prompts, completions, **kwargs):
        calls.append((prompts, completions))
        return [float(len(c)) for c in completions]

    wrapper = ppo.RewardFnWrapper(reward_fn, _CharTokenizer())
    queries, qr = _ppo_batch(["42", "Paris is it", ""])
    wrapper.begin_batch(queries, _CharTokenizer.pad_token_id)
    assert _score(wrapper, qr, queries.shape[1]) == [2.0, 11.0, 0.0]
    # Padding reaches the wrapper as token id 0; it is not part of the text.
    assert calls == [(PROMPTS, ["42", "Paris is it", ""])]


def test_ppo_each_slice_gets_its_own_rows():
    seen = []

    def reward_fn(prompts, completions, **kwargs):
        seen.append((prompts, kwargs.get("answer"), kwargs.get("conversations")))
        return [0.0] * len(completions)

    tok = _CharTokenizer()
    wrapper = ppo.RewardFnWrapper(reward_fn, tok)
    queries, qr = _ppo_batch(["a", "b", "c"])
    key = ppo._prompt_key
    wrapper.dataset_rows = {
        key(queries[0].tolist(), tok.pad_token_id): {"answer": "42"},
        key(queries[1].tolist(), tok.pad_token_id): {"answer": "Paris"},
    }
    wrapper.begin_batch(queries, tok.pad_token_id, {"conversations": [["c0"], ["c1"], ["c2"]]})
    _score(wrapper, qr, queries.shape[1], slice_size=2)
    assert seen == [
        (PROMPTS[:2], ["42", "Paris"], [["c0"], ["c1"]]),
        (PROMPTS[2:], [None], [["c2"]]),  # no dataset row for this prompt
    ]


def test_ppo_rows_that_are_not_the_generated_batch_get_no_fields(caplog):
    seen = []

    def reward_fn(prompts, completions, **kwargs):
        seen.append(sorted(kwargs))
        return [0.0] * len(completions)

    wrapper = ppo.RewardFnWrapper(reward_fn, _CharTokenizer())
    queries, _ = _ppo_batch(["a", "b"])
    wrapper.begin_batch(queries, _CharTokenizer.pad_token_id, {"tool_call_counts": [1, 2]})
    other_queries, other_qr = _ppo_batch(["a", "b"], ctx=20)
    other_qr[:, 0] = ord("X")  # different prompts, same shape
    with caplog.at_level(logging.WARNING):
        _score(wrapper, other_qr, other_queries.shape[1])
    assert seen == [[]]
    assert "not the generated batch" in caplog.text


def test_ppo_reward_fn_without_kwargs_gets_only_what_it_names():
    def strict(prompts, completions, tool_call_counts):
        return [float(t) for t in tool_call_counts]

    def responses_style(prompts, responses):
        return [float(len(r)) for r in responses]

    def completions_only(completions):
        return [1.0] * len(completions)

    queries, qr = _ppo_batch(["42", "Paris"])
    fields = {"tool_call_counts": [3, 4], "responses": ["x", "y"], "conversations": [[], []]}
    for fn, expected in (
        (strict, [3.0, 4.0]),
        (responses_style, [2.0, 5.0]),  # the rollout's `responses` does not collide
        (completions_only, [1.0, 1.0]),
    ):
        wrapper = ppo.RewardFnWrapper(fn, _CharTokenizer())
        wrapper.begin_batch(queries, _CharTokenizer.pad_token_id, fields)
        assert _score(wrapper, qr, queries.shape[1]) == expected


def test_ppo_a_type_error_inside_the_reward_fn_is_raised_not_retried():
    calls = []

    def reward_fn(prompts, completions, answer, **kwargs):
        calls.append(answer)
        return [abs(float(c) - float(a)) for c, a in zip(completions, answer, strict=True)]

    wrapper = ppo.RewardFnWrapper(reward_fn, _CharTokenizer())
    queries, qr = _ppo_batch(["42", "7"])
    wrapper.begin_batch(queries, _CharTokenizer.pad_token_id, {"answer": ["42", None]})
    with pytest.raises(TypeError):
        _score(wrapper, qr, queries.shape[1])
    assert calls == [["42", None]]  # called once, with its kwargs


def test_ppo_wrong_number_of_rewards_is_an_error():
    wrapper = ppo.RewardFnWrapper(lambda completions: [1.0], _CharTokenizer())
    queries, qr = _ppo_batch(["42", "7"])
    wrapper.begin_batch(queries, _CharTokenizer.pad_token_id)
    with pytest.raises(ValueError, match="returned 1 rewards for 2 completions"):
        _score(wrapper, qr, queries.shape[1])


def test_ppo_notebook_rewards_score_the_final_reply_against_the_answer():
    """ppo.ipynb's rewards: `reward_tool_used` + `reward_correct_answer`, weights 1:1."""
    from agenttune.backends.trl.agentic._rollout_fields import reward_fields

    combined = combine_rewards(["reward_tool_used", "reward_correct_answer"], weights=[1.0, 1.0])
    wrapper = ppo.RewardFnWrapper(combined, _CharTokenizer())
    replies = ["42", "I could not find that SKU."]
    # The decoded completion holds the tool output before the final reply.
    queries, qr = _ppo_batch([f"{CALL}{TOOL_OUTPUT}{r}" for r in replies])
    tok = _CharTokenizer()
    wrapper.dataset_rows = {
        ppo._prompt_key(q, tok.pad_token_id): {"answer": "42"} for q in queries.tolist()
    }
    fields = reward_fields(_rollout_output(replies, queries.tolist()), 2)
    wrapper.begin_batch(queries, tok.pad_token_id, fields)
    # 0.5 * reward_tool_used (1.0) + 0.5 * reward_correct_answer (1.5 / 0.0)
    assert _score(wrapper, qr, queries.shape[1]) == [1.25, 0.5]


# ── PPO: dataset columns and the batch-generation patches ────────────────────


def test_ppo_setup_data_keeps_the_reward_columns_by_prompt():
    from datasets import Dataset

    rows = [
        {"prompt": "q0", "answer": "42", "level": 1},
        {"prompt": "q1", "answer": "7", "level": 2},
        {"prompt": "q0", "answer": "42", "level": 1},  # repeated row, same values
    ]
    trainer = ppo.TrlAgenticPPO(
        train_dataset=Dataset.from_list(rows), processing_class=_CharTokenizer(), model="m"
    )
    trainer.setup_data()
    assert trainer.train_dataset.column_names == ["input_ids", "attention_mask"]
    key = ppo._prompt_key(trainer.train_dataset[1]["input_ids"], _CharTokenizer.pad_token_id)
    assert trainer._dataset_rows[key] == {"answer": "7", "level": 2}
    assert len(trainer._dataset_rows) == 2


def test_ppo_same_prompt_with_different_answers_passes_none(caplog):
    trainer = ppo.TrlAgenticPPO(model="m")
    ids = [[113, 1, 1], [113, 1, 1], [114, 1, 1]]
    with caplog.at_level(logging.WARNING):
        trainer._index_dataset_rows(ids, [{"answer": a} for a in "123"], 1)
    assert trainer._dataset_rows == {(113,): None, (114,): {"answer": "3"}}
    assert "1 prompts appear with different ['answer'] values" in caplog.text


class _Policy:
    """Fixed logits per position, so log-probs can be checked exactly."""

    def __init__(self, vocab=300):
        self.vocab = vocab

    def __call__(self, input_ids=None, attention_mask=None, **kwargs):
        row = torch.arange(self.vocab, dtype=torch.float32) / self.vocab
        return types.SimpleNamespace(logits=row.expand(*input_ids.shape, self.vocab).clone())


class _PpoTrainer:
    """The parts of PPOTrainer the batch-generation patches touch."""

    def __init__(self, wrapper):
        self.processing_class = _CharTokenizer()
        self.reward_model = wrapper
        self.args = types.SimpleNamespace(temperature=0.5)
        self.queries = _ppo_batch(["a", "b"])[0]

    def train(self):
        """As PPOTrainer.train(): calls the module-level batch_generation by name."""
        import trl.experimental.ppo.ppo_trainer as mod

        pad = _CharTokenizer.pad_token_id
        return mod.batch_generation(_Policy(), self.queries, 1, pad, None)


@pytest.fixture
def ppo_mod(monkeypatch):
    """trl's PPO module, with batch_generation restored after the test."""
    import trl.experimental.ppo.ppo_trainer as mod

    monkeypatch.setattr(mod, "batch_generation", mod.batch_generation)
    return mod


def _rollout_func(prompts, trainer=None):
    return _rollout_output(["42", "43"], [[1]] * len(prompts))


def _wrapper():
    return ppo.RewardFnWrapper(lambda **kw: [0.0], _CharTokenizer())


def test_ppo_agentic_batch_generation_hands_the_rollout_fields_to_the_wrapper(ppo_mod):
    wrapper = _wrapper()
    trainer = _PpoTrainer(wrapper)
    ppo._patch_batch_generation(trainer, _rollout_func)
    trainer.train()
    assert wrapper._ctx_len == trainer.queries.shape[1]
    assert [c[-1]["content"] for c in wrapper._batch_fields["conversations"]] == ["42", "43"]
    assert wrapper._batch_fields["tool_call_counts"] == [1, 1]


def test_ppo_old_logprobs_are_the_policys_not_the_rollouts(ppo_mod):
    # The rollout reports log-probs of 0.0; train() must get what a forward pass gives.
    trainer = _PpoTrainer(_wrapper())
    ppo._patch_batch_generation(trainer, _rollout_func)
    query_responses, logits = trainer.train()
    ctx = trainer.queries.shape[1]
    assert logits.shape[:2] == (2, query_responses.shape[1] - ctx)
    expected = torch.arange(300, dtype=torch.float32) / 300 / (0.5 + 1e-7)
    assert torch.allclose(logits, expected.expand_as(logits))


def test_ppo_without_tools_the_wrapper_still_knows_where_the_prompt_ends(ppo_mod, monkeypatch):
    queries, qr = _ppo_batch(["42", "Paris"])
    monkeypatch.setattr(ppo_mod, "batch_generation", lambda *a: (qr, None))
    seen = []

    def reward_fn(prompts, completions, **kwargs):
        seen.append((prompts, completions, kwargs.get("answer")))
        return [1.0] * len(completions)

    tok = _CharTokenizer()
    wrapper = ppo.RewardFnWrapper(reward_fn, tok)
    wrapper.dataset_rows = {
        ppo._prompt_key(queries[0].tolist(), tok.pad_token_id): {"answer": "42"}
    }
    trainer = _PpoTrainer(wrapper)
    trainer.queries = queries
    ppo._track_reward_batches(trainer, wrapper)
    assert trainer.train()[0] is qr
    assert _score(wrapper, qr, queries.shape[1]) == [1.0, 1.0]
    assert seen == [(PROMPTS[:2], ["42", "Paris"], ["42", None])]


def test_ppo_a_later_trainer_does_not_take_over_batch_generation(ppo_mod, monkeypatch):
    plain = (object(), None)
    monkeypatch.setattr(ppo_mod, "batch_generation", lambda *a: plain)
    before = ppo_mod.batch_generation

    with_tools = _PpoTrainer(_wrapper())
    ppo._patch_batch_generation(with_tools, _rollout_func)
    without_tools = _PpoTrainer(_wrapper())
    ppo._track_reward_batches(without_tools, without_tools.reward_model)

    assert with_tools.train() != plain  # still its own tool rollout
    assert with_tools.reward_model._batch_fields["tool_call_counts"] == [1, 1]
    assert without_tools.train() is plain
    assert ppo_mod.batch_generation is before


def test_ppo_batch_generation_is_restored_when_train_raises(ppo_mod):
    before = ppo_mod.batch_generation
    trainer = _PpoTrainer(_wrapper())

    def broken_rollout(prompts, trainer=None):
        raise RuntimeError("boom")

    ppo._patch_batch_generation(trainer, broken_rollout)
    with pytest.raises(RuntimeError, match="boom"):
        trainer.train()
    assert ppo_mod.batch_generation is before


def test_ppo_patches_do_not_keep_the_trainer_alive(ppo_mod):
    trainer = _PpoTrainer(_wrapper())
    ppo._patch_batch_generation(trainer, _rollout_func)
    trainer_ref = weakref.ref(trainer)
    del trainer
    gc.collect()
    assert trainer_ref() is None


def test_ppo_alias_printer_loss_does_not_create_ref_cycle():
    class _TrainerWithLog:
        def log(self, logs):
            return logs

    trainer = _TrainerWithLog()
    ppo._alias_ppo_printer_loss(trainer)
    assert trainer.log({"loss/policy_avg": 0.25})["loss"] == 0.25
    ref = weakref.ref(trainer)
    del trainer
    assert ref() is None  # freed immediately by refcounting without gc.collect()


def test_ppo_call_reward_fn_variants_and_nan_dataset_rows():
    class _CallableReward:
        def __call__(self, prompts, completions, answer=None):
            return [1.0 if a == "42" else 0.0 for a in answer]

    class _NoSigCallable:
        @property
        def __signature__(self):
            raise ValueError("uninspectable")

        def __call__(self, completions):
            return [float(len(c)) for c in completions]

    def base_fn(prompts, completions, scale=1.0, answer=None):
        return [scale * (1.0 if a == "42" else 0.0) for a in answer]

    def completions_and_answer(completions, answer=None):
        return [1.0 if a == "42" else 0.0 for a in answer]

    def pos_only_completions(completions, /):
        return [float(len(c)) for c in completions]

    fields = {"answer": ["42", "7"], "unused": [1, 2]}
    prompts = ["q0", "q1"]
    completions = ["42", "abc"]

    assert ppo._call_reward_fn(_CallableReward(), prompts, completions, fields) == [1.0, 0.0]
    assert ppo._call_reward_fn(
        functools.partial(base_fn, scale=2.0), prompts, completions, fields
    ) == [2.0, 0.0]
    assert ppo._call_reward_fn(
        functools.partial(base_fn, prompts), prompts, completions, fields
    ) == [1.0, 0.0]
    assert ppo._call_reward_fn(completions_and_answer, prompts, completions, fields) == [1.0, 0.0]
    assert ppo._call_reward_fn(pos_only_completions, prompts, completions, fields) == [2.0, 3.0]
    assert ppo._call_reward_fn(_NoSigCallable(), prompts, completions, fields) == [2.0, 3.0]

    # Repeated dataset rows containing NaN should not be treated as conflicts.
    trainer = ppo.TrlAgenticPPO(model="m")
    trainer._index_dataset_rows(
        [[113, 1], [113, 1]], [{"score": float("nan")}, {"score": float("nan")}], 1
    )
    assert trainer._dataset_rows[(113,)] is not None


def test_ppo_agentic_eval_scores_with_the_rows(ppo_mod):
    seen = []

    def reward_fn(prompts, completions, **kwargs):
        seen.append([c[-1]["content"] for c in kwargs["conversations"]])
        return [1.0] * len(completions)

    queries, _ = _ppo_batch(["a", "b"])
    trainer = _PpoTrainer(ppo.RewardFnWrapper(reward_fn, _CharTokenizer()))
    trainer.eval_dataset = [None]
    trainer.eval_dataloader = [{"input_ids": queries}]
    trainer.args = types.SimpleNamespace(report_to=[])
    trainer.stop_token_id = None
    trainer.accelerator = types.SimpleNamespace(
        device=torch.device("cpu"), gather_for_metrics=lambda t: t, is_main_process=False
    )
    ppo._patch_generate_completions(trainer, _rollout_func)
    trainer.generate_completions(sampling=True)
    assert seen == [["42", "43"]]


@pytest.mark.parametrize("algo", ["rloo", "ppo"])
def test_rollout_fn_returns_every_rollout_field(monkeypatch, algo):
    import agenttune.agentic.rollout_engines.rollout_factory as rf

    out = _rollout_output(["42"], [[1]])
    monkeypatch.setattr(rf, "create_rollout_fn", lambda **kw: lambda prompts, trainer=None: out)
    build = rloo._build_rloo_rollout_fn if algo == "rloo" else ppo._build_ppo_rollout_fn
    returned = build(tools=[])(["q"])
    assert returned["conversations"] == out["conversations"]
    assert returned["sql_tools"] == [None]
