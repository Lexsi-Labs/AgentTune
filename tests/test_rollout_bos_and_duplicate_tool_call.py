"""Two rollout fixes, CPU only, no downloads: one BOS token at generation, and a tool
call shown once in the next prompt when the template renders ``content`` and
``tool_calls`` (as Qwen 2.5 and Qwen3 do)."""

import pytest
import torch
import transformers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from agenttune.agentic.rollout_engines import rollout_factory
from agenttune.agentic.rollout_engines.rollout_factory import (
    _drop_duplicated_tool_call_text,
    _render_chat_template,
)

TURNS = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{% if m.content %}{{ m.content }}{% endif %}"
    "RENDER_CALLS"
    "<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
CALLS = (
    "{% for c in m.tool_calls or [] %}\n<tool_call>\n"
    '{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}'
    "\n</tool_call>{% endfor %}"
)
BOTH = TURNS.replace("RENDER_CALLS", CALLS)  # content and tool_calls, like Qwen 2.5
CONTENT_ONLY = TURNS.replace("RENDER_CALLS", "")  # the call survives only as text
CALL_TEXT = '<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call>'
ADD = {"type": "function", "function": {"name": "add", "arguments": {"a": 2, "b": 3}}}


def _tokenizer(template: str, adds_bos: bool = False) -> PreTrainedTokenizerFast:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(alphabet)}
    vocab["<BOS>"] = len(vocab)
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    if adds_bos:
        tk.post_processor = processors.TemplateProcessing(
            single="<BOS> $A", special_tokens=[("<BOS>", vocab["<BOS>"])]
        )
    return PreTrainedTokenizerFast(
        tokenizer_object=tk,
        bos_token="<BOS>",
        eos_token="<|im_end|>",
        pad_token="<PAD>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=template,
    )


def _conv(content: str, calls: list) -> list[dict]:
    return [
        {"role": "user", "content": "2+3?"},
        {"role": "assistant", "content": content, "tool_calls": calls},
        {"role": "tool", "name": "add", "content": "5"},
    ]


@pytest.fixture(autouse=True)
def _fresh_probe_cache(monkeypatch):
    monkeypatch.setattr(rollout_factory, "_TOOL_CALL_RENDERED_TWICE", {})


def test_tool_call_is_rendered_once_when_template_renders_content_and_tool_calls():
    tok = _tokenizer(BOTH)
    conv = _conv("Adding.\n" + CALL_TEXT, [ADD])
    assert tok.apply_chat_template(conv, tokenize=False).count("<tool_call>") == 2  # the bug
    out = _render_chat_template(tok, conv, tokenize=False)
    assert out.count("<tool_call>") == 1
    assert "Adding." in out
    assert conv[1]["content"] == "Adding.\n" + CALL_TEXT  # the stored turn keeps its text


def test_call_text_is_kept_when_template_does_not_render_tool_calls():
    tok = _tokenizer(CONTENT_ONLY)
    conv = _conv(CALL_TEXT, [ADD])
    assert _drop_duplicated_tool_call_text(tok, conv) is conv
    assert _render_chat_template(tok, conv, tokenize=False).count("<tool_call>") == 1


def test_turn_is_left_alone_when_blocks_and_parsed_calls_do_not_match():
    tok = _tokenizer(BOTH)
    conv = _conv(CALL_TEXT + "\n" + CALL_TEXT, [ADD])  # two blocks, one parsed call
    assert _drop_duplicated_tool_call_text(tok, conv) is conv


@pytest.mark.parametrize(
    "template,expected_bos",
    [
        ("<BOS>" + CONTENT_ONLY, 1),  # template writes BOS: the tokenizer must not add one
        (CONTENT_ONLY, 1),  # template does not: the tokenizer's own BOS is kept
    ],
)
def test_generation_prompt_has_one_bos(tmp_path, monkeypatch, template, expected_bos):
    from datasets import Dataset

    from agenttune.core.backend_factory import create_agentic_trainer

    tok = _tokenizer(template, adds_bos=True)
    assert tok("x").input_ids[0] == tok.bos_token_id
    cfg = transformers.LlamaConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
        pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
    )  # fmt: skip
    model_dir = tmp_path / "model"
    torch.manual_seed(0)
    transformers.AutoModelForCausalLM.from_config(cfg).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)

    seen = []

    def fake_generate(self, input_ids=None, **_):
        seen.append(input_ids[0].tolist())
        ids = tok("5", add_special_tokens=False, return_tensors="pt").input_ids
        ids = torch.cat([ids, torch.tensor([[tok.eos_token_id]])], 1)
        return torch.cat([input_ids, ids.repeat(input_ids.shape[0], 1)], 1)

    def add(a: int, b: int) -> int:
        """Add two integers.

        Args:
            a: first integer
            b: second integer
        """
        return a + b

    monkeypatch.setattr(transformers.GenerationMixin, "generate", fake_generate)
    trainer = create_agentic_trainer(
        algorithm="grpo", backend="trl", model=str(model_dir), tools=[add],
        train_dataset=Dataset.from_list([{"prompt": [{"role": "user", "content": "2+3?"}]}] * 2),
        reward_funcs=[lambda completions, **kw: [float(i) for i, _ in enumerate(completions)]],
        output_dir=str(tmp_path / "out"), max_steps=1, per_device_train_batch_size=2,
        gradient_accumulation_steps=1, num_generations=2, max_completion_length=16,
        max_steps_per_turn=2, use_vllm=False, report_to="none", save_steps=1000,
        warmup_steps=0, bf16=False, use_cpu=True, beta=0.0,
    )  # fmt: skip
    trainer.train()
    assert seen
    for ids in seen:
        assert ids.count(tok.bos_token_id) == expected_bos, tok.decode(ids[:4])
