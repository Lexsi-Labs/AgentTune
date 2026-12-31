"""The tool router: dataset building, the four scoring axes, and train/eval/save/reload."""

import json

import numpy as np
import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from agenttune.agentic.rewards.builtin_rewards import REWARD_REGISTRY
from agenttune.agentic.tool_router import (
    ABSTAIN_REPLY,
    ROUTER_REWARDS,
    RouteDecision,
    RouterExample,
    ToolRouter,
    aggregate,
    build_router_dataset,
    build_router_rows,
    is_abstain_reply,
    normalize_tool,
    parse_calls,
    render_calls,
    render_messages,
    router_argument_reward,
    score_decision,
    train_router_sft,
)
from agenttune.agentic.tool_router import router as router_module
from agenttune.agentic.tool_router.prompting import split_prompt

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
        "required": ["city"],
        "additionalProperties": False,
    },
}
SEARCH = {
    "name": "search_web",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
}
EMAIL = {
    "name": "send_email",
    "parameters": {"type": "object", "properties": {"to": {"type": "string"}}, "required": ["to"]},
}
TIMER = {
    "name": "set_timer",
    "parameters": {
        "type": "object",
        "properties": {"minutes": {"type": "integer"}, "repeat": {"type": "boolean"}},
    },
}
TWO_CITIES = {
    "query": "Weather in Paris and in Rome?",
    "tools": [WEATHER, SEARCH],
    "gold_calls": [
        {"name": "get_weather", "arguments": {"city": "Paris"}},
        {"name": "get_weather", "arguments": {"city": "Rome"}},
    ],
}


def _call(name, **arguments):
    return {"name": name, "arguments": arguments}


def _score(pred_calls, tools, gold_calls, abstained=False):
    return score_decision(pred_calls, tools, gold_calls, abstained=abstained)


def _rewards(completion, row):
    """Every router reward for one completion, by name."""
    return {
        name: fn([completion], [row["router_tools"]], [row["router_gold"]])[0]
        for name, fn in ROUTER_REWARDS.items()
    }


# ── schema and dataset ────────────────────────────────────────────────────────


def test_normalize_tool_accepts_the_openai_and_bare_forms():
    bare = normalize_tool(WEATHER)
    assert normalize_tool({"type": "function", "function": WEATHER}) == bare
    assert bare["function"]["name"] == "get_weather"
    assert normalize_tool({"name": "noop"})["function"]["parameters"] == {
        "type": "object",
        "properties": {},
    }


def test_example_kind_and_validation():
    assert RouterExample("q", [WEATHER], [_call("get_weather", city="x")]).kind == "select"
    assert (
        RouterExample("q", [WEATHER, SEARCH], [_call("get_weather", city="x")]).kind
        == "select_with_distractors"
    )
    assert RouterExample("q", [WEATHER], []).kind == "abstain"
    with pytest.raises(ValueError, match="not offered"):
        RouterExample("q", [SEARCH], [_call("get_weather")])
    with pytest.raises(ValueError, match="Duplicate"):
        RouterExample("q", [SEARCH, SEARCH], [])


def test_examples_are_checked_against_the_tool_schemas():
    broken = {"name": "broken", "parameters": {"type": "object", "properties": {"x": None}}}
    with pytest.raises(ValueError, match="not a valid JSON schema"):
        RouterExample("q", [broken], [])
    with pytest.raises(ValueError, match="not a JSON object"):
        RouterExample("q", [WEATHER], [{"name": "get_weather", "arguments": "[1, 2]"}])
    with pytest.raises(ValueError, match="doesn't match the tool's schema"):
        RouterExample("q", [WEATHER], [_call("get_weather", city="Paris", q=None)])
    # tools and gold_calls can come as the JSON strings a dataset column holds
    ex = RouterExample("q", json.dumps([WEATHER]), json.dumps([_call("get_weather", city="x")]))
    assert ex.gold_calls == [_call("get_weather", city="x")]


def test_dataset_rows_work_when_tools_and_calls_are_json_strings():
    as_json = {k: json.dumps(v) if k != "query" else v for k, v in TWO_CITIES.items()}
    other = {"query": "Find cats", "tools": json.dumps([SEARCH]), "gold_calls": "[]"}
    rows = build_router_rows(Dataset.from_list([as_json, other]))
    assert parse_calls(rows[0]["completion"]) == TWO_CITIES["gold_calls"]
    # Stored as nested structs, Arrow merges the keys of every row into each one
    # ("q": None appears in get_weather's schema), which the example check refuses.
    search_row = {
        "query": "Find cats",
        "tools": [SEARCH],
        "gold_calls": [_call("search_web", q="cats")],
    }
    nested = Dataset.from_list([TWO_CITIES, search_row])
    with pytest.raises(ValueError, match="not a valid JSON schema"):
        build_router_rows(nested)


def test_rows_add_distractors_shuffle_and_synthesize_abstain_rows():
    rows = build_router_rows(
        [TWO_CITIES],
        distractor_pool=[EMAIL, WEATHER],
        n_distractors=2,
        abstain_fraction=1.0,
        seed=1,
    )
    assert [r["router_kind"] for r in rows] == ["select_with_distractors", "abstain"]
    # WEATHER is already offered, so only EMAIL can be added.
    offered = [{t["function"]["name"] for t in json.loads(r["router_tools"])} for r in rows]
    assert offered == [{"get_weather", "search_web", "send_email"}, {"search_web", "send_email"}]
    assert rows[1]["completion"][0]["content"] == ABSTAIN_REPLY
    assert json.loads(rows[1]["router_gold"]) == []
    assert rows == build_router_rows(
        [TWO_CITIES],
        distractor_pool=[EMAIL, WEATHER],
        n_distractors=2,
        abstain_fraction=1.0,
        seed=1,
    )
    orders = {
        tuple(t["function"]["name"] for t in json.loads(r["router_tools"]))
        for seed in range(20)
        for r in build_router_rows(
            [TWO_CITIES], distractor_pool=[EMAIL], n_distractors=1, seed=seed
        )
    }
    assert len(orders) > 1  # the tool order varies with the seed


def test_abstain_rows_offer_as_many_tools_as_the_row_they_come_from():
    rows = build_router_rows(
        [TWO_CITIES],
        distractor_pool=[EMAIL, TIMER, normalize_tool(EMAIL)],  # a repeated name is dropped
        n_distractors=1,
        abstain_fraction=1.0,
    )
    select, abstain = (json.loads(r["router_tools"]) for r in rows)
    assert len(select) == len(abstain) == 3
    assert "get_weather" not in {t["function"]["name"] for t in abstain}
    with pytest.raises(ValueError, match="needs a distractor_pool"):
        build_router_rows([TWO_CITIES], n_distractors=1)


def test_an_abstain_row_is_not_made_when_no_tool_would_be_left():
    only_weather = {**TWO_CITIES, "tools": [WEATHER]}
    rows = build_router_rows([only_weather], abstain_fraction=1.0)
    assert [r["router_kind"] for r in rows] == ["select"]


def test_non_ascii_arguments_are_kept_as_written():
    ex = {
        "query": "Weather in München?",
        "tools": [WEATHER],
        "gold_calls": [_call("get_weather", city="München")],
    }
    row = build_router_rows([ex])[0]
    assert "München" in row["completion"][0]["content"]
    assert "München" in row["router_gold"]
    assert parse_calls(row["completion"]) == ex["gold_calls"]


def test_prompts_carry_one_system_message_and_split_back():
    messages = render_messages("hi", [normalize_tool(SEARCH)], "Route it.")
    assert split_prompt(messages) == ("Route it.", [{"role": "user", "content": "hi"}])
    with pytest.raises(ValueError, match="system message"):
        render_messages([{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}], [])


def test_the_gold_reply_parses_back_to_the_gold_calls():
    row = build_router_rows([TWO_CITIES])[0]
    assert parse_calls(row["completion"][0]["content"]) == TWO_CITIES["gold_calls"]
    assert parse_calls(row["completion"]) == TWO_CITIES["gold_calls"]  # message-list form
    assert parse_calls(ABSTAIN_REPLY) == []


def test_build_router_dataset_has_the_columns_the_trainers_read():
    ds = build_router_dataset([TWO_CITIES])
    assert {"prompt", "completion", "router_tools", "router_gold"} <= set(ds.column_names)


# ── scoring ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        # selection, arguments, irrelevant, abstention
        ("gold", (1.0, 1.0, 1.0, 1.0)),
        ("one_city", (0.0, 0.5, 1.0, 1.0)),
        ("extra_argument", (1.0, 0.25, 1.0, 1.0)),
        # both gold calls, but 3 calls for 2 gold calls: 2/3 on arguments
        ("plus_distractor", (0.0, pytest.approx(2 / 3), 0.0, 1.0)),
        ("unknown_tool", (0.0, 0.0, 0.0, 1.0)),
        ("abstain", (0.0, 0.0, None, 0.0)),
        ("empty", (0.0, 0.0, None, 0.0)),
    ],
)
def test_rewards_on_a_row_that_needs_two_calls(reply, expected):
    row = build_router_rows([TWO_CITIES], distractor_pool=[EMAIL], n_distractors=1)[0]
    gold = row["completion"][0]["content"]
    replies = {
        "gold": gold,
        "one_city": render_calls([_call("get_weather", city="Paris")]),
        # Same tools, but one call has an argument the schema forbids: it doesn't match
        # gold and isn't valid, so 1/2 matched x 1/2 valid.
        "extra_argument": render_calls(
            [_call("get_weather", city="Paris", x=1), _call("get_weather", city="Rome")]
        ),
        "plus_distractor": gold + "\n" + render_calls([_call("send_email", to="a@b.c")]),
        "unknown_tool": render_calls([_call("book_flight", to="Rome")]),
        "abstain": ABSTAIN_REPLY,
        "empty": "",
    }
    assert tuple(_rewards(replies[reply], row).values()) == expected


def test_rewards_on_an_abstain_row():
    row = build_router_rows([{"query": "Tell me a joke", "tools": [WEATHER], "gold_calls": []}])[0]
    assert tuple(_rewards(ABSTAIN_REPLY, row).values()) == (1.0, None, None, 1.0)
    called = render_calls([_call("get_weather", city="Paris")])
    assert tuple(_rewards(called, row).values()) == (0.0, None, 0.0, 0.0)


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "asdf",
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Par',  # cut off
        "<tool_call>get_weather</tool_call>",
        "I think get_weather(city='Paris')",
    ],
)
def test_a_malformed_reply_is_not_an_abstention(reply):
    abstain_row = build_router_rows([{"query": "Hi", "tools": [WEATHER], "gold_calls": []}])[0]
    assert tuple(_rewards(reply, abstain_row).values()) == (0.0, None, None, 0.0)
    select_row = build_router_rows([TWO_CITIES])[0]
    assert tuple(_rewards(reply, select_row).values()) == (0.0, 0.0, None, 0.0)
    decision = RouteDecision(calls=parse_calls(reply), text=reply)
    assert decision.malformed and not decision.abstained


def test_the_abstain_reply_is_recognised_with_small_variations():
    for text in (
        ABSTAIN_REPLY,
        "no tool applies",
        "  No tool applies.\n",
        "<think>hm</think>No tool applies.",
    ):
        assert is_abstain_reply(text), text
    for text in ("No tool applies, but try a search.", "", "None."):
        assert not is_abstain_reply(text), text


def test_the_argument_reward_counts_extra_calls_against_the_reply():
    row = build_router_rows(
        [
            {
                "query": "Weather in Paris?",
                "tools": [WEATHER],
                "gold_calls": [_call("get_weather", city="Paris")],
            }
        ]
    )[0]
    one_wrong = render_calls([_call("get_weather", city="Rome")])
    sprayed = render_calls(
        [_call("get_weather", city=c) for c in ("Paris", "Rome", "Oslo", "Lima")]
    )
    scores = router_argument_reward(
        [one_wrong, sprayed, row["completion"]], [row["router_tools"]] * 3, [row["router_gold"]] * 3
    )
    assert scores == [0.0, 0.25, 1.0]


def test_rewards_take_the_columns_as_lists_too():
    row = build_router_rows([TWO_CITIES])[0]
    tools, gold = json.loads(row["router_tools"]), json.loads(row["router_gold"])
    gold_reply = row["completion"][0]["content"]
    # search_web is offered and isn't gold, so all four axes apply
    assert [fn([gold_reply], [tools], [gold])[0] for fn in ROUTER_REWARDS.values()] == [1.0] * 4


def test_argument_values_compare_as_json():
    tools = [normalize_tool(WEATHER)]
    gold = [_call("get_weather", city="Paris", unit="c")]
    reordered = [_call("get_weather", unit="c", city="Paris")]
    assert _score(reordered, tools, gold).arguments_match is True
    assert (
        _score([_call("get_weather", city="paris", unit="c")], tools, gold).arguments_match is False
    )
    timer = [normalize_tool(TIMER)]
    assert _score(
        [_call("set_timer", minutes=5.0)], timer, [_call("set_timer", minutes=5)]
    ).arguments_match
    # a boolean only equals a boolean
    assert not _score(
        [_call("set_timer", repeat=1)], timer, [_call("set_timer", repeat=True)]
    ).arguments_match


def test_schema_checks_types_enums_and_required():
    tools = [normalize_tool(WEATHER)]
    for args, valid in (
        ({"city": "Paris"}, True),
        ({"city": "Paris", "unit": "k"}, False),  # not in the enum
        ({"city": 3}, False),  # wrong type
        ({"unit": "c"}, False),  # required missing
        (None, False),  # arguments that weren't a JSON object
    ):
        score = _score([{"name": "get_weather", "arguments": args}], tools, [])
        assert (score.checked_calls, score.valid_calls) == (1, int(valid))


def test_aggregate_reports_each_metric_over_the_rows_it_applies_to():
    tools = [normalize_tool(WEATHER), normalize_tool(SEARCH)]
    paris = [_call("get_weather", city="Paris")]
    scores = [
        _score(paris, tools, paris),  # right
        _score([], tools, paris, abstained=True),  # abstained wrongly
        _score([], tools, [], abstained=True),  # abstained rightly
        _score([_call("search_web", q="x")], tools, []),  # called on an abstain row
        _score([], tools, [], abstained=False),  # malformed on an abstain row
    ]
    m = aggregate(scores)
    assert m["tool_selection_accuracy"] == 0.4
    assert (m["abstention_accuracy"], m["abstention_accuracy_n"]) == (pytest.approx(1 / 3), 3)
    assert (m["false_abstention_rate"], m["false_abstention_rate_n"]) == (0.5, 2)
    assert (m["malformed_rate"], m["malformed_rate_n"]) == (0.2, 5)
    assert (m["argument_accuracy"], m["argument_accuracy_n"]) == (1.0, 1)
    # Only the two rows that made a call count for irrelevant-tool rejection.
    assert (m["irrelevant_tool_rejection"], m["irrelevant_tool_rejection_n"]) == (0.5, 2)
    assert m["hallucinated_tool_rate"] == 0.0


def test_router_rewards_are_in_the_registry():
    for name, fn in ROUTER_REWARDS.items():
        assert REWARD_REGISTRY[name] is fn


# ── train / evaluate / save / reload on a tiny CPU model ──────────────────────


def _tiny_model_and_tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tk = Tokenizer(models.BPE(vocab={ch: i for i, ch in enumerate(alphabet)}, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|pad|>"
    )
    tok.add_special_tokens({"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"})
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
    return GPT2LMHeadModel(cfg), tok


@pytest.mark.parametrize(
    ("mode", "use_lora"),
    [("full", False), ("full", True), ("lora", True)],
    ids=["full", "full_merged", "lora"],
)
def test_train_evaluate_save_and_reload(tmp_path, mode, use_lora):
    from peft import LoraConfig

    torch.manual_seed(0)  # the same init every run, so the greedy texts compared below are stable
    model, tok = _tiny_model_and_tokenizer()
    if mode == "lora":  # a LoRA save names its base model, so it must be a saved model
        model.save_pretrained(tmp_path / "base")
        model = GPT2LMHeadModel.from_pretrained(tmp_path / "base")
    examples = [TWO_CITIES, {"query": "Hi!", "tools": [SEARCH], "gold_calls": []}]
    ds = build_router_dataset(examples, system_prompt="Route it.")
    router = train_router_sft(
        model,
        tok,
        ds,
        str(tmp_path / "sft"),
        peft_config=LoraConfig(r=4, target_modules=["c_attn"]) if use_lora else None,
        max_steps=2,
        per_device_train_batch_size=2,
        report_to=[],
        use_cpu=True,
        save_strategy="no",
    )
    assert router.system_prompt == "Route it."  # read from the dataset
    assert hasattr(router.model, "peft_config") == use_lora
    router.max_new_tokens = 16
    rows = build_router_rows([TWO_CITIES], system_prompt="Route it.")
    metrics = router.evaluate(rows, return_decisions=True)
    assert metrics["n"] == 1
    assert metrics["latency_ms_p50"] is not None
    before = metrics["decisions"][0].text

    metrics["score"] = np.float64(0.5)  # numpy scalars go into the card as numbers
    saved = router.save(tmp_path / "router", mode=mode, metrics=metrics)
    card = json.loads((saved / "router_card.json").read_text())
    assert card["mode"] == mode and card["system_prompt"] == "Route it."
    assert card["metrics"]["n"] == 1 and card["metrics"]["score"] == 0.5
    assert "decisions" not in card["metrics"]

    reloaded = ToolRouter.from_pretrained(saved)
    assert hasattr(reloaded.model, "peft_config") == (mode == "lora")
    decision = reloaded.route(TWO_CITIES["query"], json.loads(rows[0]["router_tools"]))
    assert decision.text == before  # greedy, so the reloaded router decides the same
    assert reloaded.system_prompt == "Route it."


def test_evaluate_routes_each_row_with_the_routers_own_prompt(monkeypatch):
    prompts = []
    replies = iter(
        [
            render_calls(TWO_CITIES["gold_calls"]),  # right
            ABSTAIN_REPLY,  # abstains on a row that needs calls
            "",  # malformed on an abstain row
            render_calls([_call("book_flight", to="Rome")]),  # a tool that wasn't offered
        ]
    )

    def fake_generate(model, tokenizer, messages, max_new_tokens):
        prompts.append(split_prompt(messages)[0])
        return next(replies), 10.0 * len(prompts)

    monkeypatch.setattr(router_module, "_generate", fake_generate)
    abstain = {"query": "Hi!", "tools": [SEARCH], "gold_calls": []}
    rows = build_router_rows(
        [TWO_CITIES, TWO_CITIES, abstain, abstain], system_prompt="Old prompt."
    )
    model, tok = _tiny_model_and_tokenizer()
    m = ToolRouter(model, tok, system_prompt="Route it.").evaluate(rows, return_decisions=True)
    assert prompts == ["Route it."] * 4
    assert m["tool_selection_accuracy"] == 0.25
    assert (m["false_abstention_rate"], m["abstention_accuracy"], m["malformed_rate"]) == (
        0.5,
        0.0,
        0.25,
    )
    assert (m["argument_accuracy"], m["argument_accuracy_n"]) == (1.0, 1)
    assert m["hallucinated_tool_rate"] == 0.25
    assert (m["latency_ms_p50"], m["latency_ms_p95"]) == (25.0, pytest.approx(38.5))
    assert [d.abstained for d in m["decisions"]] == [False, True, False, False]
    assert [d.malformed for d in m["decisions"]] == [False, False, True, False]


def test_lora_save_needs_a_peft_model(tmp_path):
    model, tok = _tiny_model_and_tokenizer()
    with pytest.raises(ValueError, match="needs a PEFT model"):
        ToolRouter(model, tok).save(tmp_path, mode="lora")


def test_lora_save_needs_a_base_model_it_can_reload(tmp_path):
    from peft import LoraConfig, get_peft_model

    model, tok = _tiny_model_and_tokenizer()  # built from a config: no base model path
    peft_model = get_peft_model(model, LoraConfig(r=4, target_modules=["c_attn"]))
    with pytest.raises(ValueError, match="use mode='full'"):
        ToolRouter(peft_model, tok).save(tmp_path, mode="lora")


def test_grpo_reward_functions_get_the_router_columns(tmp_path):
    from agenttune.core.backend_factory import create_agentic_trainer

    seen = []

    def spy(completions, **kwargs):
        seen.append({k: kwargs[k] for k in ("router_tools", "router_gold")})
        return [0.0] * len(completions)

    model, tok = _tiny_model_and_tokenizer()
    model.save_pretrained(tmp_path / "base")
    model = GPT2LMHeadModel.from_pretrained(tmp_path / "base")
    rows = [TWO_CITIES, {"query": "Hi!", "tools": [SEARCH], "gold_calls": []}] * 2
    ds = build_router_dataset(rows)
    trainer = create_agentic_trainer(
        "grpo",
        model=model,
        processing_class=tok,
        train_dataset=ds,
        reward_funcs=[*ROUTER_REWARDS, spy],
        output_dir=str(tmp_path / "grpo"),
        max_steps=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        num_generations=2,
        max_completion_length=8,
        use_cpu=True,
        report_to=[],
        save_strategy="no",
    )
    trainer.train()
    assert seen, "the reward functions were never called"
    assert set(seen[0]["router_gold"]) <= set(ds["router_gold"])
    assert len(seen[0]["router_tools"]) == len(seen[0]["router_gold"])
