# Tool Router

A tool router is a small model that reads a request and the tools on offer and decides which
of them to call, with what arguments, or that none of them fits. It runs one turn and executes
nothing: the calls it returns are for your agent to run. Training one apart from the main
model lets a 0.5B–8B model make that decision instead of a large one.

Everything below is in `agenttune.agentic.tool_router`.

## Data

A routing example is a query, the tools offered, and the gold calls. An empty `gold_calls`
means no offered tool fits and the router should abstain.

```python
from agenttune.agentic.tool_router import build_router_dataset

weather = {
    "name": "get_weather",
    "description": "Current weather for a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}
examples = [
    {
        "query": "Weather in Paris and in Rome?",
        "tools": [weather],
        "gold_calls": [
            {"name": "get_weather", "arguments": {"city": "Paris"}},
            {"name": "get_weather", "arguments": {"city": "Rome"}},
        ],
    },
    {"query": "Tell me a joke.", "tools": [weather], "gold_calls": []},
]
train_ds = build_router_dataset(
    examples,
    distractor_pool=other_tools,  # tools to add as distractors
    n_distractors=2,
    abstain_fraction=0.2,
    seed=0,
)
```

A tool can be an OpenAI function schema (`{"type": "function", "function": {...}}`), the bare
function dict, or an AgentTune tool (anything with `to_schema()`). Each example is checked
when it is read: every tool's `parameters` must be a valid JSON schema, and every gold call
must name an offered tool, with arguments that validate against its schema. One example
that fails the check stops the build with an error naming the tool. Watch for two things
in data from elsewhere: BFCL-style schemas that use `"type": "dict"` (JSON Schema calls it
`"object"`), and gold arguments with the wrong type, such as `"5"` for an integer field.

Examples can also come from a `datasets.Dataset`, with `tools` and `gold_calls` stored as
JSON strings. Don't store them as nested structs: Arrow merges the keys of every row into
each one (a `"q": null` from one tool's arguments turns up in every other tool's), and the
check above then refuses the row.

`build_router_dataset()` options:

- **`n_distractors`**: tools from `distractor_pool` are added to each row, so the router
  learns to leave them alone.
- **`abstain_fraction`**: each row with gold calls also gets, with this probability, a copy
  of the query with the gold tools swapped for other tools from `distractor_pool`, labelled
  abstain. While the pool has enough tools left, the swap keeps the number of tools the
  same, so the router can't tell an abstain row by its tool count. Your own abstain
  examples should offer as many tools as the others, for the same reason. This assumes no
  other offered tool fits the query; leave it at 0 if one might.
- **`shuffle_tools`** (on by default): puts the tools in a random order per row, so the
  router can't learn a position.
- **`seed`**: the same seed gives the same rows.

Each row has:

| Column | Holds |
|---|---|
| `prompt` | The chat messages: a system prompt with the tools as JSON, then the query |
| `completion` | The gold reply: one `<tool_call>{"name": ..., "arguments": ...}</tool_call>` per call, or `No tool applies.` |
| `router_tools`, `router_gold` | The tools and gold calls as JSON, for the router rewards |
| `router_kind` | `select`, `select_with_distractors` or `abstain` |

## Scoring

The router's reply is parsed with the same parser the rollouts use, so a reply in any
tool-call format it reads counts, not only `<tool_call>` tags. A reply is one of three
things:

- **Calls**: at least one tool call the parser reads.
- **An abstention**: no call, and the text is `No tool applies.` Case, whitespace,
  surrounding quotes or backticks, trailing `.` or `!`, and a reasoning block before it
  don't matter.
- **Malformed**: anything else, for example an empty reply, a call cut off by the token
  limit, or a call the parser can't read. A malformed reply fails every axis that scores
  it, so it never passes for an abstention.

A decision is scored on four axes:

| Axis | Per decision | Metric (`aggregate()` / `ToolRouter.evaluate()`) |
|---|---|---|
| Tool selection | The calls name exactly the gold tools, counting repeats; on an abstain row, the reply abstains | `tool_selection_accuracy`, over all rows |
| Arguments | Each call's arguments validate against the tool's JSON schema (`jsonschema`); with the right tools, they also equal the gold arguments | `argument_validity`, over calls to offered tools; `argument_accuracy`, over rows with gold calls and the right tools |
| Irrelevant tools | Of the calls made, none goes to an offered tool outside the gold set, or to a tool that wasn't offered | `irrelevant_tool_rejection`, over rows that offer such a tool and where the router made a call; `hallucinated_tool_rate`, the share of rows with a call to a tool that wasn't offered |
| Abstention | An abstention when the gold has no call, a call when it has some | `abstention_accuracy`, over abstain rows; `false_abstention_rate`, the share of the others where the router abstained |

`malformed_rate` is the share of all rows with a malformed reply. Each metric comes with
`<metric>_n`, the number of rows (or calls) it is over. Arguments compare as JSON: key order
doesn't matter and `1` equals `1.0`, but `true` doesn't equal `1`, and strings must match
exactly.

## Training

Start with SFT on the gold replies:

```python
from peft import LoraConfig
from agenttune.agentic.tool_router import train_router_sft

router = train_router_sft(
    model,  # a causal LM loaded with from_pretrained
    tokenizer,
    train_ds,
    "out/router_sft",
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    num_train_epochs=2,
    learning_rate=2e-4,
)
```

Keyword arguments go to `trl.SFTConfig`. The loss is on the reply only. `max_length`
defaults to `None` here, not TRL's 1024: a router prompt carries every tool's schema, and TRL
truncates from the end, which is where the reply is. The router prompts with the system
prompt the dataset was built with (`build_router_dataset(..., system_prompt=...)`), read
from its first row. A custom system prompt must still ask for `No tool applies.` when no
tool fits: the targets and the scoring use that exact reply.

Then, optionally, run GRPO with the router rewards. They read the `router_tools` and
`router_gold` columns:

```python
from agenttune.agentic.tool_router import ROUTER_REWARDS, ToolRouter
from agenttune.core.backend_factory import create_agentic_trainer

trainer = create_agentic_trainer(
    "grpo",
    model=router.model,
    processing_class=tokenizer,
    train_dataset=train_ds,
    reward_funcs=list(ROUTER_REWARDS),  # registry names; weights via reward_weights=
)
trainer.train()
# wrap the trained model again to evaluate and save it
router = ToolRouter(trainer.model, tokenizer, system_prompt=router.system_prompt)
```

What each reward gives:

- **`router_tool_selection_reward`** and **`router_abstention_reward`**: `1.0` or `0.0`.
- **`router_argument_reward`**: the gold calls the reply reproduces, divided by the larger of
  the number of calls it made and the number of gold calls (so an extra call costs as much
  as a missing one), times the share of its calls to offered tools whose arguments
  validate. `None` on an abstain row.
- **`router_irrelevant_tool_reward`**: `1.0` if no call goes to a distractor or to a tool
  that wasn't offered. `None` when the row offers no distractor, or when the reply made no
  call.

With several reward functions, AgentTune combines them into one and counts `None` as `0.0`:

- A `None` for the whole row (an abstain row's argument reward, a row with no distractor) is
  the same for every completion of the prompt, so it doesn't change GRPO's advantages.
- A reply that makes no call scores `0.0` on the irrelevant-tool reward, the same as
  calling a distractor. The abstention reward is what tells the two apart.

## Evaluation, saving and reloading

```python
from agenttune.agentic.tool_router import ToolRouter, build_router_rows

metrics = router.evaluate(build_router_rows(held_out_examples))
router.save("out/router", mode="lora", metrics=metrics)  # or mode="full"

router = ToolRouter.from_pretrained("out/router")
decision = router.route("Weather in Oslo?", [weather])
decision.calls      # [{"name": "get_weather", "arguments": {"city": "Oslo"}}]
decision.abstained  # False: True only for the abstain reply
decision.malformed  # False: True for no call and no abstain reply
```

Evaluation and the latency it reports:

- **Decoding**: `evaluate()` and `route()` decode greedily, one row at a time.
- **Prompt**: `evaluate()` routes each row's query with `route()`, that is with the
  router's own system prompt, so the metrics describe what `route()` does.
- **`latency_ms_p50` / `latency_ms_p95`**: the wall time of one decision on the machine you
  run it on.

What each save mode writes:

- **Both modes**: a `router_card.json` recording the mode, the system prompt, the call format
  and the metrics you pass in, which is what `from_pretrained()` reads back.
- **`mode="lora"`**: only the adapter. Reloading it needs the base model the card names.
- **`mode="full"`**: the whole model. A LoRA adapter is merged into it first, and that merges
  the in-memory model as well.
