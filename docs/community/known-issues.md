# Known Issues

Found by reading the code directly, module by module, rather than trusting existing docs.
Most of what's below is narrow, one function, one edge case. A few are significant gaps
between what a reader might assume is wired up and what actually runs. Organized by how
much each should worry you.

## Training correctness: open issues in the tool-calling trainers

These change what the model learns. Until they are fixed, treat PPO, RLOO, DPO and BCO
with tool calls as **experimental**; GRPO is the most exercised path. Paths are under
`src/agenttune/`.

- **PPO trains on a different prompt than it generated from.** Training sequences start
  from the raw dataset prompt (padded to `max_length`), while generation used the
  chat-templated prompt with tool schemas.
- **PPO trains on tool-result tokens as policy tokens.** TRL's PPO has no mask for
  tokens inside a completion that the policy did not sample.
- **RLOO drops the tool mask.** `backends/trl/agentic/rloo/agentic_rloo.py` hands TRL only
  `completion_ids` from the rollout, so tool-result tokens are trained as policy tokens.
- **DPO counts tool tokens and loses extra columns.** Chosen/rejected masks are rebuilt as
  "not padding" (`backends/trl/agentic/dpo/agentic_dpo.py`), so tool results enter the
  log-ratio. The `answer`-column lookup is keyed by JSON but queried with decoded template
  text, so it misses on conversational prompts.
- **Online BCO trains on the final answer only.** Tool calls and results are dropped from
  the BCO examples (`backends/trl/agentic/bco/agentic_bco.py`), which can teach the model to
  answer without using tools.
- **Multi-turn token ids don't match the generation context.** In
  `agentic/rollout_engines/rollout_factory.py`, `completion_ids` join each turn's tokens with
  bare re-encoded tool text, without the chat template's role tokens, stall nudges or
  `<think>` stripping. This affects every algorithm, GRPO included, on multi-turn rollouts.
- **The Unsloth BCO backend** (`backends/unsloth/agentic/bco/agentic_bco.py`) forwards
  `max_completion_length` into `BCOConfig` (`trainer.args`), so `max_completion_length` is
  honoured there, while it still does not attach `_max_new_tokens` or `_temperature` on its
  trainer — so `max_new_tokens` (as an alias) and `temperature` still fall back to 256 / 0.7
  under `backend="unsloth"`.
- **The Unsloth PPO backend** (`backends/unsloth/agentic/ppo/agentic_ppo.py`) is a separate
  copy and was not changed with the TRL one: it keeps the old log-probability code, still puts
  the reward at one position that TRL does not read, and its eval sampling imports modules
  TRL 1.7.1 does not have.

## Looks like it works, doesn't, or gives a quietly wrong answer

- **~~Fetching *any* tool can crash on an unrelated missing dependency~~ Fixed.**
  `ToolRegistry.get(name)` now imports only the module of the builtin it's asked for, so
  fetching the pure-stdlib `read_file` no longer imports `langchain_community`; only the
  tools that wrap it (Slack/GitHub/Playwright/SQL/web-search) need it installed.
- **`DistilledJudge` silently returns an all-zero reward** if `transformers` isn't installed
  or its checkpoint fails to load; logged as a warning, not raised as an error.
- **`RougeMetric`/`BleuMetric` silently return `0.0`** if `rouge_score`/`nltk` aren't
  installed; the eval appears to succeed, the score is just meaningless.
- **`OutputStage._route_to_destination` is a dead no-op.** Harmless; real destination
  routing happens separately via `DestinationRouter.route()` after the whole pipeline
  finishes; but this specific method does nothing if you go looking at it.
- **`StageWiseRunner` silently ignores all conditional routing** (`on_result`/`rules`/
  `router`/`goto`/`next`); it just runs every stage top-to-bottom. Not a substitute for
  `GraphRunner` on any template with branching.
- **`decide/audit.py`'s `AuditReader.extract_dpo_pairs`** (and `DecideToTrainerBridge.extract_bco_labels`
  in `decide/training_bridge.py`, which wraps `AuditReader` but implements this one itself)
  look for fields (`human_feedback`, a top-level `verdict`) that `AuditWriter` never emits;
  always return an empty list against a real log. **`CollectRunner` is the working
  alternative**: it builds DPO/BCO training records directly from in-memory
  `PipelineState` during a real run, not by re-parsing the audit log afterward.
- **~~`agenttune train` cannot currently succeed~~ Fixed.** Its `--dataset` flag
  used to land in `train_dataset` (the pre-loaded-dataset path) instead of the alias
  `dataset` that routes through `DataManager`'s HF-dataset-id loading path; fixed, a
  dataset id passed via the CLI now actually loads. A new `--reward-funcs` flag (names
  from `REWARD_REGISTRY`, comma-separated) makes `grpo`/`rloo` runnable via the CLI too.
  A `--tools` flag (names from `ToolRegistry`, comma-separated) makes agentic
  tool-calling training reachable from the CLI as well. See
  [User Guide: RL Training](../user-guide/rl-training.md).
- **A registry-fetched `SQLDatabaseTool()` has no database configured.**
  `ToolRegistry` instantiates it with no `db_uri`, but
  `.execute()` handles this cleanly, returning `ToolResult(success=False, error="No db_uri
  set. Pass it at construction: SQLDatabaseTool('sqlite:///mydb.db')")` rather than
  crashing. Still, you'll want to construct `SQLDatabaseTool(db_uri=...)` yourself rather
  than fetching the unconfigured instance from the registry.
