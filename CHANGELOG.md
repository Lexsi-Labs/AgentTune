# Changelog

All notable changes to AgentTune will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- `GrepTool` no longer runs its pattern through a shell; a crafted pattern could run any
  command on the host.
- `SQLDatabaseTool`'s query action (and every tool built on it: `query`, `make_query_tool`,
  FinQA's `query_finqa_tables`) only accepts a single read-only `SELECT`/`WITH` statement.
  The setup actions `build_enron_db`, `build_finqa_db` and `create_from_dataset` are no
  longer in the model-facing schema or callable through `execute()`; call the Python
  methods instead.
- `multi_agent.router` in a trainer YAML is evaluated with `asteval` instead of `eval()`:
  documented expressions still work, imports and dunder access don't.
- `trust_remote_code` is now off by default in `ModelConfig` (SFT), `EvalConfig`, the
  Qwen3 embedding wrapper, and the dataset access check. Pass `trust_remote_code=True` for
  model repos that need it.

### Added

- `result_match_reward(..., gold_sql=..., db_paths=...)`, both optional dataset columns:
  row order counts when `gold_sql` ends in a top-level ORDER BY, and `db_paths` lists SQLite
  files on which the rollout's query and `gold_sql` must also return the same rows (#20).
- Rollouts pass `sql_tools` to reward functions: the names of the tools whose signature takes
  `sql_command`. `result_match_reward` counts only those tools' results (#20).
- `agenttune train --tools read_file,list_dir`: comma-separated `ToolRegistry` names,
  passed to the trainer as `tools=`, so agentic tool-calling training runs from the CLI.
- `result_match_reward(completions, gold_rows=...)` (opt-in, registered): `+2.0` when the last
  SQL tool result equals the gold query's rows as a multiset, else `-1.0`.

### Changed

- The reward score log no longer writes `./data/scores.jsonl` in the working directory by
  default. Set `AGENTTUNE_SCORE_LOG=path/to/scores.jsonl` to keep a trail; the last record per
  reward is still kept in memory (`get_score_logger().get_last(name)`) (#20).
- The LLM judge's verdict log (`TrajectoryEvaluator.evaluate_batch`) is no longer written to
  `data/judgments.jsonl` inside the install tree by default. Set
  `AGENTTUNE_JUDGMENT_LOG=path/to/judgments.jsonl` (the older `JUDGMENTS_FILE` still works).
  `JudgmentHook` takes `output_file` or `AGENTTUNE_JUDGMENT_LOG` and raises `ValueError`
  without either, instead of writing `data/judgments.jsonl` in the working directory.
- `result_match_reward` scores the last tool result that ran (not an error), so a failed
  look-around query after the answer no longer turns +2.0 into -1.0 (#20).
- `ToolRegistry.auto_register_builtins()` skips names that are already registered instead of
  overwriting them, and `get()` no longer calls it.
- `create_agentic_trainer` and `create_rag_trainer` default to `backend="trl"`.
  `backend="auto"` (Unsloth when importable) is still available, but opt-in.
- `DeploymentGate.evaluate_decision` blocks the deploy when the test set is empty, instead
  of approving a model it never scored.
- `EvalRunner` counts a run with no verdict as wrong, and a threshold whose metric could
  not be measured is a violation, so a crashing pipeline no longer passes CI.
- Audit entries log the pipeline's real input in `input` (the prompt template moves to
  `prompt_template`). `DeploymentGate` test sets and `training_bridge` SFT/BCO examples built
  from the audit log now see the actual cases.
- `Project.evaluate` defaults to the new `final_answer_match`, which scores only the agent's
  final answer (the last `finish` call's `answer`, or its last text), comparing case-,
  whitespace- and punctuation-insensitively and numbers by value. The old default,
  `answer_match`, gave 1.0 whenever any tool result contained the expected text: an agent
  that computed 5 and then answered "7" or "I don't know" scored full marks, and "15"
  matched "5". `answer_match` is still exported; pass `scorer=answer_match` for the old
  behaviour. `final_answer(log)` returns the final answer itself.
- Development status classifier: Beta.

### Fixed

- Chat templates that ignore `tools` (Tiny Aya, Aya Expanse, North, Gemma 3): rollouts fold tool
  results into user turns for the model, and reward functions got that folded conversation, with
  no `"tool"` turn. `result_match_reward` scored every rollout -1.0, `structure_reward` scored every
  tool call -0.15, and `query_reward` saw neither rows nor errors. Rewards now get the real tool
  turns, for any `tool_result_format` (#20).
- `result_match_reward` accepts the correct rows with their columns in another order
  (`select age, name` for `select name, age`), when one column order fits every row; thanks to
  @shro-2002 (#21).
- `result_match_reward` gave +2.0 to a query that writes its rows itself (`select 'Joe', 31
  union all ...`, `values (...)`, a CTE of literals, `sqlite_master`); a query that reads none
  of the database's tables no longer matches, nor does a result from a tool that runs no SQL
  (one that echoes its input) (#20).
- `result_match_reward` raised `TypeError` on dict rows or on a list or dict inside a cell;
  rows are compared in a canonical form. Floats compare within abs 1e-6 / rel 1e-9, so
  `0.1 + 0.2` matches `0.3` (#20).
- When one assistant turn called both a tool that could not run and one that could, each tool
  result carried the other call's id; results now stay in call order.
- `agenttune.agentic.events.judgment_hook` could not be imported (`agentic/events.py` shadowed
  the `agentic/events/` folder) and was left out of the wheel. The event types moved into
  `agentic/events/__init__.py`; `from agenttune.agentic.events import Event, EventKind, EventLog`
  works as before.
- `load_finqa_datasets(data_dir=...)` unpacked the download into `./data` whatever `data_dir`
  said, then failed to find the CSVs in `data_dir`; the files now go to `data_dir`.
- `ToolRegistry.get(name)` imports only the requested builtin's module; fetching
  `read_file` no longer raises `ImportError` when `langchain_community` isn't installed.
- A tool registered with `register_custom()` under a builtin's name (e.g. a sandboxed
  `run_bash`) was replaced by the builtin on the first `get()`; it now takes precedence.
- `ToolRegistry.list_all()` returned `[]` until the first `get()`; it now includes builtins.
- LLM judge: a non-finite score (`NaN`, `inf`) parses as 0.0 instead of 1.0
  (`min(1.0, nan)` is 1.0).
- `MathAccuracyMetric`: a lone fraction (`3/4`, `\frac{3}{4}`, `\dfrac`, `\tfrac`) is compared by
  value, and `\boxed{...}` content may hold nested braces.
- `MathAccuracyMetric`: with several conclusion sentences ("So ... Therefore ..."), the last one
  gives the answer, not the first.
- SQL `reward_correct_answer` and `numerical_match_reward` read thousands separators: `1,234` is
  1234, not 1.
- FinQA number extraction: a number ends in a digit (`5, up` is 5), `th` is an ordinal rather than
  trillions, and `-$5` keeps its sign while `$10-$20` is a range.
- `pip install agenttune` on Python 3.12/3.13 could fail: pip backtracked pandas to an sdist (2.1.0),
  which does not build (2.2.2 on Python 3.13). pandas now needs `>=2.2.3`.
- SQL `query_reward`: a WHERE clause that names no column (`where 1 = 1`) no longer earns the
  WHERE bonus, so `select * ... where 1 = 1` plus `*yes*` no longer scores the same as the real
  query (#11).
- SQL `query_reward` read rows and errors only from list/dict tool content; rollouts store
  `str(result)`, so every result counted as "no rows". Text tool output is now parsed.
- SQL `query_reward`, `structure_reward` and `result_match_reward` read the turns from the
  `conversations` the agentic trainers pass, and parse JSON-string tool-call `arguments`. They read
  only `completions`, which holds the assistant text, so in training they never saw a query or a
  tool result (`query_reward` was always -1.5, `structure_reward` always 0.0).
- `DeploymentGate.apply_decision` crashed with `TypeError` on every approved deploy that
  used the default deploy function (wrong argument name for `deploy_trained_model`).
- `hybrid_prm_reward` scored 1.0 for no tool use and 0.0 for any tool use (tool calls
  without a schema counted as invalid), sent an unused judge request every step, and
  returned all zeros inside a running event loop (Jupyter, Colab). TAC no longer scores
  calls it has no schema for; pass `tool_schemas=` to check arguments and flag
  hallucinated tools.
- `SQLDatabaseTool` kept using an override `db_uri` for later calls without one.
- `train_grpo.py --hub_private` could not be turned off; use `--no-hub_private`.

## [1.1.0] - 2026-09-28

### Added

- Cohere tool calling: the rollout parses Command R7B
  (`<|START_ACTION|>[{"tool_name", "parameters"}]<|END_ACTION|>`, also with the markers stripped)
  and Command-R / Aya Expanse (`Action: ```json [...]````) calls, and the plain
  `[{"tool_name", "parameters"}]` list the fallback prompt asks for.
- `tools_fallback_prompt` and `tool_result_format` on `create_rollout_fn` and
  `create_agentic_trainer("grpo", ...)`: for templates that ignore `tools` (every Cohere
  hackathon model: Tiny Aya, Aya Expanse, Aya Vision, North) the schemas go into the system
  prompt and tool results come back as user turns, with a warning. `None` raises instead.
- `agenttune[vllm]` extra; `require_vllm()` gives an install hint where vLLM is needed.
- GRPO and RLOO runs with tools write `<output_dir>/trajectories.jsonl`, one
  `Trajectory.to_dict()` record per rollout, with tool calls as
  `{"id", "name", "arguments": dict}` for every model family. AuditKIT's
  `episodes_from_agenttune` reads it directly. `trajectories_file=` renames it, `None` turns it off.
- `Trajectory.to_dict()` and `trajectory_writer(path)` (an `on_trajectory_end` hook).
- `lexsi_provenance.json` (`lexsi.provenance/1`) in every model/run directory saved by the TRL
  GRPO, RLOO, DPO, BCO and PPO trainers, embedding the training dataset folder's own provenance
  when it has one (`agenttune.utils.provenance`).

### Changed

- `transformers>=5.15,<6` (resolves to 5.17.0); base install uses `trl==1.7.1` and no longer
  pulls vLLM; `torchvision` added for `cohere_compass`.
- `agenttune.__version__` is read from the installed package metadata.

### Fixed

- Tool-using rollouts executed 0 tool calls on every Cohere model, and crashed on turn 2 with
  Aya Expanse and Aya Vision.
- Tool-call arguments were double-encoded as a JSON string on templates that apply `tojson`.
- The package did not install on macOS (vLLM in the base requirements).
- A reply that is a JSON list of non-objects (e.g. `[2, 3]`) raised `TypeError` in the
  tool-call parser and aborted the GRPO step.
- `final_response` (and the assistant turn sent back to the model) kept special tokens such as
  `<|START_RESPONSE|>` and `<EOS_TOKEN>`.
- A template that renders a `tool` turn empty (Tiny Aya, North) dropped the tool result
  silently; the result is now folded into a user turn, with a warning.

## [1.0.0] - 2026-09-01

First public release. The `agenttune.agentic` public API is frozen under semver —
exports, signatures, `EventKind` / `MemoryKind` values, `EventLog` projection schemas,
and documented return-dict shapes will not change without a major version bump.

### RL training

- `create_agentic_trainer(algorithm=...)` — one entry point for `grpo`, `ppo`, `dpo`,
  `rloo`, and `bco`, each running real tool-calling rollouts. Built on TRL.
- Rollout engines: `transformers` (local), `vllm` (batched), `api` (any LiteLLM provider).
- `REWARD_REGISTRY` — 26 named reward functions with `combine_rewards(...)`; `LLMJudge`
  with hosted-API, local `transformers`, and local `vllm` backends.
- Optional, unofficial Unsloth backend (`backend="unsloth"` / `"auto"`), installed
  separately.

### Agentic spine

- Two-tier `EventLog` trajectory schema — `light` (observational) and `full`
  (trainable: token spans + logprobs).
- Agent strategies: ReAct, Plan-and-Solve, Reflexion, MemoryReAct, Tree-of-Thoughts.
- Memory: InContext, Vector, Graph, plus `TrajectoryStore`.
- Harness: `DictToolHarness` (pure-Python) and `OpenEnvHarness` (sandboxed OpenEnv).
- `Project` lifecycle: `infer` / `collect` / `evaluate` / `evaluate_agentic` / `train` /
  `distill` / `heal`.
- Agentic distillation — behavior-clone a teacher's trajectories into a small student.

### DECIDE

- YAML decision-workflow engine (`llm_call`, `llm_judge`, `router`, `rules`, `parallel`,
  `human_review`, `tool_call`, `output`) compiled to a `langgraph` `StateGraph`, with
  audit logging and step-limit enforcement.
- BFSI and generic templates; `FileWriter` / `PostgresWriter` / `WebhookSender`
  destinations.
- Self-healing closed loop: detect → classify → generate → retrain → gate → redeploy.

### Agentic RAG

- Retrieval backends (`SQLiteFTSBackend`, `ChromaBackend`), a `search_corpus` tool, and
  GRPO training against a retrieval reward.
- A 6-stage docs-to-training-data synthesis pipeline.

### Multi-agent orchestration

- `AgentTuneGraph` (LangGraph) composes rollout nodes and LLM judges into one
  GRPO-compatible reward / rollout function.

### Packaging

- Python 3.12+. `pip install -e .` covers the spine, RL training, RAG, extra eval
  metrics, the PostgreSQL destination, and the OpenEnv sandbox. Extras: `[service]`,
  `[docs]`, `[dev]`, `[flash-attn]`.
- Source-available under the Lexsi Labs Source Available License (LSAL) v1.1.

---

Development prior to 1.0.0 was internal and is not tracked here.

[1.0.0]: https://github.com/Lexsi-Labs/AgentTune/releases/tag/v1.0.0
