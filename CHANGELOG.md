# Changelog

All notable changes to AgentTune will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- Pillow is now `>=13.0.0,<14` (security fixes) and `pdfplumber` `<0.12`. On Colab, which ships Pillow 11.3, installing
  AgentTune replaces it: restart the runtime afterwards.
- `GrepTool` no longer runs its pattern through a shell; a crafted pattern could run any
  command on the host.
- `SQLDatabaseTool` opens its database read-only: SQLite with `mode=ro` (a missing file is an error,
  not a new empty database). PostgreSQL and MySQL sessions are set read-only too, but a statement can
  undo that default, so connect with a database role that can only read; on those two backends the
  statement check is also stricter (no extra semicolon, dollar quote, backslash, `#`, `--` or block comment, and no server-file or dynamic-SQL functions). The query action (and
  every tool built on it: `query`, `make_query_tool`, FinQA's `query_finqa_tables`) also only accepts
  a single read-only `SELECT`/`WITH` statement. `db_uri` is set when the tool is built and is no
  longer a parameter of `execute()`, so it is not part of the tool schema the model sees. The setup
  actions `build_enron_db`, `build_finqa_db` and `create_from_dataset` are no longer in the
  model-facing schema or callable through `execute()`; call the Python methods instead.
- `SQLDatabaseTool(..., read_only_role=True)`: the query action refuses to run on a database other than
  SQLite until you say the connection uses a role that can only read. A statement check cannot cover every
  dialect, so on PostgreSQL and MySQL the role is the guard and the check is a second layer.
- `asteval` is now `>=1.0.9`, so an old install no longer keeps known sandbox escapes.
- `multi_agent.router` in a trainer YAML is evaluated with `asteval` instead of `eval()`:
  documented expressions still work, imports and dunder access don't.
- `trust_remote_code` is now off by default in `ModelConfig` (SFT), `EvalConfig`, the
  Qwen3 embedding wrapper, and the dataset access check. Pass `trust_remote_code=True` for
  model repos that need it.

### Added

- `agenttune.agentic.tool_router`: train a small model that picks which tools to call, with what
  arguments, or none (#40). `build_router_dataset()` builds SFT/GRPO rows with seeded tool shuffling,
  distractor tools and synthesized abstain rows, and checks each example against its tools' JSON
  schemas. Decisions are scored on tool selection, arguments (checked against each tool's JSON
  schema and the gold values), irrelevant-tool calls and abstention, as four GRPO rewards in
  `REWARD_REGISTRY` and as evaluation metrics; an empty or unparseable reply never counts as
  abstaining.
  `train_router_sft()` runs the SFT warm start. `ToolRouter` evaluates (with p50/p95 decision
  latency), saves as a LoRA adapter or a full model with a `router_card.json`, and reloads with
  `from_pretrained()`. See `docs/user-guide/tool-router.md`.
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

- The deployment gate now builds its test set from a real audit log: completion entries were filed as stages, so the set was empty and `FullClosedLoop` never deployed. Thanks to Priyansh.
- GRPO, RLOO and BCO rollouts on the transformers path ignored `max_completion_length` and `temperature` and always generated 256 tokens at 0.7; they now use the configured values (and `generation_kwargs`), and decode greedily when the temperature is 0. A negative temperature, or a boolean where a number is expected, now raises a `ValueError`. Thanks to anant (antcybersec).
- On Gemma and Llama 3 templates the rollout prompt got a second BOS at generation, and on Qwen 2.5 and Qwen3 every tool call appeared twice in the next prompt; both are fixed.
- Non-ASCII tool-call arguments (Hindi, Arabic and so on) were stored as `\uXXXX` escapes and shown that way to the model; they are now kept as text.
- `RunPythonTool` left its temporary script behind when the run timed out, failed to start or could not be written; it is now always removed.
- `generate_scenarios` no longer raises `TypeError` when it prints the preview or the difficulty histogram.
- `validate_config` works on a real `SFTConfig`: it raised `ModuleNotFoundError` on imports of modules that do not exist and rejected every valid precision (including `auto`), and the module raised `TypeError` on Python 3.12 and 3.13. The optimizer and scheduler availability checks, which could never run, are removed.
- `monitor_training()` no longer raises `AttributeError`: it called a `ConfigValidator.validate_config` that does not exist.
- An LLM judge reply with a null or non-numeric `score`, or a JSON object or array with no `score` at all (`{"explanation": "failed at step 1"}`, `[1]`), now scores 0.0; before, a digit in its explanation was read as the score.
- A NaN or infinite judge score now earns 0.0 in the per-stage, episode and collect decide rewards; it earned 1.0 before.
- SQL reward: a gold answer written `1,234` now matches a reply of "the total is 1,234" (or `1234`); it scored 0.0 before.
- Math metric: a boxed symbolic fraction such as `\frac{\pi}{2}` was scored by its last number, so it matched `\frac{3\pi}{2}`, and `\frac{1}{0}` matched `\frac{5}{0}`. Such answers now compare as normalized LaTeX, and a fraction at the end of free text is read as a fraction.
- Math metric: `\boxed{\frac{1}{2} \text{ or } 0.5}` is read as 0.5, not as the glued text `\frac{1}{2}0.5`; a boxed answer is kept as LaTeX only when it ends in a fraction.
- Math metric: a long run of digits in a `<SOLUTION>` tag or last sentence made the fraction scan quadratic (40,000 digits took about 4 s); it is now linear.
- Math metric: `\frac{1,000}{2}` and `1,000/2` read 2 instead of 500; thousands separators inside a fraction are now read.
- Math metric: "So the total is 16 eggs. The answer is 18" read 16 because the first matching conclusion pattern won; the latest "Therefore ... is" or "answer is" conclusion now wins, while a later "earns N per" or "takes N units" phrase no longer overrides it.
- Math metric: the "Therefore/Thus/So/Hence" pattern backtracked quadratically, so a 200 KB answer with no number took about 12 s to score; the gap is now limited to 200 characters.
- Agentic PPO: the trainer lacked `is_distributed_loading_by_transformers`, so saving a checkpoint from a rank that does not write no longer raises `AttributeError`; the trainer now sets the attribute.
- Tool calls keep their name and arguments. Arguments with a `name` or `function` key
  (`<function=create_user>{"name": "Alice"}</function>`) were read as a call to a tool named
  `Alice` with no arguments, in every format that names the tool outside the JSON (Llama,
  Mistral, DeepSeek, Functionary, Harmony, ReAct). ReAct arguments with a nested object were cut at
  the first `}` and reached the tool as one broken `input` string, and a brace inside a string
  argument lost Mistral and Functionary calls. Thanks to Saksham (saksham1341).
- Agentic PPO takes the old log-probabilities from a forward pass of the policy. They came from
  rebuilt logits holding the rollout's log-probs, which were all zero on the transformers path, so
  the first update already had a ratio far from 1 and a very large KL penalty.
- Agentic PPO rollouts generate with `response_length` and `temperature` instead of a fixed
  256 tokens at 0.7 per turn.
- A PPO trainer swaps TRL's `batch_generation` only while its own `train()` runs, so building a
  second PPO trainer no longer changes how the first one generates.
- PPO with `reward_funcs` trained on almost none of their reward. `RewardFnWrapper` put the
  score at one position, `ctx_len - 1`: the token before the response with tools, the middle of
  the sequence without (nothing set `ctx_len` there). TRL's `get_reward()` reads it at the token
  before the response's first padding token, so with tools every non-empty response scored 0.0
  (`objective/scores` stayed 0), and without tools only a response ending exactly there was
  scored. The score is now at every position. The prompts and completions the reward functions
  get no longer contain padding, which reached them as token id 0 (`!` in Qwen2.5's vocabulary).
  Without tools, the wrapper now splits prompt from completion where the prompt ends.
- PPO reward functions get the dataset columns (`answer`, ...; for a `prompt` dataset AgentTune
  tokenizes) and, with tools (or a `rollout_engine`), the rollout's `conversations`,
  `trajectories`, `tool_call_counts`, `sql_tools` and its other rollout fields (excluding
  `responses`, which PPO reserves for its fallback signature), as GRPO's do, for each slice of
  rows `get_reward()` scores. Before, only `tool_call_counts` came
  through, with tools and only when a batch was scored in one slice, so in `ppo.ipynb`
  `reward_correct_answer` got no `answer` and added nothing. A reward function without
  `**kwargs` gets only the ones it names, and a `TypeError` raised inside it is raised instead of
  retried in another calling style without its kwargs. The patched `batch_generation` holds the
  trainer weakly, so a PPO trainer can be freed. Agentic PPO with `num_sample_generations > 0`
  failed at setup: its eval path imported `truncate_response` and `get_reward` from modules TRL
  1.7.1 does not have; it now imports them from `trl.experimental` (part of #23).
- Agentic RLOO passes the rollout's fields to the reward functions, as GRPO does. Before, they
  got only the decoded rollout, tool output included, so the answer rewards changed in #24 could
  still read a number from a tool result as the answer, and the rewards that read
  `conversations` (`query_reward`, `structure_reward`, `result_match_reward`) never got it
  (part of #23).
- Multi-turn tool rollouts: the ids added to `completion_ids` after each tool step are now the
  chat template's own (the rest of the model's turn, the tool or folded user turns with their
  markers, the next generation prompt) instead of the bare `str(result)` of each call. Before,
  the trainer scored the turn after a tool call in a context it was never sampled from, which
  skews the loss and, under vLLM, the importance-sampling ratios. These ids stay out of the
  loss (`env_mask` 0); masked segments are longer than before. The user turns added by
  `force_action_on_stall` and `force_final_answer` are still not in `completion_ids`. If the
  template cannot render the tool turn, the rollout warns and adds the bare results as before (#25).
  RLOO and DPO do not read `env_mask`, so they now train on the added template markers as well as the results.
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
- SQL `reward_correct_answer` paid 1.5 when any number in the completion matched `answer`, so
  "41, 42 or 43" and `0;1;2;...;999` (one word, so also concise) scored like "42". It now reads
  the last number of the final reply. A number joined to the word or number before it
  (`ORD-1003`, `SKU-C91`, `orders_2023`) or inside a hyphenated date or range (`2026-09-03`,
  `40-44`) is not read, so `3 units short on ORD-1003` reads 3; a unit after a number is
  (`12GB` reads 12). Other numbers after the answer are read as the answer: `42 units, reorder
  point 1000`, `ticket #4418`, `due Sep 3, 2026`.
- In agentic GRPO, `completions` is the decoded `completion_ids`: every turn plus the raw tool
  output, as one message. So a number the tool returned counted as the answer, a long tool result
  made the reply "not concise", and markdown or `*no*` in tool output was scored as the reply's.
  `reward_correct_answer`, `reward_concise_answer`, `correctness_reward`, `sql_format_reward`,
  `answer_correctness_reward` and `finqa_answer_correctness_reward` now read the last assistant
  turn from the rollout's `conversations` when the trainer passes it (agentic GRPO does; RLOO and
  PPO do not). A dataset column named `conversations` is not read as the reply.
- `reward_concise_answer` gives 0.0, not 0.3, when there is no final reply.
- `answer_correctness_reward` gave 0.5 to an empty answer (`""` is a substring of every gold), to a
  sub-word fragment (`a` for `Paris`), to a list of candidates (`Paris or Lyon or Marseille`) and
  to a stop word of a long gold (`the`), and 0.5 or 1.0 to every answer when no gold was passed.
  Partial credit now needs one answer to contain the other as whole words and be at most twice as
  long. A list then pays only when the gold has at least as many words as the rest of the list,
  so at most two of its candidates can pay, and listing never beats committing to the likelier
  one (0.5 x (p1 + p2) <= max(p1, p2)). An empty answer or no gold (`None`) scores 0.0. Partial credit is gone for an answer inside a sentence (`The answer is
  Paris`, or a reply without `<answer>` more than twice the gold's length), for a short answer to
  a long gold (`Roosevelt` for `Franklin D. Roosevelt`), across inflections (`apple`/`apples`) and
  in scripts without spaces (`北京`/`北京市`). The same applies to the text path of
  `finqa_answer_correctness_reward`.
- `finqa_answer_correctness_reward` matched every number in `<answer>` against the gold, so a list
  of candidates or a spray of numbers scored 1.0. It now reads the first number in `<answer>`, as
  `numerical_match_reward` does; an answer that opens with another number (`In 2009, revenue grew
  14.1%`) reads that one.
- `DeploymentGate.apply_decision` crashed with `TypeError` on every approved deploy that
  used the default deploy function (wrong argument name for `deploy_trained_model`).
- `hybrid_prm_reward` scored 1.0 for no tool use and 0.0 for any tool use (tool calls
  without a schema counted as invalid), sent an unused judge request every step, and
  returned all zeros inside a running event loop (Jupyter, Colab). TAC no longer scores
  calls it has no schema for; pass `tool_schemas=` to check arguments and flag
  hallucinated tools.
- `train_grpo.py --hub_private` could not be turned off; use `--no-hub_private`.
- `EvalRunner` counts a run that has audit entries as measured even when its cost is 0.0, so a
  `cost_per_decision` threshold no longer fails every run on a local model.
- `FullClosedLoop` rebuilds its gate test set when it was empty at construction and runs have
  accumulated since, instead of blocking every deploy for the life of the object.
- The production-compositions guide says again that a configuration file is code: a `training.tools`
  entry of `type: custom` imports and constructs the class it names.
- `IsolatedTool` did not enforce `timeout_s`: it waited for the worker to finish, then ran the tool a second time in the calling process (a 4 s tool with `timeout_s=1` took 9 s and ran twice). A timeout now kills the worker and returns an error result (`error="timeout"`) within about `timeout_s`, without re-running the tool.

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
