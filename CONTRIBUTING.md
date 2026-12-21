# Contributing

## Set up

```sh
python -m pip install -e . --group dev     # pip 25.1 or later. Or: uv sync
```

compache has no runtime dependencies. The `dev` group in `pyproject.toml` holds what the checks run with.

## Before you push

```sh
ruff check . && ruff format --check .
mypy
python -m pytest -q                        # about five minutes
node --test site/*.test.mjs                # the calculator
```

CI runs the same four, and on one Python version measures what the tests reach: `coverage report` fails under the floor in `pyproject.toml`. To see the report yourself, run `coverage run -m pytest -q` and then `coverage report`. The tests for the SDK adapters skip unless the SDKs are installed. CI's `sdks` job installs their latest, and the workflow runs weekly as well, because those packages change without a commit here.

## Where things are

`src/compache/` is flat: each module is an import path, a logger name and a patch target in the tests. A module imports from its own row and the rows above it.

| Modules | Job | Tests |
|---|---|---|
| `errors`, `usage`, `quotes`, `agent_tools`, `_tls` | `ContractError`; provider usage counters; labels read from what a reply repeats; tool batches; certificates for urllib | with their users |
| `wire/` | Provider request and reply shapes: one module per dialect (`chat`, `anthropic`, `responses`, `gemini`), cache marks, hashing, server-sent events | `test_wire` |
| `threads`, `labels`, `record`, `notes` | Thread and label formats and their files; the record folder (`turns.jsonl`, `calls.jsonl`); labels a sampled reply writes | `test_threads`, `test_labels`, `test_record`, `test_notes` |
| `optimizer/contracts`, `parts` | `ModelSpec`; requests, sources and archive notices | `test_citation_protection`, `test_edit_accounting` |
| `models`, `models.json` | Prices and cache rules of known models | `test_api`, `site/models.test.mjs` |
| `optimizer/demand`, `pricing`, `planner` | When users return; what a request and a ping cost; when to ping. `distribution` re-exports all three | `test_distribution_planner`, `test_ping_*`, `test_request_tariff` |
| `optimizer/retention`, `edit_accounting`, `recovery` | What stays in view; the size of a sent view; the `reopen` tool | `test_retention_recipe`, `test_edit_accounting`, `test_reopen_tool` |
| `optimizer/session`, `cache_breaks`, `shared_prefix`, `header_traffic`, `usage` | The policy at run time; cache misses explained; system prompts shared across threads; OpenAI Responses usage counters | `test_session*`, `test_cache_breaks`, `test_shared_prefix`, `test_header_traffic`, `test_usage_snapshot` |
| `optimizer/solve`, `replay`, `host_ledger` | The fit; the replay; a replay against the host's own ledger | `test_solve`, `test_replay`, `test_within_run_calls` |
| `agent/` | The same for tool loops, per model call: `calls` reads them, `flow` prices them, `fit` chooses, `engine` runs | `test_agent`, `test_agent_tasks` |
| `api`, `policy`, `session`, `profile` | `fit` and `replay`; `Policy`; `Session` and `Turn`; a measured workload and its calculator link | `test_api`, `test_profile` |
| `defaults`, `stats`, `learn` | The starter policy; what a record says was saved; refits as a record grows | `test_defaults`, `test_stats`, `test_learn` |
| `langfuse`, `otel`, `mlflow`, `_observations`, `transcripts` | Trace readers. `_observations` rebuilds threads from rows for the first three; `transcripts` reads coding agents' session files | `test_langfuse`, `test_otel`, `test_mlflow`, `test_transcripts` |
| `live/` | The request path. `core` holds `Live`, in the order a request passes through it; `state`, `turns`, `view`, `reasoning`, `streams`, `tool`, `ledger` are what it works with | `test_live`, `test_agent_live`, `test_agent_paths` |
| `wrap`, `proxy`, `langchain`, `litellm`, `hermes` | Ways in: an SDK client, a base URL, framework hooks | `test_wrap`, `test_proxy`, `test_langchain`, `test_litellm`, `test_hermes`, `test_integrations` |
| `launch`, `places`, `doctor` | The `compache wrap` and `compache doctor` commands; where each coding agent's own settings send its requests | `test_launch` |
| `cli` | The command line | `test_cli`, `test_quickstart` |

- Public: the names in `compache.__all__` and `compache.optimizer.__all__`, and the adapter modules `langchain`, `litellm`, `hermes`, `langfuse`, `otel`, `mlflow`. Other modules are internal.
- `compache.wrap` and `compache.profile` are the functions. Reach their modules' other names with `from compache.wrap import ...`.
- Outside `src/`: `site/` is the calculator, whose prices and defaults tests hold to the package; `scripts/figures.py` draws `docs/assets/` from `docs/assets/data/`, in the typefaces under `docs/assets/fonts/`; `integrations/hermes/` is the Hermes plugin's entry; `benchmarks/` has a README per benchmark.

## What the code keeps to

1. **It fails open, and says so.** On the request path an error never reaches the application: the request goes out as the application wrote it. It is never silent either. Every `except Exception` logs with its traceback or raises, or carries a `# noqa: BLE001` and a line that says why it does neither, which ruff checks. An error that lets a request go out unchanged, or makes the policy stand down from a conversation, is counted in `stats["errors"]`. The tests run with `COMPACHE_STRICT=1`, which raises such an error where it happens before the request goes out.
2. **No runtime dependencies.** SDKs and frameworks are the application's to install. Import them inside the function that needs them.
3. **Types ratchet one way.** mypy does not check every module yet, and in those it checks, only the bodies of functions that are annotated. `pyproject.toml` lists the modules it skips. A module leaves that list when it is clean, and none joins it. When a listed module is split, its parts that are not clean take its place. New public functions are annotated.
4. **Every API has the same names.** The four wire dialects implement one set of methods, and `DialectTests` holds them to it. A new method goes into all four, or into that test's list of what only some have.
5. **Tests go through the entry points an application uses:** `Live.exchange`, `compache.wrap`, the proxy, the command line. A test is named for what it shows, as a sentence.
6. **New names are the provider's.** In identifiers and comments, prefer the terms a reader can search for: cache breakpoint, tool result, turn.

## Releasing

The package takes its version from `pyproject.toml`. `integrations/hermes/plugin.yaml` names it too, and a test holds the two together. `docs/README.md` names the latest release. Move the entries under "Unreleased" in `CHANGELOG.md` to the new version, bump the version in those places, tag `vX.Y.Z` and push the tag. The release workflow checks the tag against the version, runs the tests, builds, and publishes to PyPI.
