# Changelog

What changed for people who use compache. Releases up to 0.15.4 are described by their [tags](https://github.com/BarendPotijk/compache/tags).

## Unreleased

### Changed

- Under `learn=`, a chat without tools was only recorded until its notes taught a policy. It now keeps its whole history and is cached from the first request, at the provider's default lifetime and without pings. After 200 calls in two or more conversations its pings and cache lifetime are fitted on its own returns. Where that fit prices a cache above none, because too few users come back while an entry lives, its requests go out as written from then on. Nothing is left out of a chat until notes say what later turns need (`sample=`). On Claude this puts a cache mark on requests that had none.
- `compache wrap` goes on leaving an agent's requests without tools as written: its folder is marked so (`Learner(folder, chats=False)`), and `compache stats` and `compache learn` read that.
- Under `learn=`, no pings are fitted for a chat on a model without a price sheet, as for an agent on one.
- `compache stats` and `compache learn` say what a chat is given: the start, a fit of the caching alone, a fit with notes, or nothing.

## 0.16.0

### Added

- Price sheets for 17 more models, 24 in all: Claude Sonnet 5.6, Opus 5.6, Mythos 5.2, Fable 5.1, Mythos 5.1, Fable 5, Mythos 5, Opus 5 and Sonnet 5, and GPT-6.3 Astra, GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.1 Sol, GPT-6 Sol, GPT-6.1 Terra, GPT-5.6 Sol and GPT-5.6 Luna. `compache fit --model claude-sonnet-5-6` was an error, and under `learn=` such a model was trimmed at what most providers charge, with no pings and no longer cache. Every price was checked against the provider pages on 2026-12-23. `compache profile` opens the calculator at the list prices of a model it has no preset for.
- Agent fits by tool: retention and keep-warm pings are fitted per batch of tools dispatched together. `compache.tool_group(names)` names a batch, `Session.replied(tool_names=...)` reports one, and `policy.recipe.wait_cap(group)` gives the pings allowed while it runs. Thread exports may carry `task_id` and, on a model step, `tool_names`. [Coding agents](docs/agents.md)
- `compache pull codex` keeps a Codex subagent's session under its root task.
- `stats["errors"]`, exported by the proxy as `compache_errors_total`: the times compache failed and left a request, or the rest of a conversation, without the policy. Each is logged with its traceback. A request that could not be read used to pass without a word, on the same counter as requests left alone by design.
- `COMPACHE_STRICT`: set it to `1` in tests and staging to have such an error raised where it happens before a request goes out.
- Type annotations on `fit`, `replay`, `profile`, `model_spec`, `default_policy`, `tool_group`, `wrap`, the HTTP client factories, `thread`, `Policy.load`, `save` and `session`, and `Live`.

### Changed

- A name that adds a version number to a known model is not read as that model: `claude-opus-5-7` is not `claude-opus-5`. A date or a gateway's tag after the name still is. The error for a model without a price sheet names the newest known model of its line.
- `compache` without a command prints its commands. `--model` help names one model and points to `compache models`.
- `compache fit` on a chat that leaves nothing out and had few labels to go by says where labels come from.
- `compache stats` on a learned record tells chats from agents. It said a chat without tools ran on the default policy, where it is left as written until its notes are on record. With `--json`, `chat_policies` holds what chats were fitted on.
- A keep-warm ping is decided by the time at which it goes out. Pings go out one after another, and one that waited for the others until its cache had expired is no longer sent.
- `compache.__version__` is read from the installed package. A source tree that was never installed reports `0+unknown`.
- A wire dialect's `scan` raises `wire.LeftAlone`, not `ValueError`, for a conversation that the provider keeps.
- `compache pull` says which given options its source does not use, and its hint for several models names only options that source has.
- `compache stats` and `compache learn` report the calls a learned policy was fitted on, not every call on record.
- `compache.live`, `compache.wire` and `compache.agent` are packages, and parts of `api`, `threads`, `langfuse`, `otel` and `optimizer.distribution` have modules of their own (`policy`, `session`, `usage`, `optimizer.demand`, `pricing` and `planner`). Every name those modules defined is still importable from them.

### Fixed

- `fit`, `replay` and `profile` on no threads raise `ContractError`. `compache fit` on an empty file printed a traceback.
- On a chat policy, `Session.follows`, `thought`, `carries` and `without` raised `AttributeError`. They leave the session as it is. `Session.elsewhere` raises `ContractError` there, and without a prepared turn.
- A stream that broke off behind the proxy was answered a second time, with a 502 written into the open response. The connection is closed instead.
- Keep-warm pings stopped for the rest of an agent's conversation after a request went out as the application wrote it. They resume with the next call.
- Langfuse keys and the MLflow token were sent on to wherever a redirect pointed. They go to the configured host only.
- `compache check` on an empty file crashed. It says there are no threads.
- A `--since` or `--until` that is not a time, or an export file that is not UTF-8, printed a traceback, and an `--until` on an export file was written into the threads as it stood. Each is reported as an error.
- `compache learn NAME` on a folder with no record and no `--from` created the folder, or added `policies/` to it, and reported success. It is an error and changes nothing.
- `compache doctor` hung when its local proxy could not be started. It reports the problem.
- A model name ending in `.json`, from a request or a record, was read as a spec file. Only `--model spec.json` is.
- The help for `profile`, `proxy --sample` and `wrap --folder` described what they do wrongly.
- A request to Claude could leave with five cache marks where the application had marked blocks inside tool results. Those marks count toward the limit of four.
- A keep-warm ping, or a note asked in a request of its own, after a streamed OpenAI Responses request carried `stream_options` without `stream`.
- A long-running process kept a counter for every conversation name it had seen. A name is forgotten with its conversations.
- A host that sends its own requests through `Live.view` or `show`, as the Hermes engine and the LangChain middleware do, never dropped idle conversations or kept within `max_bytes`.
- The keep-warm ping thread could stop when a conversation stood down while the next due ping was looked for.
- `Live.conclude` on a path of no known API logged a warning with a traceback on every call. It passes.
- `compache.wrap` on a client that already carried compache, or twice on the same Google GenAI client, put two `Live`s in the request path. The new one replaces the earlier.
- The proxy passed on a request whose body it could not decode (zstd on a Python without a zstd module, or an unknown encoding) without counting it or saying so. It is counted as passed through, and logged once per encoding.
- Under `COMPACHE_STRICT`, the LangChain middleware raised an error in converting a request without counting it in `stats["errors"]`.
- `compache profile` dropped a label for a missing or unknown thread without a word, and raised `KeyError` on a label for another thread's run. It checks labels as `compache fit` does and raises `ContractError`.
- Calculator: where not every turn retrieves, the policy panel counted the retrieved-text window in turns back, not in turns that retrieved as the priced policy does. Its share of needed text in view and its window edge now match what was priced.
- Calculator: a chat log with tools was given a smaller system prompt and tools size than `compache profile` gives it.
- Calculator: the candidate map drew no line for the ping counts between none and the most, for want of a style rule.
