<h1><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg"><img src="docs/assets/logo.svg" alt="compache" width="260"></picture></h1>

**Compaction and prompt caching are one decision, not two.**

[![PyPI](https://img.shields.io/pypi/v/compache?color=2a78d6)](https://pypi.org/project/compache/) [![Tests](https://github.com/BarendPotijk/compache/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/BarendPotijk/compache/actions/workflows/tests.yml) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-2a78d6) ![No dependencies](https://img.shields.io/badge/dependencies-none-2a78d6) [![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-2a78d6)](LICENCE.md)

Most tools handle context compaction and prompt caching separately, or link them with fixed rules. But each one changes what the other is worth:

- **Compacting rewrites the prompt prefix**, so it throws away the cache you were paying to keep.
- **Keeping a cache warm costs in proportion to the prefix**, so it depends on what you kept.

compache fits both decisions to your traces. For chatbots it learns what to keep between messages. For long-running agents, including coding agents, it learns which tool results to keep and when to ping while a subagent runs.

![Billed on Claude Haiku 5.5. Chatbot, 1,000 messages to a document chat: $2.68 without compache, $1.45 with, 125 and 135 of 208 answers right. Coding agent, a 13-prompt task in Claude Code: $0.33 without, $0.13 with, all 14 tests passed in both](docs/assets/headline.svg)

[Get started](#get-started) · [Results](#results) · [Cost calculator](https://barendpotijk.github.io/compache/) · [Integrations](docs/integrations.md) · [Docs](docs/README.md)

## What it costs as a chat grows

![Modeled cost of each turn of a 30-turn chat on Claude Sonnet 5.5. With the whole history and prompt caching a turn goes from $0.08 to about a dollar, $16.48 for the chat. OpenClaw's defaults: $7.69. compache: $3.47](docs/assets/chat-growth.svg)

An app sends the whole history with every message, so each turn costs more than the one before: from 8 cents to about a dollar in this retrieval-heavy chat. OpenClaw's defaults level off around 28 cents once it starts clearing old tool results. compache stays near 12 cents a turn. Lighter chats cost less on every line, and reach fixed thresholds later or not at all.

## The best policy is different for every app

It depends on how long your users are away, what later turns need from earlier ones, and your model's prices and cache rules. Same chats and same model, fitted for three kinds of users:

| Users come back after | What the fit chose |
|:--|:--|
| 30 seconds | 5-minute cache, no pings |
| 4 minutes | 5-minute cache, up to 3 pings |
| 30 minutes | 1-hour cache, up to 3 pings |

Modeled on conversations the fit had not seen, that cost [30% to 70% less](docs/comparisons.md) than the best cache-only setting. So compache fits two things on your own traces.

### Fit 1: what to keep when compacting

![On the 4 sample chats a turn adds 36 tokens of question, 3,209 of retrieved text and 117 of answer. Later turns reach back for retrieved text mostly one turn, for questions and answers further. The fit keeps questions for 4 turns, retrieved text for 1 and answers for 9](docs/assets/fit-keep.svg)

For each kind of content it measures how many tokens it adds and how far back later turns reach for it. In the sample chats, retrieved text is 95% of the history, but only 8 of the 71 turns need any of it again. Questions and answers are the other 5%, so keeping them is nearly free. The fit keeps questions for 4 turns, answers for 9 and retrieved text for 1. With that, 82% of the turns that need history still have it in the request. The rest fetch it back, and that call is in the cost.

### Fit 2: when to keep the cache warm, when to compact

![One 26-turn chat. 13 returns came inside the 5-minute cache lifetime, before 4 a ping kept the cache warm, and 8 found it expired: the history was cut on those turns and no other. The last request holds 25k tokens instead of 89k](docs/assets/requests.svg)

After every answer it decides: let the cache lapse, or send a tiny ping to keep it warm. On every new message it decides: send the history as it is, or cut. A cut waits for a return that finds the cache expired. The prefix has to be written again then anyway, so the cut costs nothing extra. In this chat that happened 8 times, and the last request was 25k tokens instead of 89k.

## The calculator

Both optima depend on many inputs, but every one of them can be measured: tokens per turn, thread length, time away, what later turns need, prices, cache lifetime. So it is a calculation, not a guess. The [cost calculator](https://barendpotijk.github.io/compache/) takes your workload and shows the cheapest policy. Click any turn of a conversation to see the expected cost of cutting or not, and of each number of pings. You can drop a chat log on it: it is read in your browser and sent nowhere.

## Get started

```sh
pip install compache
compache demo -o policy.json     # the four sample chats from the figures, no API key
```

```text
Fitted on 4 sample threads, 71 turns (71 labelled) for claude-sonnet-5-5.

Keep questions from the last 4 turns, answers from the last 9 turns and retrieved text from the last turn.
Send up to 1 keep-warm ping while a user is away.
Minimum training retention: 80.00%.
On the training threads, 81.82% of what the labelled turns need from earlier turns stays in view. The rest is fetched back, and that call is in the cost.
$16.10 per 1,000 turns against $50.25 keeping everything: 68% less.
Caching alone, at its best, would cost $18.66.
```

In your own app it is one line around the client you already have:

```python
import compache
from anthropic import Anthropic

client = compache.wrap(Anthropic(), "policy.json")
```

You first run it in record mode, then `compache fit` writes the policy that this line applies:

```python
client = compache.wrap(Anthropic(), record="compache-record", sample=0.1)
```

```sh
compache fit compache-record --model claude-haiku-5-5 -o policy.json
```

The record keeps sizes and timings, never text. With `sample=0.1` the model is asked after one reply in ten which earlier parts it needed, in a billed request of compache's own. That is what the first fit learns from. [Record or import traces](docs/traces.md) · [Check a policy on conversations it has not seen](docs/fitting.md)

For a coding agent there is nothing to fit first:

```sh
compache wrap claude     # or codex, opencode, gemini and others
```

| What you have | Where to start |
|:--|:--|
| A chatbot on the OpenAI, Anthropic or Google GenAI SDK | [Wrap the client](docs/integrations.md#sdk-clients) |
| A LangChain agent, a LangGraph workflow or a LiteLLM gateway | [The adapter for it](docs/integrations.md) |
| A coding agent, or anything with a base URL | [`compache wrap`](docs/agents.md) or [the proxy](docs/integrations.md#the-proxy) |
| A service that assembles its own prompts | [One session per conversation](docs/sessions.md) |
| One long task with tool loops and delegated work | [Fit retention and cache pings by tool](docs/agents.md#one-long-running-task) |

## Results

### Three benchmarks

![Modeled saving against sending the whole history. DocChat, 30 document chats with retrieval: 43% to 89% less. BEAM, long personal chats without retrieval: 57% to 91% less. LongDS, 68 data-analysis tasks: 0% to 32% less](docs/assets/results-benchmarks.svg)

<details>
<summary>The same numbers as a table</summary>

| Benchmark | What it is | What the fit chose | Saving |
|:--|:--|:--|--:|
| DocChat | 30 document chats with retrieval | Keeps questions and answers, retrieved text for one turn | 43% to 89% |
| BEAM | Long personal chats, no retrieval | Keeps every user message, drops earlier assistant text | 57% to 91% |
| LongDS | 68 data-analysis tasks, turn building on turn | Keeps everything in five of six cases, only tunes the pings | 0% to 32% |

</details>

The saving is largest where most of the history is never needed again, and smallest where every turn builds on the work before it. [The benchmarks](benchmarks/README.md)

### Every integration, three kinds of users

- **Law.** Reviewing a contract: long passages, back after half an hour.
- **Finance.** Questions on an annual report: quick follow-ups, back within a minute.
- **Coding.** An agent in loops of tool calls, back after four minutes.

Estimated savings with each integration, using a stand-in provider:

| Integration | Law | Finance | Coding |
|:--|:-:|:-:|:-:|
| Anthropic SDK | 59% | 20% | 35% |
| OpenAI SDK, Chat Completions | 59% | 20% | 35% |
| OpenAI SDK, Responses | 40% | 19% | 35% |
| Google GenAI SDK | 40% | 20% | 35% |
| LangChain agent | 59% | 20% | 35% |
| LiteLLM | 59% | 20% | 35% |
| `compache proxy`, as `compache wrap` starts it | 59% | 20% | 35% |

Every cell is an integration test that runs with the package's tests: the SDK or framework itself, on conversations the fit had not seen, against a stand-in provider that bills by Claude Sonnet 5.5's prices and cache rules. The app already uses prompt caching in both runs. Two APIs take no cache marks, so the 1-hour cache that law's long breaks call for cannot be asked there. Next to an app that already asks for the 1-hour cache itself, it is 35%, 25% and 12% less. [The users, and how it is run](benchmarks/integrations/README.md)

| [Four synthetic release audits with subagents](benchmarks/agent_tasks/README.md) | Full history | Pooled compache | Fitted by tool |
|:--|--:|--:|--:|
| Modeled cost per task, Claude Sonnet 5.5 | $0.964 | $0.450 | $0.368 |
| Saving against full history | — | 53% | 62% |

### Billed by the provider

Live on Claude Haiku 5.5 unless noted. Both arms passed all 14 tests on the 13-prompt task. In short Claude Code sessions, compache solved 24 of 34 issues against 26.

![What the provider billed without and with compache. Document chat: 46% less per 1,000 messages, 18% less next to an app already on the 1-hour cache. Claude Code: 61% less on one task, 84% less over 16 issues in one conversation, 16% less in short sessions. Codex on GPT-6 Luna: 9% more](docs/assets/results-billed.svg)

<details>
<summary>The same numbers as a table</summary>

| Workload | Without | With compache | Change in bill |
|:--|--:|--:|--:|
| Document chat, per 1,000 messages | $2.68 | $1.45 | 46% less |
| Document chat, next to an app already on the 1-hour cache | $1.80 | $1.48 | 18% less |
| Claude Code, one task in 13 prompts | $0.33 | $0.13 | 61% less |
| Claude Code, 16 issues in one conversation | $0.98 | $0.15 | 84% less |
| Claude Code, sessions of five or six issues | $0.059 | $0.050 | 16% less |
| Codex on GPT-6 Luna, one task in 13 prompts | $0.058 | $0.063 | ≈9% more |

</details>

It saves least in short sessions and where the cache outlasts the breaks: 2% to 5% on GPT-6 Luna, whose cache lasts half an hour. [Chats](benchmarks/live/README.md) · [1-hour cache and other tools](benchmarks/compare/README.md#live) · [Coding agents](benchmarks/agents/README.md#live)

## Documentation

[Guide](docs/guide.md) · [Integrations](docs/integrations.md) · [Coding agents](docs/agents.md) · [How it works](docs/how-it-works.md) · [Other tools compared](docs/comparisons.md) · [Reference](docs/reference.md) · [Troubleshooting](docs/troubleshooting.md) · [Benchmarks](benchmarks/README.md)

## License

[Apache-2.0](LICENCE.md)
