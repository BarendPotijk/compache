<h1><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg"><img src="docs/assets/logo.svg" alt="compache" width="260"></picture></h1>

**Compaction and prompt caching are one decision, not two.**

[![PyPI](https://img.shields.io/pypi/v/compache?color=2a78d6)](https://pypi.org/project/compache/) [![Tests](https://github.com/BarendPotijk/compache/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/BarendPotijk/compache/actions/workflows/tests.yml) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-2a78d6) ![No dependencies](https://img.shields.io/badge/dependencies-none-2a78d6) [![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-2a78d6)](LICENCE.md)

Most tools handle context compaction and prompt caching separately, or link them with fixed rules. But each one changes what the other is worth:

- **Compacting rewrites the prompt prefix**, so it throws away the cache you were paying to keep.
- **Keeping a cache warm costs in proportion to the prefix**, so it depends on what you kept.

compache is a Python package that fits both to your traces and applies the result on every request. For chatbots it learns what to keep between messages. For long-running agents, including coding agents, it learns which tool results to keep and when to keep the cache warm while a subagent runs.

Billed live, a chatbot paid 46% less and a coding agent 61% less for the same work:

![Billed on Claude Haiku 5.5, prompt caching on in every run. Chatbot, a document chat, per 1,000 messages: $2.68 without compache, $1.45 with, 125 and 135 of 208 answers right. Coding agent, a 13-prompt task in Claude Code: $0.33 without, $0.13 with, all 14 tests passed in both](docs/assets/headline.svg)

[Get started](#get-started) · [Results](#results) · [Cost calculator](https://barendpotijk.github.io/compache/) · [Integrations](docs/integrations.md) · [Docs](docs/README.md)

## What it costs as a chat grows

![Modeled cost of each turn of a 30-turn chat on Claude Sonnet 5.5. With the whole history and prompt caching a turn goes from $0.08 to about a dollar, $16.48 for the chat. OpenClaw's defaults: $7.69. compache: $3.47](docs/assets/chat-growth.svg)

An app sends the whole history with every message, so each turn costs more than the one before: from 8 cents to about a dollar in this retrieval-heavy chat. A fixed rule, here OpenClaw's defaults, levels off around 28 cents once it starts clearing old tool results. compache stays near 12 cents a turn. A chat with less retrieved text costs less on every line, and the fixed rule starts clearing later, or never.

## The best policy is different for every app

It depends on how long your users are away, what later turns need from earlier ones, and your model's prices and cache rules. Same chats and same model, fitted for three kinds of users:

| Users come back after | What the fit chose |
|:--|:--|
| 30 seconds | 5-minute cache, no pings |
| 4 minutes | 5-minute cache, up to 3 pings |
| 30 minutes | 1-hour cache, up to 3 pings |

A ping is a tiny request that keeps the cache from expiring. Modeled on conversations the fit had not seen, these policies cost [30% to 70% less](#the-longer-users-are-away-the-more-it-saves) than the best that caching alone can do. So compache fits two things on your own traces.

### Fit 1: what to keep when compacting

![On the 4 sample chats a turn adds 36 tokens of question, 3,209 of retrieved text and 117 of answer. Later turns reach back for retrieved text mostly one turn, for questions and answers further. The fit keeps questions for 4 turns, retrieved text for 1 and answers for 9](docs/assets/fit-keep.svg)

For each kind of content it measures how many tokens it adds and how far back later turns reach for it. In the sample chats, retrieved text is 95% of the history, but only 8 of the 71 turns need any of it again. Questions and answers are the other 5%, so keeping them longer is nearly free. The fit keeps questions for 4 turns, answers for 9 and retrieved text for 1. With that, 82% of the turns that need history still have it in the request. The rest fetch it back: a cut part is not summarised, it leaves a short notice that the model can reopen with a tool call. That call is in the cost.

### Fit 2: when to keep the cache warm, when to compact

![One 26-turn chat. 13 returns came inside the 5-minute cache lifetime, before 4 a ping kept the cache warm, and 8 found it expired: the history was cut on those turns and no other. The last request holds 25k tokens instead of 89k](docs/assets/requests.svg)

After every answer it decides: let the cache lapse, or send a ping to keep it warm. It pings where that is expected to pay, given how soon users come back at that point of a chat. On every new message it decides: send the history as it is, or cut. A cut waits for a return that finds the cache expired. The prefix has to be written again then anyway, so the cut costs nothing extra. In this chat that happened 8 times, and the last request was 25k tokens instead of 89k.

## The calculator

Both optima depend on many inputs, but every one of them can be measured: tokens per turn, thread length, time away, what later turns need, prices, cache lifetime. So it is a calculation, not a guess. The [cost calculator](https://barendpotijk.github.io/compache/) takes your workload and shows the cheapest policy. Click any turn of a conversation to see the expected cost of cutting or not, and of each number of pings. You can drop a chat log on it: it is read in your browser and sent nowhere.

## Get started

```sh
pip install compache
compache demo -o policy.json     # the four sample chats from the figures, no API key
```

```text
Fitted on 4 sample threads, 71 turns (71 labelled) for claude-sonnet-5-5.

Keep questions from the last 4 turns, answers from the last 9 turns and retrieved text
from the last turn.
Send up to 1 keep-warm ping while a user is away.
Minimum training retention: 80.00%.
On the training threads, 81.82% of what the labelled turns need from earlier turns
stays in view. The rest is fetched back, and that call is in the cost.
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

compache takes about half off the bill, or more, where chats run long or users step away, little where sessions are short, and next to nothing where the provider's cache outlasts the breaks. For your own number, put your workload in the [cost calculator](https://barendpotijk.github.io/compache/).

### What providers billed

![The share of the bill compache saved on live runs. On Claude Haiku 5.5, whose cache lasts 5 minutes by default: a document chat 46% less, and 18% less than an app already on the 1-hour cache. Claude Code 61% less on one task in 13 prompts, 84% less over 16 issues in one conversation, 16% less in sessions of five or six issues. On GPT-6 Luna, whose cache lasts 30 minutes: a document chat 2% less, Codex 9% more on one task](docs/assets/results-billed.svg)

Long sessions save most: without compache, Claude Code's requests grow past 100,000 tokens, above which Haiku costs five times as much. On GPT-6 Luna the cache outlasts these breaks, so there was next to nothing to cut, and Codex's bill moved with the calls the agent chose to make.

The work held up. With compache 135 of 208 strictly graded answers were right on the document chat (125 without), all 14 tests passed on the long task either way, and the short sessions solved 24 of 34 issues (26 without). No difference is beyond chance.

<details>
<summary>The same numbers as a table</summary>

On Claude Haiku 5.5 unless a row names another model. Chat bills are per 1,000 messages, agent bills per task or session.

| Workload | Without | With compache | Change in bill |
|:--|--:|--:|--:|
| Document chat | $2.68 | $1.45 | 46% less |
| Document chat, app already on the 1-hour cache | $1.80 | $1.48 | 18% less |
| Claude Code, one task in 13 prompts | $0.33 | $0.13 | 61% less |
| Claude Code, 16 issues in one conversation | $0.98 | $0.15 | 84% less |
| Claude Code, sessions of five or six issues | $0.059 | $0.050 | 16% less |
| Document chat on GPT-6 Luna | $0.90 | $0.88 | 2% less |
| Codex on GPT-6 Luna, one task in 13 prompts | $0.058 | $0.063 | ≈9% more |

</details>

[Chats](benchmarks/live/README.md) · [1-hour cache and other tools](benchmarks/compare/README.md#live) · [Coding agents](benchmarks/agents/README.md#live)

### The longer users are away, the more it saves

![Modeled cost per 1,000 messages of the same document chats, for users back after 30 seconds, 4 minutes and 30 minutes. Whole history on the default cache: $34.1, $143.3 and $286.2. Caching alone at its best: $27.6, $37.2 and $107.7. compache: $19.4, $24.1 and $32.1, which is 43%, 83% and 89% less than the default cache and 30%, 35% and 70% less than caching alone](docs/assets/breaks-cost.svg)

With the whole history on the default cache, five minutes on Claude, a message costs eight times as much when users take half an hour instead of half a minute: almost every return finds the cache expired and pays full price for the history. With compache it goes from $19 to $32 per 1,000 messages. These chats run up to 90 turns on Claude Sonnet 5.5, so they cost more than the billed ones above. [Other tools on the same chats](docs/comparisons.md)

### The less of the history is needed again, the more it saves

| Benchmark | What the fit kept | Saving |
|:--|:--|--:|
| Long personal chats, no retrieval ([BEAM](benchmarks/beam/README.md)) | Every user message, no earlier assistant text: 8% of the tokens | 57%&nbsp;to&nbsp;91% |
| 30 document chats with retrieval ([DocChat](benchmarks/docchat/README.md)) | Questions and answers, retrieved text for one turn: 22% to 57% of the tokens | 43%&nbsp;to&nbsp;89% |
| 68 data-analysis tasks, each turn building on the last (LongDS) | Everything in five of six cases: only the pings are tuned | 0%&nbsp;to&nbsp;32% |

Modeled on conversations the fit had not seen, against the whole history on the default cache. Each range is over how soon users return, among other settings. For an agent that delegates to subagents, keeping each tool's results for a length of its own saved 62% on [four synthetic release audits](benchmarks/agent_tasks/README.md), against 53% with one length for all tools. [The benchmarks](benchmarks/README.md)

### Through every integration

What compache took off the bill of three users, played through each integration:

| | Finance | Coding | Law |
|:--|:-:|:-:|:-:|
| The user is back after | 30&nbsp;seconds | 4&nbsp;minutes | 30&nbsp;minutes |
| Anthropic SDK · OpenAI Chat Completions · LangChain · LiteLLM · the proxy | 20% | 35% | 59% |
| OpenAI Responses | 19% | 35% | 40% |
| Google GenAI SDK | 20% | 35% | 40% |
| First row, next to an app already on the 1-hour cache | 25% | 12% | 35% |

Every integration runs the same code on the request, so the same conversations save the same. Two APIs cannot be asked for a cache lifetime, so the 1-hour cache that law's long breaks call for is out of reach there. Each number is an integration test on conversations the fit had not seen, with prompt caching on in both runs, against a stand-in provider that bills by Claude Sonnet 5.5's prices and cache rules. [The users, and how it is run](benchmarks/integrations/README.md)

## Documentation

[Guide](docs/guide.md) · [Integrations](docs/integrations.md) · [Coding agents](docs/agents.md) · [How it works](docs/how-it-works.md) · [Other tools compared](docs/comparisons.md) · [Reference](docs/reference.md) · [Troubleshooting](docs/troubleshooting.md) · [Benchmarks](benchmarks/README.md)

## License

[Apache-2.0](LICENCE.md)
