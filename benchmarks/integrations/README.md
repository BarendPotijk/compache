# Integrations

Three kinds of users through every major integration: what the application is billed as it is, and with compache in it.

| Integration | Law | Finance | Coding |
|:--|:-:|:-:|:-:|
| Anthropic SDK | 59% | 20% | 35% |
| OpenAI SDK, Chat Completions | 59% | 20% | 35% |
| OpenAI SDK, Responses | 40% | 19% | 35% |
| Google GenAI SDK | 40% | 20% | 35% |
| LangChain agent | 59% | 20% | 35% |
| LiteLLM | 59% | 20% | 35% |
| `compache proxy`, as `compache wrap` starts it | 59% | 20% | 35% |
| A transport of your own, `Live.exchange` | 59% | 20% | 35% |

Less on the bill than the same application without compache, on conversations the fit had not seen.

- **The integration does not change the saving.** Every way in runs the same code on the request, so the same conversations cost the same.
- **What the fit priced is what was billed.** `compache replay` puts these conversations at 60%, 19% and 34%.
- **Two APIs take no cache marks.** Law's long breaks call for one-hour cache entries. OpenAI's Responses API and Google's API have no one-hour entries, and OpenAI's 12-hour ones are not asked for yet, so there the policy works with the default cache.
- **Against the one-hour cache.** Next to an application that already asks for one-hour entries itself, it is 35%, 25% and 12% less.

## The users

| | Law | Finance | Coding |
|:--|:--|:--|:--|
| What they do | Review a contract | Ask about an annual report | Give a coding agent tasks |
| A turn | A question, 4,000 tokens of passages, an answer | The same | A prompt, then about five tool calls that return 1,300 tokens each |
| Back after, at the median | 30 minutes | 30 seconds | 4 minutes |
| Without compache, per 1,000 turns | $129 | $24 | $195 |
| What the fit chose | Passages for 8 turns, one-hour cache entries, 1 ping | Passages for 5 turns, no pings | Every tool result, up to 3 pings |
| Fitted on, played on | 112 turns, 40 turns | 124 turns, 37 turns | 48 prompts, 16 prompts |

Law and finance are [DocChat](../docchat/README.md)'s contract and filing chats: sizes, and the needs DocChat measured, at the pace of its slow and its fast build. Coding is generated from the numbers at the top of [`users.py`](users.py). The files in [`users/`](users) hold sizes and times, no text.

## How it is run

| Part | What it is |
|:--|:--|
| The application | A tool loop written the way each SDK's guide writes it, with prompt caching on. The same code runs with and without compache |
| The provider | The test suite's stand-in. It answers each API in its own format and bills by Claude Sonnet 5.5's list prices and cache rules, one-hour entries included |
| The model | Played from the conversation. A turn that needs an earlier part which is no longer in its request calls `reopen` for it, and that call is billed |
| Time | A clock that the run moves, so half an hour between two messages takes no time. Pings for a user who never returns are billed too |

The same runs are tests: [`tests/test_integrations.py`](../../tests/test_integrations.py) plays every integration on every test run and fails when a number in the table moves, when an answer does not reach the application, or when the application is shown anything of compache.

```sh
pip install openai anthropic google-genai langchain langchain-openai langgraph litellm
python benchmarks/integrations/run.py --output docs/assets/data/integrations.json

python benchmarks/integrations/users.py coding                  # rewrites users/coding.json
python benchmarks/integrations/users.py chats --law <slow DocChat build> --finance <fast DocChat build>
```

`run.py` prints the table, and `--output` writes the data the tests hold it to. No provider is called and nothing is billed. Hermes' context engine is not among them: it needs Hermes itself. For what providers billed, see the [live runs](../live/README.md) and the [agents](../agents/README.md).
