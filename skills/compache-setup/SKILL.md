---
name: compache-setup
description: Integrate compache into a chatbot or coding agent, fit a policy on its conversations, and verify request routing and usage.
---

# Integrate compache into an application

Locate the code that constructs the model client, the conversation ID and the history passed on each call. Identify any existing gateway, compaction, retry loop and scheduler. Use one integration point per request path and retain the application's original conversation history for recovery.

## Choose the integration

- **Existing provider SDK.** Reuse the application's configured OpenAI, Anthropic or Google GenAI client. Wrap it where it is created and use the returned client throughout the app. Bind the application conversation ID with `compache.thread(id)`.
- **Framework.** For LangChain `create_agent`, use the middleware with a stable graph thread ID. For a custom LangGraph node, inject the wrapped transport into the node that calls the model. For other frameworks, follow the [integration guide](https://github.com/BarendPotijk/compache/blob/main/docs/integrations.md) for their actual extension point.
- **Gateway or configurable base URL.** Point the application at `compache proxy`. When a gateway or cloud deployment is in use, keep the existing final destination by passing it as `--upstream URL`.
- **Application-owned prompt and sends.** Create one `policy.session(thread_id)` per active conversation. The host supplies usage receipts and handles the reopen tool and scheduled pings. [Session lifecycle](https://github.com/BarendPotijk/compache/blob/main/docs/sessions.md)
- **Coding agent CLI.** Use `compache wrap --watch <agent>` to observe, or `compache wrap <agent>` for the learning integration. `compache wrap --print <agent>` shows the harness-specific routing settings.

## Select the data and policy

Apply an existing policy with `compache.wrap(client, policy)`. If starting with observation, explicitly enable local recording with `compache.wrap(client, record="compache-record")`. Keep that directory out of version control. The record holds sizes, timing, usage, hashed conversation IDs and which earlier parts replies relied on, never text. Exported traces and generated labeling packets may contain full text.

Chat fitting on metadata alone tunes caching and preserves history. To fit chat compaction, use existing dependency labels, or sampled labeling (`sample=0.1` next to `record`) only when the user has opted into sending conversation text to their configured provider in additional billable requests. For tool-loop agents, the recording infers dependency evidence from what replies quote. Fit with `compache fit <threads file or record folder> [--labels labels.jsonl] --model MODEL -o policy.json` and check it with `compache replay` on held-out threads. Keep training and evaluation conversations disjoint and preserve their original IDs. [Fit and evaluate](https://github.com/BarendPotijk/compache/blob/main/docs/fitting.md)

## Verify the application's path

Use the project's existing tests or an in-memory provider. Confirm that a completed turn appears in the record or increases `client.compache.stats["calls"]` (the proxy: `calls` in `/compache/stats`). For multi-turn changes, inspect the actual outgoing request and verify the original application history remains available. An application that sends only server-side references or an already-truncated history gives compache less context to manage.

Report the integration point, policy source, and what was verified. State whether a cost is a modeled replay estimate, a usage-based estimate or a provider charge. For evaluated workloads, include cost units, the baseline and observed held-out retention. [Offline examples](https://github.com/BarendPotijk/compache/blob/main/examples/README.md) · [Diagnostics](https://github.com/BarendPotijk/compache/blob/main/docs/troubleshooting.md)
