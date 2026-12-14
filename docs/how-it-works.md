# How it works

compache fits a policy for which parts of a conversation to send, when to keep the prefix warm, and which cache lifetime to request. These decisions affect each other. Trimming can invalidate a cached prefix, a ping costs more on a longer prefix, and a longer lifetime can trade more expensive writes for fewer misses.

The fit and replay estimate cost from trace data and a model price sheet. To measure a deployment, compare billed usage and grade answers on comparable conversations. [Fitting and replay](fitting.md) · [Live benchmark](../benchmarks/live/README.md)

![Record threads, fit a policy, apply it on every request](assets/workflow.svg)

## What is read from the threads

| From | The fit learns |
|---|---|
| Timestamps | For each turn position: whether the user came back, after how long, and how long the answer took. A second turn and a twentieth are measured apart, so a thread that has come far can be more likely to go on, and sooner. A wait that the record cuts short is treated as unfinished, not as a user who left |
| Text sizes | How much each turn adds: its question, its retrieved text, its answer |
| Calls | How many model calls a turn made, when the record says. Chat replay models later calls as repeat sends of the initial view within the cache lifetime. It does not reconstruct tool-loop suffix growth |
| Usage | Where the provider's usage is recorded: how much of a request still in the cache the next turn actually read. A record that shows no cache reads or writes at all says nothing, and the provider's rules are assumed |
| Labels | For each kind of part, how far back the evidence a turn needed lies |

**Chat retention** counts labelled needs for earlier context. A need counts as retained if every part of at least one acceptable source set is present before recovery. One turn can contribute multiple needs. Unlabelled turns and needs confined to the current turn are outside the denominator. With no observed historical needs the metric is unmeasured. The default 80% floor applies during training. Held-out retention and answer correctness are measured separately.

## The candidates

A cut is three windows: how many turns of questions, of answers and of retrieved text stay in view. Three refinements: earlier retrieved text that matches the new question may stay, parts under a size may always stay, and where answers record the sources they cited, cited sources may stay for a number of turns of their own.

- Windows follow 1, 2, 5, 10 and so on, plus the look-backs that cover 80% to 100% of the labelled needs of each kind.
- Every cut is scored without a replay: an applied cut archives a part once it leaves its window, so how much of what turns needed is still in view follows from how far back that evidence lies.
- Where every turn is labelled and none needs an earlier turn, a cut is admitted on that evidence. One turn whose need is unknown rules it out.
- The cuts worth pricing are those on the frontier: each keeps at least one point more in view than every smaller one, down to the requested training minimum (80% by default). Up to six of them, plus keeping everything, are each paired with 0, 1 and 3 pings, and with each cache lifetime the model can be asked for. Claude keeps an entry for five minutes, or for an hour at 2× the input price for a write instead of 1.25×.

## The price of a candidate

Token counts cannot rank policies, because what a cut or a ping is worth depends on how often the cache is still warm when the user returns.

- Each candidate runs through the runtime session against the provider's cache rules: lifetime, smallest cacheable prefix, write and read prices and any long-request surcharge. Requests and pings fall at the threads' own timestamps.
- A thread is priced with a model of returns fitted on the other threads, in three folds. The same threads say how much of a live cache entry is read: the cached tokens of each return inside the lifetime, as a share of the request before it. Every request and ping of every candidate is priced at that share.
- A cut pays for what it loses. Each missing labelled need incurs a modeled recovery request. Replay prices the smallest missing source set that would satisfy that need, including the cached view, reopened text and tool-call overhead. That rate carries from the labelled turns to all turns.
- The cheapest candidate wins. Ties go to more in view, then to the shorter lifetime, then to fewer pings.

The winner is the cheapest policy the fit priced on your threads. Keeping everything, with and without pings and under each lifetime, is always among those, so the fit also says what caching alone would cost at its best. `compache replay` prices it on threads it has not seen.

## At runtime

| Moment | Decision |
|---|---|
| A new user message | Send the history as it is, or apply the cut. The session compares expected cost over the fitted returns, three turns ahead. A cut usually waits for a return that finds the cache cold, when rewriting the prefix costs nothing extra |
| An answer is recorded | Let the cache lapse, or schedule up to the fitted number of pings before its lifetime ends. Pings are charged for users who never return. A returning user cancels the timer |
| A ping comes back | Its usage shows whether the cache was read. If so, the next ping is priced again. If not, pinging stops for that wait |
| The model asks for an archived part | The reopen tool returns the original text from the session's history |

A request that should have hit the cache and read nothing suspends pings for that conversation and records which part of the prefix changed. In the request path, a miss that the application's own change explains costs the pings of that one wait only.

## In the request path

`compache.wrap` and `compache proxy` run that session on the JSON of every model call. Your application keeps sending its whole history.

| Step | What happens |
|---|---|
| Read the request | A user message opens a turn. Tool results are its retrieved text, assistant text its answer. The text blocks of one tool result are one part, as in a recorded thread |
| Find the conversation | By its name, or by what it has said so far |
| Decide | A new user message: the session decides as above. Another call of the same turn, as in a tool loop: the decision stands, and what the tools returned joins the turn |
| Rewrite a copy | Archived parts get their notice, and from the first notice on the model has a `reopen` tool. A notice says that its part was read in full: a model that finds only a reference tends to take what it wrote from that part for made up. A part no larger than its notice stays. Tool calls, images, thinking blocks and anything unknown stay as they were |
| Mark for the cache | Where a provider caches only what a request marks, as Claude's does, a cache breakpoint goes at the end of the conversation. That includes an application that marks only its instructions or tools, which keep their breakpoints: without one after them, the conversation is paid in full with every request. An application that places breakpoints in its conversation itself keeps them, and gets none added after them, since what follows its last breakpoint may be sent for one request only. The exception is a turn whose tools are running: there the end is marked as well, after the application's breakpoints, where a ping or the next turn reads it. That holds under a policy that pings, in an agent's conversation, and in one that still holds tool results of an earlier turn, but not once the application is seen to rewrite its tool results. An application that rewrites its question once it has the answer, for example by folding what its tools found into the question and dropping the tool results, gets the breakpoint before the question instead: that is what its next request sends again. No request carries more than the four breakpoints the provider accepts: a ping marks the answer it adds where there is room, and otherwise goes out with the application's breakpoints alone |
| Read the reply | The model's `reopen` calls are answered and the model asked again, inside a stream too. A model still fetching after three rounds, or saying nothing, gets the application's own request instead, and a conversation where that happens twice is left alone. Of a turn with several calls, the first call's usage says what the turn found cached and the last call's what it leaves |
| Ping | Only on a stable cache. Every request is hashed as the provider's cache reads it: the model and its settings, the tools, the instructions, then the conversation block by block, leaving out the cache breakpoints. A ping goes out only where the application's latest request began with everything its previous request left in the cache, and where the ping begins exactly as that latest request did. A tool loop and a user's return are judged apart, since an application may resend the same prefix within a turn and not from one turn to the next. Until a conversation has returned once, it is judged by the conversations that opened the same way, and where there are none, its cache counts as stable. Where the application's own breakpoints leave no room for one on the conversation, the conversation is not cached and no ping is sent. Where the application rewrites its question in the next request, a ping keeps warm what stands before the question. A ping held back is counted in `pings_held`, what changed is logged once, and pings resume with the first request that keeps to what was sent before |

## Agents

A turn of an agent is a loop of many calls, so there the unit is the call. `compache fit` sees it by the calls per turn and fits a policy of its own, `compache.agent`.

| | |
|---|---|
| What is decided | The newest rounds of tool results stay in full. Older ones become a notice, and the reasoning of finished turns goes with them, at the next call where that is cheaper at once (the cache has expired, or a long request is billed dearer), or where what goes is so many times as large as what would be written again behind it |
| What is fitted | How many rounds, how many times, keep-warm pings while a tool runs and while a user is away, the cache lifetime, and whether instructions and tools get a longer one. Some 250 candidates, each priced on every recorded call by the provider's cache rules |
| What has to stay | The requested share of observed calls that rely on earlier results must find them in view (80% by default). A call relies on a result where its reply repeats a line that only this tool returned. A call that does not find it is priced as fetching it back: one more call, and the result again |
| Reasoning | Claude takes its reasoning back only behind what stood ahead of it when it was made. Where that has changed, the provider drops it or refuses the request. So a cut takes out all reasoning behind it, and what is reasoned after it stays. OpenAI from GPT-6.2 on drops the reasoning behind an item that was changed, and keeps it behind items taken out whole: there a cleared result leaves with its call, and a list at the end of the request names it. With other models the reasoning of the turn that goes on stays, whatever is cut |
| Sizes | The provider's own count. What a request grew by belongs to the results that joined it, so text that is dense in tokens counts as dense. A result with a picture goes as a whole, and comes back with it |
| Shared instructions | A conversation that begins while another has the same instructions and tools in the cache reads them |
| Too little data | Under 200 calls, only the cut that public runs taught is priced, with every lifetime and number of pings |

`Flow`, what a conversation holds and what the provider has cached of it, is one class that the fit, the replay and the runtime share, so all three use the same cut logic. Actual cache hits, reopen requests and provider charges depend on the live run.

The runtime uses tool-call IDs and conversation history to distinguish loops and branches, including agents sharing a conversation name. A model switch preserves each model's state. If the host rewrites a tool result, the runtime rebuilds its view from that history. Reopened results return at their original positions. Repeated reopens extend the retention window when space allows. [Agent integration](agents.md)

## Notes from the model

Labels normally come from reading past conversations. Where those cannot be read, the model that answered is asked, on a sample of turns.

- **What is asked.** Once the reply is in, one short request continues the conversation: the reply, a list of the conversation's parts with a label and the first words of each, and the request to name the parts the reply needed. A part is needed if a fact came from it, or if the user's message only makes sense with it. The application's own request and reply are not touched.
- **What comes back.** One line of labels, such as `R3.1` for the first text retrieved in turn 3 or `A2` for the answer of turn 2. No text.
- **What they become.** For that turn, a label that it needed those earlier parts. A part the model fetched back while answering counts too.
- **What it costs.** The note request can reuse the prefix cached by the answer request. On Claude Haiku 5.5 a note cost about half of what a turn does, most of it the model thinking before it writes the line.

A model names what helped as readily as what the turn could not do without, so notes are looser than a measurement. [The live runs](../benchmarks/live/README.md#the-models-notes) compare both on the same conversations, and the policies fitted on each.

## Assumptions

- One model call per user message, unless the threads record more. An agent's policy takes the calls one by one.
- The cache lifetime counts from when a request is sent, so a long answer leaves less of it for the user's return.
- A cache entry lives exactly the lifetime in the model spec.
- Tokens are estimated at four bytes each unless the engine is given a tokenizer.
- A need counts as in view only when a whole alternative is in the request before anything is fetched back.
- Labels are judgements about need. [DocChat](../benchmarks/docchat/README.md) measures them instead, by answering each turn again with parts withheld.
