"""Threads from trace rows shaped as Langfuse observations, and the span attributes that fill them."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable

from .errors import ContractError
from .threads import Thread, cache_read_reported, canonical_usage, normalize_thread

_ROLES = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "ai": "assistant",
    "model": "assistant",
    "tool": "tool",
    "function": "tool",
}
_RESULT_BLOCKS = {"tool_result", "tool_call_response", "function_call_output"}
_TEXT_BLOCKS = {None, "text", "input_text", "output_text"}
_PIECE_KEYS = ("page_content", "content", "text", "document", "body")
# A request that resends less than this share of the conversation has trimmed it.
_RESENT_SHARE = 0.8
_CHAT = {"chat", "text_completion", "generate_content"}


# -- one row ---------------------------------------------------------------


def _loads(value: Any) -> Any:
    """Langfuse returns inputs and outputs as text. JSON where it parses."""
    if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _plain(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        text = _blocks(value)[0]
        if text:
            return text
    return json.dumps(value, ensure_ascii=False)


def _blocks(content: Any) -> tuple[str, list[str]]:
    """The text of a message's content, and the tool results it carries."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return "", []
    texts, results = [], []
    for block in content:
        if isinstance(block, str):
            texts.append(block)
        elif isinstance(block, dict):
            kind = block.get("type")
            if kind in _RESULT_BLOCKS:
                inner = block.get("content", block.get("response", block.get("output")))
                results.append(_plain(inner))
            elif kind in _TEXT_BLOCKS:
                # OpenTelemetry message parts keep their text under `content`.
                text = block.get("text", block.get("content"))
                if isinstance(text, str):
                    texts.append(text)
            # Tool calls, reasoning and images add no text.
    return "\n\n".join(t for t in texts if t), [r for r in results if r]


def _message(raw: Any) -> dict | None:
    """One message as its role, text and tool results. None for what is not a message."""
    if isinstance(raw, str):
        return {"role": "user", "text": raw, "results": []}
    if not isinstance(raw, dict):
        return None
    kind = raw.get("type")
    if kind == "function_call_output":
        return {"role": "tool", "text": "", "results": [_plain(raw.get("output"))]}
    role = _ROLES.get(str(raw.get("role") or "").lower())
    if role is None:
        if kind in ("function_call", "reasoning"):
            return {"role": "assistant", "text": "", "results": []}
        return None
    text, results = _blocks(raw["parts"] if "parts" in raw else raw.get("content"))
    if role == "tool":
        results, text = ([text] if text else []) + results, ""
    return {"role": role, "text": text, "results": results}


def _messages(value: Any) -> list[dict]:
    """The messages a model call was sent, from any of the shapes integrations record."""
    value = _loads(value)
    if isinstance(value, dict):
        for key in ("messages", "input"):
            if isinstance(value.get(key), (list, str)):
                return _messages(value[key])
        if "role" in value:
            message = _message(value)
            return [message] if message else []
        return []
    if isinstance(value, list):
        return [m for m in map(_message, value) if m is not None]
    if isinstance(value, str) and value.strip():
        return [{"role": "user", "text": value, "results": []}]
    return []


def _answer(value: Any) -> str:
    """The assistant's text in the output of a model call or of a trace's root."""
    value = _loads(value)
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        message = _message({**value, "role": "assistant"})
        return message["text"] if message else ""
    if isinstance(value, list):
        found = [_message(v) if isinstance(v, dict) else None for v in value]
        return "\n\n".join(
            m["text"] for m in found if m and m["role"] == "assistant" and m["text"]
        )
    return ""


def _asked(value: Any) -> str:
    """The user's message in the input of a trace's root, where it can be told."""
    value = _loads(value)
    if isinstance(value, str):
        return value.strip()
    users = [m["text"] for m in _messages(value) if m["role"] == "user" and m["text"]]
    if users:
        return users[-1]
    if isinstance(value, dict):
        named = next(
            (
                value[k]
                for k in ("question", "query", "message", "prompt", "user_input")
                if isinstance(value.get(k), str) and value[k].strip()
            ),
            None,
        )
        if named:
            return named.strip()
    # The arguments of a traced function: a single text among them is the message.
    leaves: list[str] = []

    def walk(item, depth):
        if isinstance(item, str):
            if item.strip():
                leaves.append(item.strip())
        elif depth < 3 and isinstance(item, (list, dict)):
            for inner in item.values() if isinstance(item, dict) else item:
                walk(inner, depth + 1)

    walk(value, 0)
    return leaves[0] if len(leaves) == 1 else ""


def _tools(value: Any) -> list | None:
    value = _loads(value)
    if isinstance(value, dict) and isinstance(value.get("tools"), list):
        return value["tools"] or None
    return None


def _pieces(value: Any) -> list[str]:
    """The texts a retrieval returned."""
    value = _loads(value)
    if isinstance(value, str):
        value = [value]
    elif isinstance(value, dict):
        nested = next(
            (
                value[k]
                for k in ("documents", "results", "chunks", "nodes")
                if isinstance(value.get(k), list)
            ),
            None,
        )
        value = nested if nested is not None else [value]
    found = []
    for item in value if isinstance(value, list) else []:
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, dict):
            text = next(
                (item[k] for k in _PIECE_KEYS if isinstance(item.get(k), str)), None
            )
            if text:
                found.append(text)
    return [p for p in found if len(p.strip()) >= 20]


def _usage(details: Any) -> dict | None:
    """Canonical token counters from Langfuse's usage details.

    Langfuse stores exclusive buckets: `input` is what was neither read from
    the cache nor written to it, and `output` leaves reasoning out. A `total`
    that the buckets do not add up to marks a shape this does not know.
    """
    usage = canonical_usage(details)
    if usage is not None or not isinstance(details, dict):
        return usage
    counts = {k: v for k, v in details.items() if type(v) is int and v >= 0}
    total = counts.pop("total", None)

    def some(test):
        return sum(v for k, v in counts.items() if test(k))

    read = some(lambda k: "cache" in k and ("read" in k or "cached" in k))
    written = some(lambda k: "cache" in k and ("creation" in k or "write" in k))
    given = some(lambda k: k.startswith("input")) + some(
        lambda k: "cache" in k and not k.startswith(("input", "output"))
    )
    output = some(lambda k: k.startswith("output"))
    if not given and not output:
        return None
    if total is not None and given + output != total:
        return None
    if read + written > given:
        return None
    return {
        "input": given,
        "output": output,
        "cache_read": read,
        "cache_write": written,
    }


def _slim(row: dict) -> dict:
    """What the rebuild needs from a row, without the whole input it came with."""
    kind = row.get("type")
    slim = {
        "id": row.get("id"),
        "trace": row.get("traceId"),
        "parent": row.get("parentObservationId"),
        "session": row.get("sessionId"),
        "type": kind,
        "start": row.get("startTime"),
        "end": row.get("endTime") or row.get("startTime"),
    }
    if kind == "GENERATION":
        sent = _messages(row.get("input"))
        cut = max(
            (i for i, m in enumerate(sent) if m["role"] == "assistant"), default=-1
        )
        spoken = [m for m in sent if m["role"] != "system"]
        slim.update(
            prior=sum(m["role"] == "assistant" for m in sent),
            last=sent[cut]["text"] if cut >= 0 else None,
            new=[m for m in sent[cut + 1 :] if m["role"] != "system"],
            size=sum(len(m["text"]) + sum(map(len, m["results"])) for m in spoken),
            system=next(
                (m["text"] for m in sent if m["role"] == "system" and m["text"]), None
            ),
            tools=_tools(row.get("input")),
            answer=_answer(row.get("output")),
            model=row.get("model") or None,
            usage=_usage(row.get("usageDetails")),
            read_reported=cache_read_reported(row.get("usageDetails")),
            text=bool(sent),
        )
    elif kind in ("RETRIEVER", "TOOL"):
        slim["pieces"] = _pieces(row.get("output"))
    elif slim["parent"] is None:
        # The root of a trace: what the user asked and what came back.
        slim["asked"] = _asked(row.get("input"))
        slim["said"] = _answer(row.get("output"))
    return slim


# -- one session -----------------------------------------------------------


def _same(a: str | None, b: str | None) -> bool:
    """The same answer, allowing for one side being trimmed or cut short."""
    a, b = (a or "").strip(), (b or "").strip()
    if a == b:
        return True
    short, long = sorted((a, b), key=len)
    return len(short) >= 40 and long.startswith(short)


def _one_per_call(calls: list[dict]) -> tuple[list[dict], int]:
    """One record per model call, where two instrumentations recorded the same one."""
    by_id = {c["id"]: c for c in calls}
    dropped: set = set()
    for call in calls:
        outer = by_id.get(call["parent"])
        if outer is not None and outer["id"] not in dropped:
            # A model call recorded inside another one. Keep the one with the text.
            dropped.add(
                call["id"] if outer["text"] or not call["text"] else outer["id"]
            )
    kept: list[dict] = []
    for call in calls:
        if call["id"] in dropped:
            continue
        twin = kept[-1] if kept else None
        if twin and (twin["trace"], twin["start"], twin["end"]) == (
            call["trace"],
            call["start"],
            call["end"],
        ):
            # Recorded twice side by side: same trace, same start and end.
            if call["text"] and not twin["text"]:
                kept[-1] = call
            dropped.add(call["id"])
            continue
        kept.append(call)
    return kept, len(calls) - len(kept)


def _conversation(calls: list[dict]) -> tuple[list[dict], bool]:
    """The calls that carry the conversation, and whether it began before the record.

    A call continues a conversation when the last answer in its input is that
    conversation's last answer. Helper calls, such as a query rewriter, start
    chains of their own and are left out.
    """
    # Most recently continued last.
    chains: list[dict] = []
    for call in calls:
        chain = None
        if call["prior"]:
            said = (call["last"] or "").strip()
            for candidate in reversed(chains):
                ended = (candidate["last"] or "").strip()
                # After a tool call that said nothing, the latest chain waiting on one.
                if _same(ended, said) if said else not ended:
                    chain = candidate
                    break
        if chain is None:
            chain = {"calls": [], "turns": 0, "last": None, "cut": bool(call["prior"])}
        else:
            chains.remove(chain)
        chains.append(chain)
        chain["calls"].append(call)
        chain["turns"] += any(m["role"] == "user" and m["text"] for m in call["new"])
        chain["last"] = call["answer"]
    best = max(chains, key=lambda c: (c["turns"], len(c["calls"])))
    return best["calls"], best["cut"]


def _unpaste(text: str, pieces: Iterable[str]) -> tuple[str, list[str]]:
    """`text` without the retrieved pieces pasted into it, and those pieces."""
    taken: list[str] = []
    for piece in pieces:
        if piece in text:
            text, taken = text.replace(piece, "", 1), taken + [piece]
    if not taken:
        return text, taken
    return re.sub(r"\n{3,}", "\n\n", text).strip(), taken


def _retrieved_before(call: dict, found) -> list[str]:
    return [
        piece
        for row in found.get(call["trace"], ())
        if row["end"] <= call["start"]
        for piece in row["pieces"]
    ]


def _chat_log(calls, found, trace_start, trace_first) -> tuple[list[dict], dict]:
    """Messages of one thread in the chat-log form, and what was noticed on the way.

    Retrieved text that the app pasted into the prompt, in the user message or
    the system prompt, is taken out of it and recorded as retrieved text.
    """
    prompts: Counter = Counter()
    messages: list[dict] = []
    seen = {"turns": 0, "pasted": 0, "trimmed": False, "overlap": 0}
    held = 0
    last_end = None
    for call in calls:
        at = call["start"]
        if trace_first.get(call["trace"]) == call["id"]:
            at = min(at, trace_start[call["trace"]])
        if last_end is not None and at < last_end:
            at, seen["overlap"] = last_end, seen["overlap"] + 1
        near = _retrieved_before(call, found)
        system, in_system = _unpaste(call["system"] or "", near)
        if system:
            prompts[system] += 1
        added = 0
        for message in call["new"]:
            if message["role"] == "user" and message["text"]:
                rest, pasted = _unpaste(message["text"], near)
                if not rest:
                    rest, pasted = message["text"], []
                pasted, in_system = pasted + in_system, []
                seen["pasted"] += bool(pasted)
                messages.append({"role": "user", "content": rest, "at": at})
                messages += [{"role": "tool", "content": p} for p in pasted]
                seen["turns"] += 1
                added += len(message["text"]) + sum(map(len, pasted))
            for result in message["results"]:
                messages.append({"role": "tool", "content": result})
                added += len(result)
        if held and call["size"] < _RESENT_SHARE * (held + added):
            seen["trimmed"] = True
        held += added + len(call["answer"])
        entry = {"role": "assistant", "content": call["answer"], "at": call["end"]}
        if call["usage"]:
            entry["usage"] = call["usage"]
            entry["cache_read_reported"] = call["read_reported"]
        if call["model"]:
            entry["model"] = call["model"]
        messages.append(entry)
        last_end = call["end"]
    if prompts:
        messages.insert(0, {"role": "system", "content": prompts.most_common(1)[0][0]})
    return messages, seen


def _trace_log(calls, roots, found) -> tuple[list[dict], dict]:
    """Messages of a thread whose turns are its traces: the root's input and output.

    For an app whose model calls do not carry the conversation, such as one
    that rewrites each question to stand alone and answers it from retrieved
    text only.
    """
    made = defaultdict(list)
    for call in calls:
        made[call["trace"]].append(call)
    prompts: Counter = Counter()
    messages: list[dict] = []
    seen = {"turns": 0, "pasted": 0, "trimmed": True, "overlap": 0}
    last_end = None
    for root in sorted(roots.values(), key=lambda r: r["start"]):
        at = root["start"]
        if last_end is not None and at < last_end:
            at, seen["overlap"] = last_end, seen["overlap"] + 1
        messages.append({"role": "user", "content": root["asked"], "at": at})
        pieces = [p for row in found.get(root["trace"], ()) for p in row["pieces"]]
        messages += [{"role": "tool", "content": piece} for piece in pieces]
        turn = made.get(root["trace"], [])
        for call in turn:
            system = _unpaste(call["system"] or "", pieces)[0]
            if system:
                prompts[system] += 1
            entry = {
                "role": "assistant",
                "content": root["said"] if call is turn[-1] else "",
                "at": max(call["end"], at),
            }
            if call["usage"]:
                entry["usage"] = call["usage"]
                entry["cache_read_reported"] = call["read_reported"]
            if call["model"]:
                entry["model"] = call["model"]
            messages.append(entry)
        if not turn:
            messages.append(
                {
                    "role": "assistant",
                    "content": root["said"],
                    "at": max(root["end"], at),
                }
            )
        last_end = messages[-1]["at"]
        seen["turns"] += 1
    if prompts:
        messages.insert(0, {"role": "system", "content": prompts.most_common(1)[0][0]})
    return messages, seen


# -- threads ---------------------------------------------------------------


def threads_from_observations(
    rows: Iterable[dict], *, observed_until: str | None = None
) -> tuple[list[dict], dict]:
    """Chat-log threads from Langfuse observation rows, and a report of what was left out.

    Rows are what `GET /api/public/v2/observations` returns with the fields
    `core,basic,io,model,usage`. Every session with a readable conversation
    becomes one thread that `fit`, `replay` and `profile` take as it is.
    """
    if observed_until and isinstance(observed_until, str):
        try:
            datetime.fromisoformat(observed_until.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise ContractError(
                f"{observed_until!r}: expected an ISO timestamp"
            ) from exc
    sessions: dict[str, dict] = defaultdict(
        lambda: {"calls": [], "found": defaultdict(list), "roots": {}}
    )
    trace_start: dict[str, str] = {}
    loose: set = set()
    report: Counter = Counter()
    for row in rows:
        if not isinstance(row, dict) or not row.get("startTime"):
            continue
        report["observations"] += 1
        slim = _slim(row)
        if not slim["session"]:
            loose.add(slim["trace"])
            continue
        trace = slim["trace"]
        if trace not in trace_start or slim["start"] < trace_start[trace]:
            trace_start[trace] = slim["start"]
        session = sessions[slim["session"]]
        if slim["type"] == "GENERATION":
            session["calls"].append(slim)
        elif slim.get("pieces"):
            session["found"][trace].append(slim)
        elif slim.get("asked") and slim.get("said"):
            session["roots"][trace] = slim
    threads = []
    models: Counter = Counter()
    for session_id in sorted(
        sessions,
        key=lambda s: min((c["start"] for c in sessions[s]["calls"]), default=""),
    ):
        session = sessions[session_id]
        calls = sorted(session["calls"], key=lambda c: (c["start"], c["end"]))
        if not calls:
            continue
        report["sessions"] += 1
        calls, twice = _one_per_call(calls)
        report["calls_recorded_twice"] += twice
        report["model_calls"] += len(calls)
        if not any(c["text"] for c in calls):
            report["sessions_without_text"] += 1
            continue
        chosen, cut = _conversation(calls)
        told = sum(
            any(m["role"] == "user" and m["text"] for m in c["new"]) for c in chosen
        )
        by_trace = len(session["roots"]) > told
        if by_trace:
            # More traces with a question and an answer than turns the calls carry.
            messages, seen = _trace_log(calls, session["roots"], session["found"])
            chosen = calls
        elif cut:
            report["sessions_begun_earlier"] += 1
            continue
        else:
            trace_first: dict[str, str] = {}
            for call in calls:
                trace_first.setdefault(call["trace"], call["id"])
            messages, seen = _chat_log(
                chosen, session["found"], trace_start, trace_first
            )
        thread: dict[str, Any] = {"thread_id": session_id, "messages": messages}
        tools = next((c["tools"] for c in reversed(chosen) if c["tools"]), None)
        if tools:
            thread["tools"] = tools
        if observed_until:
            thread["observed_until"] = observed_until
        try:
            Thread(normalize_thread(thread))
        except ContractError:
            report["sessions_unreadable"] += 1
            continue
        threads.append(thread)
        report["threads"] += 1
        report["threads_read_trace_by_trace"] += by_trace
        report["turns"] += seen["turns"]
        report["helper_calls"] += len(calls) - len(chosen)
        report["turns_with_pasted_retrieval"] += seen["pasted"]
        report["threads_with_trimmed_history"] += seen["trimmed"]
        report["overlapping_turns"] += seen["overlap"]
        models.update(c["model"] for c in chosen if c["model"])
    report["traces_without_session"] = len(loose)
    return threads, {**dict(report), "models": dict(models.most_common())}


# -- OTLP JSON -------------------------------------------------------------


def _value(value: Any) -> Any:
    """A plain value from an OTLP AnyValue, spelled in camelCase or snake_case."""
    if not isinstance(value, dict):
        return value
    for key, inner in value.items():
        kind = key.replace("_", "").lower()
        if kind == "intvalue":
            # A 64-bit integer is a decimal string in JSON.
            try:
                return int(inner)
            except (TypeError, ValueError):
                return inner
        if kind == "arrayvalue":
            return [_value(v) for v in (inner or {}).get("values") or ()]
        if kind == "kvlistvalue":
            return {
                pair.get("key"): _value(pair.get("value"))
                for pair in (inner or {}).get("values") or ()
            }
        if kind in ("stringvalue", "boolvalue", "doublevalue", "bytesvalue"):
            return inner
    return None


def _attributes(attributes: Any) -> dict:
    """Attributes by key, from OTLP's list of keys and typed values."""
    if isinstance(attributes, dict):
        return attributes
    return {
        pair.get("key"): _value(pair.get("value"))
        for pair in attributes or ()
        if isinstance(pair, dict)
    }


def _time(nanoseconds: Any) -> str | None:
    """An ISO time from nanoseconds since the epoch, which OTLP JSON writes as text.

    Always with six decimals, so that the order of the texts is that of the times.
    """
    try:
        nanoseconds = int(nanoseconds)
    except (TypeError, ValueError):
        return None
    if nanoseconds <= 0:
        return None
    moment = datetime.fromtimestamp(nanoseconds // 10**9, timezone.utc)
    return f"{moment:%Y-%m-%dT%H:%M:%S}.{nanoseconds % 10**9 // 1000:06d}Z"


# -- conventions -----------------------------------------------------------


def _first(attributes: dict, *keys: str) -> Any:
    return next((attributes[k] for k in keys if attributes.get(k) is not None), None)


def _with_system(system: Any, sent: Any) -> Any:
    """Messages with a system prompt that was recorded apart from them in front."""
    if not system:
        return sent
    if isinstance(sent, str):
        sent = [{"role": "user", "content": sent}]
    elif not isinstance(sent, list):
        sent = [sent] if sent else []
    return [{"role": "system", "content": system}, *sent]


def _buckets(given: Any, output: Any, read: Any = None, written: Any = None):
    """Langfuse's usage details, from an input count that includes cached tokens.

    A cache counter is kept only where one was recorded, so that a call without
    one does not read as a call that found nothing cached. Some instrumentations
    leave a zero out: a write counter alone still shows that nothing was read.
    """

    def count(value):
        return value if type(value) is int and value >= 0 else None

    given, output, read, written = map(count, (given, output, read, written))
    if given is None and output is None:
        return None
    given, cached = given or 0, (read or 0) + (written or 0)
    # An input smaller than its cached part was counted without it, as Anthropic does.
    details = {
        "input": given - cached if cached <= given else given,
        "output": output or 0,
    }
    if read is not None or written is not None:
        details["input_cached_tokens"] = read or 0
    if written is not None:
        details["input_cache_creation"] = written
    return details


def _part(part: Any) -> Any:
    """A part of a GenAI message, with a tool's answer where the schema has it.

    The schema names the answer `response`. An older example names it `result`.
    """
    if isinstance(part, dict) and "result" in part:
        return {"response": part["result"], **part}
    return part


def _spoken(messages: Any) -> Any:
    """GenAI messages, given as JSON text or as a value."""
    messages = _loads(messages)
    if not isinstance(messages, list):
        return messages
    return [
        {**message, "parts": [_part(part) for part in message["parts"]]}
        if isinstance(message, dict) and isinstance(message.get("parts"), list)
        else message
        for message in messages
    ]


def _genai(attributes: dict) -> dict:
    """The type of row and what it holds, from a span in the GenAI conventions (`gen_ai.*`)."""

    def count(*names: str) -> Any:
        return _first(attributes, *("gen_ai.usage." + name for name in names))

    operation = attributes.get("gen_ai.operation.name")
    sent = _spoken(attributes.get("gen_ai.input.messages"))
    said = _spoken(attributes.get("gen_ai.output.messages"))
    # Before the conventions named the operation, a span with a model was a call.
    if operation in _CHAT or (
        operation is None and "gen_ai.request.model" in attributes
    ):
        sent = _with_system(_loads(attributes.get("gen_ai.system_instructions")), sent)
        tools = _loads(attributes.get("gen_ai.tool.definitions"))
        model = _first(attributes, "gen_ai.response.model", "gen_ai.request.model")
        return {
            "type": "GENERATION",
            "input": {"tools": tools, "messages": sent} if tools else sent,
            "output": said,
            "model": model,
            # Each counter under its name of today, then the one it had before.
            "usageDetails": _buckets(
                count("input_tokens", "prompt_tokens"),
                count("output_tokens", "completion_tokens"),
                count("cache_read.input_tokens"),
                count("cache_write.input_tokens", "cache_creation.input_tokens"),
            ),
        }
    if operation == "execute_tool":
        return {
            "type": "TOOL",
            "input": attributes.get("gen_ai.tool.call.arguments"),
            "output": attributes.get("gen_ai.tool.call.result"),
        }
    if operation == "retrieval":
        return {
            "type": "RETRIEVER",
            "input": attributes.get("gen_ai.retrieval.query.text"),
            "output": attributes.get("gen_ai.retrieval.documents"),
        }
    return {"type": "SPAN", "input": sent, "output": said}


def _listed(attributes: dict, prefix: str) -> list[dict]:
    """The items of a list that OpenInference spreads over numbered keys."""
    items: dict[int, dict] = {}
    for key, value in attributes.items():
        if isinstance(key, str) and key.startswith(prefix):
            number, _, rest = key[len(prefix) :].partition(".")
            if number.isdigit():
                items.setdefault(int(number), {})[rest] = value
    return [items[number] for number in sorted(items)]


def _flat_message(item: dict) -> dict:
    """An OpenAI chat message from the keys of one OpenInference message."""
    message = {"role": item.get("message.role"), "content": item.get("message.content")}
    parts = _listed(item, "message.contents.")
    if parts and not message["content"]:
        message["content"] = [
            {
                "type": p.get("message_content.type"),
                "text": p.get("message_content.text"),
            }
            for p in parts
        ]
    calls = _listed(item, "message.tool_calls.")
    if calls:
        message["tool_calls"] = [
            {
                "id": call.get("tool_call.id"),
                "type": "function",
                "function": {
                    "name": call.get("tool_call.function.name"),
                    "arguments": call.get("tool_call.function.arguments"),
                },
            }
            for call in calls
        ]
    if item.get("message.tool_call_id"):
        message["tool_call_id"] = item["message.tool_call_id"]
    return message


def _openinference(attributes: dict) -> dict:
    """The type of row and what it holds, from a span in OpenInference (`llm.*`, `retrieval.*`)."""
    kind = attributes.get("openinference.span.kind")
    sent, said = attributes.get("input.value"), attributes.get("output.value")
    if kind == "LLM":
        asked = _listed(attributes, "llm.input_messages.")
        answered = _listed(attributes, "llm.output_messages.")
        tools = [
            tool
            for item in _listed(attributes, "llm.tools.")
            if (tool := _loads(item.get("tool.json_schema")))
        ]
        if asked:
            sent = [_flat_message(item) for item in asked]
        return {
            "type": "GENERATION",
            "input": {"tools": tools, "messages": sent} if tools else sent,
            "output": [_flat_message(item) for item in answered] if answered else said,
            "model": _first(
                attributes,
                "llm.model_name",
                "llm.response.model_name",
                "llm.request.model_name",
            ),
            "usageDetails": _buckets(
                attributes.get("llm.token_count.prompt"),
                attributes.get("llm.token_count.completion"),
                attributes.get("llm.token_count.prompt_details.cache_read"),
                attributes.get("llm.token_count.prompt_details.cache_write"),
            ),
        }
    if kind == "RETRIEVER":
        found = [
            {"id": item.get("document.id"), "content": item.get("document.content")}
            for item in _listed(attributes, "retrieval.documents.")
        ]
        return {"type": "RETRIEVER", "input": sent, "output": found or said}
    return {"type": "TOOL" if kind == "TOOL" else "SPAN", "input": sent, "output": said}


def _fields(attributes: dict) -> dict:
    """What a span's attributes say it was: the type of row and what it holds."""
    if "openinference.span.kind" in attributes:
        fields = _openinference(attributes)
    else:
        fields = _genai(attributes)
    session = _first(attributes, "gen_ai.conversation.id", "session.id")
    fields["sessionId"] = None if session is None else str(session)
    return fields
