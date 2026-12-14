"""Claude Code ``UserPromptSubmit`` hook.

Contract: never block a prompt. Any failure is logged to ``<cache>/hook.log`` and the hook
exits 0 without output. It also never downloads a model or builds an index from scratch.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from .config import Config, load_config
from .embed import EmbedderFactory, default_factory
from .search import build_corpus
from .store import Store, atomic_write, cache_root, private_dir
from .text import ascii_fold, content_stems, leans_on_context, topic_words, words
from .vault import Resolver, is_excluded

MIN_WORDS = 3
MAX_CONTEXT_CHARS = 4000
SESSION_TTL_SECONDS = 7 * 24 * 3600
LOG_MAX_BYTES = 64_000
_DEFAULT = object()
HEADER = "Possibly relevant notes from the memory vault (read before acting if relevant):"

_ACK_WORDS = frozenset(
    """
    ok okay k yes yep yeah no nope thanks thank you thx ty great good nice cool perfect sure
    fine right sounds looks lgtm go ahead continue proceed do it please done got it
    a lot much very so that works worked all
    evet hayir tamam peki tesekkurler sagol olur devam hadi yap et
    """.split()  # noqa: SIM905 - a word list reads better as prose
)


def is_acknowledgement(prompt: str) -> bool:
    tokens = words(prompt)
    return bool(tokens) and len(tokens) <= 6 and all(ascii_fold(t) in _ACK_WORDS for t in tokens)


# Messages the harness writes into the prompt slot, not the user: background task results,
# reminders and the summary that opens a compacted session.
SYSTEM_PREFIXES = (
    "<task-notification",
    "<system-reminder",
    "This session is being continued from a previous conversation",
)


def should_skip(prompt: str, min_words: int = MIN_WORDS, topic_gate: bool = False) -> bool:
    stripped = prompt.strip()
    return (
        not stripped
        or stripped.startswith("/")
        or stripped.startswith(SYSTEM_PREFIXES)
        or len(words(stripped)) < min_words
        or is_acknowledgement(stripped)
        or (topic_gate and not topic_words(stripped))
    )


def snippet(body: str, query: str, limit: int) -> str:
    """The paragraph of ``body`` that shares the most words with ``query``, cut to ``limit``.

    Empty when no paragraph shares a word: the description already says what the note is.
    """
    if limit <= 0:
        return ""
    wanted = content_stems(query)
    best, best_score = "", 0
    for block in body.replace("\r\n", "\n").split("\n\n"):
        text = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if not text or (text.startswith("#") and len(text) < 80):
            continue
        score = len(wanted & content_stems(text))
        if score > best_score:
            best, best_score = text, score
    if len(best) > limit:
        best = best[: limit - 1].rstrip() + "\u2026"
    return best


def _session_file(store: Store, session_id: str) -> Path:
    digest = hashlib.sha256(session_id.encode()).hexdigest()[:24]
    return store.dir / "sessions" / f"{digest}.json"


def _injected(path: Path) -> set[str]:
    try:
        return set(json.loads(path.read_text(encoding="utf-8")).get("injected", []))
    except (OSError, ValueError, AttributeError):
        return set()


def _remember(path: Path, injected: set[str]) -> None:
    payload = json.dumps({"injected": sorted(injected)}).encode()
    atomic_write(path, lambda fh: fh.write(payload))
    cutoff = time.time() - SESSION_TTL_SECONDS
    for old in path.parent.glob("*.json"):
        try:
            if old.stat().st_mtime < cutoff:
                old.unlink()
        except OSError:
            continue


TRANSCRIPT_TAIL_BYTES = 256 * 1024
PREVIOUS_CHARS = 600


def _text_of(message: object) -> str:
    """The typed text of a transcript message: a string, or its text blocks joined."""
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        ]
        return "\n".join(parts)
    return ""


def previous_prompt(transcript_path: object, current: str) -> str | None:
    """The user's last typed message before ``current``, read from the end of the transcript."""
    if not isinstance(transcript_path, str) or not transcript_path:
        return None
    try:
        with open(transcript_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - TRANSCRIPT_TAIL_BYTES))
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    current = current.strip()
    for line in reversed(tail.splitlines()):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("type") != "user":
            continue
        text = _text_of(entry.get("message")).strip()
        if not text or text == current or text.startswith(("<", "/", *SYSTEM_PREFIXES)):
            continue
        return text[:PREVIOUS_CHARS]
    return None


def handle(payload: object, cfg: Config, factory: EmbedderFactory | None) -> str | None:
    """The JSON to print for this prompt, or ``None`` when nothing should be injected."""
    if not isinstance(payload, dict):
        return None
    prompt = payload.get("prompt")
    if not isinstance(prompt, str):
        return None
    # A short prompt that points back ("ona ek olarak neler vardi?") is read together with the
    # previous message, so it finds that topic's notes instead of whatever "ona" resembles.
    query = prompt
    if cfg.hook_context_carry and leans_on_context(prompt) and not prompt.strip().startswith("/"):
        before = previous_prompt(payload.get("transcript_path"), prompt)
        if before:
            query = f"{prompt}\n{before}"
    if should_skip(query, cfg.hook_min_words, cfg.hook_topic_gate):
        return None
    session_id = payload.get("session_id")

    store = Store(cfg.vault, cfg.model)
    corpus = build_corpus(
        cfg, factory, max_updates=cfg.hook_max_updates, require_index=True, store=store
    )
    if corpus is None:
        return None

    # Notes the index files link to: their index line is in the assistant's context, but
    # not their body. ``hook_skip_indexed = false`` lets them be injected like any other.
    exclude: set[str] = set()
    if cfg.hook_skip_indexed:
        notes_by_path = {n.path: n for n in corpus.notes}
        exclude = {
            notes_by_path[target].rel
            for target, sources in Resolver(corpus.vault).inbound().items()
            if target in notes_by_path and any(src.is_index for src, _ in sources)
        }
    state = _session_file(store, session_id) if isinstance(session_id, str) and session_id else None
    seen = _injected(state) if state else set()
    hidden = {n.rel for n in corpus.notes if is_excluded(n.rel, cfg.hook_exclude)}
    # A note another note supersedes is retired: it takes no part, not even as the best match.
    retired = set(Resolver(corpus.vault).superseded())
    skip = exclude | seen | hidden

    # Rank over every note, so that a strong match that is skipped (already in context)
    # still sets the bar: weaker notes must be close to it, or nothing is injected.
    lexical = " ".join(topic_words(query)) if cfg.hook_topic_gate else None
    hits = corpus.search(query, k=None, lexical_query=lexical)
    hits = [h for h in hits if h.note.rel not in retired]
    cosines = [h.cosine for h in hits if h.cosine is not None]
    floor = cfg.min_similarity
    if cosines:
        floor = max(floor, max(cosines) - cfg.relative_margin)
    chosen = []
    outranked = False  # a skipped note ranks higher: the runners-up must clear the margin
    for rank, hit in enumerate(hits):
        if hit.note.rel in skip:
            outranked = True
            continue
        if cfg.hook_name_match and hit.name_match >= 1.0:
            pass  # the query names the note's whole topic: keep it whatever the cosine says
        elif (
            rank < cfg.k
            and not outranked
            and hit.bm25 > 0
            and hit.cosine is not None
            and hit.cosine >= cfg.min_similarity
        ):
            pass  # a top-ranked note both rankings agree on needs no margin to the best cosine
        elif hit.cosine is None:
            # No vector for this note. Lexical matches count only when there are no embeddings.
            if corpus.hybrid or hit.bm25 <= 0:
                continue
        elif hit.cosine < floor:
            continue
        elif hit.bm25 <= 0 and hit.cosine < cfg.strong_similarity:
            # Embeddings alone are too loose: without a shared word the match must be strong.
            continue
        chosen.append(hit)
        if len(chosen) == cfg.k:
            break
    if not chosen:
        return None

    lines = [HEADER]
    size = len(HEADER)
    shown = []
    for hit in chosen:
        note = hit.note
        desc = f" \u2014 {note.description}" if note.description else ""
        line = f"- {note.label}{desc} ({note.path})"
        quote = snippet(note.body, query, cfg.hook_snippet_chars)
        if quote:
            line += f"\n  > {quote}"
        if size + 1 + len(line) > MAX_CONTEXT_CHARS:
            break
        lines.append(line)
        shown.append(hit)
        size += 1 + len(line)
    if not shown:
        return None
    chosen = shown
    if state:
        _remember(state, seen | {h.note.rel for h in chosen})
    return json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": "\n".join(lines),
            }
        },
        ensure_ascii=False,
    )


def _write_log(log: Path, text: str, flag: int) -> None:
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | flag, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def log_failure(exc: BaseException, root: Path | None = None) -> None:
    """Append one line to ``hook.log``. Must not raise."""
    try:
        root = root or cache_root()
        private_dir(root)
        log = root / "hook.log"
        if log.exists() and log.stat().st_size > LOG_MAX_BYTES:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-100:]
            _write_log(log, "\n".join(tail) + "\n", os.O_TRUNC)
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        message = " ".join(f"{type(exc).__name__}: {exc}".split())[:300]
        _write_log(log, f"{stamp} {message}\n", os.O_APPEND)
    except Exception:
        return


def run(
    vault: str | None,
    config: str | None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    factory: EmbedderFactory | object | None = _DEFAULT,
) -> int:
    """Entry point used by the CLI. Always returns 0."""
    try:
        payload = json.loads((stdin or sys.stdin).read())
        cfg = load_config(vault, config)
        if factory is _DEFAULT:
            factory = default_factory(cfg.model, cache_root(), local_only=True)
        out = handle(payload, cfg, factory)  # type: ignore[arg-type]
        if out:
            (stdout or sys.stdout).write(out + "\n")
    except Exception as exc:
        log_failure(exc)
    return 0
