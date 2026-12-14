from __future__ import annotations

import dataclasses
import io
import json
import os
import time

import pytest

from conftest import write_note
from markdown_memory_mcp import hook
from markdown_memory_mcp.config import load_config
from markdown_memory_mcp.embed import HashingEmbedder
from markdown_memory_mcp.store import Store, cache_root
from markdown_memory_mcp.vault import load_vault

PROMPT = "how do I keep the sourdough starter alive"


@pytest.fixture
def lenient(vault_dir):
    """The hashing embedder produces low cosines, so the threshold is lowered for the tests."""
    (vault_dir / ".markdown-memory.toml").write_text("min_similarity = 0.1\n")
    return load_config(str(vault_dir))


@pytest.fixture
def indexed(lenient, embedder):
    Store(lenient.vault, lenient.model).update(load_vault(lenient).notes, embedder)
    return lenient


def call(cfg, prompt=PROMPT, session="s1", embedder=None, **extra):
    payload = {"prompt": prompt, "session_id": session, "cwd": "/path/to/project", **extra}
    factory = (lambda: embedder or HashingEmbedder()) if embedder is not False else None
    return hook.handle(payload, cfg, factory)


def context(out):
    data = json.loads(out)
    assert set(data) == {"hookSpecificOutput"}
    assert data["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    return data["hookSpecificOutput"]["additionalContext"]


# --- skip rules


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "ok",
        "yes please",
        "thanks a lot",
        "ok thank you",
        "go ahead",
        "/compact now please",
        "  /verify the build output  ",
        "two words",
        "tamam sağol",
        "<task-notification> <summary>how do I keep the sourdough starter alive</summary>",
        "  <system-reminder>how do I keep the sourdough starter alive</system-reminder>",
        "This session is being continued from a previous conversation. sourdough starter feeding",
    ],
)
def test_short_acknowledgements_and_commands_are_skipped(prompt):
    assert hook.should_skip(prompt)


@pytest.mark.parametrize(
    "prompt", [PROMPT, "yes but what about the cache headers", "fix the nginx config please"]
)
def test_real_prompts_are_not_skipped(prompt):
    assert not hook.should_skip(prompt)


def test_skipped_prompt_prints_nothing(indexed):
    assert call(indexed, "ok") is None
    assert call(indexed, "/compact") is None


def test_no_index_yet_means_no_output_and_no_index_is_built(lenient, embedder):
    assert call(lenient) is None
    assert not Store(lenient.vault, lenient.model).exists()


def test_bm25_only_mode_works_without_embeddings(lenient):
    out = call(lenient, embedder=False)
    assert "sourdough-starter-feeding" in context(out)


# --- output


def test_output_format(indexed):
    text = context(call(indexed))
    lines = text.split("\n")
    assert lines[0] == hook.HEADER
    first = lines[1]
    assert first.startswith("- sourdough-starter-feeding — How often to feed a sourdough")
    assert first.endswith(f"({indexed.vault / 'sourdough-starter-feeding.md'})")
    assert len(lines) - 1 <= indexed.k


def test_notes_linked_from_the_index_are_excluded(indexed):
    # backup-before-migrations is listed in MEMORY.md, so it is already in context.
    # Its unlisted near-duplicate is a fair candidate.
    text = context(call(indexed, "always snapshot the database before running schema migrations"))
    assert "/backup-before-migrations.md)" not in text
    assert "/backup-before-migrations-old.md)" in text


def test_threshold_filters_weak_matches(indexed, vault_dir):
    (vault_dir / ".markdown-memory.toml").write_text("min_similarity = 0.99\n")
    assert call(load_config(str(vault_dir))) is None


def test_hybrid_mode_requires_a_vector(indexed, vault_dir):
    write_note(
        vault_dir,
        "marsupial-field-log.md",
        "---\nname: marsupial-field-log\ndescription: d\n---\nquokka habitat",
    )
    # With the update budget at zero the new note stays unindexed and must not be injected.
    (vault_dir / ".markdown-memory.toml").write_text("min_similarity = 0.0\nhook_max_updates = 0\n")
    out = call(load_config(str(vault_dir)), "tell me about the quokka habitat please")
    assert out is None or "marsupial-field-log" not in context(out)


def test_a_full_file_name_match_is_kept_even_without_a_vector(indexed, vault_dir):
    write_note(
        vault_dir,
        "quokka-habitat.md",
        "---\nname: quokka-habitat\ndescription: d\n---\nquokka habitat",
    )
    (vault_dir / ".markdown-memory.toml").write_text("min_similarity = 0.0\nhook_max_updates = 0\n")
    out = call(load_config(str(vault_dir)), "tell me about the quokka habitat please")
    assert "quokka-habitat" in context(out)
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = 0.0\nhook_max_updates = 0\nhook_name_match = false\n"
    )
    out = call(load_config(str(vault_dir)), "tell me about the quokka habitat please", session="n")
    assert out is None or "quokka-habitat" not in context(out)


def test_indexed_notes_can_be_injected_when_configured(indexed, vault_dir):
    prompt = "always snapshot the database before running schema migrations"
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = 0.1\nhook_skip_indexed = false\n"
    )
    text = context(call(load_config(str(vault_dir)), prompt))
    assert "/backup-before-migrations.md)" in text


def test_min_words_and_meaningless_short_prompts(indexed, vault_dir):
    assert hook.should_skip("sourdough starter")
    assert not hook.should_skip("sourdough starter", min_words=1)
    assert hook.should_skip("tamam devam", min_words=1)
    assert hook.should_skip("   ", min_words=1)


def test_snippet_quotes_the_best_matching_paragraph(indexed, vault_dir):
    body = "# Title\n\nIntro about nothing.\n\nFeed the starter twice a day with rye flour.\n"
    assert hook.snippet(body, "how often to feed the starter", 200).startswith("Feed the starter")
    assert hook.snippet(body, "unrelated words here", 200) == ""
    assert hook.snippet(body, "feed the starter", 0) == ""
    assert hook.snippet(body, "feed the starter", 10).endswith("\u2026")
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = 0.1\nhook_snippet_chars = 120\n"
    )
    text = context(call(load_config(str(vault_dir))))
    assert "\n  > " in text


def test_small_changes_are_indexed_on_the_fly(indexed, vault_dir):
    write_note(
        vault_dir,
        "quokka-habitat.md",
        "---\nname: quokka-habitat\ndescription: where quokkas live\n---\nquokka habitat quokka",
    )
    out = call(indexed, "tell me about the quokka habitat please")
    assert "quokka-habitat" in context(out)


# --- session dedupe


def test_a_note_is_injected_once_per_session(indexed):
    assert "sourdough-starter-feeding" in context(call(indexed, session="a"))
    second = call(indexed, session="a")
    assert second is None or "sourdough-starter-feeding" not in context(second)
    assert "sourdough-starter-feeding" in context(call(indexed, session="b"))


def test_without_a_session_id_nothing_is_remembered(indexed):
    assert call(indexed, session=None)
    assert call(indexed, session=None)


def test_old_session_files_are_pruned(indexed):
    store = Store(indexed.vault, indexed.model)
    call(indexed, session="fresh")
    sessions = store.dir / "sessions"
    stale = sessions / "stale.json"
    stale.write_text("{}")
    old = time.time() - hook.SESSION_TTL_SECONDS - 60
    os.utime(stale, (old, old))
    call(indexed, session="another")
    assert not stale.exists()
    assert len(list(sessions.glob("*.json"))) == 2


# --- never blocks a prompt


def run(vault, stdin_text, factory=None):
    out = io.StringIO()
    code = hook.run(str(vault), None, io.StringIO(stdin_text), out, factory)
    return code, out.getvalue()


@pytest.mark.parametrize(
    "stdin_text",
    ["", "not json", "[]", "null", '{"prompt": 5}', '{"prompt": null}', "{", "\x00\xff"],
)
def test_garbage_stdin_is_silent(vault_dir, stdin_text):
    code, out = run(vault_dir, stdin_text)
    assert (code, out) == (0, "")


def test_failures_are_logged_and_silent(vault_dir, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(hook, "handle", boom)
    code, out = run(vault_dir, json.dumps({"prompt": PROMPT}))
    assert (code, out) == (0, "")
    log = (cache_root() / "hook.log").read_text()
    assert "RuntimeError: model exploded" in log and log.count("\n") == 1


def test_broken_vault_path_is_silent(tmp_path):
    code, out = run(tmp_path / "does-not-exist", json.dumps({"prompt": PROMPT}))
    assert (code, out) == (0, "")
    assert "not a directory" in (cache_root() / "hook.log").read_text()


def test_unloadable_model_is_silent(indexed):
    from markdown_memory_mcp.embed import EmbedUnavailable

    def factory():
        raise EmbedUnavailable("model not downloaded")

    code, out = run(indexed.vault, json.dumps({"prompt": PROMPT}), factory)
    assert (code, out) == (0, "")
    assert "model not downloaded" in (cache_root() / "hook.log").read_text()


def test_log_is_trimmed(monkeypatch):
    monkeypatch.setattr(hook, "LOG_MAX_BYTES", 200)
    for i in range(40):
        hook.log_failure(RuntimeError(f"failure {i}"))
    assert (cache_root() / "hook.log").read_text().count("\n") <= 101


def test_hook_prints_json_through_run(indexed):
    code, out = run(
        indexed.vault, json.dumps({"prompt": PROMPT, "session_id": "x"}), lambda: HashingEmbedder()
    )
    assert code == 0
    assert "sourdough-starter-feeding" in context(out)
    assert out.endswith("\n") and out.count("\n") == 1


def test_log_failure_never_raises(monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    hook.log_failure(RuntimeError("x"), root=blocker / "sub")


def test_nothing_is_injected_when_the_best_match_is_already_in_context(indexed):
    # The nginx note is linked from MEMORY.md, so it is skipped. The notes below it are far
    # weaker, and must not be injected as filler.
    prompt = "cache control headers for static assets served by nginx"
    assert call(indexed, prompt) is None


def test_relative_margin_decides_how_close_a_runner_up_must_be(indexed, vault_dir):
    prompt = "cache control headers for static assets served by nginx"
    # The runner-ups share only function words with this prompt; the topic gate would drop them.
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = 0.0\nrelative_margin = 2.0\nhook_topic_gate = false\n"
    )
    wide = call(load_config(str(vault_dir)), prompt)
    assert wide is not None and "nginx-cache-headers.md)" not in context(wide)


def test_runner_up_within_the_margin_is_kept(indexed):
    # The unlisted near-duplicate is about as close as the listed note it copies.
    prompt = "take a database snapshot and verify it restores before running schema migrations"
    assert "backup-before-migrations-old" in context(call(indexed, prompt))


def test_embedding_only_matches_must_be_strong(indexed, vault_dir):
    # The query shares no word with the vault, so bm25 is 0 for every note and the cosine
    # alone decides. Probe the real cosines first, then place the threshold around one.
    from markdown_memory_mcp.search import build_corpus

    prompt = "zzzzqq wwwwxx yyyyvv"
    corpus = build_corpus(indexed, lambda: HashingEmbedder())
    listed = {"backup-before-migrations", "static-site-deploy", "home-lab-dns"}
    listed |= {"nginx-cache-headers", "bread-baking-schedule"}  # linked from MEMORY.md
    top = next(h for h in corpus.search(prompt, k=None) if h.note.stem not in listed)
    assert top.bm25 == 0 and top.cosine is not None

    def configure(strong):
        (vault_dir / ".markdown-memory.toml").write_text(
            f"min_similarity = -1.0\nrelative_margin = 2.0\nstrong_similarity = {strong}\nk = 50\n"
        )
        return load_config(str(vault_dir))

    dropped = call(configure(top.cosine + 0.01), prompt)
    assert dropped is None or str(top.note.path) not in context(dropped)
    kept = call(configure(top.cosine - 0.01), prompt, session="other")
    assert str(top.note.path) in context(kept)


def test_alias_bomb_is_rejected_quickly_and_output_is_bounded(indexed, vault_dir):
    levels = ["a0: &a0 [lol, lol, lol, lol, lol, lol, lol, lol, lol]"]
    levels += [f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 9)}]" for i in range(1, 12)]
    write_note(
        vault_dir,
        "bomb.md",
        "---\nname: bomb\ndescription: sourdough starter alive\n" + "\n".join(levels) + "\n---\n"
        "sourdough starter alive",
    )
    started = time.monotonic()
    out = call(indexed, PROMPT)
    assert time.monotonic() - started < 5
    assert out is not None
    assert len(context(out)) <= hook.MAX_CONTEXT_CHARS


def test_context_is_capped(vault_dir):
    for i in range(30):
        write_note(
            vault_dir,
            f"long-{i}.md",
            f"---\nname: long-{i}\ndescription: {'sourdough starter ' * 40}\n---\nsourdough\n",
        )
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = -1.0\nrelative_margin = 2.0\nstrong_similarity = -1.0\nk = 50\n"
    )
    cfg = load_config(str(vault_dir))
    Store(cfg.vault, cfg.model).update(load_vault(cfg).notes, HashingEmbedder())
    text = context(call(cfg, "sourdough starter feeding schedule"))
    assert len(text) <= hook.MAX_CONTEXT_CHARS
    assert text.count("\n- ") >= 5  # it still lists several notes, then stops


def test_hook_state_is_private(indexed):
    call(indexed, session="private")
    hook.log_failure(RuntimeError("x"))
    store = Store(indexed.vault, indexed.model)
    mode = lambda p: p.stat().st_mode & 0o777  # noqa: E731
    assert mode(cache_root() / "hook.log") == 0o600
    assert mode(store.dir / "sessions") == 0o700
    (session_file,) = (store.dir / "sessions").glob("*.json")
    assert mode(session_file) == 0o600
    assert mode(store.dir) == 0o700 and mode(cache_root()) == 0o700


def test_hook_exclude_keeps_notes_out_of_the_hook_only(indexed, vault_dir):
    before = context(call(indexed))
    assert "/sourdough-starter-feeding.md)" in before
    (vault_dir / ".markdown-memory.toml").write_text(
        'min_similarity = 0.1\nhook_exclude = ["sourdough-*"]\n'
    )
    cfg = load_config(str(vault_dir))
    out = call(cfg, session="s2")
    assert out is None or "/sourdough-starter-feeding.md)" not in context(out)
    # Still part of the vault: explicit search finds it and links to it resolve.
    from markdown_memory_mcp.search import build_corpus

    corpus = build_corpus(cfg, lambda: HashingEmbedder())
    assert any(h.note.rel == "sourdough-starter-feeding.md" for h in corpus.search(PROMPT, k=5))


# --- name matching and quotes (0.4.0 review)


def test_name_matching_rules():
    from markdown_memory_mcp.text import covers, name_words

    assert name_words("2026-12-12-ops-b3108535") == {"ops"}  # dates and hashes dropped
    assert name_words("acme-proje") == {"acme"}
    assert name_words("MEMORY") == set() and name_words("log") == set()
    # A one-word name must be named exactly: "cleanup" must not pick cleanroom-notes.md.
    assert not covers("cleanroom", {"cleanup"}, single=True)
    assert covers("cleanroom", {"cleanroom"}, single=True)
    # Several words: inflected forms count.
    assert covers("uygulama", {"uygulamasi"}, single=False)
    assert not covers("uygulama", {"uygulamasi"}, single=True)


def test_turkish_letters_match_ascii_file_names(vault_dir):
    write_note(
        vault_dir,
        "acme-kalan-isler.md",
        "---\nname: acme-kalan-isler\ndescription: d\n---\nyapilacaklar",
    )
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = 0.99\nhook_max_updates = 0\n"
    )
    cfg = load_config(str(vault_dir))
    Store(cfg.vault, cfg.model).update(load_vault(cfg).notes, HashingEmbedder())
    assert "acme-kalan-isler" in context(call(cfg, "acme projesinde kalan işler neler"))
    out = call(cfg, "kalan zaman ne kadar", session="b")
    assert out is None or "acme-kalan-isler" not in context(out)


def test_a_one_word_name_is_not_picked_by_a_longer_word(vault_dir):
    write_note(
        vault_dir,
        "cleanroom.md",
        "---\nname: cleanroom\ndescription: d\n---\nlab hygiene",
    )
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = 0.99\nhook_max_updates = 0\n"
    )
    cfg = load_config(str(vault_dir))
    Store(cfg.vault, cfg.model).update(load_vault(cfg).notes, HashingEmbedder())
    out = call(cfg, "cleanup the temp files please")
    assert out is None or "cleanroom" not in context(out)


def test_margin_exemption_is_off_when_a_skipped_note_ranks_higher(indexed):
    prompt = "cache control headers for static assets served by nginx"
    first = call(indexed, prompt)  # nginx note listed in MEMORY.md: skipped, nothing else
    assert first is None


def test_snippet_ignores_stop_words_and_handles_crlf():
    body = "Intro the thing.\r\n\r\nFeed rye flour daily.\r\n"
    assert hook.snippet(body, "what is the best rye", 200) == "Feed rye flour daily."
    assert hook.snippet(body, "what is the", 200) == ""


def test_quotes_stay_within_the_context_budget(vault_dir):
    for i in range(20):
        write_note(
            vault_dir,
            f"long-{i}.md",
            f"---\nname: long-{i}\ndescription: d\n---\n{'sourdough starter ' * 200}\n",
        )
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = -1.0\nrelative_margin = 2.0\nstrong_similarity = -1.0\nk = 50\n"
        "hook_snippet_chars = 2000\n"
    )
    cfg = load_config(str(vault_dir))
    Store(cfg.vault, cfg.model).update(load_vault(cfg).notes, HashingEmbedder())
    assert len(context(call(cfg, "sourdough starter feeding schedule"))) <= hook.MAX_CONTEXT_CHARS


def test_turkish_acknowledgements_are_skipped():
    assert hook.should_skip("teşekkürler", min_words=1)
    assert hook.should_skip("sağol devam", min_words=1)


# --- topic gate


@pytest.mark.parametrize(
    "prompt",
    [
        "eyvallah süper olmuş",
        "hmm emin değilim",
        "bekle bir dakika",
        "olur öyle yapalım",
        "ok sounds good thanks",
        "tamamdir sagol",
    ],
)
def test_prompts_without_a_topic_word_are_skipped_by_the_gate(prompt):
    assert hook.should_skip(prompt, min_words=1, topic_gate=True)
    assert not hook.should_skip(prompt, min_words=1, topic_gate=False) or hook.is_acknowledgement(
        prompt
    )


@pytest.mark.parametrize("prompt", ["signoff ne", "mac minide yap", "devam et sourdough", "hts?"])
def test_one_topic_word_keeps_the_prompt(prompt):
    assert not hook.should_skip(prompt, min_words=1, topic_gate=True)


def test_chat_words_do_not_count_as_a_lexical_match(vault_dir, embedder):
    from markdown_memory_mcp.search import build_corpus
    from markdown_memory_mcp.text import topic_words

    write_note(vault_dir, "chatter.md", "Tamam, devam. Süper olmuş, harika.\n")
    cfg = load_config(str(vault_dir))
    corpus = build_corpus(cfg, lambda: embedder)
    prompt = "süper olmuş harika sourdough"
    plain = {h.note.stem: h for h in corpus.search(prompt, k=None)}
    gated = {
        h.note.stem: h
        for h in corpus.search(prompt, k=None, lexical_query=" ".join(topic_words(prompt)))
    }
    assert plain["chatter"].bm25 > 0
    assert "chatter" not in gated or gated["chatter"].bm25 == 0
    assert gated["sourdough-starter-feeding"].bm25 > 0


def test_topic_gate_can_be_turned_off(vault_dir, embedder):
    (vault_dir / ".markdown-memory.toml").write_text("hook_topic_gate = false\n")
    cfg = load_config(str(vault_dir))
    assert cfg.hook_topic_gate is False


# --- supersedes


def _supersede_vault(vault_dir, embedder, old_extra=""):
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = 0.1\nhook_skip_indexed = false\n"
    )
    write_note(
        vault_dir,
        "kiln-firing-old.md",
        "---\nname: kiln-firing-old\ndescription: kiln firing schedule for stoneware glaze\n"
        f"{old_extra}---\nFire the stoneware glaze kiln to cone six over eight hours.\n",
    )
    write_note(
        vault_dir,
        "kiln-firing.md",
        "---\nname: kiln-firing\ndescription: kiln firing schedule for stoneware glaze, revised\n"
        'supersedes: "[[kiln-firing-old]]"\n---\n'
        "Fire the stoneware glaze kiln to cone six over ten hours with a hold.\n",
    )
    cfg = load_config(str(vault_dir))
    Store(cfg.vault, cfg.model).update(load_vault(cfg).notes, embedder)
    return cfg


def test_a_superseded_note_is_never_injected(vault_dir, embedder):
    cfg = _supersede_vault(vault_dir, embedder)
    text = context(call(cfg, prompt="kiln firing schedule stoneware glaze", embedder=embedder))
    assert "kiln-firing.md)" in text
    assert "kiln-firing-old" not in text


def test_a_supersedes_cycle_retires_neither(vault_dir, embedder):
    cfg = _supersede_vault(vault_dir, embedder, old_extra="supersedes: kiln-firing\n")
    from markdown_memory_mcp.vault import Resolver

    assert Resolver(load_vault(cfg)).superseded() == {}


# --- context carry


def _transcript(tmp_path, *user_texts):
    path = tmp_path / "t.jsonl"
    lines = []
    for text in user_texts:
        lines.append(json.dumps({"type": "user", "message": {"role": "user", "content": text}}))
        lines.append(
            json.dumps(
                {"type": "assistant", "message": {"content": [{"type": "text", "text": "ok"}]}}
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_previous_prompt_skips_system_text_and_the_current_prompt(tmp_path):
    t = _transcript(tmp_path, "sourdough starter feeding", "<system-reminder>x", "do that again")
    assert hook.previous_prompt(t, "do that again") == "sourdough starter feeding"
    assert hook.previous_prompt(str(tmp_path / "missing.jsonl"), "x") is None


def test_a_pointing_follow_up_finds_the_previous_topic(indexed, tmp_path, vault_dir):
    (vault_dir / ".markdown-memory.toml").write_text(
        "min_similarity = 0.1\nhook_min_words = 1\nhook_skip_indexed = false\n"
    )
    cfg = load_config(str(vault_dir))
    t = _transcript(tmp_path, "how do I keep the sourdough starter alive")
    out = call(cfg, prompt="what else was there about that", transcript_path=t)
    assert out is not None and "sourdough-starter-feeding" in context(out)
    off = call(
        dataclasses.replace(cfg, hook_context_carry=False),
        prompt="what else was there about that",
        session="s2",
        transcript_path=t,
    )
    assert off is None or "sourdough-starter-feeding" not in context(off)
