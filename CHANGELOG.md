# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.7.0] - 2026-12-14

### Added
- Hook: `hook_context_carry` (on by default). A short prompt that points back ("ona ek olarak
  neler vardı?", "do the same there") is searched together with the user's previous message,
  read from the end of the transcript. Measured on follow-ups to a 48-question blind set: the
  expected note came back for 37/48 instead of 0/48, and unrelated-only injections fell
  from 32/48 to 11/48.
- Embedders may offer `embed_query`; the fastembed backend uses the model's query and passage
  prompts (`query_embed` / `passage_embed`), which models such as EmbeddingGemma and E5 need.
  Models without prompts give the same vectors as before.

### Changed
- A note edited since the last index keeps its old vector for search and the hook until it is
  re-embedded, instead of dropping out of semantic ranking.
- "site" and "website" are generic file-name words, like "project": "acme sitesi" no longer
  lifts every `*-site-*` note above `acme-…`.

## [0.6.0] - 2026-12-14

### Added
- `supersedes` frontmatter field (name, file name or `[[link]]`, or a list). The hook never
  injects a superseded note; cycles retire neither. `search` and MCP results are unchanged.
- Lint VR011: `supersedes` naming an unknown note, the note itself, an index file, or a cycle.

## [0.5.0] - 2026-12-14

### Added
- Hook: `hook_topic_gate` (on by default). A prompt with no topic word (only answers,
  thanks, fillers, pronouns and conversation verbs, English and Turkish) injects nothing, and
  those words no longer count as a word or file-name match. Measured on a private vault:
  noise prompts that injected notes fell from 7/10 to 1/10 and from 16/20 to 3/20 on a set
  written before the change, with recall on a 48-question blind set unchanged (40/48).
- `search` takes an optional `lexical_query` for the word and file-name rankings.

## [0.4.0] - 2026-12-14

### Added
- Ranking: a third list for notes whose file name the query covers (ASCII-folded words;
  generic words, numbers, dates and hashes ignored; one-word names must match exactly).
  `search` results carry `name_match`.
- Hook: `hook_name_match` keeps a note whose whole file-name topic is in the prompt.
- Hook: `hook_snippet_chars` quotes the paragraph of each note that best matches the prompt
  (stop words ignored, CRLF notes supported). Off by default: it sends note bodies to the model.
- Hook: `hook_skip_indexed` and `hook_min_words` make the index skip and the short-prompt
  skip configurable.

### Changed
- A top-`k` note that both rankings agree on (shared word, cosine at least
  `min_similarity`) no longer needs to be within `relative_margin` of the best cosine,
  unless a skipped note ranks above it.
- Acknowledgements are matched without Turkish letters ("teşekkürler", "sağol"), and
  "devam", "hadi", "yap", "et" count as acknowledgements.

### Compatibility
- Existing configs work unchanged; all new keys are optional.

## [0.3.0] - 2026-12-02

### Added
- The hook skips harness-written prompts (task notifications, system reminders, the summary
  that opens a compacted session); they are not the user's words.
- `hook_exclude`: glob patterns for notes the hook never injects. Unlike `exclude`, the notes
  stay in the vault, so explicit search, lint and links to them keep working.

### Compatibility
- Existing configs work unchanged: `hook_exclude` is optional and defaults to an empty list.

## [0.2.0] - 2026-11-16

### Changed
- Renamed from vault-recall to markdown-memory-mcp (package, command, config file, environment
  variables); old config file name still read for this release.

## [0.1.0] - 2026-11-16

### Added
- `vault-recall index`: incremental embedding index in a cache directory outside the vault.
- `vault-recall search`: hybrid ranking with BM25 and embedding cosine, fused with Reciprocal
  Rank Fusion, with a score breakdown in `--json`.
- `vault-recall lint`: rules VR001-VR010, human and JSON output, `--fail-on`.
- `vault-recall hook`: Claude Code `UserPromptSubmit` hook that injects relevant notes that the
  index files do not already link to, once per session, and stays silent on any failure.
- `vault-recall serve`: MCP server over stdio with `search_notes`, `read_note`, `backlinks` and
  `lint_vault`, and `write_note` only with `--allow-write`.
- `.vault-recall.toml` configuration.
- Works on BM25 alone when the `embed` extra is not installed.

[Unreleased]: https://github.com/amercans/markdown-memory-mcp/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/amercans/markdown-memory-mcp/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/amercans/markdown-memory-mcp/releases/tag/v0.1.0
