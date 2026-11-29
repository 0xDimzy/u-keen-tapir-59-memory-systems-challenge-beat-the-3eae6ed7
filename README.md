# Memory Systems Challenge — retrieval system

A memory retrieval system for the memeval protocol: given a case
(`{"events": [...], "request": {...}}`), it returns the ranked source
evidence for the request, or `[]` when nothing supports it.

Entry for the make.fun competition
`u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7`.

## How it works

All offline, Python 3.13 standard library only, deterministic, no network.

1. **Eligibility filter** implementing memeval/PMB's published gold rule:
   the asking user's own events, not superseded/archived, not resolved,
   not an open question, not pinned, scope not `user:universal`, and
   scope sharing a domain with the query's scope. Only eligible events
   can be returned — and only eligible events can be gold.
2. **BM25** over content + `canonical_name` + `aliases` (name fields
   weighted higher), with stopword removal and Porter stemming.
3. **Fuzzy term matching** under a single-typo model: a query token may
   stand in for a document token if it is a prefix of it, or differs by
   one edit (insertion/deletion, adjacent transposition, substitution)
   that is not the final character. This lets a misspelled query term
   find its event while a different word that merely resembles one
   (component/compose, decisions/decided) does not.
4. **Supersession chains**: a query term matching a superseded event
   also credits the terminal successor of that event's `superseded_by`
   chain.
5. **Relation expansion**: a matching relation event boosts its
   eligible participants.
6. **Location questions** ("which city ...", "where does the user live")
   are answered from "moved to / lives in / based in <Place>" events.
7. **Empty result**: `[]` unless at least one returned event is
   supported — at least two distinct query terms matched with at least
   one of them exact, or a single term strongly anchored to the event's
   canonical name or aliases. A single generic content-word match is
   not evidence, and neither are two or more approximate matches with
   no exact term at all, nor a lone substitution (the edit most likely
   to turn one real word into a different real word).

## Running

The grader runs it with no arguments: it reads the single case file in
`/input/<id>.in` and writes `/output/<id>.out` (a JSON array of at most
`top_k` event ids, `[]` when nothing supports the request).

Local check: `python3 main.py <input.in> <output.out>`

Per-case wall time is ~0.05 s (cap 0.9 s including interpreter startup);
output is byte-identical across repeated runs.

## Scores (public PMB dev suite, 77 cases, 100 pts)

Measured with the kit's own scorer (`program/scorer/main.ts`) over
`examples/reference`:

| system | dev score / 100 |
|---|---|
| **this entry** | **96** (74/77 cases: 44/44 evidence hits, 30/33 empty correct) |
| bm25 + eligibility filter + aliases (own implementation) | 80 |
| bm25 content + aliases (own implementation) | 64 |
| bm25 content only (own implementation) | 53 |
| recent + eligibility filter (own implementation) | 49 |
| null (always `[]`) | 41 |
| recent (own implementation) | 11 |
| fullcontext (returns every event) | 0 (invalid: >10 ids) |

The kit publishes the hidden-suite baselines as null 27, recent 25,
bm25 65, fullcontext 0 (out of 100). This entry's dev evidence-hit
rate is 44/44 and its empty-decision accuracy is 30/33; the three
remaining dev misses are all empty cases where the query lexically
matches an event that a careful reader would not cite (advice
questions whose anchor is incidental, and a bare topic phrase).

## Reproduce the measurement

1. Download the kit and extract it.
2. Run the entry over every dev case:
   `for f in examples/input/*.in; do python3 main.py "$f" out/$(basename "$f" .in).out; done`
3. Score with the kit scorer:
   `MAKEFUN_OUTPUT_DIR=out MAKEFUN_REFERENCE_DIR=examples/reference MAKEFUN_SCORES_DIR=scores node program/scorer/main.ts`
   → `scores/scores.json` reports `score` 96, `tests_passed` 74/77.

## Layout

- `main.py` — the whole system (stdlib only, no vendored deps).
- `LICENSE` — MIT.
- `README.md` — this file.
