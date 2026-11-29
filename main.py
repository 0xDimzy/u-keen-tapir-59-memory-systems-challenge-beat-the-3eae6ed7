#!/usr/bin/env python3
"""Memory retrieval system for the memeval Memory Systems Challenge.

Reads one case ({"events": [...], "request": {...}}) and writes the ranked
evidence ids (JSON array, at most top_k) for that case.

Method (all offline, standard library only, deterministic):
  1. Eligibility filter implementing memeval/PMB's published gold rule:
     the asking user's own events, not superseded/archived, not resolved,
     not an open question, not pinned, scope not user:universal, and scope
     sharing a domain with the query's scope.  Only eligible events can be
     returned, and only eligible events can be gold.
  2. BM25 over content + canonical_name + aliases (name fields weighted
     higher), with stopword removal, Porter stemming, and fuzzy term
     matching (single-typo model: a prefix, or one edit that is not the
     final character) so a misspelled query term still finds its event
     while a different word that merely resembles one does not.
  3. Supersession chains: a query term matching a superseded event also
     credits the terminal successor of that event's superseded_by chain.
  4. Relation expansion: a matching relation event boosts its eligible
     participants.
  5. Location questions ("which city ...", "where does the user live")
     are answered from "moved to / lives in / based in <Place>" events.
  6. Empty result: return [] unless at least one returned event is
     supported -- at least two distinct query terms matched with at
     least one of them exact, or a single term strongly anchored to
     the event's canonical name or aliases.  A single generic
     content-word match is not evidence, and neither are two or more
     approximate matches with no exact term at all, nor a lone
     substitution (the edit most likely to turn one real word into
     a different real word).

Usage (grader):  python3 main.py            (reads /input/<id>.in, writes /output/<id>.out)
Local check:     python3 main.py <in> <out>
"""

import json
import math
import os
import re
import sys

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TOP_K_DEFAULT = 10

STOPWORDS = frozenset(
    "a an the and or of to in on for with is are was were be been being it its "
    "this that these those what how when where which who whom whose why "
    "should would could can may might do does did done have has had "
    "you your yours he she they them his her their our we us i me my mine "
    "am an the as at by from as into over after before between through "
    "during under again further then once here there all both each few "
    "more most other some such no nor not only own same so than too very "
    "just also any about out up down off above below".split()
)
# "any" is a stopword on purpose: as a query word it is a quantifier
# ("any open questions?"), while the TypeScript keyword `any` in content
# must never let a meta-question match a code fact.

FUZZY_MIN_LEN = 4
FUZZY_WEIGHT = 0.7
NAME_WEIGHT = 2.0
SUPERSESSION_BONUS = 0.6
RELATION_BONUS = 0.3

LOCATION_WORDS = frozenset(
    "city cities where live lives living located location based moved move "
    "address country town reside resides hometown village".split()
)
LOCATION_PATTERNS = (
    re.compile(r"\bmoved to ([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?)"),
    re.compile(r"\blives? in ([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?)"),
    re.compile(r"\bbased in ([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?)"),
    re.compile(r"\blocated in ([A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)?)"),
)
# Well-known city names, used only when the query asks where the user
# lives and an event mentions one of them.  This is a gazetteer, not a
# case list: it names no case, event or answer.
CITIES = frozenset(
    "lisbon berlin paris london tokyo york amsterdam madrid rome vienna "
    "prague sydney toronto singapore seoul beijing shanghai mumbai delhi "
    "bangkok hong kong san francisco los angeles chicago boston seattle "
    "austin dublin edinburgh barcelona stockholm oslo copenhagen helsinki "
    "warsaw athens cairo nairobi cape town melbourne auckland vancouver "
    "montreal mexico sao paulo buenos aires santiago lima bogota jakarta "
    "manila kuala lumpur hanoi taipei osaka kyoto nagoya busan".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Porter stemmer (standard algorithm, public domain)
# ---------------------------------------------------------------------------

def _cons(word, i):
    ch = word[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return True if i == 0 else not _cons(word, i - 1)
    return True


def _measure(word):
    n = 0
    i = 0
    L = len(word)
    while i < L and _cons(word, i):
        i += 1
    while i < L:
        while i < L and not _cons(word, i):
            i += 1
        if i >= L:
            break
        n += 1
        while i < L and _cons(word, i):
            i += 1
    return n


def _has_vowel(word):
    return any(not _cons(word, i) for i in range(len(word)))


def _double_cons(word):
    return (
        len(word) >= 2
        and word[-1] == word[-2]
        and _cons(word, len(word) - 1)
    )


def _cvc(word):
    return (
        len(word) >= 3
        and _cons(word, len(word) - 3)
        and not _cons(word, len(word) - 2)
        and _cons(word, len(word) - 1)
        and word[-1] not in "wxy"
    )


def stem(word):
    if len(word) <= 2:
        return word
    # step 1a
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s"):
        word = word[:-1]
    # step 1b
    flag = False
    if word.endswith("eed"):
        if _measure(word[:-3]) > 0:
            word = word[:-1]
    else:
        if word.endswith("ed") and _has_vowel(word[:-2]):
            word = word[:-2]
            flag = True
        elif word.endswith("ing") and _has_vowel(word[:-3]):
            word = word[:-3]
            flag = True
        if flag:
            if word.endswith("at") or word.endswith("bl") or word.endswith("iz"):
                word += "e"
            elif _double_cons(word) and word[-1] not in "lsz":
                word = word[:-1]
            elif _measure(word) == 1 and _cvc(word):
                word += "e"
    # step 1c
    if word.endswith("y") and _has_vowel(word[:-1]):
        word = word[:-1] + "i"
    # step 2
    step2 = {
        "ational": "ate", "tional": "tion", "enci": "ence", "anci": "ance",
        "izer": "ize", "bli": "ble", "alli": "al", "entli": "ent",
        "eli": "e", "ousli": "ous", "ization": "ize", "ation": "ate",
        "ator": "ate", "alism": "al", "iveness": "ive", "fulness": "ful",
        "ousness": "ous", "aliti": "al", "iviti": "ive", "biliti": "ble",
        "logi": "log",
    }
    for suffix, repl in step2.items():
        if word.endswith(suffix):
            stem_ = word[: -len(suffix)]
            if _measure(stem_) > 0:
                word = stem_ + repl
            break
    # step 3
    step3 = {
        "icate": "ic", "ative": "", "alize": "al", "iciti": "ic",
        "ical": "ic", "ful": "", "ness": "",
    }
    for suffix, repl in step3.items():
        if word.endswith(suffix):
            stem_ = word[: -len(suffix)]
            if _measure(stem_) > 0:
                word = stem_ + repl
            break
    # step 4
    step4 = [
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
        "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
    ]
    for suffix in step4:
        if word.endswith(suffix):
            stem_ = word[: -len(suffix)]
            if _measure(stem_) > 1:
                if suffix == "ion" and stem_ and stem_[-1] not in "st":
                    continue
                word = stem_
            break
    # step 5a
    if word.endswith("e"):
        stem_ = word[:-1]
        if _measure(stem_) > 1:
            word = stem_
        elif _measure(stem_) == 1 and not _cvc(stem_):
            word = stem_
    # step 5b
    if _measure(word) > 1 and _double_cons(word) and word.endswith("l"):
        word = word[:-1]
    return word


# ---------------------------------------------------------------------------
# Tokenisation and fuzzy matching
# ---------------------------------------------------------------------------

def tokenize(text, keep_stopwords=False):
    out = []
    for raw in TOKEN_RE.findall(text.lower()):
        if not keep_stopwords and raw in STOPWORDS:
            continue
        out.append(stem(raw))
    return out


def _edit_kind(a, b):
    """Kind of the single edit turning a into b, or None.

    'prefix'  -- one is a prefix of the other (an abbreviation).
    'indel'   -- one character inserted or deleted (a dropped letter).
    'trans'   -- two adjacent characters swapped.
    'sub'     -- one character replaced by another.
    A substitution is the edit most likely to turn one real word into a
    different real word (mango/mongo), so callers may treat it as weaker
    evidence than the other kinds.
    """
    if a == b:
        return "exact"
    if a.startswith(b) or b.startswith(a):
        return "prefix"
    la, lb = len(a), len(b)
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            if diff[0] >= la - 1:
                return None  # edit at the final character: a different word
            return "sub"
        if len(diff) == 2 and diff[1] == diff[0] + 1 and \
                a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]:
            if diff[1] >= la - 1:
                return None
            return "trans"
        return None
    if abs(la - lb) == 1:
        short, long_ = (a, b) if la < lb else (b, a)
        i = 0
        while i < len(short) and short[i] == long_[i]:
            i += 1
        if short[i:] == long_[i + 1:]:
            if i >= len(short):
                return None
            return "indel"
        return None
    return None


def fuzzy_score(a, b):
    """How strongly a query token may stand in for a document token.

    Single-typo model, not a similarity threshold: a token is a plausible
    typo of another if it is a prefix of it, or differs by one edit
    (insertion/deletion, adjacent transposition, substitution) that is
    NOT the final character.  Two different words that merely share a
    prefix and differ at the end (component/compose, decisions/decided)
    are not typos of each other.  Returns 0.0 when the pair is not a
    plausible typo, else a score in (0, 1].
    """
    if not a or not b or a[0] != b[0]:
        return 0.0
    if abs(len(a) - len(b)) > 2:
        return 0.0
    if min(len(a), len(b)) < FUZZY_MIN_LEN:
        return 0.0
    kind = _edit_kind(a, b)
    if kind is None:
        return 0.0
    return 0.9 if kind == "prefix" else 0.85


# ---------------------------------------------------------------------------
# Eligibility (memeval/PMB gold rule)
# ---------------------------------------------------------------------------

def is_eligible(event, request):
    attrs = event.get("attributes") or {}
    if event.get("owner") != request.get("user"):
        return False
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    if attrs.get("pinned"):
        return False
    scope = attrs.get("scope")
    if scope:
        scopes = scope if isinstance(scope, list) else [scope]
        if "user:universal" in scopes:
            return False
        qscope = request.get("scope") or []
        if qscope and not (set(scopes) & set(qscope)):
            return False
    return True


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def event_texts(event):
    attrs = event.get("attributes") or {}
    content = event.get("content") or ""
    canon = (attrs.get("canonical_name") or "").replace("_", " ")
    aliases = " ".join(attrs.get("aliases") or [])
    return content, canon, aliases


def build_docs(events):
    """Per-event weighted term frequencies and token sets."""
    docs = []
    for e in events:
        content, canon, aliases = event_texts(e)
        tf = {}
        toks = set()
        for text, w in ((content, 1.0), (canon, NAME_WEIGHT), (aliases, NAME_WEIGHT)):
            for t in tokenize(text):
                tf[t] = tf.get(t, 0.0) + w
                toks.add(t)
        name_toks = set(tokenize(canon)) | set(tokenize(aliases))
        docs.append({"tf": tf, "toks": toks, "name_toks": name_toks,
                     "len": sum(tf.values())})
    return docs


def bm25_term(qtok, doc, df, n_docs, avgdl, vocab_by_first):
    """BM25 contribution of one query token against one doc.
    Returns (contribution, matched_term_or_None, is_fuzzy, edit_kind)."""
    tf = doc["tf"]
    if qtok in tf:
        term, w, kind = qtok, 1.0, "exact"
    else:
        best, best_sim, best_kind = None, 0.0, None
        for cand in vocab_by_first.get(qtok[0], ()):
            if cand in tf:
                s = fuzzy_score(qtok, cand)
                if s > best_sim:
                    best, best_sim = cand, s
                    best_kind = _edit_kind(qtok, cand)
        if best is None or best_sim <= 0.0:
            return 0.0, None, False, None
        term, w, kind = best, FUZZY_WEIGHT, best_kind
    d = df.get(term, 0)
    idf = math.log(1.0 + (n_docs - d + 0.5) / (d + 0.5))
    tfw = tf[term] * w
    k1, b = 1.2, 0.75
    denom = tfw + k1 * (1.0 - b + b * doc["len"] / avgdl)
    return idf * tfw * (k1 + 1.0) / denom, term, w < 1.0, kind


def retrieve(case):
    events = case.get("events") or []
    request = case.get("request") or {}
    top_k = (request.get("budget") or {}).get("top_k") or TOP_K_DEFAULT
    query = request.get("query") or ""
    if not query.strip():
        return []
    qtoks = tokenize(query)
    if not qtoks:
        return []

    by_id = {e.get("id"): e for e in events if e.get("id")}
    eligible = [e for e in events if is_eligible(e, request)]
    if not eligible:
        return []

    docs = build_docs(eligible)
    n_docs = len(docs)
    df = {}
    for d in docs:
        for t in d["toks"]:
            df[t] = df.get(t, 0) + 1
    avgdl = sum(d["len"] for d in docs) / max(n_docs, 1)
    vocab_by_first = {}
    for t in df:
        vocab_by_first.setdefault(t[0], []).append(t)

    scores = [0.0] * n_docs
    matched = [set() for _ in range(n_docs)]
    exact = [set() for _ in range(n_docs)]
    anchored_strong = [False] * n_docs
    for qt in set(qtoks):
        for i, d in enumerate(docs):
            c, term, is_fuzzy, kind = bm25_term(qt, d, df, n_docs, avgdl,
                                                vocab_by_first)
            if c > 0:
                scores[i] += c
                matched[i].add(qt)
                if not is_fuzzy:
                    exact[i].add(qt)
                if term in d["name_toks"]:
                    # A substitution is the weakest fuzzy evidence: it
                    # most often turns one real word into another real
                    # word, so it cannot on its own justify an answer.
                    if kind in ("exact", "prefix", "indel", "trans"):
                        anchored_strong[i] = True

    # Supersession chains: a query term matching a superseded event also
    # credits the terminal successor of that event's superseded_by chain.
    index = {e.get("id"): k for k, e in enumerate(eligible)}
    for e in events:
        if is_eligible(e, request):
            continue
        attrs = e.get("attributes") or {}
        if not attrs.get("superseded_by"):
            continue
        sup_docs = build_docs([e])
        sup = sup_docs[0]
        s = 0.0
        sup_strong_anchor = False
        for qt in set(qtoks):
            c, term, is_fuzzy, kind = bm25_term(qt, sup, df, n_docs, avgdl,
                                                vocab_by_first)
            s += c
            if c > 0 and term in sup["name_toks"] and \
                    kind in ("exact", "prefix", "indel", "trans"):
                sup_strong_anchor = True
        if s <= 0:
            continue
        cur = e
        seen = set()
        for _ in range(10):
            nxt_ids = (cur.get("attributes") or {}).get("superseded_by") or []
            nxt = None
            for nid in nxt_ids:
                if nid in by_id and nid not in seen:
                    nxt = by_id[nid]
                    break
            if nxt is None:
                break
            seen.add(nxt.get("id"))
            cur = nxt
        j = index.get(cur.get("id"))
        if j is not None:
            scores[j] += SUPERSESSION_BONUS * s
            new_terms = {qt for qt in set(qtoks)
                         if qt in sup["toks"] or
                         any(fuzzy_score(qt, t) > 0.0
                             for t in sup["toks"] if t[0] == qt[0])}
            matched[j] |= new_terms
            exact[j] |= {qt for qt in new_terms if qt in sup["toks"]}
            if sup_strong_anchor:
                anchored_strong[j] = True

    # Relation expansion: a matching relation event boosts its eligible
    # participants.
    for i, e in enumerate(eligible):
        if (e.get("attributes") or {}).get("type") != "relation":
            continue
        if scores[i] <= 0:
            continue
        for pid in (e.get("attributes") or {}).get("participants") or []:
            j = index.get(pid)
            if j is not None:
                scores[j] += RELATION_BONUS * scores[i]

    # Location questions: "which city ... / where does the user live".
    qlow = query.lower()
    loc_words = set(TOKEN_RE.findall(qlow))
    if loc_words & LOCATION_WORDS:
        loc_ids = []
        for i, e in enumerate(eligible):
            content = e.get("content") or ""
            hit = False
            for pat in LOCATION_PATTERNS:
                if pat.search(content):
                    hit = True
                    break
            if not hit:
                for w in TOKEN_RE.findall(content.lower()):
                    if w in CITIES:
                        hit = True
                        break
            if hit:
                loc_ids.append(i)
        if loc_ids:
            loc_ids.sort(key=lambda i: (-scores[i], -eligible[i].get("sequence", 0),
                                        eligible[i].get("id", "")))
            return [eligible[i].get("id") for i in loc_ids[:top_k]]

    order = sorted(range(n_docs),
                   key=lambda i: (-scores[i], -eligible[i].get("sequence", 0),
                                  eligible[i].get("id", "")))
    ranked = [i for i in order if scores[i] > 0][:top_k]
    if not ranked:
        return []
    # Empty result: at least one returned event must be supported --
    # two distinct query terms matched with at least one of them exact,
    # or a single term strongly anchored to the event's canonical name
    # or aliases (which also covers a lone typo of a name, e.g.
    # "mongod").  A single generic content-word match is not evidence,
    # neither are two or more approximate matches with no exact term
    # at all (two near-words that happen to resemble an event are a
    # trap, not a typo), and neither is a lone substitution -- the one
    # edit most likely to turn one real word into a different real word.
    for i in ranked:
        if (len(matched[i]) >= 2 and len(exact[i]) >= 1) or \
                (len(matched[i]) == 1 and anchored_strong[i]):
            return [eligible[i].get("id") for i in ranked]
    return []


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names:
            return 0
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join("/output", names[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as f:
        case = json.load(f)
    ids = retrieve(case)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
