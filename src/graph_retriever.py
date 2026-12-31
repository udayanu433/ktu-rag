"""Graph side of the hybrid search: question -> entities -> facts + chunks."""

import re

from . import graph_store

MAX_FACTS = 40
MODULE_ASKED = re.compile(r"\bmodule\s*[-–]?\s*([1-6])\b", re.IGNORECASE)


def _words(text):
    """Lowercase words with a space at each end, for whole-word matching."""
    return " " + " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower())) + " "


def link_entities(question, entities):
    """Return the keys of the graph entities that the question talks about."""
    q = _words(question)
    squashed = question.upper().replace(" ", "")
    keys, courses = [], set()

    for e in entities:
        if e["type"] == "MODULE":
            continue
        if e["type"] == "COURSE" and e["code"]:
            name_hit = len(e["name"]) > 3 and _words(e["name"]) in q
            if e["code"] in squashed or name_hit:
                keys.append(e["key"])
                courses.add(e["code"])
            continue
        if len(e["name"]) > 2 and _words(e["name"]) in q:
            keys.append(e["key"])

    asked = MODULE_ASKED.search(question)
    if asked and courses:
        modules = [
            e["key"] for e in entities
            if e["type"] == "MODULE"
            and e["course_code"] in courses
            and e["number"] == asked.group(1)
        ]
        if modules:
            return modules  # narrow the search to that module

    return keys


def graph_search(question, limit=10):
    """Return (facts, chunk_ids), best chunk first."""
    entities = graph_store.list_entities()
    keys = link_entities(question, entities)
    if not keys:
        return [], []

    # A course question also needs what is inside its modules
    if not MODULE_ASKED.search(question):
        courses = [k for k in keys if k.startswith("COURSE:")]
        if courses:
            keys = keys + graph_store.get_module_keys(courses)

    facts, seen, votes = [], set(), {}
    for fact in graph_store.get_facts(keys):
        votes[fact["chunk_id"]] = votes.get(fact["chunk_id"], 0) + 1
        triple = (fact["source_key"], fact["relation"], fact["target_key"])
        if triple not in seen:
            seen.add(triple)
            facts.append(fact)

    # Credits are stored on the course node, not as a relationship
    for e in entities:
        if e["key"] in keys and e.get("credits"):
            mentioned = graph_store.get_mention_chunk_ids([e["key"]], 1)
            if mentioned:
                facts.insert(0, {
                    "source": e["name"], "relation": "HAS_CREDITS",
                    "target": e["credits"], "chunk_id": mentioned[0],
                })

    chunk_ids = sorted(votes, key=votes.get, reverse=True)
    for chunk_id in graph_store.get_mention_chunk_ids(keys):
        if chunk_id not in chunk_ids:
            chunk_ids.append(chunk_id)

    return facts[:MAX_FACTS], chunk_ids[:limit]
