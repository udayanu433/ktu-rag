"""Extract a KTU knowledge graph (entities + relationships) from one chunk."""

import json
import re

from google import genai
from google.genai import types

from .config import GEMINI_API_KEY, GEMINI_MODEL

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is not set.")

client = genai.Client(api_key=GEMINI_API_KEY)


# ---------------------------------------------------------------- ontology

ALLOWED_ENTITY_TYPES = {
    "SCHEME",          # 2019 Scheme, 2024 Scheme
    "PROGRAM",         # B.Tech, M.Tech, MCA
    "BRANCH",          # Computer Science and Engineering
    "SEMESTER",        # S1 ... S8
    "COURSE",          # CST201 Data Structures
    "MODULE",          # Module 1 ... of one course
    "TOPIC",           # Stacks, Deadlock, Normalization
    "COURSE_OUTCOME",  # CO1, CO2
    "TEXTBOOK",
    "REGULATION",      # B.Tech Regulations
    "RULE",            # attendance, CGPA, registration, credit rules
    "NOTICE",          # notification, circular, university order
    "EXAM",
    "DATE",
}

_SCOPED = {"PROGRAM", "BRANCH", "SEMESTER", "COURSE", "EXAM"}
_DOCUMENTS = {"REGULATION", "NOTICE"}

# relation -> (allowed source types, allowed target types)
RELATION_SCHEMA = {
    "HAS_PREREQUISITE":   ({"COURSE"}, {"COURSE"}),
    "HAS_MODULE":         ({"COURSE"}, {"MODULE"}),
    "COVERS":             ({"MODULE", "COURSE"}, {"TOPIC"}),
    "HAS_COURSE_OUTCOME": ({"COURSE"}, {"COURSE_OUTCOME"}),
    "USES_TEXTBOOK":      ({"COURSE"}, {"TEXTBOOK"}),
    "OFFERED_IN":         ({"COURSE"}, {"SEMESTER"}),
    "FOR_BRANCH":         ({"COURSE"}, {"BRANCH"}),
    "UNDER_SCHEME":       ({"COURSE"} | _DOCUMENTS, {"SCHEME"}),
    "HAS_RULE":           (_DOCUMENTS, {"RULE"}),
    "APPLIES_TO":         (_DOCUMENTS | {"RULE"}, _SCOPED | {"SCHEME"}),
    "AMENDS":             (_DOCUMENTS, _DOCUMENTS),
    "SUPERSEDES":         (_DOCUMENTS, _DOCUMENTS),
    "SCHEDULES":          ({"NOTICE"}, {"EXAM"}),
    "HAS_DATE":           ({"NOTICE", "EXAM"}, {"DATE"}),
}

ALLOWED_RELATIONS = set(RELATION_SCHEMA)


def _string(enum=None):
    return {"type": "STRING", "enum": sorted(enum)} if enum else {"type": "STRING"}


EXTRACTION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "entities": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": _string(),
                    "name": _string(),
                    "type": _string(ALLOWED_ENTITY_TYPES),
                    "course_code": _string(),
                    "credits": _string(),
                    "number": _string(),
                },
                "required": ["id", "name", "type"],
            },
        },
        "relationships": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "source_id": _string(),
                    "relation": _string(ALLOWED_RELATIONS),
                    "target_id": _string(),
                    "evidence": _string(),
                },
                "required": ["source_id", "relation", "target_id", "evidence"],
            },
        },
    },
    "required": ["entities", "relationships"],
}


# ---------------------------------------------------------------- helpers

COURSE_CODE = re.compile(r"\b[A-Z]{3}\s?\d{3}\b|\b[A-Z]{5}\d{3}\b")
_ROMAN = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5", "VI": "6"}


def _clean(text):
    """Collapse the line breaks and extra spaces that PDF extraction leaves."""
    return " ".join(str(text or "").split())


def _code(text):
    match = COURSE_CODE.search(str(text or "").upper())
    return match.group().replace(" ", "") if match else ""


def _module_number(text):
    match = re.search(r"\b(\d{1,2}|VI|IV|V|III|II|I)\b", str(text or "").upper())
    return _ROMAN.get(match.group(1), match.group(1)) if match else ""


def _semester(text):
    match = re.search(r"[1-8]", str(text or ""))
    return f"S{match.group()}" if match else _clean(text)


def _scheme(text):
    """Make "2019 Scheme" and "2019" the same scheme."""
    match = re.search(r"20\d\d", str(text or ""))
    return match.group() if match else _clean(text)


def _make_entity(raw, meta):
    """Return a normalised entity with a stable key, or None if unusable."""
    name = _clean(raw.get("name"))
    etype = str(raw.get("type", "")).upper()
    if not name or etype not in ALLOWED_ENTITY_TYPES:
        return None

    props = {}
    meta_code = _code(meta.get("course_code"))
    meta_course = _clean(meta.get("course_name"))
    scheme = _scheme(meta.get("scheme"))
    key = f"{etype}:{name.casefold()}"

    if etype == "COURSE":
        code = _code(raw.get("course_code")) or _code(name)
        if not code and name.casefold() == meta_course.casefold():
            code = meta_code
        if code:
            key = f"COURSE:{code}"
            props["code"] = code
            title = COURSE_CODE.sub("", name).strip(" -:")
            name = title or (meta_course if code == meta_code else "") or code
        if raw.get("credits"):
            props["credits"] = _clean(raw["credits"])

    elif etype in {"MODULE", "COURSE_OUTCOME"}:
        # "Module 1" exists in every course, so the course must be part of the key.
        course = _code(raw.get("course_code")) or meta_code
        number = _clean(raw.get("number")) or name
        number = (_module_number(number) if etype == "MODULE"
                  else "".join(re.findall(r"\d+", number)[:1]))
        if not course or not number:
            return None
        label = f"Module {number}" if etype == "MODULE" else f"CO{number}"
        props = {"course_code": course, "number": number}
        if etype == "MODULE" and name.casefold() != label.casefold():
            props["title"] = name
        name = f"{course} {label}"
        key = f"{etype}:{scheme}:{course}:{number}"

    elif etype == "SCHEME":
        name = _scheme(name)
        key = f"SCHEME:{name}"

    elif etype == "SEMESTER":
        name = _semester(name)
        key = f"SEMESTER:{name}"

    return {"key": key, "name": name, "type": etype, "properties": props}


def _build_prompt(chunk_text, meta):
    relations = "\n".join(
        f"- {rel}: {'/'.join(sorted(src))} -> {'/'.join(sorted(dst))}"
        for rel, (src, dst) in RELATION_SCHEMA.items()
    )
    return f"""Extract a knowledge graph from a chunk of an official KTU
(APJ Abdul Kalam Technological University) document.

Entity types: {", ".join(sorted(ALLOWED_ENTITY_TYPES))}

Relationships (source type -> target type):
{relations}

Rules:
1. Extract only facts stated in TEXT. Never use outside knowledge.
2. DOCUMENT METADATA only tells you what the chunk belongs to. If TEXT lists
   modules or prerequisites without naming the course, use the metadata course.
3. Give every entity a short unique id (e1, e2, ...) and link by id.
4. For COURSE, fill course_code and credits when known. For MODULE and
   COURSE_OUTCOME, fill number and course_code.
5. "X HAS_PREREQUISITE Y" means Y must be studied before X.
   If the prerequisite is "Nil" or "None", create no relationship.
6. TOPIC names are the individual topics in a module, not whole paragraphs.
7. Use AMENDS or SUPERSEDES only when the text clearly says so.
8. evidence must be a short excerpt copied exactly from TEXT.
9. If there is nothing to extract, return empty arrays.

DOCUMENT METADATA:
{json.dumps(meta, ensure_ascii=False)}

TEXT:
{chunk_text}
"""


# ---------------------------------------------------------------- main

def extract_graph_data(chunk_text, metadata=None):
    """Extract entities and relationships from one chunk.

    metadata (optional): any of course_code, course_name, scheme, branch,
    semester, taken from the chunker.
    """
    meta = {k: v for k, v in (metadata or {}).items() if v}

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=_build_prompt(chunk_text, meta),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EXTRACTION_SCHEMA,
            temperature=0.0,
        ),
    )

    try:
        data = json.loads(response.text)
    except (TypeError, ValueError) as error:
        # Raise, so a failed chunk is not mistaken for an empty one.
        raise RuntimeError("Model did not return valid JSON.") from error

    entities = {}      # key -> entity
    relationships = {}  # (source_key, relation, target_key) -> relationship

    def add_entity(entity):
        if entity is None:
            return None
        saved = entities.setdefault(entity["key"], entity)
        saved["properties"].update(entity["properties"])
        return saved

    def add_relation(source, relation, target, evidence, origin):
        if not source or not target or source["key"] == target["key"]:
            return
        source_types, target_types = RELATION_SCHEMA[relation]
        if source["type"] not in source_types or target["type"] not in target_types:
            return
        relationships.setdefault(
            (source["key"], relation, target["key"]),
            {
                "source": source["name"],
                "source_key": source["key"],
                "relation": relation,
                "target": target["name"],
                "target_key": target["key"],
                "evidence": evidence,
                "origin": origin,  # "text" or "metadata"
            },
        )

    by_id = {}
    for raw in data.get("entities", []):
        entity = add_entity(_make_entity(raw, meta))
        if entity:
            by_id[raw.get("id")] = entity

    text = _clean(chunk_text).casefold()
    for rel in data.get("relationships", []):
        relation = str(rel.get("relation", "")).upper()
        evidence = _clean(rel.get("evidence"))
        if relation not in RELATION_SCHEMA or not evidence:
            continue
        # Evidence must really occur in the chunk.
        if evidence.casefold() not in text:
            continue
        add_relation(by_id.get(rel.get("source_id")), relation,
                     by_id.get(rel.get("target_id")), evidence, "text")

    # Facts already known from the chunker do not depend on the model.
    if _code(meta.get("course_code")):
        course = add_entity(_make_entity({
            "type": "COURSE",
            "name": meta.get("course_name") or meta["course_code"],
            "course_code": meta["course_code"],
        }, meta))
        for field, etype, relation in (
            ("semester", "SEMESTER", "OFFERED_IN"),
            ("branch", "BRANCH", "FOR_BRANCH"),
            ("scheme", "SCHEME", "UNDER_SCHEME"),
        ):
            if meta.get(field):
                target = add_entity(
                    _make_entity({"type": etype, "name": str(meta[field])}, meta))
                add_relation(course, relation, target, "", "metadata")

    # Link every module and outcome to its course.
    for item in list(entities.values()):
        relation = {"MODULE": "HAS_MODULE",
                    "COURSE_OUTCOME": "HAS_COURSE_OUTCOME"}.get(item["type"])
        if relation:
            code = item["properties"]["course_code"]
            course = add_entity(_make_entity(
                {"type": "COURSE", "name": code, "course_code": code}, meta))
            add_relation(course, relation, item, "", "metadata")

    return {
        "entities": list(entities.values()),
        "relationships": list(relationships.values()),
    }