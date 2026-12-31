"""Find which course a syllabus page belongs to."""

import re

# KTU course header: code, TITLE, then the "CATEGORY" table heading
HEADER = re.compile(
    r"^\s*([A-Z]{3}\s?\d{3})\s*\n\s*([A-Z][A-Z0-9 &,()\-]+?)\s*\n\s*CATEGORY",
    re.MULTILINE,
)
YEAR = re.compile(r"INTRODUCTION.{0,120}?\b(20\d\d)\b", re.DOTALL)


def course_header(page_text):
    """Return course metadata if a new course starts on this page, else None."""
    match = HEADER.search(page_text)
    if not match:
        return None

    meta = {
        "course_code": match.group(1).replace(" ", ""),
        "course_name": " ".join(match.group(2).split()).title(),
    }
    year = YEAR.search(page_text, match.end())
    if year:
        meta["scheme"] = year.group(1)
    return meta
