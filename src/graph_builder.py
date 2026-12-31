import logging

from .graph_extractor import extract_graph_data
from .graph_store import store_chunk_graph

logger = logging.getLogger(__name__)

# Chunk fields that help the extractor place modules and prerequisites.
METADATA_FIELDS = ("course_code", "course_name", "scheme", "branch", "semester")


def build_graph_for_chunk(chunk):
    """
    Build graph data for one already-indexed document chunk.

    Expected chunk format:
    {
        "chunk_id": "...",
        "text": "...",
        "source": "...",
        "page": 1,

        # optional (top level, or inside "metadata")
        "course_code": "CST201",
        "course_name": "Data Structures",
        "scheme": "2019",
        "branch": "CSE",
        "semester": 3
    }
    """

    chunk_id = chunk["chunk_id"]
    text = chunk["text"]

    merged = {**(chunk.get("metadata") or {}), **chunk}
    metadata = {f: merged[f] for f in METADATA_FIELDS if merged.get(f)}

    # Step 1: Extract entities and relationships.
    graph_data = extract_graph_data(text, metadata)

    # Step 2: Store extracted information in Neo4j.
    store_chunk_graph(
        chunk_id=chunk_id,
        text=text,
        source=chunk["source"],
        page=chunk["page"],
        entities=graph_data["entities"],
        relationships=graph_data["relationships"]
    )

    return {
        "chunk_id": chunk_id,
        "entities_found": len(graph_data["entities"]),
        "relationships_found": len(graph_data["relationships"])
    }


def build_graph_for_chunks(chunks):
    """Process many chunks. One failed chunk does not stop the rest."""

    results, failed = [], []

    for chunk in chunks:
        try:
            results.append(build_graph_for_chunk(chunk))
        except Exception as error:
            chunk_id = chunk.get("chunk_id")
            logger.exception("Graph build failed for chunk %s", chunk_id)
            failed.append({"chunk_id": chunk_id, "error": str(error)})

    return {"processed": results, "failed": failed}