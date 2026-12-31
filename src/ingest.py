import argparse
import time
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from qdrant_client.models import PointStruct

from .config import DOCUMENT_DIR, GRAPH_DELAY_SECONDS
from .pdf_loader import extract_pdf
from .chunker import chunk_text
from .metadata import course_header
from .embeddings import generate_embeddings
from .vector_store import initialize_collection, store_chunks


def load_chunks(file_path):
    """PDF -> chunk records. Vector and graph share the same chunk_id."""
    file_path = Path(file_path)
    source = file_path.name
    course = {}
    chunks = []

    for page_data in extract_pdf(file_path):
        # A course carries on over later pages until the next header
        course = course_header(page_data["text"]) or course
        page = page_data["page"]

        for index, text in enumerate(chunk_text(page_data["text"])):
            chunks.append({
                "chunk_id": str(uuid5(NAMESPACE_URL, f"{source}:{page}:{index}")),
                "text": text,
                "source": source,
                "page": page,
                "chunk_index": index,
                **course,
            })

    return chunks


def index_vectors(chunks):
    vectors = generate_embeddings([c["text"] for c in chunks])
    store_chunks([
        PointStruct(id=c["chunk_id"], vector=v.tolist(), payload=c)
        for c, v in zip(chunks, vectors)
    ])


def index_graph(chunks, rebuild=False):
    """One LLM call per chunk. Finished chunks are skipped on the next run."""
    # Imported here so --no-graph works without Neo4j
    from .graph_builder import build_graph_for_chunk
    from .graph_store import chunk_is_built

    failed = 0
    for number, chunk in enumerate(chunks, start=1):
        label = f"  [{number}/{len(chunks)}] page {chunk['page']}"

        if not rebuild and chunk_is_built(chunk["chunk_id"], chunk["text"]):
            print(f"{label}: already in graph")
            continue

        for attempt in range(3):
            try:
                result = build_graph_for_chunk(chunk)
                print(f"{label}: {result['entities_found']} entities, "
                      f"{result['relationships_found']} relationships")
                break
            except Exception as error:
                print(f"{label}: attempt {attempt + 1} failed: {error}")
                time.sleep(20 * (attempt + 1))  # usually a rate limit
        else:
            failed += 1

        time.sleep(GRAPH_DELAY_SECONDS)

    if failed:
        print(f"{failed} chunks failed. Run ingest again to retry them.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-graph", action="store_true", help="vectors only")
    parser.add_argument("--rebuild", action="store_true",
                        help="re-extract chunks already in the graph")
    args = parser.parse_args()

    pdf_files = sorted(DOCUMENT_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {DOCUMENT_DIR}")
        return

    initialize_collection()
    if not args.no_graph:
        from .graph_store import initialize_graph
        initialize_graph()

    for pdf_file in pdf_files:
        chunks = load_chunks(pdf_file)
        if not chunks:
            print(f"{pdf_file.name}: no text (scanned PDF?)")
            continue

        index_vectors(chunks)
        print(f"Indexed {len(chunks)} chunks from {pdf_file.name}")

        if not args.no_graph:
            index_graph(chunks, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
