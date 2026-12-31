from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from qdrant_client.models import PointStruct

from .config import DOCUMENT_DIR
from .pdf_loader import extract_pdf
from .chunker import chunk_text
from .embeddings import generate_embeddings
from .vector_store import initialize_collection, store_chunks


def ingest_pdf(file_path):

    file_path = Path(file_path)

    source = file_path.name

    pages = extract_pdf(file_path)

    all_points = []

    for page_data in pages:

        page_text = page_data["text"]
        page_number = page_data["page"]

        chunks = chunk_text(page_text)

        vectors = generate_embeddings(chunks)

        for index, (chunk, vector) in enumerate(
            zip(chunks, vectors)
        ):

            point_id = str(uuid5(
                NAMESPACE_URL,
                f"{source}:{page_number}:{index}"
            ))

            point = PointStruct(
                id=point_id,
                vector=vector.tolist(),
                payload={
                    "chunk_id": point_id,
                    "text": chunk,
                    "source": source,
                    "page": page_number,
                    "chunk_index": index
                }
            )

            all_points.append(point)

    if all_points:
        store_chunks(all_points)

    print(f"Indexed {len(all_points)} chunks from {source}")


def main():

    initialize_collection()

    pdf_files = list(DOCUMENT_DIR.glob("*.pdf"))

    for pdf_file in pdf_files:
        ingest_pdf(pdf_file)


if __name__ == "__main__":
    main()