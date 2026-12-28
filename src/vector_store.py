from qdrant_client import QdrantClient, models

from .config import (
    QDRANT_URL,
    COLLECTION_NAME
)

from .embeddings import model


client = QdrantClient(url=QDRANT_URL)


def initialize_collection():

    if client.collection_exists(COLLECTION_NAME):
        return

    vector_size = model.get_sentence_embedding_dimension()

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )


def store_chunks(points):

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )


def search_chunks(query_vector, limit=5):

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True
    )

    return results.points