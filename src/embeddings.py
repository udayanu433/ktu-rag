import torch

from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL


device = "cuda" if torch.cuda.is_available() else "cpu"

model = SentenceTransformer(
    EMBEDDING_MODEL,
    device=device
)


def generate_embeddings(texts):

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return vectors


def generate_query_embedding(query):

    query = (
        "Represent this sentence for searching "
        "relevant passages: " + query
    )

    vector = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return vector