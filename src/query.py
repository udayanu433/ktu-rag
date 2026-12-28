import ollama

from .config import TOP_K
from .config import LLM_MODEL

from .embeddings import generate_query_embedding
from .vector_store import search_chunks


def retrieve_context(question):

    query_vector = generate_query_embedding(question)

    results = search_chunks(
        query_vector,
        limit=TOP_K
    )

    retrieved_chunks = []

    for result in results:

        payload = result.payload

        retrieved_chunks.append({
            "text": payload["text"],
            "source": payload["source"],
            "page": payload["page"],
            "score": result.score
        })

    return retrieved_chunks




def generate_answer(question, context):

    context_text = ""

    for index, chunk in enumerate(context, start=1):

        context_text += (
            f"\n[Source {index}: {chunk['source']}, "
            f"Page {chunk['page']}]\n"
            f"{chunk['text']}\n"
        )

    system_prompt = """
    You are a KTU academic assistant.

    Answer questions using ONLY the provided context.

    Rules:
    1. Do not invent academic information.
    2. If the answer is not present in the context,
       explicitly say that you could not find it.
    3. Keep answers clear and structured.
    4. Refer to the provided source information.
    """

    user_prompt = f"""
    CONTEXT:
    {context_text}

    QUESTION:
    {question}

    Answer using the context above.
    """

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": 0.1
        }
    )

    return response.message.content


def ask_question(question):

    context = retrieve_context(question)

    if not context:
        return {
            "answer": "No relevant information found.",
            "sources": []
        }

    answer = generate_answer(
        question,
        context
    )

    sources = [
        {
            "document": chunk["source"],
            "page": chunk["page"],
            "score": round(chunk["score"], 4)
        }
        for chunk in context
    ]

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":

    while True:

        question = input("\nAsk KTU: ")

        if question.lower() in ["exit", "quit"]:
            break

        result = ask_question(question)

        print("\nANSWER:")
        print(result["answer"])

        print("\nSOURCES:")

        for source in result["sources"]:
            print(source)