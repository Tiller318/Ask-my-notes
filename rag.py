"""Tiny local RAG pipeline: Ollama embeddings + Llama 3.2, standard library only."""
import json
import math
import urllib.request

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"
TOP_K = 2


def post(path, payload):
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def embed(texts):
    return post("/api/embed", {"model": EMBED_MODEL, "input": texts})["embeddings"]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def load_index(path="notes.txt"):
    """Prepare: split the notes into chunks (one per paragraph) and embed each."""
    text = open(path, encoding="utf-8").read()
    chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
    return chunks, embed(chunks)


def retrieve(question, chunks, vectors, k=TOP_K):
    """Retrieve: return the k (score, chunk) pairs closest in meaning to the question."""
    qv = embed([question])[0]
    scored = [(cosine(qv, v), c) for c, v in zip(chunks, vectors)]
    return sorted(scored, reverse=True)[:k]


def answer(question, chunks, vectors):
    """Generate: give the retrieved chunks to the model and ask it to answer from them."""
    hits = retrieve(question, chunks, vectors)
    context = "\n\n".join(chunk for _, chunk in hits)
    prompt = (
        "Answer the question using only the context below. "
        "If the answer isn't in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    reply = post(
        "/api/generate",
        {
            "model": CHAT_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},  # 0 = most predictable, good for testing
        },
    )["response"]
    return reply, hits


def main():
    chunks, vectors = load_index()
    print(f"Loaded {len(chunks)} chunks.")
    while True:
        q = input("\nAsk a question (or 'quit'): ")
        if q.lower() == "quit":
            break
        reply, hits = answer(q, chunks, vectors)
        print("\n" + reply)
        print("\nSources used:")
        for score, chunk in hits:
            print(f"  [{score:.2f}] {chunk[:70]}...")


if __name__ == "__main__":
    main()
