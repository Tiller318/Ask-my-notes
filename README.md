# Local RAG Demo

A small retrieval-augmented generation (RAG) pipeline that runs entirely on a laptop using [Ollama](https://ollama.com). It answers questions about a text file by retrieving the most relevant passages and giving them to a local LLM. It uses only the Python standard library.

## How it works

1. **Prepare:** `notes.txt` is split into chunks (one per paragraph), and each chunk is turned into an embedding with `nomic-embed-text`.
2. **Retrieve:** the question is embedded the same way, and the 2 chunks with the highest cosine similarity are selected.
3. **Generate:** those chunks are placed in a prompt, and `llama3.2:3b` is told to answer only from that context, or say it doesn't know.

The sample data (`notes.txt`) is a made-up cafe so the model can't already know the answers. That makes it easy to tell retrieval from memorized knowledge.

## Setup

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
python rag.py
```

Requires Ollama running locally and Python 3. No packages to install.

## Evaluation

`python eval.py` runs a few questions with known answers and reports two scores separately:

- **Retrieval:** did the right chunk come back?
- **Answer:** did the model's reply contain the expected fact (or refuse, for a question the notes can't answer)?

Scoring them separately shows whether a failure came from search or from the model.

## Limitations

- Chunks are whole paragraphs, so very long paragraphs would need smarter splitting.
- Embeddings are kept in memory and recomputed on each start. A vector database (Chroma, pgvector) would be the next step for larger documents.
- A 3B model on CPU is slow and occasionally gets things wrong. The eval uses simple keyword matching, which is fast but approximate.

## Ideas to extend

- Swap in real documents and chunk by size with overlap
- Compare answers with a hosted model through an API (latency, cost, quality)
- Add a similarity threshold so low-scoring retrievals trigger "I don't know"
