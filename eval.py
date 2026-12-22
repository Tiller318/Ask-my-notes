"""Tiny eval: checks retrieval and answers against questions with known answers."""
from rag import answer, load_index

# (question, word that should appear in a retrieved chunk, acceptable words in the answer)
# For a question the notes can't answer, retrieval word is None and the answer should refuse.
REFUSALS = ["don't know", "do not know", "not mentioned", "not specified",
            "no information", "isn't", "not provided", "not stated"]

CASES = [
    ("What time does the cafe open on Saturday?", "9am", ["9"]),
    ("How much is the lavender honey latte?", "lavender", ["5.50"]),
    ("How much extra does almond milk cost?", "almond", ["75"]),
    ("How long is barista training for new hires?", "training", ["two", "2"]),
    ("When does the cafe close on Sunday?", "sunday", ["5"]),
    ("Who founded the cafe?", None, REFUSALS),
]


def main():
    chunks, vectors = load_index()
    retrieval_ok = answer_ok = 0
    for question, retrieval_word, expected in CASES:
        reply, hits = answer(question, chunks, vectors)
        found = retrieval_word is None or any(
            retrieval_word.lower() in chunk.lower() for _, chunk in hits
        )
        correct = any(word.lower() in reply.lower() for word in expected)
        retrieval_ok += found
        answer_ok += correct
        print(f"retrieval {'PASS' if found else 'FAIL'} | answer {'PASS' if correct else 'FAIL'} | {question}")
        if not correct:
            print(f"    model said: {reply.strip()[:150]}")
    n = len(CASES)
    print(f"\nRetrieval: {retrieval_ok}/{n}   Answers: {answer_ok}/{n}")


if __name__ == "__main__":
    main()
