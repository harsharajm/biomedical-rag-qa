"""Step 4 (online): ask one question from the command line.

Run:  python ask.py "Is the protein Papilin secreted?"
      python ask.py "Is the protein Papilin secreted?" --no-llm   (retrieval only, no API key needed)
"""
import sys

from rag import LLMUnavailable, generate_answer, load_retrievers

TOP_K = 5


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        return
    question = args[0]
    use_llm = "--no-llm" not in sys.argv

    retrievers, id_to_text = load_retrievers()
    ids = retrievers["hybrid"].search(question, k=TOP_K)
    passages = [(pid, id_to_text[pid]) for pid in ids]

    print(f"\nQuestion: {question}\n\nRetrieved passages:")
    for n, (pid, text) in enumerate(passages, start=1):
        print(f"  [{n}] PubMed {pid}: {text[:150]}...")

    if not use_llm:
        return
    try:
        print("\nAnswer:\n" + generate_answer(question, passages))
    except LLMUnavailable as e:
        print(f"\nNo answer generated: {e}")


if __name__ == "__main__":
    main()
