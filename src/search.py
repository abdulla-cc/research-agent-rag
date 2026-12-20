"""Look at raw search results from the terminal: python src/search.py your question

Shows the nearest passages with their distance, including the ones beyond the
relevance cutoff that the app would leave out.
"""

import sys

from rag import MAX_DISTANCE, search


def main():
    query = " ".join(sys.argv[1:])
    if not query:
        print("Usage: python src/search.py your question here")
        return
    for i, chunk in enumerate(search(query, k=5), 1):
        note = "" if chunk["distance"] <= MAX_DISTANCE else "  (too far, not used)"
        print(f"\n[{i}] distance {chunk['distance']:.3f}{note}\n{chunk['title'][:90]}\n{chunk['text'][:350]}...")


if __name__ == "__main__":
    main()
