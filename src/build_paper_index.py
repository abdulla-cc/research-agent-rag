"""Write data/papers.json: the paper details the API and frontend show.

data/raw is git-ignored and too big to ship, so this keeps only title, authors
and year. Run it after fetch_papers.py: python src/build_paper_index.py"""

import glob
import json
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    papers = []
    for path in sorted(glob.glob(os.path.join(_ROOT, "data", "raw", "*.json"))):
        with open(path, encoding="utf-8") as f:
            paper = json.load(f)
        papers.append({
            "id": paper["id"],
            "title": " ".join(paper["title"].split()),
            "authors": paper["authors"],
            "year": int(paper["published"][:4]),
        })
    with open(os.path.join(_ROOT, "data", "papers.json"), "w", encoding="utf-8") as f:
        json.dump(papers, f, indent=1, ensure_ascii=False)
    print(f"Wrote {len(papers)} papers.")


if __name__ == "__main__":
    main()
