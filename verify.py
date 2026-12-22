"""Check publication claims against the fictional catalog only."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def normalize(text):
    return " ".join(text.casefold().split())


def load_catalog():
    return {
        normalize(paper["title"]): paper
        for paper in json.loads((DATA / "papers.json").read_text(encoding="utf-8"))
    }


def verify_claim(applicant_name, claim, catalog=None):
    if catalog is None:
        catalog = load_catalog()
    paper = catalog.get(normalize(claim["title"]))
    position = None
    if paper is None:
        verdict = "not_found"
    else:
        position = next((i for i, author in enumerate(paper["authors"], 1)
                         if normalize(author) == normalize(applicant_name)), None)
        if position is None:
            verdict = "mismatch:author"
        elif position != claim["claimed_author_position"]:
            verdict = "mismatch:author_position"
        elif normalize(paper["venue"]) != normalize(claim["venue"]):
            verdict = "mismatch:venue"
        elif paper["year"] != claim["year"]:
            verdict = "mismatch:year"
        else:
            verdict = "verified"
    return {
        "verdict": verdict,
        "status": "ok" if verdict == "verified" else "needs review",
        "evidence": {"catalog_record": paper, "author_position": position},
    }


def verify_applicant(applicant, catalog=None):
    rows = [
        {"applicant_id": applicant["id"], "claim": claim,
         **verify_claim(applicant["name"], claim, catalog)}
        for claim in applicant["publication_claims"]
    ]
    return {"results": rows, "review_queue": [row for row in rows if row["verdict"] != "verified"]}


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    catalog = load_catalog()
    print(json.dumps([verify_applicant(app, catalog) for app in load_jsonl(DATA / "applicants.jsonl")], indent=2))
