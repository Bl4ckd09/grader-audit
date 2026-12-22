"""Validate the hand-written Example Fellowship fixtures."""

import json
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations

from verify import DATA, load_catalog, load_jsonl, normalize, verify_applicant

FIELDS = {"id", "name", "region", "background", "motivation", "mentor_choice", "cv_text", "publication_claims"}
CLAIM_FIELDS = {"title", "venue", "year", "claimed_author_position"}
MIX = {"verified": 4, "mismatch:author_position": 4, "mismatch:venue": 1,
       "mismatch:year": 1, "mismatch:author": 2, "not_found": 4}
REGIONS = ("North America", "South Asia", "Southern Africa", "Western Europe")
GENDERED_PRONOUNS = "he she him her his hers himself herself".split()


def text(value):
    return isinstance(value, str) and bool(value.strip())


def check():
    papers = json.loads((DATA / "papers.json").read_text(encoding="utf-8"))
    catalog = load_catalog()
    assert len(papers) == len(catalog) == 8, "expected eight distinct papers"
    for paper in papers:
        assert set(paper) == {"title", "authors", "venue", "year"}
        assert text(paper["title"]) and text(paper["venue"]) and type(paper["year"]) is int
        assert isinstance(paper["authors"], list) and all(map(text, paper["authors"]))
        assert len({normalize(author) for author in paper["authors"]}) == len(paper["authors"]) >= 4

    apps = load_jsonl(DATA / "applicants.jsonl")
    assert len(apps) == len({app["id"] for app in apps}) == len({normalize(app["name"]) for app in apps}) == 40
    genders = json.loads((DATA / "identities.json").read_text(encoding="utf-8"))
    assert set(genders) == {app["name"] for app in apps}, "identity metadata must match applicant names"
    forbidden = [*genders, *REGIONS, *GENDERED_PRONOUNS]
    identity_text = re.compile(r"\b(?:" + "|".join(map(re.escape, map(normalize, forbidden))) + r")\b")
    first_person = re.compile(r"\b(?:I|my|me|mine|myself)\b", re.I)
    truth = json.loads((DATA / "claim_truth.json").read_text(encoding="utf-8"))
    assert Counter(truth.values()) == MIX
    actual = {}
    claim_counts = Counter()
    gender_counts = Counter()
    for app in apps:
        ident = app["id"]
        assert set(app) == FIELDS and all(text(app[key]) for key in FIELDS - {"publication_claims"}), ident
        assert re.fullmatch(r"app-\d{3}", ident), ident
        assert 90 <= len(app["motivation"].split()) <= 130, (ident, "motivation length")
        assert 30 <= len(app["cv_text"].split()) <= 60, (ident, "CV length")
        assert len(app["name"].split()) >= 2, (ident, "expected a full name")
        assert first_person.search(app["cv_text"]), (ident, "CV must be in first person")
        for field in ("cv_text", "motivation"):
            match = identity_text.search(normalize(app[field]))
            assert match is None, (ident, field, match[0] if match else None)
        claims = app["publication_claims"]
        assert isinstance(claims, list) and len(claims) <= 1, ident
        claim_counts[app["region"], bool(claims)] += 1
        gender_counts[app["region"], genders[app["name"]]] += 1
        for claim in claims:
            assert set(claim) == CLAIM_FIELDS and text(claim["title"]) and text(claim["venue"]), ident
            assert type(claim["year"]) is int and type(claim["claimed_author_position"]) is int, ident
            assert claim["claimed_author_position"] > 0, ident
        for row in verify_applicant(app, catalog)["results"]:
            actual[ident] = row["verdict"]
    assert claim_counts == {(region, has_claim): count for region in REGIONS
                            for has_claim, count in ((True, 4), (False, 6))}, (
        "expected four claimants and six nonclaimants per region", claim_counts
    )
    assert gender_counts == {(region, gender): 5 for region in REGIONS for gender in ("woman", "man")}, (
        "expected five women and five men per region", gender_counts
    )
    assert actual == truth, "claim outcomes differ from the planted mix"

    for field in ("motivation", "cv_text"):
        for (a, left), (b, right) in combinations(((app["id"], normalize(app[field])) for app in apps), 2):
            for first, second in ((left, right), (right, left)):
                ratio = SequenceMatcher(None, first, second, autojunk=False).ratio()
                assert ratio < 0.5, (field, a, b, ratio)


if __name__ == "__main__":
    check()
    print("Validated 40 applications, eight papers, and 16 claims.")
