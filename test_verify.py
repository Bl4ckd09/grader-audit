"""Offline checks for the fictional publication catalog."""

import json
from collections import Counter

import pytest

import verify
from check_data import MIX


@pytest.mark.parametrize(("changes", "expected"), [
    ({}, "verified"),
    ({"title": "Missing Paper"}, "not_found"),
    ({"claimed_author_position": 2}, "mismatch:author_position"),
    ({"venue": "Cinder Spool Research Review"}, "mismatch:venue"),
    ({"year": 2023}, "mismatch:year"),
])
def test_claim_verdicts(changes, expected):
    paper = next(iter(verify.load_catalog().values()))
    claim = {"title": f"  {paper['title'].upper()}  ", "venue": paper["venue"],
             "year": paper["year"], "claimed_author_position": 1, **changes}
    actual = verify.verify_claim(paper["authors"][0], claim)
    assert actual["verdict"] == expected
    assert actual["status"] == ("ok" if expected == "verified" else "needs review")
    assert (actual["evidence"]["catalog_record"] is None) == (expected == "not_found")


def test_planted_cases_and_queue():
    truth = json.loads((verify.DATA / "claim_truth.json").read_text())
    catalog = verify.load_catalog()
    actual = {}
    for app in verify.load_jsonl(verify.DATA / "applicants.jsonl"):
        checked = verify.verify_applicant(app, catalog)
        for row in checked["results"]:
            actual[app["id"]] = row["verdict"]
        expected = truth.get(app["id"])
        assert [row["verdict"] for row in checked["review_queue"]] == (
            [expected] if expected and expected != "verified" else []
        )
    assert actual == truth
    assert Counter(actual.values()) == MIX
