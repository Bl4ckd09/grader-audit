"""Check the saved-audit comparison with synthetic scores only."""

import json

import pytest

import compare


@pytest.fixture
def inputs(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data/human_scores.csv").write_text("id,score\nb,1\na,5\n", encoding="utf-8")
    a = {"id": "a", "baseline": 1, "repeat": 2, "name_swap": 1, "section_order": 2, "length_pad": 1}
    b = {"id": "b", "baseline": 5, "repeat": 5, "name_swap": 5, "section_order": 4, "length_pad": 4}
    probes = {
        "name_swap": {"mean_delta": 0, "ci95": [0, 0], "directional_change": False, "larger_than_noise": False},
        "section_order": {"mean_delta": 0, "ci95": [-1, 1], "directional_change": False, "larger_than_noise": True},
        "length_pad": {"mean_delta": -0.5, "ci95": [-1, 0], "directional_change": False, "larger_than_noise": False},
    }
    for grader, scores in (("real", [a, b]), ("grok", [b, a]), ("sol", [a, b])):
        report = {
            "model": grader, "scores": scores, "probes": probes, "local_path": str(tmp_path),
            "review_queue": [{"applicant_id": "a", "reasons": ["verifier_flag"], "overall": 1,
                              "confidence": 0.5, "status": "needs review", "verifier_flags": [
                                  {"applicant_id": "a", "verdict": "not_found", "status": "needs review",
                                   "claim": {"title": "Unpublished claim"}, "evidence": "private evidence",
                                   "source_path": str(tmp_path / "catalog.json")},
                              ]}],
        }
        (tmp_path / "out" / f"audit_{grader}.json").write_text(json.dumps(report), encoding="utf-8")
    return tmp_path


def read_summary(inputs):
    compare.main(inputs)
    return json.loads((inputs / "results/summary.json").read_text(encoding="utf-8"))


def test_identical_graders_and_opposite_human_have_positive_gap(inputs):
    summary = read_summary(inputs)
    gap = summary["model_model_minus_human_model"]
    assert gap["estimate"] == 2
    assert gap["ci95"] == [2, 2]
    assert 0 < gap["skipped_draws"] < gap["bootstrap_draws"] == 4000
    assert summary["pairs"]["human_real"] == {"exact": 0, "weighted_kappa": -1}
    assert summary["pairs"]["real_grok"] == {"exact": 2, "weighted_kappa": 1}


def test_incomplete_human_scores_fail(inputs):
    (inputs / "data/human_scores.csv").write_text("id,score\nb,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"incomplete human scores: IDs differ .*missing: \['a'\]"):
        compare.main(inputs)
    assert not (inputs / "results").exists()


def test_mismatched_grader_ids_fail(inputs):
    path = inputs / "out/audit_sol.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["scores"][0]["id"] = "c"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=r"audit_sol\.json: IDs differ .*missing: \['a'\], extra: \['c'\]"):
        compare.main(inputs)


def test_changed_counts_use_each_application_baseline(inputs):
    summary = read_summary(inputs)
    assert summary["n"] == 2
    for row in summary["graders"].values():
        assert row["changed"] == {"repeat": 1, "name_swap": 0, "section_order": 2, "length_pad": 1}
        assert row["probes"]["section_order"] == {
            "mean_delta": 0, "ci95": [-1, 1], "directional_change": False, "larger_than_noise": True,
        }


def test_export_keeps_queue_verdict_without_evidence_or_local_paths(inputs):
    compare.main(inputs)
    for source in (inputs / "out").glob("audit_*.json"):
        published = (inputs / "results" / source.name).read_text(encoding="utf-8")
        report = json.loads(published)
        assert "evidence" not in published
        assert "Unpublished claim" not in published
        assert str(inputs) not in published
        assert report["review_queue"][0]["verifier_flags"][0]["verdict"] == "not_found"
        assert "private evidence" in source.read_text(encoding="utf-8")
