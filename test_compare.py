"""Check the saved-audit comparison with synthetic scores only."""

import json
import shutil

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
    stats = summary["paired_bootstrap"]
    gap = stats["model_model_minus_human_model"]
    # Human kappas are -1 and -12/13. Cross-model kappas are 1, 12/13, 12/13 and 1.
    assert gap["estimate"] == pytest.approx(25/13)
    assert gap["ci95"] == pytest.approx([25/13, 25/13])
    assert 0 < stats["skipped_draws"] < stats["bootstrap_draws"] == 4000
    assert stats["real_minus_sol"] == {"estimate": 0, "ci95": [0, 0]}
    assert summary["pairs"]["human_real"]["weighted_kappa"] == pytest.approx(-25/26)
    assert summary["pairs"]["real_grok"]["weighted_kappa"] == pytest.approx(25/26)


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


@pytest.mark.parametrize("value", [None, True, 0, 6, 1.5])
def test_invalid_repeat_fails(inputs, value):
    path = inputs / "out/audit_real.json"
    audit = json.loads(path.read_text())
    audit["scores"][0]["repeat"] = value
    with pytest.raises(ValueError, match="invalid repeat"):
        compare.index_scores(audit, "real")
    del audit["scores"][0]["repeat"]
    with pytest.raises(ValueError, match="missing repeat"):
        compare.index_scores(audit, "real")


def test_flip_repeat_and_undefined_draws(inputs, monkeypatch):
    monkeypatch.setattr(compare, "BOOTSTRAP_DRAWS", 100)
    audits = {g: json.loads((inputs / f"out/audit_{g}.json").read_text()) for g in compare.GRADERS}
    human = {"a": 5, "b": 1}
    for g, report in audits.items():
        for row in report["scores"]:
            row["repeat"] = human[row["id"]] if g == "real" else row["baseline"]
    summary = compare.summarize(audits, human)
    assert summary["pairs"]["human_real"]["weighted_kappa"] == 0
    assert summary["paired_bootstrap"]["real_minus_sol"] == {"estimate": 1, "ci95": [1, 1]}
    for report in audits.values():
        for row in report["scores"]:
            row["baseline"] = row["repeat"] = 5
    stats = compare.summarize(audits, {"a": 5, "b": 5})["paired_bootstrap"]
    assert stats["skipped_draws"] == 100
    assert stats["human_sol"] == {"estimate": None, "ci95": None}


def test_published_summary_and_table_match_saved_scores(tmp_path):
    for folder in ("data", "results"):
        shutil.copytree(compare.ROOT / folder, tmp_path / folder)
    expected = (tmp_path / "results/summary.json").read_bytes()
    compare.main(tmp_path, saved=True)
    assert (tmp_path / "results/summary.json").read_bytes() == expected
    readme = (compare.ROOT / "README.md").read_text()
    summary = json.loads(expected)
    for g, name in zip(compare.GRADERS, ("Claude Sonnet 5.6", "Grok 4.7", "GPT-6.2 Sol"), strict=True):
        row = summary["graders"][g]
        k = [row["human_agreement"][run]["weighted_kappa"] for run in ("baseline", "repeat")]
        assert (f"| {name} | {k[0]:.3f} | {k[1]:.3f} | {(k[0]+k[1])/2:.3f} | "
                f"{row['changed']['repeat']} |") in readme
