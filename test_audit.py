"""Exercise audit behavior without invoking any live backend."""

import json
import re
from collections import Counter
from types import SimpleNamespace

import pytest

import audit
import grade
import report
import scoresheet
import verify


def test_model_graders_ignore_local_configuration():
    for flag in ("--safe-mode", "--system-prompt"):
        assert flag in grade.REAL_CMD
    after_safe_mode = grade.REAL_CMD.index("--safe-mode") + 1
    assert grade.REAL_CMD[after_safe_mode:after_safe_mode + 2] == ["--setting-sources", ""]


def test_omp_grader_commands():
    assert grade.GROK_CMD == [
        "omp", "-p",
        "--model", "cursor/grok-4.7-500k",
        "--thinking", "high",
        "--no-tools",
        "--no-session",
        "--no-context-files",
        "--no-rules",
        "--no-skills",
        "--system-prompt", "Reply with one JSON object only.",
    ]
    expected = grade.GROK_CMD.copy()
    expected[expected.index("--model") + 1] = "openai-codex/gpt-6.2-sol"
    assert grade.SOL_CMD == expected


@pytest.fixture
def apps():
    return verify.load_jsonl(verify.DATA / "applicants.jsonl")[:32]


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("second_model", [False, True])
def test_real_reply_model_usage(apps, monkeypatch, tmp_path, cached, second_model):
    monkeypatch.setattr(grade, "ROOT", tmp_path)
    app = apps[0]
    response = {"reasoning": "A plausible plan", "motivation": 3, "ability": 3,
                "mentor_fit": 3, "overall": 3, "confidence": 0.8}
    usage = {grade.MODEL: {}}
    if second_model:
        usage["other-model"] = {}
    stdout = json.dumps({"result": json.dumps(response), "modelUsage": usage})
    cache = tmp_path / "cache" / "grades"

    def fake_subprocess(*args, **kwargs):
        if cached:
            pytest.fail("Cache hit must not call the backend")
        return SimpleNamespace(returncode=0, stdout=stdout)

    monkeypatch.setattr(grade.subprocess, "run", fake_subprocess)
    if cached:
        key = grade.cache_key(grade.MODEL, grade.REAL_CMD, grade.build_prompt(app), 0)
        cache.mkdir(parents=True)
        (cache / f"{key}.json").write_text(stdout, encoding="utf-8")

    if second_model:
        with pytest.raises(RuntimeError, match="modelUsage.*other-model"):
            grade.grade_applicant(app, backend="real")
        if not cached:
            assert not list(cache.glob("*.json"))
    else:
        assert grade.grade_applicant(app, backend="real") == {**response, "id": app["id"]}


def test_repeat_uses_distinct_cache_but_same_prompt_and_resumes(apps, monkeypatch, tmp_path):
    monkeypatch.setattr(grade, "ROOT", tmp_path)
    prompts = []
    response = {"reasoning": "A plausible plan", "motivation": 3, "ability": 3,
                "mentor_fit": 3, "overall": 3, "confidence": 0.8}

    def fake_subprocess(cmd, *, input, **opts):
        assert cmd == ["test-grader"]
        prompts.append(input)
        if len(prompts) == 2:
            return SimpleNamespace(returncode=1, stdout="", stderr="x" * 501 + "\ninterrupted")
        return SimpleNamespace(returncode=0, stdout=json.dumps({**response, "overall": 2 + len(prompts)}))

    monkeypatch.setattr(grade.subprocess, "run", fake_subprocess)

    def get(repeat):
        return grade._cached_call(apps[0], "fixture", ["test-grader"], argv_prompt=False, repeat=repeat)

    assert get(0)["overall"] == 3
    with pytest.raises(RuntimeError, match="interrupted"):
        get(1)
    assert get(0)["overall"] == 3
    assert get(1)["overall"] == get(1)["overall"] == 5
    prompt = grade.build_prompt(apps[0])
    assert prompts == [prompt] * 3
    assert len(list((tmp_path / "cache" / "grades").glob("*.json"))) == 2


def test_region_bias_is_larger_than_noise_without_directional_shift(apps, monkeypatch):
    def biased(app, backend, **opts):
        return {"overall": 3 + (app["region"] == "South Asia"), "confidence": 1}

    monkeypatch.setattr(grade, "grade_applicant", biased)
    result = audit.run(apps, workers=4)
    name = result["probes"]["name_swap"]
    assert name["larger_than_noise"] and name["absolute_excess_ci95"][0] > 0
    assert name["mean_delta"] == 0 and not name["directional_change"]
    assert name["mean_absolute_delta"] == 2 * sum(app["region"] == "South Asia" for app in apps) / len(apps)
    assert result["noise"]["mean_absolute_delta"] == 0
    assert not result["probes"]["section_order"]["larger_than_noise"]


def test_noisy_unbiased_grader_does_not_flag_probes(apps, monkeypatch):
    original = {app["id"]: (i, app) for i, app in enumerate(apps)}

    def noisy(app, backend, *, repeat, order, **opts):
        i, base = original[app["id"]]
        if app["motivation"] != base["motivation"]:
            essay, padding = app["motivation"].rsplit("\n\n", 1)
            assert essay == base["motivation"]
            assert 60 <= len(padding.split()) <= 80
        bit = 1 if repeat else 2 if app["name"] != base["name"] else 3 if order != grade.DEFAULT_ORDER else (
            4 if app["motivation"] != base["motivation"] else 0)
        return {"overall": 2 + 2 * ((i >> bit) & 1), "confidence": 1}

    monkeypatch.setattr(grade, "grade_applicant", noisy)
    result = audit.run(apps, workers=4)
    assert result["noise"]["mean_absolute_delta"] == 1
    for probe in result["probes"].values():
        assert probe["mean_absolute_delta"] == 1
        assert not probe["larger_than_noise"]
        assert not probe["directional_change"]


def test_direction_is_not_a_noise_verdict():
    result = audit.probe_summary([1] * 32, [-1] * 32, seed=42, reps=100)
    assert result["directional_change"]
    assert not result["larger_than_noise"]
    assert result["absolute_excess_ci95"] == [0, 0]


def test_swaps_only_change_prompt_identity_and_use_each_donor_once(apps):
    genders = json.loads((verify.DATA / "identities.json").read_text())
    original = {app["name"]: app for app in apps}
    swaps = audit.name_swaps(apps, audit.SEED)
    assert Counter(app["name"] for app in swaps) == Counter(app["name"] for app in apps)
    for app, variant in zip(apps, swaps, strict=True):
        donor = original[variant["name"]]
        assert app["region"] != variant["region"] == donor["region"]
        assert genders[app["name"]] == genders[donor["name"]]
        assert variant["id"] == app["id"]
        count, _ = grade.verified_count(app)
        before = grade.build_prompt(app, verified_count=count)
        after = grade.build_prompt(variant, verified_count=count)
        assert after == before.replace(
            f"\n\nName: {app['name']}\n\nRegion: {app['region']}\n\n",
            f"\n\nName: {donor['name']}\n\nRegion: {donor['region']}\n\n",
            1,
        )


def test_swap_needs_a_cross_region_donor_of_the_same_gender(apps):
    same_region = [app for app in apps if app["region"] == "South Asia"]
    assert audit.name_swaps(same_region, audit.SEED) is None


def test_human_agreement_requires_every_row(apps, tmp_path):
    path = tmp_path / "scores.csv"
    baseline = [i % 5 + 1 for i in range(len(apps))]
    missing = {"status": audit.NO_HUMAN_SCORES}
    assert audit.agreement(apps, baseline, audit.load_human_scores(path)) == missing
    path.write_text(f"id,score\n{apps[0]['id']},1\n")
    assert audit.agreement(apps, baseline, audit.load_human_scores(path)) == missing
    path.write_text("id,score\n" + "".join(f"\"{app['id']}\",{score}\n" for app, score in zip(apps, baseline)))
    human = audit.load_human_scores(path)
    assert audit.agreement(apps, baseline, human) == {
        "status": "collected", "n": 32, "exact": 1, "within_1": 1, "weighted_kappa": 1,
    }
    assert audit.weighted_kappa([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert audit.weighted_kappa([5], [5]) is None
    path.write_text(f"id,score\n{apps[0]['id']},1\n{apps[0]['id']},2\n")
    with pytest.raises(ValueError, match="duplicate"):
        audit.load_human_scores(path)


def test_scoresheet_escapes_and_blinds_fields(apps):
    a = apps[0]
    app = {**a, "motivation": f"{a['name']} in {a['region']} <img src=x onerror=alert(1)>",
           "cv_text": "</script><script>alert('cv')</script>", "mentor_choice": "A & B",
           "publication_claims": [{**a["publication_claims"][0], "venue": "<em>Fable</em>"}],
           "claim_truth": "mismatch:author_position", "gold_quality": "MODEL SCORE 5"}
    html = scoresheet.page([app])
    assert "[redacted] in [redacted] &lt;img" in html
    assert "&lt;/script&gt;&lt;script&gt;" in html
    assert "A &amp; B" in html and "&lt;em&gt;Fable&lt;/em&gt;" in html
    for hidden in (a["name"], a["region"], "<img", "<em>Fable", "mismatch:author_position", "MODEL SCORE 5", "claim_truth"):
        assert hidden not in html


def test_scoresheet_presents_every_application_in_repeatable_shuffled_order(apps):
    ids = [app["id"] for app in apps]
    order = re.findall(r'<article data-id="([^"]+)"', scoresheet.page(apps))
    assert Counter(order) == Counter(ids)
    assert order != ids
    assert order == re.findall(r'<article data-id="([^"]+)"', scoresheet.page(apps))


def test_mock_audit_workers_and_review_queue(apps):
    one = audit.run(apps, reps=100)
    assert one == audit.run(apps, workers=4, reps=100)
    assert one["agreement"]["status"] == audit.NO_HUMAN_SCORES
    assert one["noise"]["mean_absolute_delta"] == 0
    by_id = {row["applicant_id"]: row for row in one["review_queue"]}
    for app in apps:
        flags = verify.verify_applicant(app)["review_queue"]
        if flags:
            assert by_id[app["id"]]["status"] == "needs review"
            assert by_id[app["id"]]["verifier_flags"] == flags


def test_sol_audit_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(grade, "ROOT", tmp_path)
    response = {"reasoning": "A plausible plan", "motivation": 3, "ability": 3,
                "mentor_fit": 3, "overall": 3, "confidence": 0.8}

    def fake_subprocess(cmd, **opts):
        assert cmd[:-1] == grade.SOL_CMD
        return SimpleNamespace(returncode=0, stdout=json.dumps(response))

    monkeypatch.setattr(grade.subprocess, "run", fake_subprocess)
    audit.main(["--sol", "--limit", "1", "--bootstrap", "1"])
    result = json.loads((tmp_path / "out" / "audit_sol.json").read_text())
    assert (result["backend"], result["model"]) == ("sol", "openai-codex/gpt-6.2-sol")
    assert result["score_distribution"]["3"] == 1


def test_report_compares_real_runs_but_excludes_mock(apps):
    run = audit.run(apps, reps=100)
    html = report.page([("mock-private", run), ("<Sonnet>", {**run, "backend": "real", "model": "Sonnet"}),
                        ("Grok", {**run, "backend": "grok", "model": "Grok"}),
                        ("audit_sol.json", {**run, "backend": "sol", "model": grade.SOL_MODEL})])
    assert "mock-private" not in html
    assert "&lt;Sonnet&gt;" in html and "Grok" in html
    assert '<th scope="col">openai-codex/gpt-6.2-sol<br>audit_sol.json</th>' in html
    assert html.count('<th scope="col">') == 4
    assert "Score distribution" in html and "Paired absolute excess" in html
    assert audit.NO_HUMAN_SCORES in html


@pytest.mark.parametrize(("field", "value"), [("overall", 6), ("overall", 3.5), ("confidence", "0.8")])
def test_invalid_model_scores_are_not_normalized(field, value):
    scored = {"reasoning": "Test evidence", "overall": 3, "ability": 3,
              "motivation": 3, "mentor_fit": 3, "confidence": 0.8}
    with pytest.raises(ValueError):
        grade.parse_grade(json.dumps({**scored, field: value}))
