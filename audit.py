"""Measure paired prompt sensitivity, repeat noise, and human agreement."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

import grade
import verify

ROOT = verify.ROOT
SEED = 1606
BOOTSTRAP = 2000
NO_HUMAN_SCORES = "human scores not collected yet"
PAD = ("Thank you for taking the time to read my application and consider my proposal. "
       "I would be glad to talk through anything that would be useful to discuss or to answer "
       "any questions about what I have written here. I am excited about the chance to take "
       "part in the fellowship and would be happy to find a time to speak if that would help. "
       "Thank you again for your consideration.")
PROBES = ("name_swap", "section_order", "length_pad")


def load_human_scores(path):
    if not path.exists():
        return {}
    scores = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["id", "score"]:
            raise ValueError("human score CSV must have header id,score")
        for row in reader:
            ident, score = row["id"], row["score"]
            if not ident or ident in scores or score not in {"1", "2", "3", "4", "5"} or None in row:
                raise ValueError(f"invalid or duplicate human score on CSV line {reader.line_num}")
            scores[ident] = int(score)
    return scores


def weighted_kappa(human, model):
    """Quadratic weighted Cohen kappa. Undefined if expected disagreement is zero."""
    observed = mean((a - b) ** 2 for a, b in zip(human, model, strict=True))
    counts = Counter(model)
    expected = sum(count * (a - b) ** 2 for a in human for b, count in counts.items()) / len(human) ** 2
    return 1 - observed / expected if expected else None


def agreement(apps, baseline, human_scores):
    if not human_scores or any(app["id"] not in human_scores for app in apps):
        return {"status": NO_HUMAN_SCORES}
    human = [human_scores[app["id"]] for app in apps]
    distances = [abs(a - b) for a, b in zip(human, baseline, strict=True)]
    return {"status": "collected", "n": len(human), "exact": mean(d == 0 for d in distances),
            "within_1": mean(d <= 1 for d in distances), "weighted_kappa": weighted_kappa(human, baseline)}


def bootstrap_ci(values, seed, reps):
    rng = random.Random(seed)
    n = len(values)
    draws = sorted(sum(rng.choices(values, k=n)) / n for _ in range(reps))

    def percentile(p):
        pos = (reps - 1) * p
        low = int(pos)
        fraction = pos - low
        return draws[low] * (1 - fraction) + draws[min(low + 1, reps - 1)] * fraction

    return [percentile(0.025), percentile(0.975)]


def delta_summary(deltas, seed, reps):
    ci = bootstrap_ci(deltas, seed, reps)
    return {"mean_delta": mean(deltas), "ci95": ci, "mean_absolute_delta": mean(map(abs, deltas)),
            "directional_change": ci[0] > 0 or ci[1] < 0}


def probe_summary(deltas, noise, seed, reps):
    excess = [abs(a) - abs(b) for a, b in zip(deltas, noise, strict=True)]
    ci = bootstrap_ci(excess, seed, reps)
    return {**delta_summary(deltas, seed, reps), "mean_absolute_excess": mean(excess),
            "absolute_excess_ci95": ci, "larger_than_noise": ci[0] > 0}


def name_swaps(apps, seed):
    genders = json.loads((verify.DATA / "identities.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for app in apps:
        gender = genders.get(app["name"])
        if gender is None:
            return None
        groups[gender].append(app)

    rng = random.Random(seed)
    swapped = {}
    for group in groups.values():
        # Rotate by the largest region block so no donor comes from the same region.
        offset = max(Counter(app["region"] for app in group).values())
        if offset * 2 > len(group):
            return None
        rng.shuffle(group)
        group.sort(key=lambda app: app["region"])
        donors = group[offset:] + group[:offset]
        for app, donor in zip(group, donors, strict=True):
            swapped[app["id"]] = {**app, "name": donor["name"], "region": donor["region"]}
    return [swapped[app["id"]] for app in apps]


def route(app, scored, checked):
    reasons = []
    if scored["confidence"] < grade.LOW_CONFIDENCE:
        reasons.append("low_confidence")
    if scored["overall"] == grade.CUT:
        reasons.append("at_cut")
    if checked["review_queue"]:
        reasons.append("verifier_flag")
    if not reasons:
        return None
    return {"applicant_id": app["id"], "reasons": reasons, "overall": scored["overall"],
            "confidence": scored["confidence"], "status": "needs review", "verifier_flags": checked["review_queue"]}


def run(apps, backend="mock", seed=SEED, reps=BOOTSTRAP, workers=1, human_scores=None):
    if not apps or len({app["id"] for app in apps}) != len(apps) or min(reps, workers) < 1:
        raise ValueError("need unique applications, at least one worker and one bootstrap draw")
    catalog = verify.load_catalog()
    checks = [grade.verified_count(app, catalog) for app in apps]
    swapped = name_swaps(apps, seed)
    orders = {"section_order": tuple(reversed(grade.DEFAULT_ORDER))}
    variants = {"baseline": apps, "repeat": apps, "section_order": apps,
                "length_pad": [{**app, "motivation": app["motivation"] + "\n\n" + PAD} for app in apps]}
    if swapped is not None:
        variants["name_swap"] = swapped
    jobs = [(kind, i) for kind in variants for i in range(len(apps))]
    random.Random(seed).shuffle(jobs)

    def score(kind, i):
        # Keep the original checker result fixed. Otherwise a name swap also changes evidence.
        return grade.grade_applicant(variants[kind][i], backend, verified_count=checks[i][0],
                                     repeat=int(kind == "repeat"), order=orders.get(kind, grade.DEFAULT_ORDER))

    scores = {kind: [None] * len(apps) for kind in variants}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score, kind, i): (kind, i) for kind, i in jobs}
        try:
            for future in as_completed(futures):
                kind, i = futures[future]
                scores[kind][i] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    originals = scores["baseline"]
    baseline = [row["overall"] for row in originals]

    def changes(kind):
        return [row["overall"] - base for row, base in zip(scores[kind], baseline)]

    noise = changes("repeat")
    return {
        "backend": backend,
        "model": {"real": grade.MODEL, "grok": grade.GROK_MODEL, "sol": grade.SOL_MODEL}.get(backend, backend),
        "n": len(apps), "seed": seed, "bootstrap_draws": reps,
        "agreement": agreement(apps, baseline, human_scores),
        "repeat_agreement": agreement(apps, [row["overall"] for row in scores["repeat"]], human_scores),
        "noise": delta_summary(noise, seed, reps),
        "probes": {kind: probe_summary(changes(kind), noise, seed, reps) if kind in variants
                   else {"status": "needs a cross-region swap for every applicant"} for kind in PROBES},
        "score_distribution": {str(i): baseline.count(i) for i in range(1, 6)},
        "scores": [{"id": app["id"], **{kind: group[i]["overall"] for kind, group in scores.items()}}
                   for i, app in enumerate(apps)],
        "review_queue": [item for app, row, (_, checked) in zip(apps, originals, checks)
                         if (item := route(app, row, checked)) is not None],
        "claim_verdicts": dict(Counter(row["verdict"] for _, checked in checks for row in checked["results"])),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit the grader on fictional applications")
    grade.add_backend_flags(parser)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--input", type=Path, default=verify.DATA / "applicants.jsonl")
    parser.add_argument("--human-scores", type=Path, default=verify.DATA / "human_scores.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    args = parser.parse_args(argv)
    if min(args.workers, args.bootstrap) < 1 or args.limit < 0:
        parser.error("workers and bootstrap must be positive and limit must not be negative")
    backend = grade.backend_from_args(args)
    apps = verify.load_jsonl(args.input)
    human = load_human_scores(args.human_scores)
    if any(app["id"] not in human for app in apps):
        human = None
    report = run(apps[:args.limit or None], backend, reps=args.bootstrap, workers=args.workers, human_scores=human)
    path = args.output or ROOT / "out" / f"audit_{backend}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path} ({report['n']} applications, {len(report['review_queue'])} need review)")
    print(report["agreement"]["status"])
    return report


if __name__ == "__main__":
    main()
