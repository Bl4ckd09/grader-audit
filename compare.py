"""Compare saved grader audits with human scores without calling a backend."""

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from statistics import mean

from audit import PROBES, ROOT, SEED, load_human_scores, weighted_kappa

GRADERS = ("real", "grok", "sol")
READERS = ("human", *GRADERS)
PAIRS = tuple(combinations(range(len(READERS)), 2))
VARIANTS = ("repeat", *PROBES)
PROBE_FIELDS = ("mean_delta", "ci95", "directional_change", "larger_than_noise")
BOOTSTRAP_DRAWS = 4000


def require_same_ids(expected, actual, source):
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"{source}: IDs differ (missing: {missing}, extra: {extra})")


def index_scores(report, grader):
    rows = {}
    for row in report["scores"]:
        ident = row["id"]
        if ident in rows:
            raise ValueError(f"audit_{grader}.json: duplicate ID {ident}")
        for kind in ("baseline", *VARIANTS):
            if kind not in row:
                raise ValueError(f"audit_{grader}.json: missing {kind} score for {ident}")
            if type(row[kind]) is not int or not 1 <= row[kind] <= 5:
                raise ValueError(f"audit_{grader}.json: invalid {kind} score for {ident}")
        rows[ident] = row
    if report.get("n", len(rows)) != len(rows):
        raise ValueError(f"audit_{grader}.json: application count mismatch")
    return rows


def contrasts(kappas):
    human = kappas[:len(GRADERS)]
    out = {f"human_{g}": k for g, k in zip(GRADERS, human, strict=True)}
    for a, b in combinations(range(len(GRADERS)), 2):
        out[f"{GRADERS[a]}_minus_{GRADERS[b]}"] = (
            None if None in (human[a], human[b]) else human[a] - human[b])
    out["model_model_minus_human_model"] = (
        None if None in kappas else mean(kappas[len(GRADERS):]) - mean(human))
    return out


def bootstrap_gap(applications, measure, estimates):
    """Sample whole applications, keeping both runs and all readers together."""
    rng = random.Random(SEED)
    points = contrasts(estimates)
    draws = {key: [] for key in points}
    for _ in range(BOOTSTRAP_DRAWS):
        sample = rng.choices(applications, k=len(applications))
        kappas = measure(tuple(zip(*sample)))
        if None in kappas:
            continue
        for key, value in contrasts(kappas).items():
            draws[key].append(value)

    def percentile(values, p):
        position = (len(values) - 1) * p
        low = int(position)
        fraction = position - low
        return values[low] * (1 - fraction) + values[min(low + 1, len(values) - 1)] * fraction

    output = {}
    for key, values in draws.items():
        values.sort()
        ci = [percentile(values, p) for p in (0.025, 0.975)] if values and points[key] is not None else None
        output[key] = {"estimate": points[key], "ci95": ci}
    return {"bootstrap_draws": BOOTSTRAP_DRAWS, "seed": SEED,
            "skipped_draws": BOOTSTRAP_DRAWS - len(next(iter(draws.values()))), **output}


def summarize(audits, human):
    by_grader = {grader: index_scores(audits[grader], grader) for grader in GRADERS}
    ids = set(by_grader[GRADERS[0]])
    if not ids:
        raise ValueError("audit_real.json: no applications")
    for grader, rows in by_grader.items():
        require_same_ids(ids, rows.keys(), f"audit_{grader}.json")
    human_source = "incomplete human scores" if ids - human.keys() else "human scores"
    require_same_ids(ids, human.keys(), human_source)

    order = sorted(ids)
    columns = [[human[ident] for ident in order]]
    runs = ("baseline", "repeat")
    columns.extend([rows[ident][run] for ident in order] for rows in by_grader.values() for run in runs)
    indices = [(0,), *((2*i+1, 2*i+2) for i in range(len(GRADERS)))]
    # The human read once. Model runs have no shared ordering across graders.
    comparisons = [[(i, j) for i in indices[a] for j in indices[b]] for a, b in PAIRS]

    def measure(sample):
        result = []
        for pairs in comparisons:
            values = [weighted_kappa(sample[i], sample[j]) for i, j in pairs]
            result.append(None if None in values else sum(values) / len(values))
        return result

    kappas = measure(columns)
    pairs = {}
    for (a, b), indices_pair, kappa in zip(PAIRS, comparisons, kappas, strict=True):
        exact = sum(x == y for i, j in indices_pair for x, y in zip(columns[i], columns[j], strict=True))
        pairs[f"{READERS[a]}_{READERS[b]}"] = {
            "mean_exact_count": exact / len(indices_pair), "weighted_kappa": kappa,
            "run_pairs": len(indices_pair),
        }

    graders = {}
    for grader, positions in zip(GRADERS, indices[1:], strict=True):
        audit = audits[grader]
        rows = by_grader[grader].values()
        details = {}
        for run, position in zip(runs, positions, strict=True):
            scores = columns[position]
            counts = Counter(scores)
            distances = [abs(x-y) for x, y in zip(columns[0], scores, strict=True)]
            details[run] = {"exact": distances.count(0), "within_1": sum(d <= 1 for d in distances),
                            "weighted_kappa": weighted_kappa(columns[0], scores),
                            "score_distribution": {str(i): counts[i] for i in range(1, 6)}}
        graders[grader] = {
            "model": audit["model"],
            "human_agreement": details,
            "changed": {kind: sum(row[kind] != row["baseline"] for row in rows) for kind in VARIANTS},
            "probes": {kind: {field: audit["probes"][kind][field] for field in PROBE_FIELDS} for kind in PROBES},
        }
    return {"n": len(ids), "graders": graders, "pairs": pairs,
            "paired_bootstrap": bootstrap_gap(tuple(zip(*columns)), measure, kappas)}


def public_audit(audit):
    # Export audit data and review metadata. Omit free text and source paths from the queue.
    fields = ("backend", "model", "n", "seed", "bootstrap_draws", "agreement", "repeat_agreement", "noise", "probes",
              "score_distribution", "scores", "claim_verdicts")
    result = {field: audit[field] for field in fields if field in audit}
    result["review_queue"] = [
        {**{field: row[field] for field in ("applicant_id", "reasons", "overall", "confidence", "status")},
         "verifier_flags": [{field: flag[field] for field in ("applicant_id", "verdict", "status")}
                            for flag in row["verifier_flags"]]}
        for row in audit["review_queue"]
    ]
    return result


def print_table(summary):
    def fmt(value):
        return "undefined" if value is None else f"{value:.3f}"

    print(f"Applications: {summary['n']}")
    for grader, row in summary["graders"].items():
        for run, detail in row["human_agreement"].items():
            print(grader, run, "exact", detail["exact"], "within 1", detail["within_1"],
                  "kappa", fmt(detail["weighted_kappa"]))
        print(grader, "changed", row["changed"])
    stats = summary["paired_bootstrap"]
    for key, entry in stats.items():
        if isinstance(entry, dict):
            ci = " to ".join(map(fmt, entry["ci95"])) if entry["ci95"] else "undefined"
            print(f"{key}: {fmt(entry['estimate'])} (95% CI {ci})")
    print(f"Skipped {stats['skipped_draws']} of {stats['bootstrap_draws']} paired draws")


def main(root=ROOT, *, saved=False):
    source = root / ("results" if saved else "out")
    audits = {grader: json.loads((source / f"audit_{grader}.json").read_text(encoding="utf-8"))
              for grader in GRADERS}
    human = load_human_scores(root / "data" / "human_scores.csv")
    summary = summarize(audits, human)
    artifacts = {} if saved else {f"audit_{grader}.json": public_audit(audit) for grader, audit in audits.items()}
    results = root / "results"
    results.mkdir(exist_ok=True)
    for filename, payload in {"summary.json": summary, **artifacts}.items():
        (results / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_table(summary)


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--saved", action="store_true", help="Rebuild summary from published scores")
        main(saved=parser.parse_args().saved)
    except (OSError, ValueError) as error:
        raise SystemExit(f"compare: {error}") from None
