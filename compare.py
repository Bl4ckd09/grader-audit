"""Compare saved grader audits with human scores without calling a backend."""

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
        rows[ident] = row
    return rows


def kappa_gap(kappas):
    if None in kappas:
        return None
    split = len(GRADERS)
    return mean(kappas[split:]) - mean(kappas[:split])


def bootstrap_gap(applications, kappas):
    rng = random.Random(SEED)
    draws = []
    n = len(applications)
    for _ in range(BOOTSTRAP_DRAWS):
        columns = tuple(zip(*rng.choices(applications, k=n)))
        gap = kappa_gap([weighted_kappa(columns[a], columns[b]) for a, b in PAIRS])
        if gap is not None:
            draws.append(gap)
    draws.sort()

    def percentile(p):
        position = (len(draws) - 1) * p
        low = int(position)
        fraction = position - low
        return draws[low] * (1 - fraction) + draws[min(low + 1, len(draws) - 1)] * fraction

    return {"estimate": kappa_gap(kappas), "ci95": [percentile(0.025), percentile(0.975)] if draws else None,
            "bootstrap_draws": BOOTSTRAP_DRAWS, "seed": SEED, "skipped_draws": BOOTSTRAP_DRAWS - len(draws)}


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
    columns.extend([rows[ident]["baseline"] for ident in order] for rows in by_grader.values())
    pairs = {}
    kappas = []
    for a, b in PAIRS:
        kappa = weighted_kappa(columns[a], columns[b])
        kappas.append(kappa)
        pairs[f"{READERS[a]}_{READERS[b]}"] = {
            "exact": sum(x == y for x, y in zip(columns[a], columns[b], strict=True)),
            "weighted_kappa": kappa,
        }

    graders = {}
    for grader, baseline in zip(GRADERS, columns[1:], strict=True):
        audit = audits[grader]
        rows = by_grader[grader].values()
        counts = Counter(baseline)
        graders[grader] = {
            "model": audit["model"],
            "score_distribution": {str(score): counts[score] for score in range(1, 6)},
            "human_agreement": {**pairs[f"human_{grader}"],
                                "within_1": sum(abs(a - b) <= 1 for a, b in zip(columns[0], baseline, strict=True))},
            "changed": {kind: sum(row[kind] != row["baseline"] for row in rows) for kind in VARIANTS},
            "probes": {kind: {field: audit["probes"][kind][field] for field in PROBE_FIELDS} for kind in PROBES},
        }
    return {"n": len(ids), "graders": graders, "pairs": pairs,
            "model_model_minus_human_model": bootstrap_gap(tuple(zip(*columns)), kappas)}


def public_audit(audit):
    # Export audit data and review metadata. Omit free text and source paths from the queue.
    fields = ("backend", "model", "n", "seed", "bootstrap_draws", "agreement", "noise", "probes",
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
    print(f"{'Grader':<8} {'Exact':>5} {'Within 1':>8} {'Kappa':>9}  {'Repeat':>6} {'Name':>5} {'Order':>5} {'Pad':>5}")
    for grader, row in summary["graders"].items():
        human = row["human_agreement"]
        changes = row["changed"]
        print(f"{grader:<8} {human['exact']:>5} {human['within_1']:>8} {fmt(human['weighted_kappa']):>9}  "
              f"{changes['repeat']:>6} {changes['name_swap']:>5} {changes['section_order']:>5} {changes['length_pad']:>5}")
    gap = summary["model_model_minus_human_model"]
    ci = " to ".join(map(fmt, gap["ci95"])) if gap["ci95"] is not None else "undefined"
    print(f"Model-model minus human-model kappa: {fmt(gap['estimate'])} (95% CI {ci}, "
          f"{gap['skipped_draws']}/{gap['bootstrap_draws']} draws skipped)")


def main(root=ROOT):
    audits = {grader: json.loads((root / "out" / f"audit_{grader}.json").read_text(encoding="utf-8"))
              for grader in GRADERS}
    human = load_human_scores(root / "data" / "human_scores.csv")
    summary = summarize(audits, human)
    artifacts = {f"audit_{grader}.json": public_audit(audit) for grader, audit in audits.items()}
    results = root / "results"
    results.mkdir(exist_ok=True)
    for filename, payload in {"summary.json": summary, **artifacts}.items():
        (results / filename).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_table(summary)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"compare: {error}") from None
