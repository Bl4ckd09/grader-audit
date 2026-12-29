"""Compare real grader audits in one static report."""

import json
from html import escape

from audit import NO_HUMAN_SCORES, PROBES, ROOT

OUT = ROOT / "out"
BACKENDS = {"real", "grok", "sol"}


def fmt(value):
    return "undefined" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def interval(pair):
    return f"[{fmt(pair[0])}, {fmt(pair[1])}]"


def delta(row):
    return (f"Mean change {fmt(row['mean_delta'])}, 95% CI {interval(row['ci95'])}. "
            f"Mean absolute change {fmt(row['mean_absolute_delta'])}.")


def probe(row):
    if "status" in row:
        return row["status"]
    direction = "yes" if row["directional_change"] else "no"
    larger = "yes" if row["larger_than_noise"] else "no"
    return (f"{delta(row)} Directional change: {direction}. Larger than noise: {larger}. "
            f"Paired absolute excess {fmt(row['mean_absolute_excess'])}, "
            f"95% CI {interval(row['absolute_excess_ci95'])}.")


def agreement(row):
    if row["status"] == NO_HUMAN_SCORES:
        return NO_HUMAN_SCORES
    return (f"Exact {fmt(row['exact'])}, within 1 {fmt(row['within_1'])}, "
            f"quadratic kappa {fmt(row['weighted_kappa'])} (n={row['n']}).")


def page(audits):
    real = [(name, row) for name, row in audits if row.get("backend") in BACKENDS]
    content = "<p>No real grader audits found.</p>"
    if real:
        rows = [
            ("Applications", lambda row: row["n"]),
            ("Score distribution (repeat 0)", lambda row: ", ".join(
                f"{i}: {row['score_distribution'][str(i)]}" for i in range(1, 6))),
            ("Repeat noise (repeat 1 minus repeat 0)", lambda row: delta(row["noise"])),
            *((kind, lambda row, kind=kind: probe(row["probes"][kind])) for kind in PROBES),
            ("Human agreement (repeat 0)", lambda row: agreement(row["agreement"])),
            ("Human agreement (repeat 1)", lambda row: agreement(row["repeat_agreement"])
             if "repeat_agreement" in row else "Unavailable in this audit"),
            ("Human review queue", lambda row: f"{len(row['review_queue'])} of {row['n']}"),
        ]
        columns = "".join(f'<th scope="col">{escape(row["model"])}<br>{escape(name)}</th>' for name, row in real)
        content = f'<div class="scroll"><table><thead><tr><th scope="col">Metric</th>{columns}</tr></thead><tbody>'
        for label, cell in rows:
            content += f'<tr><th scope="row">{escape(label)}</th>'
            content += "".join(f"<td>{escape(str(cell(row)))}</td>" for _, row in real) + "</tr>"
        content += "</tbody></table></div>"
    return f'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Example Fellowship grader audit</title>
<style>
body {{font:1rem/1.5 system-ui; max-width:72rem; margin:2rem auto; padding:0 1rem}}
.scroll {{overflow-x:auto}}
table {{border-collapse:collapse; width:100%}}
th, td {{border:1px solid #888; padding:.5rem; text-align:left; vertical-align:top}}
td {{min-width:12rem}}
</style>
<main>
<h1>Example Fellowship grader audit</h1>
<p>All applicants, mentors, and papers are fictional. A queue entry asks for human review only.</p>
{content}
<h2>How to read the estimates</h2>
<p>Each change uses repeat 0 as its baseline. The bootstrap resamples whole applicants. Directional change means the signed interval excludes zero. Larger than noise means the interval for the paired difference in absolute changes is entirely above zero.</p>
<p>Each interval is nominal. There is no adjustment for multiple probes. A result on these applications does not establish population fairness. Name and region change together, so their effects cannot be separated. The human scoresheet hides identity and does not show publication verification results. The grader sees both.</p>
</main>
</html>
'''


def main():
    audits = [(path.name, json.loads(path.read_text(encoding="utf-8"))) for path in sorted(OUT.glob("audit_*.json"))]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "report.html"
    path.write_text(page(audits), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
