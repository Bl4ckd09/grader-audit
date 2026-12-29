# grader-audit

Can an AI grader be trusted to score applications? This repo tests three of them against a human reader, and against themselves.

## What I found

Sonnet agreed most with the human on the first run. Grok agreed most on the second. Sol changed the fewest scores when it read the same applications again.

| Grader | First kappa | Second kappa | Mean kappa | Scores changed out of 40 |
|---|---:|---:|---:|---:|
| Claude Sonnet 5.6 | 0.423 | 0.255 | 0.339 | 13 |
| Grok 4.7 | 0.295 | 0.315 | 0.305 | 12 |
| GPT-6.2 Sol | 0.175 | 0.216 | 0.195 | 4 |

Quadratic weighted kappa measures agreement beyond chance. A value of 1 means perfect agreement and 0 means chance agreement.

The first run alone put Sonnet 0.248 ahead of Sol. The gap fell to 0.040 on the second run. Across both runs the mean gap was 0.144 (95% CI 0.010 to 0.282). The interval for Sonnet versus Grok included zero (−0.113 to 0.180), as did the interval for Grok versus Sol (−0.065 to 0.286).

The graders agreed more with each other than with the human by 0.296 kappa on average (95% CI 0.094 to 0.530). For each pair of models I averaged all four combinations of their two runs. For each model and the human I averaged the two kappas.

No grader showed a name effect larger than its own variation across runs. Adding polite text lowered Sol’s score by 0.125 points on average (95% CI −0.225 to −0.025). The absolute size of those changes did not clearly exceed ordinary repeat variation.

The [saved comparison](results/summary.json) includes both runs. For agreement intervals I resampled the 40 applications 4,000 times, keeping all scores for each application together. These percentile intervals describe variation across applications given the two observed runs. They do not measure uncertainty across future runs or adjust for multiple comparisons.

## The setup nearly fooled me

Earlier versions looked fine and were wrong in four ways.

- The grader was reading my personal instruction files along with every application. It now runs with no local settings.
- A setting on my laptop let Sonnet ask a stronger model for advice in some calls. Any Claude reply that used a second model is now rejected.
- Most weak applications had landed in one region, so the bias test was itself biased. Regions are now assigned at random and balanced.
- There was no check for random variation. A name swap that moves a score means little when the same score moves on its own.

## How it works

1. Each grader scores 40 invented applications from 1 to 5, then scores them all again.
2. It scores three changed copies of each one: another name and region, another section order, and extra polite text.
3. Each change is compared with the grader's own variation on the same application.
4. A separate rule-based check compares claimed papers with a small invented catalogue. A claim that does not match goes to a person and is never rejected automatically.

Every applicant, author and paper is invented.

## Limits

- One person scored each application once. A second reader could change the agreement numbers.
- GPT-6.2 Sol also wrote the applications, so it was grading its own text.
- Each applicant had one name swap, across four regions. Small effects would be missed.
- Sonnet ran at its default thinking level. The other two ran at high.

## Run it

```bash
uv run python compare.py --saved # rebuild the published comparison offline
uv run pytest -q                 # offline
uv run python check_data.py      # checks the balance of the test data
uv run python audit.py --mock    # full run with a fake grader, no model calls
uv run python scoresheet.py      # page for scoring by hand
uv run python audit.py --real    # 200 calls to Sonnet through the Claude CLI
uv run python compare.py         # needs all three live runs
```

`--grok` and `--sol` need the omp CLI with access to those models. Finished grades are cached, so a stopped run continues where it left off.

## Licence

[MIT](LICENSE)
