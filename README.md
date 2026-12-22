# grader-audit

Can an AI grader be trusted to score applications? This repo tests three of them against a human reader, and against themselves.

![Two bar charts. Scores changed on a second try: Sonnet 13, Grok 12, Sol 4 out of 40. Agreement with the human: Sonnet 0.42, Grok 0.30, Sol 0.17](docs/result.png)

## What I found

1. A steady grader is not a correct one. GPT-6.2 Sol changed only 4 of 40 scores when it graded the same applications again. Its agreement with the human was still lower than Sonnet's, by 0.25 in kappa (95% CI 0.07 to 0.43). Its gap to Grok could be chance.
2. The AI graders agreed with each other more than with the human. The average gap in kappa was 0.29 (95% CI 0.09 to 0.52). When two models agree, that does not show they are right.
3. No grader showed a name effect larger than its own random variation. That does not prove there is no bias. The test is small, and the prompt tells each grader to ignore names.

| Grader | Same score as the human | Within 1 point | Kappa | Changed on a second try | Changed after a name and region swap |
|---|---|---|---|---|---|
| Claude Sonnet 5.6 | 17 of 40 | 31 of 40 | 0.42 | 13 of 40 | 5 of 40 |
| Grok 4.7 | 11 of 40 | 29 of 40 | 0.30 | 12 of 40 | 10 of 40 |
| GPT-6.2 Sol | 13 of 40 | 26 of 40 | 0.17 | 4 of 40 | 2 of 40 |

Kappa is agreement beyond chance, where 1 is perfect and 0 is chance. All numbers are in [results/summary.json](results/summary.json).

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
