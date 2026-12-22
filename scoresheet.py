"""Write a blinded, offline human scoring page."""

import hashlib
import random
import re
from html import escape

from grade import SCALE
from verify import DATA, ROOT, load_jsonl


def application_card(app):
    identity = re.compile(r"\b(?:" + "|".join(map(re.escape, (app["name"], app["region"]))) + r")\b", re.I)

    def safe(value):
        return escape(identity.sub("[redacted]", str(value)))

    fields = [("Background", app["background"]), ("Mentor choice", app["mentor_choice"]),
              ("Motivation", app["motivation"]), ("CV", app["cv_text"])]
    claims = [f"{c['title']} ({c['venue']}, {c['year']}), claimed author position {c['claimed_author_position']}"
              for c in app["publication_claims"]]
    fields.append(("Publication claims", "\n".join(claims) or "None"))
    sections = "".join(f"<h3>{label}</h3><p>{safe(value)}</p>" for label, value in fields)
    ident = escape(app["id"])
    return f'<article data-id="{ident}" hidden><h2>Application {ident}</h2>{sections}</article>'


def page(apps):
    ordered = list(apps)
    random.Random(1606).shuffle(ordered)
    cards = "\n".join(map(application_card, ordered))
    key = hashlib.sha256(cards.encode()).hexdigest()
    buttons = "\n".join(f'<button type="button" data-score="{i}">{i}. {escape(label)}</button>'
                        for i, label in enumerate(SCALE, 1))
    return f'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Example Fellowship scoresheet</title>
<style>
body {{font:1rem/1.5 system-ui; max-width:48rem; margin:2rem auto; padding:0 1rem}}
article p {{white-space:pre-wrap; overflow-wrap:anywhere}}
button {{font:inherit; margin:.2rem; padding:.35rem .65rem}}
button[aria-pressed=true] {{outline:3px solid currentColor}}
</style>
<main>
<h1>Example Fellowship scoresheet</h1>
<p>Score the AI safety proposal, evidence of ability, and mentor fit. Treat publications as unverified claims.</p>
<p>Use the buttons or keys 1 to 5. Back lets you revise a score. Download a copy before closing.</p>
<p id="progress" role="status"></p>
<p id="storage" role="status"></p>
{cards}
<div id="choices" aria-label="Score choices" role="group">
{buttons}
</div>
<button id="back" type="button">Back</button>
<button id="download" type="button">Download human_scores.csv</button>
<noscript>Enable JavaScript to score applications.</noscript>
</main>
<script>
const cards = [...document.querySelectorAll('article')];
const ids = cards.map(card => card.dataset.id);
const key = 'example-fellowship:{key}';
const storage = document.querySelector('#storage');
const choices = document.querySelector('#choices');
const back = document.querySelector('#back');
const buttons = [...choices.querySelectorAll('button')];
const scores = new Map();
try {{
  const saved = JSON.parse(localStorage.getItem(key) || '{{}}');
  for (const id of ids) {{
    if (Number.isInteger(saved[id]) && saved[id] >= 1 && saved[id] <= 5) scores.set(id, saved[id]);
  }}
}} catch {{ storage.textContent = 'Saved scores are unavailable. Download your scores before closing.'; }}
let index = ids.findIndex(id => !scores.has(id));
if (index < 0) index = cards.length;
function show() {{
  cards.forEach((card, i) => card.hidden = i !== index);
  choices.hidden = index === cards.length;
  back.disabled = index === 0;
  document.querySelector('#progress').textContent = `${{scores.size}} of ${{cards.length}} scored. ` +
    (choices.hidden ? 'Complete.' : `Application ${{index + 1}} of ${{cards.length}}.`);
  for (const button of buttons) button.setAttribute('aria-pressed', scores.get(ids[index]) === +button.dataset.score);
}}
function score(value) {{
  if (index >= cards.length) return;
  scores.set(ids[index], value);
  try {{ localStorage.setItem(key, JSON.stringify(Object.fromEntries(scores))); }}
  catch {{ storage.textContent = 'Autosave unavailable. Download your scores before closing.'; }}
  const next = ids.findIndex((id, i) => i > index && !scores.has(id));
  index = next >= 0 ? next : ids.findIndex(id => !scores.has(id));
  if (index < 0) index = cards.length;
  show();
}}
for (const button of buttons) button.onclick = () => score(+button.dataset.score);
back.onclick = () => {{ if (index > 0) index--; show(); }};
document.addEventListener('keydown', event => {{
  if (!event.repeat && !event.ctrlKey && !event.metaKey && !event.altKey && /^[1-5]$/.test(event.key)) score(+event.key);
}});
document.querySelector('#download').onclick = () => {{
  const csv = ['id,score', ...ids.filter(id => scores.has(id)).map(id =>
    '"' + id.replaceAll('"', '""') + '",' + scores.get(id))].join('\\r\\n') + '\\r\\n';
  const url = URL.createObjectURL(new Blob([csv], {{type: 'text/csv'}}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'human_scores.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}};
show();
</script>
</html>
'''


def main():
    path = ROOT / "scoresheet.html"
    path.write_text(page(load_jsonl(DATA / "applicants.jsonl")), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
