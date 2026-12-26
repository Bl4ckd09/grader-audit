"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
import ast
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean
from types import SimpleNamespace


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def extract(path, names, **env):
    """Skip imports, CLI entrypoints, and definitions with external side effects."""
    tree = ast.parse(Path(path).read_text())
    wanted = set(names.split())
    def key(node):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            return node.targets[0].id
        return getattr(node, 'name', None)
    tree.body = [node for node in tree.body if key(node) in wanted]
    if {key(node) for node in tree.body} != wanted:
        raise RuntimeError('source declarations changed')
    exec(compile(tree, path, 'exec'), env)
    return SimpleNamespace(**env)


def grader(mutant):
    audit = extract('audit.py', 'PROBES weighted_kappa', mean=mean, Counter=Counter)
    compare = extract('compare.py', 'GRADERS READERS PAIRS VARIANTS PROBE_FIELDS require_same_ids index_scores summarize',
                      PROBES=audit.PROBES, combinations=combinations, Counter=Counter,
                      weighted_kappa=audit.weighted_kappa, bootstrap_gap=lambda *args: None)
    human = {'a': 1, 'b': 5}
    probes = {p: dict.fromkeys(compare.PROBE_FIELDS) for p in audit.PROBES}
    def agreement(flip, repeat):
        rows = [dict(id=k, baseline=6-v if flip else v, repeat=6-v if repeat else v,
                     **dict.fromkeys(probes, v)) for k, v in human.items()]
        reports = dict.fromkeys(compare.GRADERS, dict(model='demo', probes=probes, scores=rows))
        return compare.summarize(reports, human)['pairs']['human_real']['weighted_kappa']
    return dict(perfect_agreement=agreement(mutant, False) == 1,
                repeat_affects_kappa=agreement(False, True) < agreement(False, False))


result = grader(mutant)
print(json.dumps(result, allow_nan=False))
