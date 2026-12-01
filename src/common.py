"""Shared paths, serialization and scientifically explicit metric definitions."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['Left hand', 'Right hand', 'Feet', 'Tongue']
DIRECTIONS = ['Left', 'Right', 'Up', 'Down']

def config():
    return json.loads((ROOT / 'config.json').read_text())

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))

def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'Cannot write empty table {path}')
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))

def policy_metrics(y, probabilities, threshold):
    y = np.asarray(y)
    p = np.asarray(probabilities)
    assert p.shape == (len(y), 4) and len(y) > 0
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    pred = p.argmax(axis=1)
    accepted = p.max(axis=1) >= threshold
    correct = int(((pred == y) & accepted).sum())
    wrong = int(((pred != y) & accepted).sum())
    n = len(y)
    k = int(accepted.sum())
    return {'threshold': float(threshold), 'total': n, 'accepted': k,
            'correct': correct, 'wrong': wrong, 'skipped': n-k,
            'coverage': k/n, 'accepted_accuracy': correct/k if k else None,
            'wrong_per_total': wrong/n, 'correct_per_total': correct/n}

def choose_threshold(y, probabilities, settings):
    rows = [policy_metrics(y, probabilities, t) for t in settings['thresholds']]
    eligible = [r for r in rows if r['coverage'] >= settings['minimum_validation_coverage']]
    if not eligible:
        raise ValueError('No threshold meets the predeclared coverage requirement')
    chosen = max(eligible, key=lambda r: (r['accepted_accuracy'], r['coverage'], -r['threshold']))
    return chosen, rows
