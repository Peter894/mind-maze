"""Evaluate the locked model, export real replay data, and make report figures."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT, LABELS, config, digest, read_csv, write_csv, write_json, policy_metrics
from model import EEGNet, predict

def evaluate(cache_dir):
    cfg = config(); torch.set_num_threads(cfg['cpu_threads'])
    lock = json.loads((ROOT/'results'/'decision_lock.json').read_text())
    for field, path in [('checkpoint', 'results/eegnet.pt'), ('config', 'config.json'),
                        ('normalization', 'results/normalization.npz'), ('manifest', 'results/split_manifest.csv'),
                        ('model_source', 'src/model.py')]:
        assert digest(ROOT/path) == lock[field+'_sha256'], f'Locked {field} changed'
    d = np.load(Path(cache_dir)/'test.npz')
    model = EEGNet(cfg)
    model.load_state_dict(torch.load(ROOT/'results'/'eegnet.pt', map_location='cpu', weights_only=True))
    probabilities = predict(model, d['X'])
    y, ids = d['y'], d['ids']
    pred = probabilities.argmax(1); confidence = probabilities.max(1)
    np.savez(ROOT/'results'/'test_predictions.npz', y=y, probabilities=probabilities, ids=ids)
    threshold = lock['threshold']
    policies = [{'policy': name, **policy_metrics(y, probabilities, t)}
                for name, t in [('Always move', 0.0), ('Wait when unsure', threshold)]]
    write_csv(ROOT/'results'/'policy_comparison.csv', policies)
    subjects = np.array([int(uid[1:3]) for uid in ids])
    per_subject = []
    for s in range(1, 10):
        mask = subjects == s
        gated = policy_metrics(y[mask], probabilities[mask], threshold)
        per_subject.append({'subject': s, 'n': int(mask.sum()),
                            'accuracy': float(accuracy_score(y[mask], pred[mask])),
                            'macro_f1': float(f1_score(y[mask], pred[mask], labels=range(4), average='macro', zero_division=0)),
                            'gated_coverage': gated['coverage'], 'gated_accuracy': gated['accepted_accuracy'],
                            'gated_correct': gated['correct'], 'gated_wrong': gated['wrong'], 'gated_skipped': gated['skipped']})
    write_csv(ROOT/'results'/'participant_metrics.csv', per_subject)
    report = classification_report(y, pred, labels=range(4), target_names=LABELS, output_dict=True, zero_division=0)
    write_csv(ROOT/'results'/'class_metrics.csv', [{'class': name, **report[name]} for name in LABELS])
    cm = confusion_matrix(y, pred, labels=range(4))
    train = np.load(Path(cache_dir)/'train.npz')
    majority = int(np.bincount(train['y'], minlength=4).argmax())
    result = {'evaluated_utc': datetime.now(timezone.utc).isoformat(),
              'test_n': len(y), 'accuracy': float(accuracy_score(y, pred)),
              'macro_f1': float(f1_score(y, pred, labels=range(4), average='macro', zero_division=0)),
              'uniform_random_expected_accuracy': 0.25, 'training_majority_class': LABELS[majority],
              'training_majority_test_accuracy': float((y == majority).mean()),
              'threshold': threshold, 'policies': policies, 'participants': per_subject,
              'classification_report': report, 'confusion_matrix': cm.tolist(),
              'decision_lock_sha256': digest(ROOT/'results'/'decision_lock.json')}
    write_json(ROOT/'results'/'metrics.json', result)
    manifest = {r['id']: r for r in read_csv(ROOT/'results'/'split_manifest.csv')}
    rows, replay = [], []
    for i, uid in enumerate(ids):
        row = {'id': str(uid), 'subject': int(subjects[i]), 'run': int(manifest[uid]['run']),
               'trial': int(manifest[uid]['trial']), 'label': int(y[i]), 'prediction': int(pred[i]),
               'confidence': float(confidence[i]), 'accepted': int(confidence[i] >= threshold)}
        rows.append({**row, **{f'p_{k}': float(probabilities[i,k]) for k in range(4)}})
        replay.append({**row, 'probabilities': probabilities[i].tolist()})
    write_csv(ROOT/'results'/'test_predictions.csv', rows)
    payload = {'title': 'Mind Maze', 'threshold': threshold, 'labels': LABELS,
               'source': 'BCI-IV 2a / BNCI 2014-001; session E; artifact-free trials',
               'checkpoint_sha256': lock['checkpoint_sha256'], 'trials': replay, 'metrics': result}
    # A script payload works offline without a server or cross-origin fetch permissions.
    (ROOT/'docs'/'replay_data.js').write_text('window.MIND_MAZE_DATA = '+json.dumps(payload, allow_nan=False)+';\n')
    make_figures(cm, lock, result)
    print(json.dumps(result, indent=2), flush=True)

def make_figures(cm, lock, results):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    figdir = ROOT/'figures'; figdir.mkdir(exist_ok=True)
    h = read_csv(ROOT/'results'/'training_history.csv')
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    for name, color in [('train', '#157d80'), ('validation', '#be5b35')]:
        ax[0].plot([int(r['epoch']) for r in h], [float(r[name+'_loss']) for r in h], label=name.title(), color=color)
        ax[1].plot([int(r['epoch']) for r in h], [float(r[name+'_accuracy'])*100 for r in h], label=name.title(), color=color)
    for a in ax:
        a.axvline(lock['best_epoch'], color='#333', linestyle=':', label='Selected epoch')
        a.set_xlabel('Epoch'); a.legend(fontsize=8)
    ax[0].set_ylabel('Cross-entropy loss'); ax[1].set_ylabel('Accuracy (%)')
    fig.tight_layout(); fig.savefig(figdir/'learning_curves.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    norm = cm/cm.sum(axis=1, keepdims=True)
    im = ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{cm[i,j]}\n{norm[i,j]:.1%}', ha='center', va='center', color='white' if norm[i,j] > .55 else 'black')
    ax.set_xticks(range(4), LABELS); ax.set_yticks(range(4), LABELS)
    ax.set_xlabel('Predicted imagery'); ax.set_ylabel('Recorded imagery label')
    ax.set_title('Held-out session E: counts and row percentages')
    fig.colorbar(im, ax=ax, shrink=.8); fig.tight_layout(); fig.savefig(figdir/'confusion_matrix.png', dpi=180); plt.close(fig)
    v = read_csv(ROOT/'results'/'validation_thresholds.csv')
    fig, ax = plt.subplots(figsize=(6.7, 3.6))
    x = [float(r['threshold']) for r in v]
    ax.plot(x, [float(r['coverage'])*100 for r in v], 'o-', label='Commands accepted', color='#157d80')
    ax.plot(x, [float(r['accepted_accuracy'])*100 if r['accepted_accuracy'] else np.nan for r in v], 's-', label='Accuracy among accepted', color='#be5b35')
    ax.axvline(lock['threshold'], color='#333', linestyle=':', label='Selected threshold')
    ax.axhline(50, color='#aaa', linestyle='--', linewidth=.8)
    ax.set(xlabel='Confidence threshold', ylabel='Percent', ylim=(0, 105), title='Validation only: choosing the waiting rule')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figdir/'threshold_tradeoff.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.7, 3.0))
    left = np.zeros(2)
    for key, label, color in [('correct', 'Correct command', '#157d80'), ('wrong', 'Wrong command', '#cd624b'), ('skipped', 'Skipped command', '#e5b743')]:
        values = np.array([p[key]/p['total']*100 for p in results['policies']])
        ax.barh([1,0], values, left=left, label=label, color=color)
        for j, val in enumerate(values):
            if val > 5: ax.text(left[j]+val/2, 1-j, f'{val:.1f}%', ha='center', va='center', fontsize=9)
        left += values
    ax.set_yticks([1,0], ['Always move', 'Wait when unsure'])
    ax.set(xlabel='Percentage of all held-out trials', xlim=(0,100), title='Test outcomes: errors must be weighed against skipped commands')
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.24), ncol=3, fontsize=8)
    fig.tight_layout(); fig.savefig(figdir/'policy_comparison.png', dpi=180, bbox_inches='tight'); plt.close(fig)
    e = np.load(ROOT/'results'/'example_signal.npz')
    fig, ax = plt.subplots(figsize=(7, 2.6))
    # Channels C3, Cz, C4 in the official ordering (zero-based 7, 9, 11).
    for channel, name, color in [(7,'C3','#157d80'),(9,'Cz','#ae7936'),(11,'C4','#6c65a2')]:
        ax.plot(np.arange(500)/125, e['signal'][channel], label=name, color=color, linewidth=.7)
    ax.set(xlabel='Seconds after cue', ylabel='Filtered EEG (microvolts)', title=f'Development example: {e["id"].item()} / {LABELS[int(e["label"])]}')
    ax.legend(ncol=3); fig.tight_layout(); fig.savefig(figdir/'example_signal.png', dpi=180); plt.close(fig)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--cache-dir', required=True)
    evaluate(p.parse_args().cache_dir)
