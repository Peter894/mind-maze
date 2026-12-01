"""Prepare independent runs; never use test observations to fit preprocessing."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, resample_poly
from common import ROOT, config, digest, write_csv, write_json

def prepare(data_dir, cache_dir):
    cfg = config()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    arrays = {s: [] for s in ('train', 'validation', 'test')}
    labels = {s: [] for s in arrays}
    ids = {s: [] for s in arrays}
    manifest, summaries = [], []
    sos = butter(cfg['filter_order'], cfg['bandpass_hz'], btype='bandpass', fs=250, output='sos')
    for subject in range(1, 10):
        for session in ('T', 'E'):
            path = Path(data_dir) / f'A{subject:02d}{session}.mat'
            blocks = loadmat(path, simplify_cells=True)['data']
            runs = [r for r in blocks if np.asarray(r['trial']).size]
            assert len(runs) == 6, (path, len(runs))
            for run_number, run in enumerate(runs, 1):
                split = 'test' if session == 'E' else ('train' if run_number in cfg['train_runs'] else 'validation')
                assert int(run['fs']) == 250
                assert list(run['classes']) == ['left hand', 'right hand', 'feet', 'tongue']
                signal = np.asarray(run['X'], dtype=np.float64)[:, :22]
                assert signal.shape[1] == 22 and np.isfinite(signal).all()
                onsets = np.asarray(run['trial']).reshape(-1).astype(int) - 1
                y = np.asarray(run['y']).reshape(-1).astype(int) - 1
                artifacts = np.asarray(run['artifacts']).reshape(-1).astype(int)
                assert len(onsets) == len(y) == len(artifacts) == 48
                assert set(y) == {0, 1, 2, 3} and np.all(np.bincount(y) == 12)
                assert set(artifacts).issubset({0, 1})
                filtered = sosfiltfilt(sos, signal, axis=0)
                for trial, (onset, label, artifact) in enumerate(zip(onsets, y, artifacts), 1):
                    uid = f'A{subject:02d}{session}_R{run_number}_T{trial:02d}'
                    start = int(onset + 2*250)
                    stop = start + 4*250
                    assert 0 <= start < stop <= len(signal)
                    row = {'id': uid, 'subject': subject, 'session': session, 'run': run_number,
                           'trial': trial, 'label': int(label), 'split': split,
                           'artifact': int(artifact), 'included': int(not artifact),
                           'trial_onset_zero_based': int(onset), 'epoch_start': start, 'epoch_stop_exclusive': stop}
                    manifest.append(row)
                    if artifact:
                        continue
                    epoch = resample_poly(filtered[start:stop], up=1, down=2, axis=0).T.astype('float32')
                    assert epoch.shape == (22, 500) and np.isfinite(epoch).all()
                    arrays[split].append(epoch)
                    labels[split].append(int(label))
                    ids[split].append(uid)
                summaries.append({'subject': subject, 'session': session, 'run': run_number,
                                  'split': split, 'total': 48, 'excluded': int(artifacts.sum()),
                                  'included': int((artifacts == 0).sum())})
            print(f'Prepared {path.name}', flush=True)
    assert len(manifest) == 5184 and len({r['id'] for r in manifest}) == 5184
    assert not(set(ids['train']) & set(ids['validation']))
    assert not(set(ids['test']) & (set(ids['train']) | set(ids['validation'])))
    for s in arrays:
        arrays[s] = np.stack(arrays[s])
    mean = arrays['train'].mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype('float32')
    std = arrays['train'].std(axis=(0, 2), keepdims=True, dtype=np.float64).astype('float32')
    assert np.all(std > 0)
    np.savez(ROOT/'results'/'normalization.npz', mean=mean, std=std)
    # Example is development-only and in microvolts, not normalized units.
    np.savez(ROOT/'results'/'example_signal.npz', signal=arrays['train'][0], label=labels['train'][0], id=ids['train'][0])
    summary = {'original_total': 5184, 'included': {}, 'class_counts': {}, 'input_shape': [22, 500]}
    for split in arrays:
        normalized = ((arrays[split] - mean) / std).astype('float32')
        assert np.isfinite(normalized).all()
        np.savez(cache/f'{split}.npz', X=normalized, y=np.array(labels[split], dtype='int64'), ids=np.array(ids[split]))
        summary['included'][split] = len(normalized)
        summary['class_counts'][split] = dict(sorted(Counter(labels[split]).items()))
    summary['excluded'] = 5184-sum(summary['included'].values())
    write_csv(ROOT/'results'/'split_manifest.csv', manifest)
    write_csv(ROOT/'results'/'run_summary.csv', summaries)
    summary['manifest_sha256'] = digest(ROOT/'results'/'split_manifest.csv')
    summary['config_sha256'] = digest(ROOT/'config.json')
    write_json(ROOT/'results'/'data_audit.json', summary)
    print(summary, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--cache-dir', required=True)
    a = p.parse_args()
    prepare(a.data_dir, a.cache_dir)
