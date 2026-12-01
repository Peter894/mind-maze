"""Train using T only, then lock checkpoint and threshold before test inference."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from common import ROOT, config, digest, write_csv, write_json, choose_threshold
from model import EEGNet, predict

def train(cache_dir):
    cfg = config()
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['cpu_threads'])
    torch.use_deterministic_algorithms(True)
    device = 'cpu'
    a, b = [np.load(Path(cache_dir)/f'{s}.npz') for s in ('train', 'validation')]
    X, y, Xv, yv = a['X'], a['y'], b['X'], b['y']
    model = EEGNet(cfg).to(device)
    model.constrain()
    loader = DataLoader(TensorDataset(torch.from_numpy(X).unsqueeze(1), torch.from_numpy(y)),
                        batch_size=cfg['batch_size'], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(cfg['seed']))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    criterion = nn.CrossEntropyLoss()
    best, best_epoch, stale, history = float('inf'), 0, 0, []
    checkpoint = ROOT/'results'/'eegnet.pt'
    start_time = time.monotonic()
    print(f'Training {sum(p.numel() for p in model.parameters())} parameters on {device}', flush=True)
    for epoch in range(1, cfg['max_epochs']+1):
        model.train()
        total_loss = correct = 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            assert torch.isfinite(loss)
            loss.backward(); optimizer.step(); model.constrain()
            total_loss += loss.item()*len(yb)
            correct += int((logits.argmax(1) == yb).sum())
        pv = predict(model, Xv)
        val_loss = float(-np.log(np.clip(pv[np.arange(len(yv)), yv], 1e-12, 1)).mean())
        row = {'epoch': epoch, 'train_loss': total_loss/len(y), 'train_accuracy': correct/len(y),
               'validation_loss': val_loss, 'validation_accuracy': float((pv.argmax(1) == yv).mean()),
               'elapsed_seconds': time.monotonic()-start_time}
        history.append(row)
        write_csv(ROOT/'results'/'training_history.csv', history)
        if val_loss < best:
            best, best_epoch, stale = val_loss, epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f'Epoch {epoch}: train={row["train_accuracy"]:.3f}, validation={row["validation_accuracy"]:.3f}, val_loss={val_loss:.3f}, elapsed={row["elapsed_seconds"]:.1f}s', flush=True)
        if stale >= cfg['patience']:
            break
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    pv = predict(model, Xv)
    chosen, sweep = choose_threshold(yv, pv, cfg)
    write_csv(ROOT/'results'/'validation_thresholds.csv', sweep)
    np.savez(ROOT/'results'/'validation_predictions.npz', y=yv, probabilities=pv, ids=b['ids'])
    lock = {'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': cfg['seed'],
            'best_epoch': best_epoch, 'epochs_run': len(history), 'best_validation_loss': best,
            'validation_accuracy': float((pv.argmax(1) == yv).mean()), 'threshold': chosen['threshold'],
            'validation_policy': chosen, 'device': device, 'cpu_threads': cfg['cpu_threads'],
            'parameters': sum(p.numel() for p in model.parameters()),
            'training_seconds': time.monotonic()-start_time,
            'checkpoint_sha256': digest(checkpoint), 'config_sha256': digest(ROOT/'config.json'),
            'normalization_sha256': digest(ROOT/'results'/'normalization.npz'),
            'manifest_sha256': digest(ROOT/'results'/'split_manifest.csv'),
            'model_source_sha256': digest(ROOT/'src'/'model.py'),
            'test_used_for_selection': False}
    write_json(ROOT/'results'/'decision_lock.json', lock)
    print('LOCKED:', lock, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--cache-dir', required=True)
    train(p.parse_args().cache_dir)
