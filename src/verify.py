"""Independent numerical audits of saved data, decisions and predictions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import torch
from common import ROOT, config, read_csv, digest, write_json, choose_threshold, policy_metrics
from model import EEGNet, predict

def verify(cache_dir, final=False):
    checks = []
    rows = read_csv(ROOT/'results'/'split_manifest.csv')
    assert len(rows) == 5184 and len({r['id'] for r in rows}) == 5184
    assert sum(int(r['included']) for r in rows) + sum(int(r['artifact']) for r in rows) == 5184
    for r in rows:
        assert int(r['included']) == 1-int(r['artifact'])
        assert int(r['epoch_start'])-int(r['trial_onset_zero_based']) == 500
        assert int(r['epoch_stop_exclusive'])-int(r['epoch_start']) == 1000
        assert r['split'] == ('test' if r['session']=='E' else ('train' if int(r['run'])<=4 else 'validation'))
    checks.append('All 5,184 IDs, artifact decisions, 2-6 second epochs and run/session splits verified')
    splits={s:np.load(Path(cache_dir)/f'{s}.npz') for s in ['train','validation','test']}
    for s,d in splits.items():
        expected=[r for r in rows if r['split']==s and r['included']=='1']
        assert list(d['ids']) == [r['id'] for r in expected]
        assert list(d['y']) == [int(r['label']) for r in expected]
        assert d['X'].shape == (len(expected),22,500) and np.isfinite(d['X']).all()
    mean=splits['train']['X'].mean(axis=(0,2),dtype=np.float64)
    std=splits['train']['X'].std(axis=(0,2),dtype=np.float64)
    assert np.max(np.abs(mean))<1e-5 and np.max(np.abs(std-1))<1e-5
    checks.append('Cached label alignment and finite input shapes verified; training channels have mean 0 and SD 1')
    # Edge cases are scientific invariants: abstain-all must not masquerade as perfect accuracy.
    y=np.array([0,1,2]); p=np.array([[.5,.2,.2,.1],[.1,.6,.2,.1],[.1,.2,.3,.4]])
    assert policy_metrics(y,p,1)['accepted_accuracy'] is None
    at_half=policy_metrics(y,p,.5)
    assert at_half['accepted']==2 and at_half['correct']==2 and at_half['skipped']==1
    assert policy_metrics(y,p,0)['wrong']==1
    checks.append('Threshold equality, all-abstained accuracy and correct/wrong/skipped accounting pass')
    if final:
        lock=json.loads((ROOT/'results'/'decision_lock.json').read_text())
        results=json.loads((ROOT/'results'/'metrics.json').read_text())
        for field,path in [('checkpoint','results/eegnet.pt'),('config','config.json'),('normalization','results/normalization.npz'),('manifest','results/split_manifest.csv'),('model_source','src/model.py')]:
            assert digest(ROOT/path)==lock[field+'_sha256']
        assert results['decision_lock_sha256']==digest(ROOT/'results'/'decision_lock.json')
        assert results['evaluated_utc']>=lock['created_utc']
        val=np.load(ROOT/'results'/'validation_predictions.npz')
        chosen,_=choose_threshold(val['y'],val['probabilities'],config())
        assert chosen==lock['validation_policy']
        test=np.load(ROOT/'results'/'test_predictions.npz')
        assert np.array_equal(test['ids'],splits['test']['ids']) and np.array_equal(test['y'],splits['test']['y'])
        pred=test['probabilities'].argmax(1); y=test['y']
        assert abs(accuracy_score(y,pred)-results['accuracy'])<1e-12
        assert abs(f1_score(y,pred,average='macro')-results['macro_f1'])<1e-12
        assert confusion_matrix(y,pred).tolist()==results['confusion_matrix']
        for stored in results['policies']:
            calc=policy_metrics(y,test['probabilities'],stored['threshold'])
            assert all(stored[k]==v for k,v in calc.items())
            assert stored['correct']+stored['wrong']+stored['skipped']==len(y)
        checks.append('Locked files unchanged; threshold recomputed from validation; test metrics independently recomputed')
        torch.set_num_threads(config()['cpu_threads'])
        m=EEGNet(config());m.load_state_dict(torch.load(ROOT/'results'/'eegnet.pt',weights_only=True,map_location='cpu'))
        again=predict(m,splits['test']['X'])
        delta=float(np.max(np.abs(again-test['probabilities'])))
        assert delta<1e-6
        checks.append(f'Fresh model reload reproduces ALL test probabilities; max absolute difference {delta:.3g}')
        for layer,limit in [(m.spatial,1.0),(m.classifier,.25)]:
            assert float(layer.weight.detach().flatten(1).norm(dim=1).max())<=limit+1e-6
        checks.append('Saved model respects spatial and classifier weight constraints')
        payload=(ROOT/'docs'/'replay_data.js').read_text()
        obj=json.loads(payload[len('window.MIND_MAZE_DATA = '):-2])
        assert len(obj['trials'])==len(y) and obj['threshold']==lock['threshold']
        assert [r['id'] for r in obj['trials']]==test['ids'].tolist()
        for i,r in enumerate(obj['trials']):
            assert r['label']==int(y[i]) and r['prediction']==int(pred[i])
            assert np.allclose(r['probabilities'],test['probabilities'][i],atol=0,rtol=0)
        checks.append('Every browser replay record matches an actual held-out test prediction')
    write_json(ROOT/'results'/('verification_final.json' if final else 'verification_pretrain.json'),{'passed':True,'checks':checks})
    print('\n'.join('PASS: '+c for c in checks))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache-dir',required=True);p.add_argument('--final',action='store_true')
    a=p.parse_args();verify(a.cache_dir,a.final)
