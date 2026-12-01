"""Download the official BNCI 2014-001 files, without redistributing raw data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess

BASE = 'https://lampx.tugraz.at/~bci/database/001-2014/'

def download(directory, manifest):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    def fetch(name):
        path = directory / name
        if not path.exists():
            tmp = path.with_suffix('.part')
            subprocess.run(['curl', '-sSL', '--fail', '--retry', '3', '--max-time', '240', BASE + name, '-o', str(tmp)], check=True)
            if tmp.stat().st_size < 1000000:
                raise ValueError(f'Unexpected download size: {name}')
            tmp.replace(path)
        row = {'file': name, 'url': BASE + name, 'bytes': path.stat().st_size,
               'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f'Verified download {name}: {row["bytes"]:,} bytes', flush=True)
        return row
    names = [f'A{s:02d}{session}.mat' for s in range(1, 10) for session in ('T', 'E')]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(fetch, names))
    Path(manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(manifest).write_text(json.dumps({'source': BASE, 'license': 'CC BY-ND 4.0', 'files': rows}, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--manifest', required=True)
    a = p.parse_args()
    download(a.data_dir, a.manifest)
