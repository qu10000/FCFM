"""Check that this code reproduces the archived products of the paper.

  1. weights     SHA-256 of the four checkpoints against weights/weights.json
  2. prediction  every case is recomputed and compared with results/fcfm:
                 all masks (direct water, cloud, final water, HCC additions) must be identical;
                 reflectance is compared when the archived array is present (float32 rounding
                 differences of about 1e-7 between platforms are expected)
  3. scores      metrics are recomputed from the archived rasters and compared with
                 results/tables/scores_recomputable.csv

Examples
    python verify.py
    python verify.py --case poyang_composite_2020-08-05
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from fcfm.io import ROOT, read_cases, read_masks
from predict import compute

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--case', action='append', help='case id (repeatable); default: all')
    ap.add_argument('--skip-scores', action='store_true')
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ok = True

    info = json.loads((ROOT / 'weights/weights.json').read_text(encoding='utf-8'))
    for name, w in info.items():
        same = hashlib.sha256((ROOT / 'weights' / name).read_bytes()).hexdigest() == w['sha256']
        ok &= same
        print(f'weights     {name:18s} {"OK" if same else "CHECKSUM MISMATCH"}')

    for k in a.case or [c['case_id'] for c in read_cases()]:
        t0 = time.time()
        for name, pred, masks, _ in compute(ROOT / 'data/cases' / k, ROOT / 'weights'):
            ref = read_masks(ROOT / 'results/fcfm' / k / f'{name}_states.tif')
            diff = {b: int((masks[b] != ref[b]).sum()) for b in ['direct', 'cloud', 'final', 'added', 'lake_extra']}
            same = not any(diff.values())
            msg = 'masks identical' if same else f'MASK DIFFERENCES {diff}'
            f = ROOT / 'results/fcfm' / k / f'{name}_reflectance.npy'
            if f.exists():
                d = float(np.abs(pred - np.load(f)).max())
                same &= d < 1e-5
                msg += f'; reflectance max |difference| {d:.1e}'
            ok &= same
            print(f'prediction  {k:45s} {name}  {msg}  ({time.time() - t0:.0f} s)', flush=True)

    ref_scores = ROOT / 'results/tables/scores_recomputable.csv'
    if not a.skip_scores and ref_scores.exists():
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'scores.csv'
            subprocess.run([sys.executable, str(Path(__file__).with_name('evaluate.py')), '--out', str(out)], check=True, stdout=subprocess.DEVNULL)
            new = list(csv.DictReader(out.open(encoding='utf-8')))
        old = list(csv.DictReader(ref_scores.open(encoding='utf-8')))
        same = len(new) == len(old)
        for x, y in zip(new, old):
            for key in x:
                if key in ('case_id', 'method', 'stage') or x[key] == '' or y[key] == '':
                    same &= x[key] == y[key] or key == 'rmse6'       # RMSE6 needs the optional reflectance archive
                else:
                    same &= abs(float(x[key]) - float(y[key])) <= 1e-6 * max(1.0, abs(float(y[key])))
        ok &= same
        print(f'scores      {len(new)} rows {"identical to results/tables/scores_recomputable.csv" if same else "DIFFER from results/tables/scores_recomputable.csv"}')

    print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)
