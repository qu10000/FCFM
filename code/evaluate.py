"""Score water maps against the Landsat labels of the nine labeled inputs.

FCFM products are read from <pred>/<case>/<config>_states.tif (band 'direct' = CT-FM
direct classification, band 'final' = FCFM after HCC).  Comparison methods are read from
<comparison>/<case>/<method>_water.tif when that directory exists.  Labels and masks are
read from <labels>/<case>_label.tif.  RMSE6 is added when the fused reflectance and the
target Landsat reflectance (data/cases/<case>/label.npz) are both available.

Examples
    python evaluate.py                                  # archived products -> ../output/scores.csv
    python evaluate.py --pred ../output/predict --out my_scores.csv
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import fcfm
from fcfm.io import ROOT, CONFIGS, read_cases, read_masks

FIELDS = ['case_id', 'method', 'stage', 'valid_pixels', 'tp', 'fp', 'fn', 'tn', 'iou', 'precision', 'recall', 'f1', 'rmse6',
          'new_n', 'new_hit', 'new_recall', 'stable_land_fp', 'new_iou', 'hcc_added_correct', 'hcc_added_incorrect', 'hcc_added_unlabeled',
          'hcc_added_in_cloud', 'open_lake_added_correct', 'open_lake_added_incorrect', 'open_lake_added_unlabeled']
PAPER_NAME = {'CT-S': ('CT-FM (S)', 'FCFM (S)'), 'CT-F': ('CT-FM (F)', 'FCFM (F)')}
COMPARISON = {'STARFM': 'STARFM', 'FSDAF': 'FSDAF', 'FSDAF2': 'FSDAF 2.0*', 'STFDiff': 'STFDiff', 'FitFC': 'Fit-FC', 'EDCSTFN': 'EDCSTFN'}   # file key -> name in the paper


def score(water, lab):
    t, v = lab['label_water'], lab['valid']
    row = fcfm.confusion(water, t, v)
    row.update(fcfm.change_strata(water, t, v, lab['reference_valid'], lab['reference_water']))
    row['valid_pixels'] = int(v.sum())
    return row


def spectral(path, case_dir, clip=False):
    label = Path(case_dir) / 'label.npz'
    if not (Path(path).exists() and label.exists()):
        return ''
    pred = np.load(path, mmap_mode='r')
    if clip:
        pred = np.clip(pred, 0, 1.2)
    with np.load(label) as z:
        return fcfm.rmse6(pred, z['target_landsat'], z['valid'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred', default=str(ROOT / 'results/fcfm'))
    ap.add_argument('--comparison', default=str(ROOT / 'results/comparison'))
    ap.add_argument('--labels', default=str(ROOT / 'results/labels'))
    ap.add_argument('--data', default=str(ROOT / 'data/cases'))
    ap.add_argument('--out', default=str(ROOT / 'output/scores.csv'))
    a = ap.parse_args()
    rows = []
    for c in read_cases():
        k = c['case_id']
        if not c['label_landsat_date']:
            continue
        lab = read_masks(Path(a.labels) / f'{k}_label.tif')
        for cfg in CONFIGS:
            f = Path(a.pred) / k / f'{cfg}_states.tif'
            if not f.exists():
                continue
            s = read_masks(f)
            rm = spectral(Path(a.pred) / k / f'{cfg}_reflectance.npy', Path(a.data) / k)
            for stage, name in zip(['direct', 'final'], PAPER_NAME[cfg]):
                row = dict(case_id=k, method=name, stage=stage, rmse6=rm, **score(s[stage], lab))
                if stage == 'final':
                    add = s['final'] & ~s['direct']
                    t, v = lab['label_water'], lab['valid']
                    lake = s['lake_extra']
                    row.update(hcc_added_correct=int((add & t & v).sum()), hcc_added_incorrect=int((add & ~t & v).sum()),
                               hcc_added_unlabeled=int((add & ~v).sum()), hcc_added_in_cloud=int((add & s['cloud']).sum()),
                               open_lake_added_correct=int((lake & t & v).sum()), open_lake_added_incorrect=int((lake & ~t & v).sum()),
                               open_lake_added_unlabeled=int((lake & ~v).sum()))
                rows.append(row)
        for f in sorted((Path(a.comparison) / k).glob('*_water.tif')) if (Path(a.comparison) / k).exists() else []:
            method = f.name[:-len('_water.tif')]
            if method in ('STARFM', 'FSDAF'):       # the base fusion results double as comparison methods
                rm = spectral(Path(a.data) / k / f'base_{method.lower()}.npy', Path(a.data) / k, clip=True)
            else:
                rm = spectral(f.with_name(method + '_reflectance.npy'), Path(a.data) / k)
            rows.append(dict(case_id=k, method=COMPARISON.get(method, method), stage='direct', rmse6=rm, **score(read_masks(f)['water'], lab)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, restval='')
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} rows written to {out}')
    for r in rows:
        if r['method'].startswith('FCFM'):
            print(f"{r['case_id']:45s} {r['method']:9s} IoU {r['iou']:.4f}  new-inundation recall {r['new_recall']:.3f}")
