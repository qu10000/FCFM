"""Run FCFM on the packaged inputs.

For every case and both configurations (S: STARFM base, F: FSDAF base) this script
  1. corrects the base fusion reflectance with CT-FM (mean of the two seed checkpoints),
  2. identifies cloud from the predicted spectra and classifies water (MNDWI > 0),
  3. completes the water map with HCC,
and writes  <out>/<case>/<config>_reflectance.npy  (float32, 6 x H x W) and
            <out>/<case>/<config>_states.tif       (uint8 masks, see README).

Examples
    python predict.py                                   # all 27 inputs -> ../output/predict
    python predict.py --case poyang_composite_2020-08-05 --out my_run
"""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
import fcfm
from fcfm.io import ROOT, CONFIGS, read_cases, load_case, write_masks


def compute(case_dir, weights_dir):
    """Yield (configuration, reflectance, masks) for one case without writing anything."""
    x = load_case(case_dir)
    roi, l0, c0, ct, qa = x['roi'], x['reference_landsat'], x['reference_modis'], x['target_modis'], x['qa_cloud']
    modis_water = (ct[1] > ct[4]) & ~qa                 # coarse water signal used by the open-lake rule
    reference_water = fcfm.mndwi(l0) > 0
    for name, (base, files) in CONFIGS.items():
        pred = fcfm.predict(l0, c0, ct, np.load(Path(case_dir) / f'base_{base}.npy'), [Path(weights_dir) / f for f in files])
        cloud, direct = fcfm.classify(pred, l0, qa, roi)
        final, lake_extra = fcfm.hcc(direct, cloud, roi, x['dem'], x['slope'], reference_water, qa, modis_water)
        yield name, pred, dict(roi=roi, direct=direct, cloud=cloud, final=final, added=final & ~direct, lake_extra=lake_extra), x['grid']


def run_case(case_dir, weights_dir, out_dir, save_reflectance=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, pred, masks, grid in compute(case_dir, weights_dir):
        if save_reflectance:
            np.save(out_dir / f'{name}_reflectance.npy', pred)
        write_masks(out_dir / f'{name}_states.tif', masks, masks['roi'], grid)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=str(ROOT / 'data/cases'), help='directory with one sub-directory per case')
    ap.add_argument('--weights', default=str(ROOT / 'weights'))
    ap.add_argument('--out', default=str(ROOT / 'output/predict'))
    ap.add_argument('--case', action='append', help='case id (repeatable); default: all cases in data/cases.csv')
    ap.add_argument('--no-reflectance', action='store_true', help='write only the mask GeoTIFFs')
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cases = a.case or [c['case_id'] for c in read_cases()]
    for k in cases:
        t0 = time.time()
        run_case(Path(a.data) / k, a.weights, Path(a.out) / k, not a.no_reflectance)
        print(f'{k}: done in {time.time() - t0:.1f} s', flush=True)
