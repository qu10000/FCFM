"""File layout of the release and small I/O helpers."""
import csv
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import Affine

ROOT = Path(__file__).resolve().parents[2]            # release root (contains code/, data/, weights/, results/)
CONFIGS = {                                           # configuration -> (base fusion model, checkpoints)
    'CT-S': ('starfm', ['CT-S_seed17.pt', 'CT-S_seed31.pt']),
    'CT-F': ('fsdaf', ['CT-F_seed17.pt', 'CT-F_seed31.pt']),
}
STATE_BANDS = ['roi', 'direct', 'cloud', 'final', 'added', 'lake_extra']


def read_cases(root=ROOT):
    with (Path(root) / 'data/cases.csv').open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load_case(case_dir):
    """Model inputs of one case.  No target-date Landsat data are read here."""
    case_dir = Path(case_dir)
    with np.load(case_dir / 'inputs.npz') as z:
        x = {k: z[k] for k in ['roi', 'reference_landsat', 'reference_modis', 'target_modis', 'qa_cloud']}
    with np.load(case_dir / 'terrain.npz') as z:
        x['dem'], x['slope'] = z['dem'], z['slope']
    x['grid'] = json.loads((case_dir / 'grid.json').read_text(encoding='utf-8'))
    return x


def write_masks(path, masks, roi, grid):
    """Write named boolean masks as a uint8 GeoTIFF (1 = true, 0 = false, 255 = outside the study area)."""
    profile = dict(driver='GTiff', height=roi.shape[0], width=roi.shape[1], count=len(masks), dtype='uint8', nodata=255,
                   crs=grid['crs'], transform=Affine(*grid['transform']), compress='deflate')
    with rasterio.open(path, 'w', **profile) as ds:
        for i, (name, a) in enumerate(masks.items(), 1):
            ds.write(np.where(roi, a, 255).astype('uint8'), i)
            ds.set_band_description(i, name)


def read_masks(path):
    """Read a mask GeoTIFF written by write_masks; returns {band name: boolean array}."""
    with rasterio.open(path) as ds:
        return {name: ds.read(i) == 1 for i, name in enumerate(ds.descriptions, 1)}
