"""HCC: height-constrained connectivity completion of the water map.

HCC only adds water pixels; it never removes water from the direct classification and
never changes the reflectance.  It has three steps:

  1. connectivity fill (visible gaps) - gaps enclosed by mapped water are filled when
     they are small, mostly surrounded by water, not higher than the surrounding water
     level plus 1 m and flatter than 5 degrees;
  2. connectivity fill (cloud areas)  - predicted-cloud pixels next to mapped water are
     filled when they lie no higher than the local shoreline elevation, within 900 m of
     mapped water, flatter than 5 degrees, and were water in the reference image (or
     belong to a gap enclosed by water);
  3. open-lake fill - a final rule for residual gaps inside large open-water bodies,
     supported by the coarse MODIS water signal and gated again by local terrain.

Inputs are boolean (H, W) masks on the 30 m grid plus elevation (m) and slope (degrees).
All thresholds are fixed; nothing is tuned per scene and no target-date Landsat data are used.
"""
import warnings
import numpy as np
from scipy import ndimage as nd
from scipy.ndimage import (label, binary_dilation, binary_fill_holes, binary_propagation,
                           find_objects, distance_transform_edt, generate_binary_structure)
from scipy.spatial import cKDTree

CROSS = generate_binary_structure(2, 1)      # 4-neighbour connectivity
BOX = np.ones((3, 3), bool)                  # 8-neighbour connectivity
PIXEL = 30.0                                 # metres
MODIS_PIXEL = 463.3127                       # metres

# step 1
MAX_GAP = 5000            # pixels: largest enclosed gap considered
MAX_VISIBLE_GAP = 500     # pixels: largest gap filled outside cloud
MIN_SURROUND = 0.75       # share of the 2-pixel ring around a gap that must be water
HEIGHT_TOLERANCE = 1.0    # metres above the 75th percentile elevation of the surrounding water
MAX_SLOPE = 5.0           # degrees
# step 2
CLOUD_RULE = dict(mode='reference_closed', tol=0.0, distance=900)


# --------------------------------------------------------------------------- step 1
def _enclosed_gaps(seed, roi, z):
    """Label the gaps enclosed by water and describe their surrounding ring."""
    h, w = roi.shape
    candidate = binary_fill_holes(seed) & ~seed & roi
    ids, n = label(candidate, structure=CROSS)
    sizes = np.bincount(ids.ravel())
    level = np.full(n + 1, -np.inf, np.float32)
    surround = np.zeros(n + 1, np.float32)
    for k, sl in enumerate(find_objects(ids), 1):
        if sl is None or sizes[k] > 10000:
            continue
        ys, xs = sl
        ss = (slice(max(0, ys.start - 3), min(h, ys.stop + 3)), slice(max(0, xs.start - 3), min(w, xs.stop + 3)))
        comp = ids[ss] == k
        ring = binary_dilation(comp, structure=CROSS, iterations=2) & ~comp & roi[ss]
        ringwater = ring & seed[ss]
        if not ringwater.any():
            continue
        surround[k] = ringwater.sum() / max(1, ring.sum())
        level[k] = np.quantile(z[ss][ringwater], .75)
    return dict(ids=ids, sizes=sizes, level=level, surround=surround, candidate=candidate)


# --------------------------------------------------------------------------- step 2
def _shoreline(f):
    """Elevation samples along the open shoreline of every water body (>= 64 pixels)."""
    seed, roi, z, obs = f['seed'], f['roi'], f['z'], f['obs']
    owners, n = label(seed, structure=CROSS)
    sizes = np.bincount(owners.ravel())
    exterior = ~binary_fill_holes(seed) & obs & ~seed & roi        # excludes inner gaps and cloud edges
    shore = seed & binary_dilation(exterior, structure=CROSS) & (f['slope'] < 5) & (sizes[owners] >= 64)
    f['shore_ids'] = owners
    f['shore_trees'] = {}
    f['shore_samples'] = {}
    yy, xx = np.where(shore)
    oid = owners[yy, xx]
    ind = np.argsort(oid)
    yy, xx, oid = yy[ind], xx[ind], oid[ind]
    keys, starts, counts = np.unique(oid, return_index=True, return_counts=True)
    for k, st, ct in zip(keys, starts, counts):
        if ct < 10:
            continue
        y = yy[st:st + ct]
        x = xx[st:st + ct]
        f['shore_trees'][int(k)] = cKDTree(np.c_[y, x])
        f['shore_samples'][int(k)] = z[y, x]


def _cloud_fields(f):
    """Local shoreline water level for cloud pixels near mapped water."""
    _shoreline(f)
    seed, u, roi = f['seed'], f['unknown'], f['roi']
    dist, idx = distance_transform_edt(~seed, return_indices=True)
    owners = f['shore_ids'][tuple(idx)]
    ys, xs = np.where(u & roi & (dist <= 60))
    levels = np.full(seed.shape, np.nan, np.float32)
    owner = owners[ys, xs]
    for k in np.unique(owner):
        k = int(k)
        if k == 0 or k not in f['shore_trees']:
            continue
        sel = np.flatnonzero(owner == k)
        tree = f['shore_trees'][k]
        values = f['shore_samples'][k]
        for start in range(0, len(sel), 12000):
            s = sel[start:start + 12000]
            dd, jj = tree.query(np.c_[ys[s], xs[s]], k=min(32, len(values)), workers=2)
            dd = np.atleast_2d(dd) * PIXEL
            zz = values[jj]
            zz = np.where(dd <= 3000, zz, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)      # rows without any sample within 3 km
                h = np.nanmedian(zz, axis=1)
            h[np.sum(np.isfinite(zz), axis=1) < 10] = np.nan
            levels[ys[s], xs[s]] = h
    return dict(level=levels, distance=dist.astype(np.float32) * PIXEL)


def _cloud_fill(f, rule, base):
    enclosed_unknown = base & f['unknown']
    base = f['seed'] | (base & ~f['unknown'])
    a = _cloud_fields(f)
    h = a['level'] + rule['tol']
    allowed = f['unknown'] & f['roi'] & np.isfinite(h) & (f['z'] <= h) & (a['distance'] <= rule['distance']) & (f['slope'] < 5)
    allowed &= f['reference_water'] | enclosed_unknown
    return binary_propagation(f['seed'], structure=CROSS, mask=base | allowed) & f['roi']


def connectivity_fill(water, cloud, roi, dem, slope, reference_water):
    """Steps 1 and 2.  Returns the water map after the connectivity fill."""
    f = dict(seed=water, unknown=cloud, roi=roi, z=dem, slope=slope, obs=roi & ~cloud, reference_water=reference_water)
    q = _enclosed_gaps(water, roi, dem)
    ids = q['ids']
    geom = q['candidate'] & (q['sizes'][ids] <= MAX_GAP) & (q['surround'][ids] >= MIN_SURROUND)
    allowed = geom & (dem <= q['level'][ids] + HEIGHT_TOLERANCE) & (slope < MAX_SLOPE)
    initial = binary_propagation(water, structure=CROSS, mask=water | allowed) & roi
    filled = _cloud_fill(f, CLOUD_RULE, initial) if cloud.any() else initial
    in_cloud = filled & cloud
    visible = filled & ~cloud & ~water & (q['sizes'][ids] <= MAX_VISIBLE_GAP)
    return binary_propagation(water, structure=CROSS, mask=water | in_cloud | visible) & roi


# --------------------------------------------------------------------------- step 3
def _open_lake_candidates(roi, w, cl, qa, mw, slope):
    """Gaps inside large open-water bodies that the coarse MODIS signal supports as water."""
    lab, n = nd.label(roi & ~w, BOX)
    small = np.bincount(lab.ravel()) <= 900
    small[np.unique(lab[roi & ~nd.binary_erosion(roi, BOX)])] = False
    small[0] = False
    dist = nd.distance_transform_edt(np.pad(w | small[lab], 1))[1:-1, 1:-1] * PIXEL
    idx = np.arange(1, n + 1)
    d = nd.minimum(dist, lab, idx)
    neigh = nd.uniform_filter(w.astype(float), 41, mode='constant')
    med = nd.median(neigh, lab, idx)
    pool, _ = nd.label(w, BOX)
    large = w & (np.bincount(pool.ravel())[pool] >= 2000)
    touch = np.zeros(n + 1, bool)
    touch[np.unique(lab[nd.binary_dilation(large, BOX, iterations=2)])] = True
    geom = (small & touch & np.r_[False, (d >= 2 * MODIS_PIXEL) & (med >= .8)])[lab] & (slope < 5)
    clearfrac = nd.uniform_filter((roi & ~qa).astype(float), 33, mode='constant')
    wetfrac = nd.uniform_filter((roi & mw).astype(float), 33, mode='constant')
    return geom & mw & ~cl, geom & qa & (clearfrac >= .15) & (wetfrac >= .9 * clearfrac)


def _terrain_gate(w, roi, dem, slope, base, qa):
    """Keep open-lake candidates only where the gap is low and flat relative to its water ring."""
    lab, n = nd.label(roi & ~w, BOX)
    expanded = np.zeros_like(w)
    boxes = nd.find_objects(lab)
    for k in np.unique(lab[base]):
        if not k:
            continue
        b = tuple(slice(max(0, s.start - 4), min(m, s.stop + 4)) for s, m in zip(boxes[k - 1], roi.shape))
        z = lab[b] == k
        ring = nd.binary_dilation(z, BOX, iterations=4) & w[b]
        if not ring.any() or not np.isfinite(dem[b][ring]).all():
            continue
        high = dem[b] - np.median(dem[b][ring])
        s = slope[b]
        if np.median(high[z]) > 2 or np.quantile(s[z], .90) > 3:
            continue
        keep = base[b] & z
        extra = keep.copy()
        if keep.sum() >= .5 * z.sum():
            extra |= z & qa[b] & (high <= 2) & (s < 3)
        expanded[b] |= extra
    return expanded


def open_lake_fill(water, cloud, roi, dem, slope, qa, modis_water):
    """Step 3.  Returns the pixels added by the open-lake rule (possibly none)."""
    a, b = _open_lake_candidates(roi, water, cloud, qa, modis_water, slope)
    return _terrain_gate(water, roi, dem, slope, a | b, qa)


# --------------------------------------------------------------------------- full HCC
def hcc(direct_water, cloud, roi, dem, slope, reference_water, qa, modis_water):
    """Complete HCC.  Returns (final water map, pixels added by step 3).

    direct_water     water map from the direct classification of the fused reflectance
    cloud            predicted cloud mask
    reference_water  water in the reference Landsat image (MNDWI > 0)
    qa               MODIS QA cloud flag on the 30 m grid
    modis_water      target MODIS water signal (green > SWIR1) outside QA cloud
    """
    first = connectivity_fill(direct_water, cloud, roi, dem, slope, reference_water)
    extra = open_lake_fill(first, cloud, roi, dem, slope, qa, modis_water)
    assert not (extra & (first | ~roi)).any()
    return first | extra, extra
