"""Cloud identification from the predicted spectra, and direct water classification.

The rule uses only the predicted reflectance, the reference Landsat image and the MODIS
QA cloud flag.  No target-date Landsat information is used.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from .model import mndwi

CLOUD_CONFIG = dict(
    blue_min=.12, green_min=.18, red_min=.18, whiteness_max=.30, hot_min=.04, ndvi_max=.40, swir2_min=.03,
    visible_increase_min=.04, strong_increase=.10, reference_bright_min=.14, stable_change_max=.03,
    fringe_green_min=.15, fringe_red_min=.15, fringe_radius_m=120, fringe_ndvi_max=.35,
    resolution_m=30)


def detect_cloud(pr, l0, qa, roi, fringe=True, config=None):
    """Boolean cloud mask: a bright, white spectral core plus a connected fringe.

    pr  predicted target-date reflectance (6, H, W)
    l0  reference Landsat reflectance     (6, H, W)
    qa  MODIS QA cloud flag on the 30 m grid (H, W)
    roi study-area mask (H, W)
    """
    c = CLOUD_CONFIG if config is None else config
    b, g, r, n, s1, s2 = pr
    mean = pr[:3].mean(0)
    change = mean - l0[:3].mean(0)
    white = np.mean(abs(pr[:3] - mean), axis=0) / np.maximum(mean, .01)
    ndvi = (n - r) / np.maximum(n + r, 1e-4)
    hot = b - .5 * r
    persistent = (l0[1] > c['reference_bright_min']) & (l0[2] > c['reference_bright_min']) & (abs(change) < c['stable_change_max'])
    temporal = (change > c['visible_increase_min']) & (qa | (change > c['strong_increase'])) & ~persistent
    spectral = (b > c['blue_min']) & (white < c['whiteness_max']) & (hot > c['hot_min']) & (ndvi < c['ndvi_max']) & (s2 > c['swir2_min'])
    core = (g > c['green_min']) & (r > c['red_min']) & spectral & temporal & roi
    halo = np.zeros_like(roi)
    if fringe and core.any():
        weak = (g > c['fringe_green_min']) & (r > c['fringe_red_min']) & (ndvi < c['fringe_ndvi_max']) & spectral & temporal & roi
        halo = weak & ~core & (distance_transform_edt(~core) * c['resolution_m'] <= c['fringe_radius_m'])
    return core | halo


def classify(pr, l0, qa, roi, threshold=0.0):
    """Direct water classification: (cloud mask, water mask).

    water = MNDWI(pr) > threshold, outside predicted cloud, inside the study area.
    """
    cloud = detect_cloud(pr, l0, qa, roi)
    return cloud, (mndwi(pr) > threshold) & ~cloud & roi
