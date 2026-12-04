"""FCFM: Fusion-Connectivity Flood Mapping.

Two stages:
  1. CT-FM  - change-guided temporal fusion model: a bounded spectral correction of a
              base fusion result (STARFM or FSDAF) driven by the MODIS reflectance change.
  2. HCC    - height-constrained connectivity completion of the water map.

Band order of every six-band array: blue, green, red, NIR, SWIR1, SWIR2
(surface reflectance, unitless, nominally 0-1).
"""
from .model import N_FEATURES, mndwi, features, Adapter, load_model, predict
from .cloud import CLOUD_CONFIG, detect_cloud, classify
from .hcc import connectivity_fill, open_lake_fill, hcc
from .metrics import confusion, rmse6, change_strata

__version__ = "1.0.0"
