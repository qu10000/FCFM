"""CT-FM: features, network and inference.

The network is a small per-pixel multilayer perceptron (73 -> 48 -> 24 -> 7, SiLU).
Its seven outputs are one gate logit and six band-wise correction logits.  The
correction is added to the base fusion reflectance and is bounded in two ways:
  * its amplitude is at most 0.25 * gate, where the gate is scaled by the magnitude of
    the MODIS change (zero change -> zero correction);
  * the corrected reflectance is squashed so that it stays inside [0, 1.2].
"""
import numpy as np
import torch
from torch import nn
from scipy.ndimage import uniform_filter

N_FEATURES = 73
CHANGE_SCALE = 0.035      # RMS MODIS change at which the change factor saturates at 1
MAX_CORRECTION = 0.25     # upper bound of the correction amplitude (reflectance units)
REFLECTANCE_MAX = 1.2


def mndwi(p):
    """Modified normalised difference water index from a six-band array (green, SWIR1)."""
    return (p[1] - p[4]) / np.maximum(p[1] + p[4], 1e-4)


def features(l0, c0, ct, base):
    """Per-pixel input features, shape (73, H, W), float32.

    l0   reference-date Landsat reflectance        (6, H, W)
    c0   reference-date MODIS reflectance on the 30 m grid
    ct   target-date MODIS reflectance on the 30 m grid
    base base fusion prediction for the target date (STARFM or FSDAF)

    Layout: 0-5 l0 | 6-11 c0 | 12-17 ct | 18-23 ct-c0 | 24-29 base |
            30-33 MNDWI of l0, c0, ct, base | 34 MNDWI(ct)-MNDWI(c0) |
            35 RMS of the six-band MODIS change | 36 its 9x9 mean |
            37-72 local context (3x3 and 9x9): l0 minus its local mean, local mean of
            base, local mean of the MODIS change.
    """
    delta = ct - c0
    rms = np.sqrt(np.mean(delta ** 2, axis=0))
    ii = [mndwi(np.clip(a, 0, REFLECTANCE_MAX)) for a in [l0, c0, ct, base]]
    core = np.concatenate([l0, c0, ct, delta, base, np.stack(ii), (ii[2] - ii[1])[None],
                           rms[None], uniform_filter(rms, 9)[None]])
    local = []
    for size in [3, 9]:
        blur = lambda a: uniform_filter(a, size=(1, size, size), mode='reflect')
        local.extend([l0 - blur(l0), blur(base), blur(delta)])
    core = np.concatenate([core] + local)
    assert core.shape[0] == N_FEATURES
    return np.asarray(core, dtype='float32')


class Adapter(nn.Module):
    """Bounded residual corrector of the base fusion reflectance."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(len(mean), 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 7))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[0] = -1.5

    def forward(self, f):
        z = self.net(((f - self.mean) / self.std).clamp(-12, 12))
        change = (f[:, 35:36] / CHANGE_SCALE).clamp(0, 1)          # change factor min(1, d / 0.035)
        gate = change * z[:, :1].sigmoid()
        q = f[:, 24:30].clamp(0, REFLECTANCE_MAX)                  # base fusion reflectance
        delta = MAX_CORRECTION * gate * z[:, 1:7].tanh()
        room = torch.where(delta >= 0, REFLECTANCE_MAX - q, q).clamp_min(0)
        p = (q + room * torch.tanh(delta / room.clamp_min(1e-7))).clamp(0, REFLECTANCE_MAX)
        return p, gate, z[:, 0]


def load_model(path):
    """Load one checkpoint; returns (network in eval mode, checkpoint dictionary)."""
    c = torch.load(path, map_location='cpu', weights_only=True)
    assert c['variant'] == 'D', 'only the published CT-FM structure is supported'
    net = Adapter(c['mean'], c['std'])
    net.load_state_dict(c['state_dict'])
    net.eval()
    return net, c


@torch.no_grad()
def predict(l0, c0, ct, base, checkpoints):
    """Target-date six-band reflectance, float32 (6, H, W).

    The outputs of all checkpoints (two random seeds in the paper) are averaged before
    any water classification.  Processing is strip-wise to bound memory use.
    """
    h, w = base.shape[1:]
    out = np.empty_like(base, dtype='float32')
    nets = [load_model(p)[0] for p in checkpoints]
    for row in range(0, h, 128):
        end = min(h, row + 128)
        a = max(0, row - 5)
        b = min(h, end + 5)
        sl = np.s_[:, a:b, :]
        ft = features(l0[sl], c0[sl], ct[sl], base[sl])[:, row - a:end - a, :]
        flat = ft.reshape(ft.shape[0], -1).T
        pred = []
        for start in range(0, len(flat), 32768):
            f = torch.from_numpy(flat[start:start + 32768].copy())
            pred.append(np.mean([m(f)[0].numpy() for m in nets], axis=0))
        out[:, row:end] = np.concatenate(pred).T.reshape(6, end - row, w)
    return out
