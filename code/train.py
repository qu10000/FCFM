"""Train the four CT-FM checkpoints (configurations S and F, seeds 17 and 31).

Training samples: 288,000 pixels from nine Landsat-MODIS date pairs at Poyang Lake
(2017-2018).  Checkpoint selection: three date pairs of 2019.  No image of 2020 or of the
Brazil and Sudan cases is used.  Each run takes 1,600 optimiser steps (batch 2,048) and
keeps the step with the best validation score among the evaluations made every 200 steps.

Loss = L1 reflectance error
       + 0.3 * excess error over the base fusion on unchanged pixels
       + w * (BCE + 0.5 * soft-IoU + 0.5 * boundary BCE) on the MNDWI-derived water probability
       + 0.001 * BCE of the change-gate logit,
with w = 0.03 for S (STARFM base) and w = 0.01 for F (FSDAF base).

Example
    python train.py --out ../output/weights
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from fcfm.model import Adapter
from fcfm.io import ROOT

STEPS = 1600
WATER_WEIGHT = {'starfm': .03, 'fsdaf': .01}
SEEDS = [17, 31]
NAME = {'starfm': 'CT-S', 'fsdaf': 'CT-F'}


def metric_key(a):
    return a['selection_score'], -a['rmse6']


@torch.no_grad()
def validate(net, ft, y, classes, cases):
    """Validation score: mean water IoU over the validation date pairs, penalised when the
    RMSE (all pixels, or unchanged pixels) exceeds 1.05 times that of the base fusion."""
    outputs = []
    for start in range(0, len(ft), 16384):
        outputs.append(net(ft[start:start + 16384])[0])
    p = torch.cat(outputs)
    water = p[:, 1] > p[:, 4]
    truth = y[:, 1] > y[:, 4]
    ss = []
    for ci in torch.unique(cases):
        v = cases == ci
        stable = v & ((classes == 0) | (classes == 3))
        e = (p - y).square().mean(1)
        be = (ft[:, 24:30] - y).square().mean(1)
        iou = float((water & truth & v).sum() / ((water | truth) & v).sum().clamp_min(1))
        rmse = float(e[v].mean().sqrt())
        ratio = float((e[v].mean() / be[v].mean().clamp_min(1e-10)).sqrt())
        sr = float((e[stable].mean() / be[stable].mean().clamp_min(1e-10)).sqrt())
        ss.append(dict(case=int(ci), iou=iou, rmse6=rmse, ratio=ratio, stable_ratio=sr))
    score = float(np.mean([a['iou'] - .20 * max(a['ratio'] - 1.05, 0) - .20 * max(a['stable_ratio'] - 1.05, 0) for a in ss]))
    return dict(selection_score=score, direct_iou=float(np.mean([a['iou'] for a in ss])), rmse6=float(np.mean([a['rmse6'] for a in ss])), cases=ss)


def train(base, seed, data_dir, out_dir):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    weight = WATER_WEIGHT[base]
    dest = Path(out_dir) / f'{NAME[base]}_seed{seed}.pt'
    with np.load(Path(data_dir) / f'train_{base}.npz') as z:
        ft = torch.from_numpy(z['features'])
        ident = torch.from_numpy(z['identity'])
        y = torch.from_numpy(z['truth'])
        ref = torch.from_numpy(z['reference_truth'])
        cl = torch.from_numpy(z['classes'])           # 0 stable land, 1 land to water, 2 water to land, 3 stable water
        boundary = torch.from_numpy(z['boundary'])
    with np.load(Path(data_dir) / f'validation_{base}.npz') as z:
        vf = torch.from_numpy(z['features'])
        vy = torch.from_numpy(z['truth'])
        vc = torch.from_numpy(z['classes'])
        vi = torch.from_numpy(z['case'])
    mean = ft.mean(0).numpy()
    std = ft.std(0).clamp_min(.01).numpy()
    net = Adapter(mean, std)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00008)
    best = (-float('inf'), 0)
    hist = []
    started = time.time()
    for step in range(STEPS + 1):
        if step:
            ids = torch.randint(len(ft), (2048,))
            f = ft[ids].clone()
            yy = y[ids].clone()
            cc = cl[ids].clone()
            bd = boundary[ids].clone()
            # 10% identity examples: target MODIS = reference MODIS, the answer is the reference Landsat image
            identity = torch.rand(2048) < .10
            f[identity] = ident[ids][identity]
            yy[identity] = ref[ids][identity]
            cc[identity] = 3 * (yy[identity, 1] > yy[identity, 4]).long()
            bd[identity] = False
            p, g, z = net(f)
            stable = (cc == 0) | (cc == 3)
            err = (p - yy).abs()
            excess = F.relu(err - (f[:, 24:30] - yy).abs() - .002)
            logits = ((p[:, 1] - p[:, 4]) / (p[:, 1] + p[:, 4]).clamp_min(1e-4) / .10).clamp(-15, 15)
            target = (yy[:, 1] > yy[:, 4]).float()
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
            prob = logits.sigmoid()
            siou = 1 - (prob * target).sum() / ((prob + target - prob * target).sum().clamp_min(1))
            loss = err.mean() + .3 * excess[stable].mean() + .001 * F.binary_cross_entropy_with_logits(z, ((cc == 1) | (cc == 2)).float())
            loss = loss + weight * (bce.mean() + .5 * siou + .5 * (bce[bd].mean() if bd.any() else bce.mean()))
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            schedule.step()
        if step % 200 == 0:
            net.eval()
            row = validate(net, vf, vy, vc, vi)
            row.update(step=step, seconds=time.time() - started)
            hist.append(row)
            if metric_key(row) > best:
                best = metric_key(row)
                torch.save(dict(state_dict=net.state_dict(), mean=mean.tolist(), std=std.tolist(), variant='D', water_weight=weight,
                                seed=seed, base=base, step=step, validation=row), dest)
            net.train()
            print(f'{NAME[base]} seed {seed} step {step:4d}  validation IoU {row["direct_iou"]:.5f}  RMSE6 {row["rmse6"]:.5f}  score {row["selection_score"]:.5f}', flush=True)
    dest.with_suffix('.history.json').write_text(json.dumps(hist, indent=2), encoding='utf-8')
    return dest


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=str(ROOT / 'data/training'))
    ap.add_argument('--out', default=str(ROOT / 'output/weights'))
    ap.add_argument('--reference', default=str(ROOT / 'weights'), help='published checkpoints to compare with')
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for base in ['starfm', 'fsdaf']:
        for seed in SEEDS:
            f = train(base, seed, a.data, a.out)
            new = torch.load(f, map_location='cpu', weights_only=True)
            ref_file = Path(a.reference) / f.name
            msg = f'{f.name}: selected step {new["step"]}'
            if ref_file.exists():
                ref = torch.load(ref_file, map_location='cpu', weights_only=True)
                diff = max(float((new['state_dict'][k].float() - v.float()).abs().max()) for k, v in ref['state_dict'].items())
                msg += f' (published: step {ref["step"]}); largest parameter difference {diff:.3g}'
            print(msg, '| sha256', hashlib.sha256(f.read_bytes()).hexdigest()[:16], flush=True)
