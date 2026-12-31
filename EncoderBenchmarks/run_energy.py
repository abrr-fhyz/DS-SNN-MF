"""Energy per scan of the trained encoders, from measured spikes on held-out scans.

    python EncoderBenchmarks/run_energy.py --configs snn_v2_all_vol cnn_all_vol snn_current_all_vol
    python EncoderBenchmarks/run_energy.py --configs ... --gpu        # also measure real GPU power
    python EncoderBenchmarks/run_energy.py --pipeline runs/oasis3_full_...   # MRI, PET, CT and their total

``--configs`` needs the checkpoints written by ``run_tune_snn.py --test``. ``--pipeline`` takes the encoders
of a ``main.py`` run and compares each with a CNN of the same shape (views 2 and 3). Four views, from most to least
favourable to the SNN:

1. ``arith fp32``  the usual paper estimate: 4.6 pJ per multiply-add (MAC), 0.9 pJ per addition (AC).
2. ``arith int8``  same counts with 8-bit weights: MAC 0.3 pJ, AC 0.1 pJ. Multiplication is cheap here.
3. ``+ memory``    int8 plus reading weights / activations and updating membrane potentials in SRAM.
4. GPU             measured board power x time (idle subtracted). GPUs do not exploit spikes.

All 45 nm, 0.9 V (Horowitz, ISSCC 2014): fp32 add 0.9 / mult 3.7, int8 mult 0.2, int32 add 0.1,
32-bit read from an 8 KB SRAM 5 pJ (scaled by word width). Counted for every network:

* synapses: real-valued inputs cost a MAC; spikes cost one AC per synapse per spike. An input of 2
  (SEW-ADD) is two spikes.
* ``cnn skip0``: a CNN accelerator can also skip zeros left by ReLU, so that row is shown too.
* neurons: each PLIF update is one MAC (decay x potential + input) and one AC (threshold) per step.
* normalisation: GroupNorm needs statistics of every scan, so 2 MACs per element. BatchNorm folds
  into the weights and is free.
* memory (view 3): MAC = 8-bit weight + 8-bit input read; AC = 8-bit weight read + 16-bit potential
  read and write; neuron update = 16-bit read and write; CNN activation = 8-bit write. No data
  reuse is assumed for either side. This is a simple model, not a chip simulation.
"""
import argparse
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import cfg  # noqa: E402
from EncoderBenchmarks.common import RESULTS_DIR, load_mri_only_sequences, log  # noqa: E402
from EncoderBenchmarks.run_tune_snn import Net, Visits  # noqa: E402
from MODULE.DataModule import load_dataset, load_volume_tensor, make_stratified_folds  # noqa: E402
from MODULE.FusionModule import extract_view  # noqa: E402
from MODULE.SNNModule import PLIFNeuron, SNN3DEncoderV2  # noqa: E402

SRAM_BIT = 5.0 / 32                                        # pJ per bit
MAC_MEM, AC_MEM = 16 * SRAM_BIT, (8 + 2 * 16) * SRAM_BIT   # per synaptic operation
NEURON_MEM, WRITE8 = 2 * 16 * SRAM_BIT, 8 * SRAM_BIT


def load(name, fold, seed=0):
    blob = torch.load(RESULTS_DIR / 'tuned' / f'{name}_s{seed}' / f'fold{fold}.pt', map_location=cfg.DEVICE)
    model = Net(blob['config']).to(cfg.DEVICE)
    model.load_state_dict(blob['state'])
    return model.eval(), blob['config']


@torch.no_grad()
def count(model, X):
    """Operations per scan. Every call of every layer is counted, so repeated steps count repeatedly."""
    n = dict(mac=0.0, mac_nz=0.0, ac=0.0, syn_dense=0.0, neuron=0.0, norm=0.0, act=0.0)
    spikes, updates, hooks = [0.0], [0.0], []

    def conv(m, inp, out):
        x, dense = inp[0], m.weight[0].numel() * out[0].numel() * len(out)
        if bool((x == x.round()).all()) and spiking:
            n['ac'] += dense * float(x.mean())
            n['syn_dense'] += dense
        else:
            n['mac'] += dense
            n['mac_nz'] += dense * float((x != 0).float().mean())
            n['act'] += out.numel()

    def plif(m, inp, out):
        n['neuron'] += out[0].numel()
        spikes[0] += float(out[0].sum())
        updates[0] += out[0].numel()

    spiking = any(isinstance(m, PLIFNeuron) for m in model.modules())
    for m in model.encoder.modules():
        if isinstance(m, nn.Conv3d):
            hooks.append(m.register_forward_hook(conv))
        elif isinstance(m, PLIFNeuron):
            hooks.append(m.register_forward_hook(plif))
        elif isinstance(m, nn.GroupNorm):
            hooks.append(m.register_forward_hook(lambda m, i, o: n.__setitem__('norm', n['norm'] + 2 * o.numel())))
    for x in X.split(8):
        model.encoder(x.float())
    for h in hooks:
        h.remove()
    out = {k: v / len(X) for k, v in n.items()}
    out['rate'] = spikes[0] / updates[0] if updates[0] else float('nan')
    return out


def energy(n, skip_zeros=False):
    """mJ per scan for views 1-3. Neuron updates and normalisation are included in all three."""
    mac = n['mac_nz'] if skip_zeros else n['mac']
    all_mac, all_ac = mac + n['norm'] + n['neuron'], n['ac'] + n['neuron']
    int8 = all_mac * 0.3 + all_ac * 0.1
    memory = mac * MAC_MEM + n['ac'] * AC_MEM + n['neuron'] * NEURON_MEM + n['act'] * WRITE8 + n['norm'] * MAC_MEM
    return {'synapses_only_fp32': (mac * 4.6 + n['ac'] * 0.9) * 1e-9,
            'arith_fp32': (all_mac * 4.6 + all_ac * 0.9) * 1e-9, 'arith_int8': int8 * 1e-9,
            'int8_memory': (int8 + memory) * 1e-9}


def _power():
    out = subprocess.run(['nvidia-smi', '--query-gpu=power.draw', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    return float(out.split('\n')[0])


@torch.no_grad()
def gpu_measure(model, x, idle, seconds=12.0):
    """(ms, mJ above idle) per scan at batch 8, fp32."""
    samples, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            samples.append(_power())
            time.sleep(0.1)

    for _ in range(20):
        model.encoder(x)
    torch.cuda.synchronize()
    thread = threading.Thread(target=sample)
    t0, done = time.time(), 0
    thread.start()
    while time.time() - t0 < seconds:
        model.encoder(x)
        torch.cuda.synchronize()
        done += len(x)
    took = time.time() - t0
    stop.set()
    thread.join()
    watts = float(np.mean(samples[len(samples) // 4:]))        # skip the ramp-up
    return took / done * 1e3, (watts - idle) * took / done * 1e3, watts


def pipeline_table(run_dirs, scans):
    """Energy of the pipeline's own encoders on their test scans, against same-shape CNNs."""
    sequences, rows = load_dataset(), {}
    for source in ('mri', 'pet', 'ct'):
        prefix = 'shared_encoder.' if source == 'mri' else f'{source}_encoder.'
        norm, snn, cnn = 'bn' if source == 'mri' else cfg.PET_CT_NORM, [], []
        for path in sorted(p for d in run_dirs for p in Path(d).glob('fold_r*f*_best.pt')):
            state = {k[len(prefix):]: v for k, v in torch.load(path, map_location='cpu').items() if k.startswith(prefix)}
            if not state:
                continue
            r, f = map(int, re.match(r'fold_r(\d+)f(\d+)', path.name).groups())
            test = make_stratified_folds(sequences, cfg.N_FOLDS, cfg.SPLIT_SEED + r - 1, cfg.CV_VAL_FRAC)[f - 1]['test']
            ids = [v[f'{source}_id'] for i in test for v in sequences[i][-1:] if v.get(f'{source}_id')][:scans]
            X = torch.stack([load_volume_tensor(i, 1) for i in ids]).to(cfg.DEVICE)
            X = extract_view(X, *cfg.MRI_VIEWS.values(), cfg.VIEW_SHAPE) if source == 'mri' else \
                F.interpolate(X, size=cfg.VIEW_SHAPE, mode='trilinear', align_corners=False)
            for out, kw in ((snn, {}), (cnn, dict(spiking=False, T=1))):
                model = nn.Module()
                model.encoder = SNN3DEncoderV2(norm=norm, **kw)
                if not kw:
                    model.encoder.load_state_dict(state)
                out.append(count(model.to(cfg.DEVICE).eval(), X))
        if snn:
            mean = [{k: float(np.mean([c[k] for c in counts])) for k in counts[0]} for counts in (snn, cnn)]
            rows[source] = {'folds': len(snn), 'rate': mean[0]['rate'], 'snn': energy(mean[0]), 'cnn': energy(mean[1])}
    if len(rows) > 1:
        rows['total'] = {net: {k: sum(r[net][k] for r in rows.values()) for k in rows['mri' if 'mri' in rows else 'pet'][net]}
                         for net in ('snn', 'cnn')}
    for view, title in (('arith_fp32', '32-bit arithmetic'), ('int8_memory', '8-bit arithmetic + memory')):
        log.info(f"\n  {title}\n  {'source':<8}{'folds':>6}{'firing':>9}{'CNN mJ':>9}{'SNN mJ':>9}{'saved mJ':>10}{'saved':>8}")
        for source, r in rows.items():
            c, s = r['cnn'][view], r['snn'][view]
            log.info(f"  {source:<8}{r.get('folds', ''):>6}{format(r['rate'], '.1%') if 'rate' in r else '':>9}"
                     f"{c:>9.3f}{s:>9.3f}{c - s:>10.3f}{1 - s / c:>8.0%}")
    out = RESULTS_DIR / 'tuned' / 'energy_pipeline.json'
    out.write_text(json.dumps(rows, indent=2))
    log.info(f"\n  Written to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--configs', nargs='+', default=[])
    p.add_argument('--pipeline', nargs='+', metavar='RUN_DIR', help='runs of main.py to measure instead of --configs')
    p.add_argument('--reference', default='cnn_v2_all_vol')
    p.add_argument('--scans', type=int, default=16, help='held-out scans per fold')
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if args.pipeline:
        return pipeline_table(args.pipeline, args.scans)
    if not args.configs:
        p.error('give --configs or --pipeline')
    sequences = load_mri_only_sequences()
    d, folds = Visits(sequences), make_stratified_folds(sequences)
    rows = {}
    for name in dict.fromkeys([args.reference, *args.configs]):
        counts = []
        for k, fold in enumerate(folds, 1):
            model, c = load(name, k)
            idx = torch.as_tensor(d.pick(fold['test'][:args.scans], 'last'), device=d.X.device)
            counts.append(count(model, d.X[idx]))
        n = {key: float(np.mean([c_[key] for c_ in counts])) for key in counts[0]}
        rows[name] = {'ops': n, 'energy_mJ': energy(n), 'params': sum(q.numel() for q in model.encoder.parameters())}
        if n['ac'] == 0:
            rows[f'{name} skip0'] = {'ops': n, 'energy_mJ': energy(n, True), 'params': rows[name]['params']}
    ref = rows[args.reference]['energy_mJ']
    log.info(f"\n  {'encoder':<30}{'MAC (M)':>9}{'AC (M)':>9}{'rate':>7} | mJ per scan (x = {args.reference} / this)")
    for name, r in rows.items():
        n, e = r['ops'], r['energy_mJ']
        log.info(f"  {name:<30}{(n['mac'] + n['norm'] + n['neuron']) / 1e6:>9.0f}{(n['ac'] + n['neuron']) / 1e6:>9.0f}{n['rate']:>7.3f} | "
                 + ' | '.join(f"{k} {v:.3f} ({ref[k] / v:.1f}x)" for k, v in e.items()))
    for name, r in rows.items():
        n = r['ops']
        if n['ac']:
            # firing rate at which synapse energy equals the CNN's, everything else unchanged
            per_rate = n['ac'] / n['rate']
            fixed = {k: energy({**n, 'ac': 0.0})[k] for k in ref}
            unit = {'synapses_only_fp32': 0.9e-9, 'arith_fp32': 0.9e-9, 'arith_int8': 0.1e-9, 'int8_memory': (0.1 + AC_MEM) * 1e-9}
            r['break_even_rate'] = {k: max((ref[k] - fixed[k]) / (per_rate * unit[k]), 0.0) for k in ref}
            log.info(f"  {name:<30} break-even firing rate: " + ', '.join(f"{k} {v:.2f}" for k, v in r['break_even_rate'].items()))
    if args.gpu:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
        torch.cuda.empty_cache()
        time.sleep(8)
        idle = float(np.mean([_power() for _ in range(20)]))
        x = d.X[:8].float()
        for name in [r for r in rows if not r.endswith('skip0')]:
            ms, mj, watts = gpu_measure(load(name, 1)[0], x, idle)
            rows[name]['gpu'] = {'ms_per_scan': ms, 'mJ_per_scan_above_idle': mj, 'watts': watts, 'idle_watts': idle}
            log.info(f"  {name:<30} GPU {ms:.2f} ms, {mj:.0f} mJ per scan above idle ({watts:.0f} W, idle {idle:.0f} W)")
    out = RESULTS_DIR / 'tuned' / 'energy.json'
    out.write_text(json.dumps(rows, indent=2))
    log.info(f"  Written to {out}")


if __name__ == '__main__':
    main()
