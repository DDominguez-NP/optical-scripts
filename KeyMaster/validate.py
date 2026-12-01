# End-to-end validation of KeyMaster on synthetic runs with known periods.
#
#   python validate.py [--only NAME ...] [--workers 4] [--reuse]
#
# Each scenario renders a run with synth.py into synthetic/<name>, analyses it with
# KeyMaster.py and compares the result with the true period:
#   noise-free runs must recover the period to better than 2 ppm;
#   noisy runs must agree within their stated expanded uncertainty (k=2).

import os
import sys
import json
import argparse
import contextlib
import io

import KeyMaster
import synth

SCENARIOS = {
    'clean_edmund_odd2d': dict(profile='edmund59276_metric', grating='odd2d', noise=False,
                               passes=[('fwd', 0), ('rev', 0)], limit_ppm=2.0),
    'noisy_edmund_odd2d': dict(profile='edmund59276_metric', grating='odd2d', noise=True,
                               passes=[('fwd', 0), ('rev', 0), ('fwd', 180)]),
    'noisy_sm4_all2d_left': dict(profile='sm4', grating='all2d', noise=True, increases_to='left',
                                 passes=[('fwd', 0), ('rev', 0)],
                                 grating_centre_um=(12500.0 - 4.2, 3.3)),
    'noisy_edmund_mixed2d_xy': dict(profile='edmund59276_metric', grating='mixed2d', noise=True,
                                    passes=[('fwd', 0), ('rev', 0), ('fwd', 90), ('rev', 270)]),
    'noisy_edmund_odd1d': dict(profile='edmund59276_metric', grating='odd1d', noise=True,
                               passes=[('fwd', 0), ('rev', 0)]),
}


def run_scenario(name, spec, workers, reuse):
    out = os.path.join(KeyMaster.SCRIPT_DIR, 'synthetic', name)
    spec = dict(spec)
    limit = spec.pop('limit_ppm', None)
    cfg = synth.Synth(seed=sum(map(ord, name)), **spec)
    if not (reuse and os.path.exists(os.path.join(out, 'truth.json'))):
        print(f"[{name}] rendering {len(cfg.passes) * cfg.n_stops} images ...")
        synth.make_run(out, cfg, workers)
    truth = json.load(open(os.path.join(out, 'truth.json')))
    print(f"[{name}] analysing ...")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res, out_dir = KeyMaster.run(KeyMaster.argparse.Namespace(
            config=os.path.join(out, 'config.ini'), run=None, images=None, cert=None, out=None,
            workers=workers))
    ok = True
    lines = []
    for ax in res['axes']:
        true = truth['period_x_um'] if ax['axis'] == 'x' else truth['period_y_um']
        if 'error' in ax:
            lines.append(f"  {ax['axis']}: ERROR {ax['error']}")
            ok = False
            continue
        err_ppm = (ax['period_20C_um'] / true - 1) * 1e6
        U = ax['U_k2_ppm']
        if limit is not None:
            good = abs(err_ppm) < limit
            crit = f"|error| < {limit} ppm"
        else:
            good = abs(err_ppm) <= U
            crit = f"|error| <= U = {U:.1f} ppm"
        ok &= good
        stat = [b for b in ax['budget'] if b['term'].startswith('statistical')][0]
        lines.append(f"  {ax['axis']}: measured {ax['period_20C_um']:.5f} um, true {true:.5f} um,"
                     f" error {err_ppm:+.2f} ppm ({crit}) -> {'OK' if good else 'FAIL'};"
                     f" fit sigma {ax['fit_sigma_um'] * 1e3:.1f} nm, statistical "
                     f"{stat['U_k2_ppm']:.1f} ppm (k=2), counting lattice "
                     f"{ax['effective_lattice']}, gap {ax['gap_magnification_ppm']:+.0f} ppm,"
                     f" {ax['n_used']}/{ax['n_stops']} stops")
        for c in ax['consistency']:
            lines.append(f"     {c['groups']}: z = {c['z']:+.2f}")
    if res['n_failed']:
        lines.append(f"  {res['n_failed']} images failed: " + "; ".join(res['stops_flagged'][:3]))
        ok = False
    print(f"[{name}] {'PASS' if ok else 'FAIL'}  ({res['run_time_s']:.0f} s, {out_dir})")
    print("\n".join(lines))
    return ok


# Stage mode: the stage readout is the length reference. A known stage scale error passes into
# the result (it cannot be seen from the images); everything else must be removed: the Keyence
# um/px error, the stage/camera axes and rotation, backlash and stage noise.
STAGE_SCENARIOS = {
    'stage_all2d': dict(period_um=113.73, grating='all2d', keyence_err_ppm=1600.0,
                        stage_err_ppm=0.0, cam_axes=((-1, 0), (0, 1)), cam_rot_deg=0.3,
                        backlash_um=3.0, orders='all'),
    'stage_odd2d_swapped': dict(period_um=242.12, grating='odd2d', keyence_err_ppm=-800.0,
                                stage_err_ppm=-300.0, cam_axes=((0, 1), (1, 0)),
                                cam_rot_deg=-0.5, backlash_um=-2.0, orders='odd'),
}


def run_stage_scenario(name, spec, workers, reuse):
    import stage
    out = os.path.join(KeyMaster.SCRIPT_DIR, 'synthetic', name)
    spec = dict(spec)
    orders = spec.pop('orders')
    if not (reuse and os.path.exists(os.path.join(out, 'truth.json'))):
        print(f"[{name}] rendering 20 images ...")
        stage.make_synthetic(out, seed=sum(map(ord, name)), **spec)
    truth = json.load(open(os.path.join(out, 'truth.json')))
    print(f"[{name}] analysing ...")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res, out_dir = KeyMaster.main([
            '--stage', os.path.join(out, '*.tif'), '--stage-table',
            os.path.join(out, 'stage_table.csv'), '--period', str(truth['period_um']),
            '--orders', orders, '--grating-name', name, '--temp', '20',
            '--out', os.path.join(out, 'output'), '--workers', str(workers)])
    terms = res['budget_k1_ppm']
    u_wo = sum(v ** 2 for k, v in terms.items() if not k.startswith('stage scale')) ** 0.5
    err = (res['period_20C_um'] / truth['expected_um'] - 1) * 1e6
    U_wo = 2 * u_wo
    checks = [
        (abs(err) <= max(U_wo, 2.0), f"period {res['period_20C_um']:.5f} um vs expected "
                                     f"{truth['expected_um']:.5f} um: {err:+.2f} ppm "
                                     f"(limit {max(U_wo, 2.0):.1f} ppm without the stage-scale term)"),
        (abs(res['stage_to_image']['rotation_deg'] - truth['cam_rot_deg']) < 0.05,
         f"stage/camera rotation {res['stage_to_image']['rotation_deg']:+.3f} deg vs "
         f"{truth['cam_rot_deg']:+.3f}"),
        (res['backlash_um'] is not None and abs(res['backlash_um'] - truth['backlash_um']) < 0.6,
         f"backlash {res['backlash_um']:+.2f} um vs {truth['backlash_um']:+.2f}"),
        (res['n_failed'] == 0 and res['n_used'] == res['n_stops'],
         f"{res['n_used']}/{res['n_stops']} stops used, {res['n_failed']} failed"),
    ]
    expect_ko = (1 + truth['stage_err_ppm'] * 1e-6) ** -1 / (1 + truth['keyence_err_ppm'] * 1e-6) - 1
    lines = [f"  {'OK  ' if g else 'FAIL'} {t}" for g, t in checks]
    lines.append(f"       stage vs Keyence pixel scale {res['stage_vs_keyence_scale_ppm']:+.0f} ppm "
                 f"(expected {expect_ko * 1e6:+.0f}); fit sigma {res['fit_sigma_um'] * 1e3:.0f} nm;"
                 f" lattice {res['effective_lattice']}")
    ok = all(g for g, _ in checks)
    print(f"[{name}] {'PASS' if ok else 'FAIL'}  ({res['run_time_s']:.0f} s, {out_dir})")
    print("\n".join(lines))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--reuse', action='store_true', help="reuse already rendered runs")
    a = ap.parse_args()
    names = a.only or list(SCENARIOS) + list(STAGE_SCENARIOS)
    results = {n: (run_stage_scenario(n, STAGE_SCENARIOS[n], a.workers, a.reuse)
                   if n in STAGE_SCENARIOS else run_scenario(n, SCENARIOS[n], a.workers, a.reuse))
               for n in names}
    print()
    for n, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {n}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == '__main__':
    main()
