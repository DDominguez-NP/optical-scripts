# ArgusEye: diffraction-angle measurement of a DOE by substitution against a reference grating.
#
# Given a camera image of the reference grating and one of the sample, both taken through the
# same Fourier lens and camera without changes in between, this script:
#   1. Finds, indexes and centroids the spot grids in both images (spots.py).
#   2. Calibrates the camera in angle from the reference, whose period is known (lattice.py):
#      focal length in pixels, rotation and Brown-Conrady lens distortion (k1 by default).
#   3. Fits the sample's spot lattice in direction cosines with that calibration, giving the
#      sample period along both grating axes.
#   4. Reports, per axis, the angle between the -1 and +1 orders, the angle between neighbouring
#      spots, the full angle between the outermost spots, and their uncertainties.
#   5. Writes results.json, per-spot CSVs and plots to a time-stamped output folder.
#
# Reference at several rotations (--ref-rotations): the reference grating shot at several angles
# about the beam (file names carry 'Rot<deg>', e.g. MS460-Rot045-Seq1-...raw, darks 'Dark'), fitted
# together with one shared camera. Without --sample this calibrates only and writes
# camera_calibration.json; [camera] calibration_file then holds its principal point and
# distortion fixed when a later session has only a single reference image.
#
# Spots cut by the sensor edge or saturated are kept out of the fits. Angles are reported at the
# wavelength in config.ini; the camera scale cancels, so the laser's actual wavelength does not
# enter as long as both images were taken with the same laser.
#
# File paths and options are read from config.ini, located next to this script, and can be
# overridden on the command line (python ArgusEye.py --help).

import os
import re
import sys
import csv
import glob
import json
import argparse
import configparser
from dataclasses import asdict
from datetime import datetime

import numpy as np

import sources
import spots
import lattice

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_configuration(config_file=os.path.join(SCRIPT_DIR, "config.ini")):
    if not os.path.exists(config_file):
        print(f"[!] Configuration file not found: {config_file}")
        sys.exit(1)
    config = configparser.ConfigParser(inline_comment_prefixes=(';', '#'))
    config.read(config_file)
    return config


def _get_float(section, key):
    """A float from config, or None when the key is missing or blank."""
    value = section.get(key, fallback='').strip()
    return float(value) if value else None


def _resolve(path):
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(SCRIPT_DIR, path))


def _split_paths(text):
    """Comma-separated paths; entries with * or ? are wildcard patterns, expanded in sorted order."""
    paths = []
    for p in (p.strip() for p in text.split(',')):
        if not p:
            continue
        path = _resolve(p)
        if glob.has_magic(path):
            matches = sorted(glob.glob(path))
            if not matches:
                raise FileNotFoundError(f"No files match {path}")
            paths.extend(matches)
        elif not os.path.exists(path):
            raise FileNotFoundError(f"Image file not found: {path}")
        else:
            paths.append(path)
    return paths


def read_period_file(path):
    """
    Reference period from a KeyMaster grating_period.json. KeyMaster's x is ArgusEye's x (the
    reference's nx direction); while y is not measured, x is used for y with the same uncertainty
    (fully correlated). Returns period_x, period_y (um), u_x, u_y (relative) and the file contents.
    """
    with open(path) as f:
        data = json.load(f)
    period_x, u_x = data['period_x_um'], data['u_period_x_ppm'] * 1e-6
    if data.get('y_measured') and data.get('period_y_um') is not None:
        period_y, u_y = data['period_y_um'], data['u_period_y_ppm'] * 1e-6
    else:
        period_y, u_y = period_x, u_x
    return period_x, period_y, u_x, u_y, data


def reference_period(ref_cfg, nx, ny, wavelength_nm):
    """
    lambda / period of the reference along x and y, their relative uncertainties, where they
    came from, and whether the result is interim (reference not traceably measured).
    Priority: KeyMaster period_file, then period_um from config, then the nominal separation.
    """
    lam_um = wavelength_nm * 1e-3
    path = ref_cfg.get('period_file', fallback='').strip()
    if path:
        path = _resolve(path)
        period_x, period_y, u_x, u_y, data = read_period_file(path)
        interim = not data.get('traceable', False)
        source = (f"KeyMaster period {period_x:.3f} x {period_y:.3f} um"
                  + ("" if data.get('y_measured') else " (y = x, y not measured)")
                  + f", {data.get('length_reference', 'length reference not given')}")
        return dict(sin_x=lam_um / period_x, sin_y=lam_um / period_y, u_rel=np.array([u_x, u_y]),
                    source=source, interim=interim, period_file=path,
                    interim_reason="reference period is not traceable (KeyMaster traceable = false)"
                    if interim else None)

    u_ppm = _get_float(ref_cfg, 'period_uncertainty_ppm') or 0.0
    period_x = _get_float(ref_cfg, 'period_um')
    if period_x:
        period_y = _get_float(ref_cfg, 'period_y_um') or period_x
        return dict(sin_x=lam_um / period_x, sin_y=lam_um / period_y,
                    u_rel=np.array([u_ppm, u_ppm]) * 1e-6,
                    source=f"period {period_x} x {period_y} um from config.ini",
                    interim=False, period_file=None, interim_reason=None)

    sep_x = _get_float(ref_cfg, 'separation_deg')
    if sep_x is None:
        raise ValueError("[reference] needs period_file, period_um or separation_deg")
    sep_y = _get_float(ref_cfg, 'separation_y_deg') or sep_x

    def sin_step(sep, count):
        # Neighbouring spots are orders -1/+1 for an even count, 0/+1 for an odd count
        return np.sin(np.radians(sep / 2 if count % 2 == 0 else sep))
    return dict(sin_x=sin_step(sep_x, nx), sin_y=sin_step(sep_y, ny),
                u_rel=np.array([u_ppm, u_ppm]) * 1e-6,
                source=f"nominal separation {sep_x} x {sep_y} deg", interim=True, period_file=None,
                interim_reason="reference period is the datasheet nominal, not a measurement")


def _detection_args(det):
    return dict(threshold_sigma=det.getfloat('threshold_sigma', 8.0),
                min_area=det.getint('min_area_px', 20),
                saturation_fraction=det.getfloat('saturation_fraction', 0.98))


ROT_RE = re.compile(r'rot[-_ ]?(\d+(?:\.\d+)?)|(?<![\d.])(\d+(?:\.\d+)?)[-_ ]?deg', re.I)
SEQ_RE = re.compile(r'seq[-_ ]?(\d+)', re.I)
ROTATION_MISMATCH_DEG = 5.0    # a fitted rotation this far from the nominal is reported
SAMPLE_RMS_WARN_RATIO = 1.5   # sample fit rms this many times the reference's: pattern not on the reference plane


def rotation_sets(args):
    """
    Groups reference images by their nominal rotation from the file names ('Rot045' or '45deg';
    the mount's dial reading works, only the differences matter),
    and by sequence ('Seq2') when the same rotation was shot more than once. Files with 'dark' in
    the name are the dark frames of their group; a group without one borrows a dark of the same
    rotation. args: folders, files or wildcard patterns; in a folder, files without a rotation in
    the name are skipped.
    """
    files = []
    for a in args:
        a = _resolve(a)
        if os.path.isdir(a):
            files += sorted(os.path.join(a, f) for f in os.listdir(a)
                            if f.lower().endswith(sources.IMAGE_EXTENSIONS) and ROT_RE.search(f))
        else:
            files += _split_paths(a)
    groups = {}
    for p in files:
        name = os.path.basename(p)
        m = ROT_RE.search(name)
        if not m:
            raise ValueError(f"{name}: no rotation in the file name (expected e.g. 'Rot045' or '45deg')")
        seq = SEQ_RE.search(name)
        key = (float(m.group(1) or m.group(2)), int(seq.group(1)) if seq else 0)
        g = groups.setdefault(key, dict(images=[], darks=[]))
        g['darks' if 'dark' in name.lower() else 'images'].append(p)
    sets = []
    for (rot, seq), g in sorted(groups.items()):
        if not g['images']:
            continue
        darks = g['darks'] or [d for (r, _), h in sorted(groups.items()) if r == rot for d in h['darks']][:1]
        sets.append(dict(label=f"Rot{rot:g}" + (f"-Seq{seq}" if seq else ''), nominal_deg=rot,
                         images=g['images'], darks=darks))
    if not sets:
        raise ValueError("no reference images found for --ref-rotations")
    # The anchor (first) is the set closest to 0 deg; its labelling defines the grating axes
    sets.sort(key=lambda r: (r['nominal_deg'], r['label']))
    anchor = min(sets, key=lambda r: abs(_wrap(r['nominal_deg'], 360)))
    return [anchor] + [r for r in sets if r is not anchor]


def _wrap(angle, period):
    return (angle + period / 2) % period - period / 2


def resolve_rotations(patterns, nominals):
    """
    A spot pattern looks the same after 180 deg, so the image alone gives each grating's axis
    only modulo 180 deg. The nominal rotations decide the rest: the sense of rotation in the image
    (mount and camera may mirror it) is taken from the images whose nominal is not a multiple of
    90 deg, then each image's labels are flipped where needed to follow its nominal. Returns the
    flips, the sense (+1/-1) and notes.
    """
    ang = np.array([np.degrees(np.arctan2(p.a1[1], p.a1[0])) for p in patterns])
    rel, nom = ang - ang[0], np.array(nominals) - nominals[0]
    notes = []
    informative = [i for i in range(1, len(patterns)) if abs(_wrap(nom[i], 90)) > 1]
    if informative:
        cost = {s: sum(abs(_wrap(rel[i] - s * nom[i], 180)) for i in informative) for s in (1, -1)}
        sense = min(cost, key=cost.get)
    else:
        sense = 1
        if any(abs(abs(_wrap(n, 180)) - 90) < 1 for n in nom):
            notes.append("rotation sense undetermined (every image is a multiple of 90 deg from the "
                         "first): images 90 deg from it may carry labels turned by 180 deg. The camera "
                         "fit is unaffected; add a 45 deg image to settle it")
    flips = [False]
    for i in range(1, len(patterns)):
        expected = sense * nom[i]
        off = _wrap(rel[i] - expected, 180)
        if abs(off) > ROTATION_MISMATCH_DEG:
            notes.append(f"image {i + 1} ({nominals[i]:g} deg nominal) is rotated {rel[i]:+.1f} deg from the "
                         f"first image; expected {expected:+.1f} (mod 180)")
        flips.append(bool(abs(_wrap(rel[i] - expected, 360)) > 90))
    return flips, sense, notes


def reference_calibration(ref_sets, config, fixed=None):
    """
    Measures the reference image(s) and calibrates the camera. ref_sets: list of
    dict(frame, label, nominal_deg); one set is the classic single-image reference, several are
    one grating at several rotations, fitted with one shared camera.
    """
    cam, det, ref_cfg = config['camera'], config['detection'], config['reference']
    det_args = _detection_args(det)
    wavelength_nm = config['wavelength'].getfloat('wavelength_nm')
    rnx, rny = ref_cfg.getint('nx'), ref_cfg.getint('ny')
    ref_info = reference_period(ref_cfg, rnx, rny, wavelength_nm)
    sin_x, sin_y = ref_info['sin_x'], ref_info['sin_y']
    F0 = cam.getfloat('focal_length_mm') * 1e3 / cam.getfloat('pixel_pitch_um')
    model = fixed.model if fixed is not None else lattice.DistortionModel.parse(det.get('distortion', 'k1'))

    pats = [spots.measure_pattern(ref_sets[0]['frame'], rnx, rny, **det_args)]
    for rs in ref_sets[1:]:
        # The zero order is the beam itself: it lands on the same pixel at every rotation
        pats.append(spots.measure_pattern(rs['frame'], rnx, rny, **det_args, center_hint=pats[0].center))
    notes = []
    if len(pats) == 1:
        ref_fit = lattice.fit_reference(pats[0], sin_x, sin_y, F0, model, fixed=fixed)
        fit_alt = (lambda m: lattice.fit_reference(pats[0], sin_x, sin_y, F0, m, leave_one_out=False))
        sense = None
    else:
        flips, sense, notes = resolve_rotations(pats, [rs['nominal_deg'] for rs in ref_sets])
        for p, f in zip(pats, flips):
            if f:
                spots.flip_labels(p)
        k1 = lattice.DistortionModel(1, False)
        singles = [lattice.fit_reference(p, sin_x, sin_y, F0, k1 if fixed is None else model,
                                         leave_one_out=False, fixed=fixed) for p in pats]
        images = [lattice.ref_image(p, rs['label'], rs['nominal_deg'], f)
                  for p, rs, f in zip(pats, ref_sets, flips)]
        ref_fit = lattice.fit_reference_multi(images, singles, sin_x, sin_y, model, fixed=fixed)
        fit_alt = (lambda m: lattice.fit_reference_multi(images, singles, sin_x, sin_y, m, checks=False))
    return dict(patterns=pats, fit=ref_fit, info=ref_info, sin=(sin_x, sin_y), model=model,
                fit_alt=None if fixed is not None else fit_alt, notes=notes, sense=sense,
                labels=[rs['label'] for rs in ref_sets], wavelength_nm=wavelength_nm)


def analyse(ref_sets, sample_frame, config, fixed=None):
    det = config['detection']
    smp_cfg = config['sample']
    det_args = _detection_args(det)
    cal = reference_calibration(ref_sets, config, fixed)
    ref_pat, ref_fit, ref_info, model = cal['patterns'][0], cal['fit'], cal['info'], cal['model']
    sin_x, sin_y = cal['sin']
    wavelength_nm = cal['wavelength_nm']

    snx, sny = smp_cfg.getint('nx'), smp_cfg.getint('ny')
    smp_pat = spots.measure_pattern(sample_frame, snx, sny, **det_args)
    smp_fit = lattice.fit_sample(smp_pat, ref_fit)
    # Self-check: measure the reference as if it were a sample; it should return its own period
    ref_check = lattice.fit_sample(ref_pat, ref_fit)

    # Distortion-model sensitivity: redo the measurement with the tangential terms toggled. The
    # shift counts only if that model also fits the reference (an inadequate model is not a
    # plausible alternative); it is taken as the half-width of a rectangular distribution.
    # A camera from a calibration file has its own uncertainty in the budget instead.
    alt_model = model.alternative()
    alternative = dict(model=alt_model.name, counted=False, shift_ppm=None, rms_px=None,
                       fixed_from=ref_fit.fixed_from)
    u_model = np.zeros(2)
    if cal['fit_alt'] is not None:
        try:
            alt_ref = cal['fit_alt'](alt_model)
            shift = lattice.fit_sample(smp_pat, alt_ref).mags / smp_fit.mags - 1
            alternative.update(shift_ppm=shift * 1e6, rms_px=_rms(alt_ref.residuals),
                               counted=_rms(alt_ref.residuals) <= lattice.ADEQUATE_RMS_RATIO * _rms(ref_fit.residuals))
            if alternative['counted']:
                u_model = np.abs(shift) / np.sqrt(3)
        except RuntimeError:
            pass

    axes = {}
    for a, (name, g, idx, count) in enumerate((('X', smp_fit.g1, slice(2, 4), snx),
                                               ('Y', smp_fit.g2, slice(4, 6), sny))):
        mag = np.hypot(*g)
        u_fit = lattice.magnitude_uncertainty(g, smp_fit.cov[idx, idx]) / mag
        u_cal = smp_fit.u_g_calib[a] / mag
        u_ref = float(ref_info['u_rel'][a])
        u_rel = np.sqrt(u_fit ** 2 + u_cal ** 2 + u_model[a] ** 2 + u_ref ** 2)
        res = lattice.axis_result(name, count, mag, u_rel, wavelength_nm)
        axes[name] = dict(asdict(res), u_rel_fit=u_fit, u_rel_calibration=u_cal,
                          u_rel_model=float(u_model[a]), u_rel_reference=u_ref)

    spec_sep = _get_float(smp_cfg, 'spec_separation_deg')
    spec_tol = _get_float(smp_cfg, 'spec_tolerance_deg')
    if spec_sep is not None and spec_tol is not None:
        for a in axes.values():
            a['spec_deviation_deg'] = a['adjacent_deg'] - spec_sep
            a['pass'] = bool(abs(a['spec_deviation_deg']) <= spec_tol)

    # Zero-order leak: should sit on the fitted pattern centre (direction 0, 0)
    zero = None
    if not (snx % 2 and sny % 2):
        pitch = min(np.hypot(*smp_pat.a1), np.hypot(*smp_pat.a2))
        zero = spots.measure_point(smp_pat.image, *smp_fit.c, smp_pat.spot_sigma, smp_pat.noise, pitch)
        zero['offset_px'] = [zero['x'] - smp_fit.c[0], zero['y'] - smp_fit.c[1]]

    def recovered(g, nominal):
        return dict(sin_step=float(np.hypot(*g)), ppm=float((np.hypot(*g) / nominal - 1) * 1e6))

    g1, g2 = smp_fit.g1, smp_fit.g2
    diagnostics = dict(
        reference_self_check_x=recovered(ref_check.g1, sin_x),
        reference_self_check_y=recovered(ref_check.g2, sin_y),
        sample_rotation_deg=float(np.degrees(np.arctan2(g1[1], g1[0]))),
        reference_rotation_deg=float(np.degrees(ref_fit.phi)),
        sample_axes_angle_deg=float(np.degrees(np.arccos(g1 @ g2 / np.hypot(*g1) / np.hypot(*g2)))),
        sample_zero_order_direction_mrad=(smp_fit.zero_dir * 1e3).tolist(),
        sample_spots_outside_calibrated_field=smp_fit.n_extrapolated,
        reference_field_deg=np.degrees(np.arctan(ref_fit.t_extent)),
        sample_field_deg=np.degrees(np.arctan(smp_fit.t_extent)),
        reference_extrapolation_rms_px=ref_fit.extrapolation_rms,
        distortion_alternative=alternative,
        reference_leave_one_out_rms_px=ref_fit.loo_rms,
        centroid_method_rms_diff_px=dict(reference=_method_diff(ref_pat), sample=_method_diff(smp_pat)),
        zero_order=zero,
        sample_to_reference_rms_ratio=_rms(smp_fit.residuals) / _rms(ref_fit.residuals),
    )
    # The lens distortion depends on where the pattern sits along the beam (about 200 ppm per mm):
    # a sample whose pattern is not on the reference's plane (e.g. mounted backwards) fits the
    # reference camera clearly worse and its result is biased
    diagnostics['position_warning'] = diagnostics['sample_to_reference_rms_ratio'] > SAMPLE_RMS_WARN_RATIO

    return dict(wavelength_nm=wavelength_nm, reference_source=ref_info['source'],
                reference_info=ref_info,
                reference_sin_steps=[sin_x, sin_y], ref_pattern=ref_pat, smp_pattern=smp_pat,
                ref_patterns=cal['patterns'], ref_labels=cal['labels'], ref_notes=cal['notes'],
                ref_fit=ref_fit, smp_fit=smp_fit, axes=axes, diagnostics=diagnostics)


def _method_diff(pattern):
    d = [(s.x - s.x_gauss) ** 2 + (s.y - s.y_gauss) ** 2 for s in pattern.used
         if np.isfinite(s.x_gauss)]
    return float(np.sqrt(np.mean(d))) if d else None


def _rms(res):
    return float(np.sqrt((res ** 2).sum(axis=1).mean()))


# --- Output ---------------------------------------------------------------------------------

def print_reference(r, ref_name):
    rf, rps = r['ref_fit'], r['ref_patterns']
    rp = rps[0]
    pitch_um = r['pixel_pitch_um']
    multi = rf.images is not None
    n_used = sum(len(p.used) for p in rps)
    print(f"\nReference  {ref_name}  {rp.nx} x {rp.ny}"
          + (f"  at {len(rps)} rotations" if multi else '') + f"   ({r['reference_source']})")
    print(f"  spots used {n_used}/{rp.nx * rp.ny * len(rps)}   fit rms {_rms(rf.residuals):.3f} px   "
          f"chi2_red {rf.chi2_red:.1f}")
    cam = rf.camera
    print(f"  focal length {rf.F:.1f} px = {rf.F * pitch_um * 1e-3:.3f} mm   "
          f"rotation {np.degrees(rf.phi):+.3f} deg   "
          + (f"held-out image rms {rf.loo_rms:.3f} px" if multi else f"leave-one-out rms {rf.loo_rms:.3f} px"))
    coefs = [f"k{i + 1} {v:+.3f}" for i, v in enumerate(cam.k_opencv)]
    if cam.model.tangential:
        coefs += [f"p1 {cam.p_opencv[0]:+.4f}", f"p2 {cam.p_opencv[1]:+.4f}"]
    print(f"  distortion (Brown-Conrady, OpenCV convention): {', '.join(coefs)}   "
          f"principal point ({cam.pp[0]:.0f}, {cam.pp[1]:.0f}) px")
    if rf.fixed_from:
        print(f"  principal point and distortion held from {rf.fixed_from}")
    print(f"  reference zero order is ({cam.axis[0] * 1e3:+.2f}, {cam.axis[1] * 1e3:+.2f}) mrad "
          "from the lens axis")
    if multi:
        print(f"\n  {'image':14s}{'nominal':>9s}{'fitted rot':>12s}{'spots':>7s}{'rms px':>8s}"
              f"{'held-out px':>13s}{'zero-order offset (mrad)':>27s}")
        for im in rf.images:
            ho = im['held_out_rms_px']
            print(f"  {im['label']:14s}{im['nominal_deg']:>9g}{im['rotation_deg']:>+12.3f}"
                  f"{im['spots_used']:>7d}{im['rms_px']:>8.3f}{('-' if ho is None else f'{ho:.3f}'):>13s}"
                  f"{'({:+.3f}, {:+.3f})'.format(*im['zero_order_offset_mrad']):>27s}"
                  + ('   labels turned 180 deg' if im['flipped'] else ''))
        if rf.y_ratio_ppm is not None:
            print(f"  period ratio y/x seen by the camera: {rf.y_ratio_ppm:+.0f} +/- {rf.u_y_ratio_ppm:.0f} ppm "
                  "(relative to the input periods)")
        if rf.grating_fixed_rms is not None:
            print(f"  residual turning with the grating (mean per order over rotations): "
                  f"{rf.grating_fixed_rms:.3f} px; noise alone would give {rf.grating_fixed_expected:.3f} px")
        if np.isfinite(rf.extrapolation_rms):
            print(f"  extrapolation check: calibrated without the outer rings, the model predicts them "
                  f"to {rf.extrapolation_rms:.3f} px rms")
        rfd = np.degrees(np.arctan(rf.t_extent))
        print(f"  field calibrated: X +/-{rfd[0]:.2f}, Y +/-{rfd[1]:.2f} deg, out to "
              f"{np.degrees(np.arctan(np.hypot(*rf.t_points.T).max())):.2f} deg from the zero order")
    for n in r.get('ref_notes', []):
        print(f"  note: {n}")


def print_summary(r, ref_name, smp_name, ref_frames, smp_frame):
    sf, sp = r['smp_fit'], r['smp_pattern']
    print(f"\nArgus  {datetime.now():%Y-%m-%d %H:%M}   angles at {r['wavelength_nm']} nm (air)")
    if r['reference_info']['interim']:
        print(f"*** INTERIM RESULT: {r['reference_info']['interim_reason']} ***")
    print_reference(r, ref_name)
    print(f"\nSample  {smp_name}  {sp.nx} x {sp.ny}")
    excluded = [s for s in sp.spots if not s.used]
    print(f"  spots used {len(sp.used)}/{sp.nx * sp.ny}"
          + (f"   excluded {len(excluded)} ({', '.join(sorted({s.note for s in excluded}))})" if excluded else "")
          + (f"   missing {len(sp.missing)}" if sp.missing else "")
          + f"   fit rms {_rms(sf.residuals):.3f} px   chi2_red {sf.chi2_red:.1f}")

    ax = r['axes']
    print(f"\n  {'':34s}{'X':>22s}{'Y':>22s}")

    def row(label, key, ukey, fmt='{:.5f}'):
        cells = [f"{fmt.format(ax[a][key])} +/- {fmt.format(ax[a][ukey])}" for a in ('X', 'Y')]
        print(f"  {label:34s}{cells[0]:>22s}{cells[1]:>22s}")

    row('separation -1 to +1 (deg)', 'sep_pm1_deg', 'u_sep_pm1_deg')
    if any(ax[a]['count'] % 2 for a in ax):
        row('neighbouring-spot separation (deg)', 'adjacent_deg', 'u_adjacent_deg')
    print(f"  {'full angle, outermost spots (deg)':34s}"
          + ''.join(f"{'{:.4f} +/- {:.4f}'.format(ax[a]['full_deg'], ax[a]['u_full_deg']):>22s}" for a in ('X', 'Y'))
          + f"   (orders +/-{ax['X']['outer_order']} x +/-{ax['Y']['outer_order']})")
    print(f"  {'period (um)':34s}" + ''.join(f"{ax[a]['period_um']:>22.4f}" for a in ('X', 'Y')))
    print(f"  {'uncertainty (ppm, k=1)':34s}" + ''.join(f"{ax[a]['u_rel'] * 1e6:>22.0f}" for a in ('X', 'Y')))
    print(f"  {'  of which: sample fit':34s}" + ''.join(f"{ax[a]['u_rel_fit'] * 1e6:>22.0f}" for a in ('X', 'Y')))
    print(f"  {'            camera calibration':34s}" + ''.join(f"{ax[a]['u_rel_calibration'] * 1e6:>22.0f}" for a in ('X', 'Y')))
    print(f"  {'            distortion model':34s}" + ''.join(f"{ax[a]['u_rel_model'] * 1e6:>22.0f}" for a in ('X', 'Y')))
    print(f"  {'            reference period':34s}" + ''.join(
        f"{(format(ax[a]['u_rel_reference'] * 1e6, '.0f') if ax[a]['u_rel_reference'] else 'not set'):>22}"
        for a in ('X', 'Y')))
    if 'pass' in ax['X']:
        print(f"  {'spec (neighbouring spots)':34s}" + ''.join(
            f"{('PASS' if ax[a]['pass'] else 'FAIL') + ' ({:+.5f})'.format(ax[a]['spec_deviation_deg']):>22s}"
            for a in ('X', 'Y')))
        if r['reference_info']['interim']:
            print("  (interim: pass/fail is against the nominal; the reference uncertainty is not yet "
                  "small enough to decide it)")
    else:
        print("  no spec set for this sample: pass/fail not evaluated")
    if r['diagnostics']['position_warning']:
        print(f"  *** WARNING: the sample fits {r['diagnostics']['sample_to_reference_rms_ratio']:.1f}x worse "
              "than the reference. Check that its grating side faces the same way as the reference's and that "
              "it sits in the same holder position, then re-shoot. Do not use this result. ***")

    clipped_outer = any(not s.used and abs(s.m) == ax['X']['outer_order'] for s in sp.spots) or \
        any(abs(m) == ax['X']['outer_order'] for m, _ in sp.missing)
    clipped_outer_y = any(not s.used and abs(s.n) == ax['Y']['outer_order'] for s in sp.spots) or \
        any(abs(n) == ax['Y']['outer_order'] for _, n in sp.missing)
    if clipped_outer or clipped_outer_y:
        which = ' and '.join(a for a, f in (('X', clipped_outer), ('Y', clipped_outer_y)) if f)
        print(f"  note: outermost spots in {which} were not measured; the full angle there is "
              "computed from the fitted period")

    d = r['diagnostics']
    print("\nDiagnostics")
    print(f"  reference self-check: X {d['reference_self_check_x']['ppm']:+.0f} ppm, "
          f"Y {d['reference_self_check_y']['ppm']:+.0f} ppm (recovered vs input period)")
    alt = d['distortion_alternative']
    if alt.get('fixed_from'):
        print(f"  distortion fixed from the calibration file; its uncertainty is in the camera calibration term")
    if alt['shift_ppm'] is not None:
        print(f"  distortion model {alt['model']} instead moves the result by X {alt['shift_ppm'][0]:+.0f} ppm, "
              f"Y {alt['shift_ppm'][1]:+.0f} ppm" + ("" if alt['counted'] else
              f" (not counted: its fit rms {alt['rms_px']:.3f} px is too poor)"))
    rfd, sfd = d['reference_field_deg'], d['sample_field_deg']
    print(f"  field reached: sample X +/-{sfd[0]:.2f}, Y +/-{sfd[1]:.2f} deg; reference calibrated "
          f"X +/-{rfd[0]:.2f}, Y +/-{rfd[1]:.2f} deg")
    if np.isfinite(d['reference_extrapolation_rms_px']):
        print(f"  extrapolation check: calibrated without the reference's outer ring, the model "
              f"predicts it to {d['reference_extrapolation_rms_px']:.3f} px rms")
    print(f"  sample rotation {d['sample_rotation_deg']:+.3f} deg (reference {d['reference_rotation_deg']:+.3f} deg), "
          f"sample axes at {d['sample_axes_angle_deg']:.4f} deg")
    zd = d['sample_zero_order_direction_mrad']
    print(f"  sample zero order is ({zd[0]:+.3f}, {zd[1]:+.3f}) mrad from the reference's")
    if d['sample_spots_outside_calibrated_field']:
        print(f"  {d['sample_spots_outside_calibrated_field']} sample spots lie outside the field the "
              "reference calibrated (distortion extrapolated there)")
    cm = d['centroid_method_rms_diff_px']
    print(f"  windowed vs Gaussian centroid rms difference: reference {cm['reference']:.3f} px, "
          f"sample {cm['sample']:.3f} px")
    if d['zero_order']:
        z = d['zero_order']
        print(f"  zero-order leak: SNR {z['snr']:.0f}, offset from fitted centre "
              f"({z['offset_px'][0]:+.2f}, {z['offset_px'][1]:+.2f}) px")
    _print_frame_notes(r, ref_frames, smp_frame)


def _print_frame_notes(r, ref_frames, smp_frame=None):
    rows = [(f"reference {lab}" if len(ref_frames) > 1 else 'reference', fr, pat)
            for lab, fr, pat in zip(r['ref_labels'], ref_frames, r['ref_patterns'])]
    if smp_frame is not None:
        rows.append(('sample', smp_frame, r['smp_pattern']))
    for label, frame, pat in rows:
        notes = frame.notes + pat.notes + ([f"{pat.hot_pixels} hot pixels replaced"] if pat.hot_pixels else [])
        for n in notes:
            print(f"  {label}: {n}")
        if not frame.dark_subtracted:
            print(f"  {label}: no dark frame; background estimated from the image")


def write_spot_csv(path, pattern, residuals):
    res = iter(residuals)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['m', 'n', 'x_px', 'y_px', 'x_err_px', 'y_err_px', 'x_gauss_px', 'y_gauss_px',
                    'sigma_px', 'peak', 'flux', 'snr', 'saturated', 'clipped', 'used',
                    'resid_x_px', 'resid_y_px', 'note'])
        for s in pattern.spots:
            dx, dy = next(res) if s.used else (np.nan, np.nan)
            w.writerow([s.m, s.n] + [f"{v:.4f}" for v in (s.x, s.y, s.x_err, s.y_err, s.x_gauss,
                                                             s.y_gauss, s.sigma_px)]
                       + [f"{s.peak:.1f}", f"{s.flux:.0f}", f"{s.snr:.1f}", s.saturated, s.clipped,
                          s.used, f"{dx:.4f}", f"{dy:.4f}", s.note])


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


def _reference_json(r, ref_frames, frame_info):
    rf = r['ref_fit']
    fit = dict(F_px=rf.F, u_F_px=rf.u_F, focal_length_mm=rf.F * r['pixel_pitch_um'] * 1e-3,
               center_px=rf.c, rotation_deg=np.degrees(rf.phi),
               distortion=dict(model='Brown-Conrady (OpenCV convention)',
                               terms=rf.model.name, k=rf.camera.k_opencv,
                               p=rf.camera.p_opencv if rf.model.tangential else None,
                               principal_point_px=rf.camera.pp,
                               zero_order_from_lens_axis_mrad=rf.camera.axis * 1e3,
                               fixed_from=rf.fixed_from),
               chi2_red=rf.chi2_red, rms_px=_rms(rf.residuals),
               leave_one_out_rms_px=rf.loo_rms,
               extrapolation_rms_px=rf.extrapolation_rms,
               spots_used=sum(len(p.used) for p in r['ref_patterns']))
    if rf.images is not None:
        fit.update(images=[{k: v for k, v in im.items() if k != 'residuals'} for im in rf.images],
                   y_ratio_ppm=rf.y_ratio_ppm, u_y_ratio_ppm=rf.u_y_ratio_ppm,
                   grating_fixed_rms_px=rf.grating_fixed_rms,
                   grating_fixed_expected_px=rf.grating_fixed_expected, notes=r['ref_notes'])
    frames = [frame_info(f) for f in ref_frames]
    return dict(source=r['reference_source'], period_file=r['reference_info']['period_file'],
                u_rel_period=r['reference_info']['u_rel'], sin_steps=r['reference_sin_steps'],
                frame=frames[0] if len(frames) == 1 else frames, fit=fit)


def _frame_info(frame):
    return dict(paths=frame.paths, n_frames=frame.n_frames, bit_depth=frame.bit_depth,
                timestamp=frame.timestamp, wavelength_nm=frame.wavelength_nm,
                environment=asdict(frame.env) if frame.env else None,
                dark_subtracted=frame.dark_subtracted, notes=frame.notes)


def write_json(path, r, ref_frames, smp_frame, names):
    sf = r['smp_fit']

    def frame_info(frame):
        return dict(paths=frame.paths, n_frames=frame.n_frames, bit_depth=frame.bit_depth,
                    timestamp=frame.timestamp, wavelength_nm=frame.wavelength_nm,
                    environment=asdict(frame.env) if frame.env else None,
                    dark_subtracted=frame.dark_subtracted, notes=frame.notes)

    out = dict(
        created=datetime.now(), wavelength_nm=r['wavelength_nm'], wavelength_medium='air',
        interim=r['reference_info']['interim'], interim_reason=r['reference_info']['interim_reason'],
        reference=dict(name=names[0], **_reference_json(r, ref_frames, frame_info)),
        sample=dict(name=names[1], frame=frame_info(smp_frame),
                    fit=dict(center_px=sf.c, zero_order_direction=sf.zero_dir, g1=sf.g1, g2=sf.g2,
                             chi2_red=sf.chi2_red,
                             rms_px=_rms(sf.residuals), spots_used=len(r['smp_pattern'].used),
                             missing_orders=r['smp_pattern'].missing),
                    axes=r['axes']),
        diagnostics=r['diagnostics'],
    )
    with open(path, 'w') as f:
        json.dump(_jsonable(out), f, indent=2)


RESIDUAL_LABEL_MAX = 60          # more spots than this: residual plot without per-spot labels


def make_plots(out_dir, r, names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for tag, pat, fit, name in (('reference', r['ref_pattern'], r['ref_fit'], names[0]),
                                ('sample', r.get('smp_pattern'), r.get('smp_fit'), names[1])):
        if pat is None:
            continue
        fig, ax = plt.subplots(figsize=(10, 8))
        img = np.clip(pat.resid, 0, None)
        ax.imshow(np.sqrt(img), cmap='gray', origin='upper')
        for s in pat.spots:
            color = 'lime' if s.used else 'red'
            ax.plot(s.x, s.y, '+' if s.used else 'x', color=color, ms=10)
            ax.annotate(f"{s.m},{s.n}", (s.x, s.y), xytext=(8, -8), textcoords='offset points',
                        color=color, fontsize=7)
        ax.plot(*fit.c, 'c+', ms=16)
        z = r.get('diagnostics', {}).get('zero_order')
        if tag == 'sample' and z:
            ax.plot(z['x'], z['y'], 'o', mfc='none', mec='orange', ms=12)
        ax.set_title(f"{name}: green = used, red = excluded, cyan = fitted centre")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"overlay_{tag}.png"), dpi=120)
        plt.close(fig)

    panels = [(r['ref_pattern'], r['ref_fit'], names[0])]
    if r.get('smp_fit') is not None:
        panels.append((r['smp_pattern'], r['smp_fit'], names[1]))
    fig, axs = plt.subplots(1, len(panels), figsize=(7 * len(panels), 6), squeeze=False)
    for ax, (pat, fit, name) in zip(axs[0], panels):
        pos = getattr(fit, 'positions', None)
        if pos is None:
            pos = np.array([[s.x, s.y] for s in pat.used])
        res = fit.residuals
        crowded = len(pos) > RESIDUAL_LABEL_MAX
        # arrows sized against the typical residual so one outlier does not dwarf the rest
        typical = np.percentile(np.hypot(*res.T), 90) if crowded else np.abs(res).max()
        scale = (0.05 if crowded else 0.25) * np.ptp(pos[:, 0]) / max(typical, 1e-9)
        ax.quiver(pos[:, 0], pos[:, 1], res[:, 0], res[:, 1], angles='xy', scale_units='xy',
                  scale=1 / scale, color='C3', width=0.002 if crowded else None)
        if not crowded:
            for (x, y), (dx, dy) in zip(pos, res):
                ax.annotate(f"{np.hypot(dx, dy):.3f}", (x, y), xytext=(4, 4), textcoords='offset points',
                            fontsize=6)
        ax.set_xlim(0, pat.image.shape[1])
        ax.set_ylim(pat.image.shape[0], 0)
        ax.set_aspect('equal')
        ax.set_title(f"{name} residuals, model - measured (px), rms {_rms(res):.3f} px; arrows x{scale:.0f}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "residuals.png"), dpi=120)
    plt.close(fig)


# --- Alignment mode -------------------------------------------------------------------------
#
# Puts the camera in the Fourier lens's back focal plane (BFP), using the reference grating alone.
#   Focus:    spot size (Gaussian sigma) is smallest at the beam focus, which is the BFP when the
#             input beam is collimated. Coarse: the depth of focus is about +/-1.4 mm.
#   Position: with the camera a distance dz beyond the BFP and the grating a distance d before the
#             lens, the apparent scale is F = f + dz * (1 - d / f). Moving the grating toward the lens
#             by delta changes F by dF/F = dz * delta / f^2, so dz = (dF/F) * f^2 / delta. At the BFP
#             (dz = 0) the scale does not depend on where the grating sits, which is what makes the
#             substitution insensitive to the reference and sample positions.
# Each run is appended to <output_dir>/align_log.csv and compared with the previous run.

SM1_TURN_MM = 0.635            # SM1 thread (40 TPI): lens-to-sensor change per turn of the SM1V05 tube
ALIGN_LOG = 'align_log.csv'
ALIGN_FIELDS = ['time', 'files', 'n_frames', 'F_px', 'F_mm', 'u_F_mean_ppm', 'sigma_median_px',
                'sigma_min_px', 'sigma_max_px', 'rms_px', 'spots_used', 'saturated', 'peak_fraction',
                'centre_x_px', 'centre_y_px', 'shift_mm', 'dz_mm']


def _read_last_align(path):
    if not os.path.exists(path):
        return None
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def align(ref_files, ref_dark, raw_format, config, shift_mm, out_root):
    cam, det, ref_cfg = config['camera'], config['detection'], config['reference']
    pitch_mm = cam.getfloat('pixel_pitch_um') * 1e-3
    F0 = cam.getfloat('focal_length_mm') / pitch_mm
    model = lattice.DistortionModel.parse(det.get('distortion', 'k1'))
    det_args = _detection_args(det)
    rnx, rny = ref_cfg.getint('nx'), ref_cfg.getint('ny')
    info = reference_period(ref_cfg, rnx, rny, config['wavelength'].getfloat('wavelength_nm'))

    def fit(frame):
        pat = spots.measure_pattern(frame, rnx, rny, **det_args)
        return pat, lattice.fit_reference(pat, info['sin_x'], info['sin_y'], F0, model,
                                          leave_one_out=False)

    frame = sources.load_frame(ref_files, ref_dark, raw_format)
    pat, rf = fit(frame)
    F, f_mm = rf.F, rf.F * pitch_mm

    # How well the mean F is known: from the scatter between the individual frames
    u_mean_ppm = None
    if len(ref_files) > 1:
        Fs = np.array([fit(sources.load_frame(p, ref_dark, raw_format))[1].F for p in ref_files])
        scatter_ppm = Fs.std(ddof=1) / Fs.mean() * 1e6
        u_mean_ppm = scatter_ppm / np.sqrt(len(Fs))

    sig = np.array([s.sigma_px for s in pat.used if np.isfinite(s.sigma_px)])
    saturated = sum(s.saturated for s in pat.spots)
    peak_fraction = max(s.raw_peak for s in pat.spots) / frame.full_scale
    h, w = frame.image.shape
    c = rf.c

    print(f"\nArgusEye alignment  {datetime.now():%Y-%m-%d %H:%M:%S}   {len(ref_files)} file(s), "
          f"{frame.n_frames} frame(s){'' if frame.dark_subtracted else ', no dark frame'}")
    print(f"  spots used {len(pat.used)}/{rnx * rny}   saturated {saturated}   "
          f"brightest peak {peak_fraction:.0%} of full scale   fit rms {_rms(rf.residuals):.3f} px")
    print(f"  focus:  spot sigma median {np.median(sig):.2f} px (range {sig.min():.2f}-{sig.max():.2f}); "
          "smallest is best focus, about 2.5-3 px expected")
    print(f"  scale:  F = {F:.1f} px = {f_mm:.4f} mm"
          + (f"   (frame-to-frame scatter {scatter_ppm:.0f} ppm, mean known to +/-{u_mean_ppm:.0f} ppm)"
             if u_mean_ppm is not None else "   (single file: give ~10 frames to judge changes)"))
    dx, dy = c[0] - (w - 1) / 2, c[1] - (h - 1) / 2
    print(f"  pattern centre (zero order) at ({c[0]:.1f}, {c[1]:.1f}) px: "
          f"{abs(dx):.0f} px {'right' if dx >= 0 else 'left'} of and {abs(dy):.0f} px "
          f"{'below' if dy >= 0 else 'above'} the sensor centre")
    for note in frame.notes:
        print(f"  note: {note}")

    os.makedirs(out_root, exist_ok=True)
    log_path = os.path.join(out_root, ALIGN_LOG)
    prev = _read_last_align(log_path)
    dz = None
    if prev:
        dF = F / float(prev['F_px']) - 1
        u_prev = float(prev['u_F_mean_ppm']) if prev['u_F_mean_ppm'] else None
        u_dF = (np.hypot(u_mean_ppm, u_prev) * 1e-6
                if u_mean_ppm is not None and u_prev is not None else None)
        print(f"\n  since the previous run ({prev['time']}): F {dF * 1e6:+.0f} ppm"
              + (f" (+/-{u_dF * 1e6:.0f})" if u_dF else "")
              + f", spot sigma {np.median(sig) - float(prev['sigma_median_px']):+.2f} px")
        if shift_mm:
            dz = dF * f_mm ** 2 / shift_mm
            u_dz = u_dF * f_mm ** 2 / abs(shift_mm) if u_dF else None
            moved = f"grating moved {abs(shift_mm):.2f} mm {'toward' if shift_mm > 0 else 'away from'} the lens"
            if u_dz is not None and abs(dz) < 2 * u_dz:
                print(f"  {moved}: F did not change; the camera is at the back focal plane "
                      f"to within +/-{2 * u_dz:.3f} mm")
            else:
                where = 'beyond' if dz > 0 else 'short of'
                fix = 'shorten' if dz > 0 else 'lengthen'
                print(f"  {moved}: the camera is {abs(dz):.3f} mm {where} the back focal plane"
                      + (f" (+/-{u_dz:.3f})" if u_dz else ""))
                print(f"  -> {fix} the lens-to-sensor distance by {abs(dz):.3f} mm "
                      f"({abs(dz) / SM1_TURN_MM:.2f} turn of the SM1V05), then repeat the two-position test")
    elif shift_mm:
        print("\n  no previous --align run in the log: run once at the first grating position, "
              "then again with --shift-mm after moving it")

    new = not os.path.exists(log_path)
    with open(log_path, 'a', newline='') as f:
        wr = csv.DictWriter(f, ALIGN_FIELDS)
        if new:
            wr.writeheader()
        wr.writerow(dict(time=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                         files=os.path.basename(ref_files[0]) + (f" (+{len(ref_files) - 1})" if len(ref_files) > 1 else ""),
                         n_frames=frame.n_frames, F_px=f"{F:.3f}", F_mm=f"{f_mm:.5f}",
                         u_F_mean_ppm=f"{u_mean_ppm:.1f}" if u_mean_ppm is not None else '',
                         sigma_median_px=f"{np.median(sig):.3f}", sigma_min_px=f"{sig.min():.3f}",
                         sigma_max_px=f"{sig.max():.3f}", rms_px=f"{_rms(rf.residuals):.4f}",
                         spots_used=len(pat.used), saturated=saturated, peak_fraction=f"{peak_fraction:.3f}",
                         centre_x_px=f"{c[0]:.2f}", centre_y_px=f"{c[1]:.2f}",
                         shift_mm='' if shift_mm is None else shift_mm,
                         dz_mm='' if dz is None else f"{dz:.4f}"))
    print(f"\n  logged to {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Argus DOE diffraction-angle measurement")
    parser.add_argument('--config', default=os.path.join(SCRIPT_DIR, 'config.ini'))
    parser.add_argument('--ref', nargs='+', help="reference image file(s); averaged")
    parser.add_argument('--sample', nargs='+', help="sample image file(s); averaged")
    parser.add_argument('--ref-dark', nargs='+', help="dark frame(s) for the reference")
    parser.add_argument('--sample-dark', nargs='+', help="dark frame(s) for the sample")
    parser.add_argument('--out', help="output folder (default: from config)")
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--align', action='store_true',
                        help="alignment mode: fit the reference images only and report focus (spot size), "
                             "camera scale F and its change since the previous --align run")
    parser.add_argument('--ref-rotations', nargs='+', metavar='PATH',
                        help="the reference shot at several rotations about the beam: folders, files or "
                             "wildcards; names carry 'Rot<deg>' (and 'Seq<n>' for repeats), darks 'Dark'. "
                             "Fitted with one shared camera; without --sample, calibrates only and writes "
                             "camera_calibration.json")
    parser.add_argument('--calibration-file',
                        help="camera_calibration.json whose principal point and distortion are held fixed "
                             "(overrides [camera] calibration_file; 'none' to ignore it)")
    parser.add_argument('--sample-name',
                        help="name of the part under test for the report and output folder "
                             "(overrides [sample] name)")
    parser.add_argument('--shift-mm', type=float,
                        help="with --align: how far the reference grating was moved along the beam since the "
                             "previous --align run, mm (positive = toward the lens); gives the camera's "
                             "offset from the back focal plane")
    args = parser.parse_args()

    config = load_configuration(args.config)
    paths = config['paths']
    def pick(cli, key):
        return _split_paths(','.join(cli) if cli else paths.get(key, ''))

    def pick_dark(cli_images, cli_dark, key):
        # Images given on the command line take darks from the command line only: the config's
        # darks belong to the config's images
        if cli_dark:
            return _split_paths(','.join(cli_dark))
        return [] if cli_images else _split_paths(paths.get(key, ''))
    cam = config['camera']
    raw_format = sources.RawFormat(width=cam.getint('raw_width', 1280),
                                   height=cam.getint('raw_height', 1024),
                                   pixel_format=cam.get('raw_pixel_format', 'auto'))
    cal_path = args.calibration_file if args.calibration_file is not None else cam.get('calibration_file', '').strip()
    fixed = None
    if cal_path and cal_path.lower() != 'none':
        fixed = lattice.load_calibration(_resolve(cal_path))
    out_root = args.out or _resolve(paths.get('output_dir', 'output'))
    ref_name = config['reference'].get('name', 'reference')

    if args.ref_rotations:
        if args.ref or args.align:
            parser.error("--ref-rotations replaces --ref and does not combine with --align")
        ref_sets = []
        for rs in rotation_sets(args.ref_rotations):
            rs['frame'] = sources.load_frame(rs['images'], rs['darks'] or None, raw_format)
            ref_sets.append(rs)
        if not args.sample:
            calibrate_only(ref_sets, config, fixed, ref_name, out_root, not args.no_plots)
            return
    ref_files = pick(args.ref, 'reference_images') if not args.ref_rotations else None
    ref_dark = pick_dark(args.ref, args.ref_dark, 'reference_darks') if not args.ref_rotations else None
    if args.align:
        if not ref_files:
            parser.error("--align needs reference images (--ref or [paths] reference_images)")
        out_root = args.out or _resolve(paths.get('output_dir', 'output'))
        align(ref_files, ref_dark or None, raw_format, config, args.shift_mm, out_root)
        return
    if args.shift_mm is not None:
        parser.error("--shift-mm is only used with --align")
    smp_files = pick(args.sample, 'sample_images')
    smp_dark = pick_dark(args.sample, args.sample_dark, 'sample_darks')
    if not (ref_files or args.ref_rotations) or not smp_files:
        parser.error("reference and sample images are required (command line or [paths] in config.ini)")

    if not args.ref_rotations:
        ref_sets = [dict(frame=sources.load_frame(ref_files, ref_dark or None, raw_format),
                         label='reference', nominal_deg=0.0)]
    smp_frame = sources.load_frame(smp_files, smp_dark or None, raw_format)
    names = (ref_name, args.sample_name or config['sample'].get('name', 'sample'))
    ref_frames = [rs['frame'] for rs in ref_sets]

    r = analyse(ref_sets, smp_frame, config, fixed)
    r['pixel_pitch_um'] = config['camera'].getfloat('pixel_pitch_um')
    print_summary(r, *names, ref_frames, smp_frame)

    out_dir = os.path.join(out_root, f"{datetime.now():%Y%m%d_%H%M%S}_{names[1]}")
    os.makedirs(out_dir, exist_ok=True)
    write_json(os.path.join(out_dir, 'results.json'), r, ref_frames, smp_frame, names)
    _write_reference_csvs(out_dir, r)
    write_spot_csv(os.path.join(out_dir, 'spots_sample.csv'), r['smp_pattern'], r['smp_fit'].residuals)
    if len(ref_sets) > 1:
        _save_calibration(out_dir, r, ref_frames, names[0])
    if not args.no_plots:
        make_plots(out_dir, r, names)
    print(f"\nResults written to {out_dir}")


def _write_reference_csvs(out_dir, r):
    rf = r['ref_fit']
    if rf.images is None:
        write_spot_csv(os.path.join(out_dir, 'spots_reference.csv'), r['ref_pattern'], rf.residuals)
        return
    for pat, im in zip(r['ref_patterns'], rf.images):
        write_spot_csv(os.path.join(out_dir, f"spots_reference_{im['label']}.csv"), pat, im['residuals'])


def _save_calibration(out_dir, r, ref_frames, ref_name):
    path = os.path.join(out_dir, 'camera_calibration.json')
    rf = r['ref_fit']
    lattice.save_calibration(path, rf, dict(
        created=datetime.now().isoformat(timespec='seconds'), reference=ref_name,
        reference_source=r['reference_source'],
        images=[dict(label=im['label'], nominal_deg=im['nominal_deg'], files=fr.paths)
                for im, fr in zip(rf.images or [dict(label='reference', nominal_deg=0.0)], ref_frames)],
        rms_px=_rms(rf.residuals), held_out_rms_px=rf.loo_rms,
        note="principal point and distortion for [camera] calibration_file; F is refitted every session"))
    print(f"  camera calibration written to {path}")


def calibrate_only(ref_sets, config, fixed, ref_name, out_root, plots):
    """--ref-rotations without a sample: the multi-image camera calibration on its own."""
    cal = reference_calibration(ref_sets, config, fixed)
    rf = cal['fit']
    r = dict(wavelength_nm=cal['wavelength_nm'], reference_source=cal['info']['source'],
             reference_info=cal['info'], reference_sin_steps=list(cal['sin']),
             ref_pattern=cal['patterns'][0], ref_patterns=cal['patterns'], ref_labels=cal['labels'],
             ref_notes=cal['notes'], ref_fit=rf,
             pixel_pitch_um=config['camera'].getfloat('pixel_pitch_um'))
    print(f"\nArgus camera calibration  {datetime.now():%Y-%m-%d %H:%M}")
    print_reference(r, ref_name)
    if cal['fit_alt'] is not None and len(ref_sets) > 1:
        try:
            alt = cal['fit_alt'](cal['model'].alternative())
            print(f"  distortion model {alt.model.name} instead: fit rms {_rms(alt.residuals):.3f} px")
        except RuntimeError:
            pass
    frames = [rs['frame'] for rs in ref_sets]
    _print_frame_notes(r, frames)

    out_dir = os.path.join(out_root, f"{datetime.now():%Y%m%d_%H%M%S}_calibration")
    os.makedirs(out_dir, exist_ok=True)
    _write_reference_csvs(out_dir, r)
    with open(os.path.join(out_dir, 'results.json'), 'w') as f:
        json.dump(_jsonable(dict(created=datetime.now(), wavelength_nm=r['wavelength_nm'],
                                 reference=dict(name=ref_name, **_reference_json(r, frames, _frame_info)))),
                  f, indent=2)
    if len(ref_sets) > 1:
        _save_calibration(out_dir, r, frames, ref_name)
    if plots:
        make_plots(out_dir, r, (ref_name, ''))
    print(f"\nResults written to {out_dir}")


if __name__ == "__main__":
    main()
