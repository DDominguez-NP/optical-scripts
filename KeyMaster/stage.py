# Stage mode: grating period from Keyence images, with the microscope's XY stage as the
# long-distance length reference (no micrometer). NOT traceable until the stage scale is
# calibrated (against the stage micrometer or another certified length).
#
# For each image (stage position S, read from the VHX TIFF or a stage table):
#   1. Fit the grating lattice (grating.py) and take the lattice point nearest the image centre.
#      Its offset from the centre (O, um) uses the Keyence um/px; it is under about one period,
#      so the Keyence scale error barely matters, and it is self-calibrated below anyway.
#   2. The lattice point's position in the image frame is F = R(phi) T S + O, where T is the
#      signed axis permutation between stage and image axes and phi a small rotation. Both are
#      found from the data: T by which choice makes the lattice counts come out whole, phi by
#      the smallest fit residual.
# Across images:
#   3. Passes are found from the capture order (a reversal of the travel starts a new pass).
#   4. Periods are counted stop to stop along the travel, on the effective lattice (the half
#      lattice for odd-orders-only gratings).
#   5. A vector least-squares fit F = F0_pass + n1 a1 + n2 a2 gives the lattice vector a1; the
#      period is |a1|, so no angle correction is needed. Each pass has its own intercept, so the
#      forward/reverse intercept difference measures the stage backlash.
#   6. The offsets O are rescaled by |a1| / (in-image period x Keyence um/px), which removes the
#      Keyence calibration from the result (the same self-calibration as the gap correction in
#      the micrometer method).
# The stage scale accuracy is not known from the data; it is a configurable budget term
# ([stage_mode] scale_u_ppm) until the stage is calibrated, and a measured correction can be
# applied with [stage_mode] scale_correction_ppm.

import os
import csv
import glob
import json
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi

import grating
import ticks
import period
import keyence

SIGNED_PERMS = [np.array(m, float) for m in (
    [[1, 0], [0, 1]], [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[-1, 0], [0, -1]],
    [[0, 1], [1, 0]], [[0, -1], [1, 0]], [[0, 1], [-1, 0]], [[0, -1], [-1, 0]])]


def rot(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


# ---------------------------------------------------------------- inputs

def read_stage_table(path):
    """Optional CSV: file, stage_x_um, stage_y_um[, um_per_px][, captured]."""
    out = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            r = {k.strip().lower(): (v or '').strip() for k, v in r.items() if k}
            if not r.get('file'):
                continue
            out[os.path.basename(r['file'])] = dict(
                stage_x_um=float(r['stage_x_um']), stage_y_um=float(r['stage_y_um']),
                um_per_px=float(r['um_per_px']) if r.get('um_per_px') else None,
                captured=r.get('captured') or None)
    return out


def image_meta(path, table, factor, mpp_override):
    m = keyence.read_meta(path, factor) or {}
    t = table.get(os.path.basename(path)) if table else None
    meta = dict(file=os.path.basename(path), path=path, zoom=m.get('zoom'),
                stage_x_um=m.get('stage_x_um'), stage_y_um=m.get('stage_y_um'),
                captured=m.get('captured'), um_per_px=m.get('um_per_px'),
                model=m.get('model'), width_scale=m.get('width_scale', 1.0),
                image_width_px=m.get('image_width_px'),
                calibration_width_px=m.get('calibration_width_px'), source='tiff')
    if t:
        meta.update({k: v for k, v in t.items() if v is not None})
        meta['source'] = 'table'
    if mpp_override:
        meta['um_per_px'] = mpp_override
    return meta


def assign_passes(metas, min_step_um=20.0):
    """Order by capture time; a reversal of the travel direction starts a new pass."""
    metas.sort(key=lambda m: (m['captured'] or '', m['file']))
    S = np.array([[m['stage_x_um'], m['stage_y_um']] for m in metas], float)
    C = S - S.mean(axis=0)
    _, sv, vt = np.linalg.svd(C, full_matrices=False)
    d = vt[0]
    t = S @ d
    if np.ptp(t) < 2 * min_step_um:
        raise RuntimeError("the stage did not move between images")
    p, sign, first_sign = 1, 0, 0
    for i, m in enumerate(metas):
        if i:
            dt = t[i] - t[i - 1]
            if abs(dt) >= min_step_um:
                sg = int(np.sign(dt))
                if sign and sg != sign:
                    p += 1
                sign = sg
                first_sign = first_sign or sg
        m['pass'] = str(p)
        m['_sign'] = sign
    if first_sign < 0:   # travel unit vector points along the first (forward) pass
        d, first_sign = -d, 1
        for m in metas:
            m['_sign'] = -m['_sign']
    for m in metas:   # direction of each pass relative to the first pass
        m['direction'] = 'fwd'
    by = {}
    for m in metas:
        by.setdefault(m['pass'], []).append(m)
    for p_, ms in by.items():
        sg = next((x['_sign'] for x in reversed(ms) if x['_sign']), first_sign)
        for x in ms:
            x['direction'] = 'fwd' if sg == first_sign else 'rev'
    return d, float(sv[1] / max(sv[0], 1e-9))


# ---------------------------------------------------------------- one image

def process_image(meta, ctx, tmpl):
    s = ctx['s']
    rec = dict(meta, ok=False, flags=[])
    try:
        mpp = meta['um_per_px']
        if not mpp:
            raise RuntimeError("no um/px in the file; give a stage table or [keyence] um_per_px")
        img, full = ctx['load_image'](meta['path'])
        sat = img >= (s['saturation'] or (0.98 * full if full else np.inf))
        rec['saturated_frac'] = float(sat.mean())
        norm, ink, pol = ticks.normalise(img, 'dark' if s['polarity'] == 'auto' else s['polarity'])
        dirt = ndi.binary_dilation(ndi.binary_opening(ink > 0.6, iterations=2), iterations=6)
        g, w = grating.prepare(norm, dirt, sat)
        H, W = img.shape
        oc = s['optical_centre'] or [(W - 1) / 2, (H - 1) / 2]
        r0 = np.array(oc, float)
        gr, tmpl = grating.measure(g, w, r0, 2, ctx['p_al'] / mpp, ctx['p_pe'] / mpp, 0.0,
                                   s['max_angle'], tmpl, s['hmax'], s['period_tol'])
        rec['flags'] += gr.flags
        # the lattice point (same template feature in every image) nearest the image centre
        q = r0 + gr.p
        k = np.rint(gr.G @ (q - r0))
        q = q - gr.A.T @ k
        a1, a2 = gr.A
        rec.update(
            ok=True, polarity=pol, mpp=float(mpp), point_px=q, offset_px=q - r0,
            A_px=np.array(gr.A, float), sigma_px=float(np.sqrt(max(np.trace(gr.cov_p) / 2, 0))),
            ratios=dict(gr.ratios), parity=dict(tmpl.parity) if hasattr(tmpl, 'parity') else {},
            period_px=float(np.hypot(*a1)), period2_px=float(np.hypot(*a2)),
            axes_angle_deg=float(np.degrees(np.arccos(a1 @ a2 / (np.hypot(*a1) * np.hypot(*a2))))),
            fit_rms=float(gr.fine_rms), repeat_reading=gr.discovery['reading'],
            period_mismatch_pct=float(gr.discovery['mismatch_pct']))
    except Exception as ex:
        rec['flags'].append(f"FAILED: {ex}")
    return rec, tmpl


def _worker(args):
    meta, ctx, tmpl = args
    return process_image(meta, ctx, tmpl)[0]


# ---------------------------------------------------------------- counting and fitting

def count_global(F, t, E, eff):
    """Lattice coordinates (true periods) of every stop, chained stop to stop along the travel."""
    M = period.HALF_BASES[eff]
    Ee = E @ M
    order = np.argsort(t, kind='stable')
    n = np.zeros((len(F), 2))
    frac = np.zeros(len(F))
    m = np.zeros(2)
    for j, i in enumerate(order):
        if j:
            c = np.linalg.solve(Ee, F[i] - F[order[j - 1]]) + m
            m = np.rint(c)
            frac[i] = float(np.max(np.abs(c - m)))
        n[i] = M @ m
    return n[:, 0], n[:, 1], frac


def vfit(F, n1, n2, passes, a2_img, use=None, outlier_sigma=3.0, flags=None):
    """Vector LS: F = F0_pass + n1 a1 (+ n2 a2). Returns None if under-determined."""
    N = len(F)
    use = np.ones(N, bool) if use is None else use.copy()
    fit_a2 = np.ptp(n2[use]) >= 3 if use.any() else False
    Y_all = F - (0 if fit_a2 else np.outer(n2, a2_img))
    for _ in range(N):
        idx = np.flatnonzero(use)
        ps = sorted({passes[i] for i in idx})
        cols = [[1.0 if passes[i] == p else 0.0 for i in idx] for p in ps]
        cols.append(list(n1[idx]))
        if fit_a2:
            cols.append(list(n2[idx]))
        X = np.array(cols).T
        if len(np.unique(n1[idx])) < 2 or len(idx) <= X.shape[1]:
            return None
        Y = Y_all[idx]
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        res = Y - X @ coef
        dof = len(idx) - X.shape[1]
        sigma = float(np.sqrt(np.sum(res ** 2) / (2 * dof)))
        rn = np.hypot(res[:, 0], res[:, 1])
        worst = int(np.argmax(rn))
        if dof > 2 and rn[worst] > outlier_sigma * sigma * np.sqrt(2):
            use[idx[worst]] = False
            if flags is not None:
                flags[idx[worst]].append(f"rejected as outlier ({rn[worst]:.3f} um)")
            continue
        break
    k = len(ps)
    XtX_inv = np.linalg.inv(X.T @ X)
    a1 = coef[k]
    a2 = coef[k + 1] if fit_a2 else np.asarray(a2_img, float)
    icp = {p: coef[j] for j, p in enumerate(ps)}
    resid = np.full((N, 2), np.nan)
    for i in range(N):
        if passes[i] in icp:
            resid[i] = Y_all[i] - icp[passes[i]] - n1[i] * a1 - (n2[i] * a2 if fit_a2 else 0)
    return dict(a1=a1, a2=a2, fit_a2=bool(fit_a2), var_a1=float(XtX_inv[k, k] * sigma ** 2),
                intercepts=icp, resid=resid, used=use, sigma=sigma, dof=int(dof),
                L=float(np.hypot(*a1)), u_L=float(np.sqrt(XtX_inv[k, k]) * sigma))


# ---------------------------------------------------------------- the run

def analyse(recs, s, sm, d_stage, T):
    """Orientation, counting, fit and budget from processed images. Returns a result dict."""
    S = np.array([[r['stage_x_um'], r['stage_y_um']] for r in recs], float) \
        * (1 + sm['scale_correction_ppm'] * 1e-6)
    O0 = np.array([r['offset_px'] * r['mpp'] for r in recs])
    passes = [r['pass'] for r in recs]
    t = S @ d_stage
    flags = [r['flags'] for r in recs]
    A_img = np.median([r['A_px'] * r['mpp'] for r in recs], axis=0)   # rows a1, a2 (um)
    # ---- stage-to-image axes: the choice that makes the counts whole
    eff0, _ = period.effective_lattice([r['ratios'] for r in recs], 2, s['amb_threshold'])
    scores = []
    for Tm in SIGNED_PERMS:
        F = S @ Tm.T + O0
        _, _, fr = count_global(F, t, A_img.T, eff0)
        scores.append(float(np.sqrt(np.mean(fr[fr > 0] ** 2))) if np.any(fr > 0) else 0.0)
    best = int(np.argmin(scores))
    Tm = SIGNED_PERMS[best]
    # ---- the measured axis: the lattice vector along the travel
    travel_img = Tm @ d_stage
    swapped = abs(A_img[1] @ travel_img) / np.hypot(*A_img[1]) > \
        abs(A_img[0] @ travel_img) / np.hypot(*A_img[0])
    if swapped:
        for r in recs:
            r['A_px'] = r['A_px'][::-1].copy()
            rt = r['ratios']
            r['ratios'] = dict(rt, **{'10': rt.get('01', np.nan), '01': rt.get('10', np.nan)})
        A_img = A_img[::-1].copy()
    eff, rmed = period.effective_lattice([r['ratios'] for r in recs], 2, s['amb_threshold'])

    def evaluate(phi, ko, E=None, use=None, fl=None):
        F = S @ (rot(phi) @ Tm).T + ko * O0
        n1, n2, fr = count_global(F, t, A_img.T if E is None else E, eff)
        f = vfit(F, n1, n2, passes, A_img[1] if E is None else E[:, 1], use,
                 s['outlier_sigma'], fl)
        return F, n1, n2, fr, f

    # ---- small stage/camera rotation. On a straight traverse the residuals cannot see it (a
    # rotation of the stage part is absorbed by the direction of a1), so it is set by making
    # the stepped lattice vector point the way the images show it. |a1| barely depends on it.
    ang_img = float(np.arctan2(A_img[0][1], A_img[0][0]))

    def wrap(x):
        return (x + np.pi) % (2 * np.pi) - np.pi

    # ---- offsets: rescale by stepped / in-image period (removes the Keyence calibration)
    local = float(np.median([r['period_px'] * r['mpp'] for r in recs]))
    phi, ko, E = 0.0, 1.0, None
    for _ in range(4):
        F, n1, n2, fr, f = evaluate(phi, ko, E)
        if f is None:
            raise RuntimeError("not enough stops spanning at least two periods")
        phi = phi + wrap(ang_img - float(np.arctan2(f['a1'][1], f['a1'][0])))
        f = evaluate(phi, ko, E)[4]
        E = np.column_stack([f['a1'], f['a2']])
        ko = f['L'] / local
    fl = [list(x) for x in flags]
    F, n1, n2, fr, f = evaluate(phi, ko, E, None, fl)
    for r, x in zip(recs, fl):
        r['flags'] = x
    L_T = f['L']
    T_run = T if T is not None else s['T_ref']
    L20 = L_T / (1 + s['grating_cte'] * 1e-6 * (T_run - s['T_ref']))
    to20 = L20 / L_T
    # ---- per pass, forward vs reverse, backlash
    per_pass = {}
    for p in sorted(set(passes)):
        m = np.array([pp == p for pp in passes]) & f['used']
        fp = vfit(F, n1, n2, passes, f['a2'], m, 1e9) if m.sum() >= 3 else None
        d = next(r['direction'] for r in recs if r['pass'] == p)
        if fp:
            per_pass[p] = dict(period_um=fp['L'] * to20, se_um=fp['u_L'] * to20, n=int(m.sum()),
                               direction=d)
    vals = [v['period_um'] for v in per_pass.values()]
    se_pass = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) >= 2 else 0.0
    u_dir = rot(phi) @ travel_img
    icp = f['intercepts']
    fwd = [icp[p] for p in icp if per_pass.get(p, {}).get('direction') == 'fwd']
    rev = [icp[p] for p in icp if per_pass.get(p, {}).get('direction') == 'rev']
    # F = P - R T (S_true - S_read): a stage that ends up beyond its readout on reverse moves
    # shifts the reverse intercepts back along the travel. Reported in stage terms: + = the
    # stage sits further along the forward direction than it reads, after a reverse move.
    backlash = float(-(np.mean(rev, axis=0) - np.mean(fwd, axis=0)) @ u_dir) if fwd and rev else None
    cons = None
    gf = [v for v in per_pass.values() if v['direction'] == 'fwd' and v['se_um'] > 0]
    gr_ = [v for v in per_pass.values() if v['direction'] == 'rev' and v['se_um'] > 0]
    if gf and gr_:
        def wm(g):
            w = np.array([1 / v['se_um'] ** 2 for v in g])
            return float(np.sum(w * [v['period_um'] for v in g]) / w.sum()), float(1 / np.sqrt(w.sum()))
        ma, ua = wm(gf)
        mb, ub = wm(gr_)
        z = (ma - mb) / np.hypot(ua, ub)
        cons = dict(groups="direction fwd vs rev", mean_a=ma, u_a=ua, mean_b=mb, u_b=ub,
                    difference_ppm=(ma / mb - 1) * 1e6, z=float(z), consistent=bool(abs(z) <= 2))
    # ---- repeat positions (closure, backlash, repeatability)
    repeats = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            if np.hypot(*(S[i] - S[j])) < 3.0:
                dF = F[j] - F[i] - (n1[j] - n1[i]) * f['a1'] - (n2[j] - n2[i]) * f['a2']
                repeats.append(dict(a=recs[i]['file'], b=recs[j]['file'],
                                    same_pass=passes[i] == passes[j],
                                    along_um=float(dF @ u_dir), norm_um=float(np.hypot(*dF))))
    # ---- sensitivities
    L_noko = evaluate(phi, 1.0, E)[4]['L']
    dphi = np.radians(sm['rotation_u_deg'])
    L_rot = max(abs(evaluate(phi + dphi, ko, E)[4]['L'] - L_T),
                abs(evaluate(phi - dphi, ko, E)[4]['L'] - L_T))
    terms = {}
    terms['statistical (location and repeatability)'] = max(f['u_L'], se_pass / to20) / L_T * 1e6
    terms['stage scale (uncalibrated)'] = sm['scale_u_ppm']
    terms['offset scale correction'] = 0.1 * abs(L_noko - L_T) / L_T * 1e6 / np.sqrt(3)
    terms['stage/camera rotation'] = L_rot / L_T * 1e6 / np.sqrt(3)
    terms['temperature'] = s['grating_cte'] * (s['temp_u'] if T is not None else 2.0)
    uc = float(np.sqrt(sum(v ** 2 for v in terms.values())))
    a1 = f['a1']
    alpha = float(np.degrees(np.arctan2(_cross(u_dir, a1), u_dir @ a1)))
    for i, r in enumerate(recs):
        r.update(F_um=F[i], n1=float(n1[i]), n2=float(n2[i]), count_frac=float(fr[i]),
                 residual_um=f['resid'][i], used=bool(f['used'][i]))
        if fr[i] > 0.25:
            r['flags'].append(f"period count uncertain (fraction {fr[i]:.2f})")
    span = float(np.ptp(t[f['used']]))
    return dict(
        period_20C_um=L20, period_at_T_um=L_T, T_run_c=T_run, u_k1_ppm=uc, U_k2_ppm=2 * uc,
        U_k2_um=2 * uc * L20 * 1e-6, budget_k1_ppm=terms,
        effective_lattice=eff, half_shift_ratios=rmed,
        stage_to_image=dict(axes=Tm.tolist(), rotation_deg=float(np.degrees(phi)),
                            orientation_scores=scores, swapped_lattice_axes=bool(swapped)),
        stage_vs_keyence_scale_ppm=(ko - 1) * 1e6,
        keyence_period_um=local, n_stops=len(recs), n_used=int(f['used'].sum()),
        span_mm=span / 1000, fit_sigma_um=f['sigma'], dof=f['dof'], lattice_vector_um=a1,
        lattice_vector2_um=f['a2'], a2_fitted=f['fit_a2'], angle_to_travel_deg=alpha,
        axes_angle_deg=float(np.degrees(np.arccos(a1 @ f['a2'] / (np.hypot(*a1) *
                                                                  np.hypot(*f['a2']))))),
        per_pass=per_pass, consistency=cons, backlash_um=backlash, repeats=repeats,
        scale_correction_ppm=sm['scale_correction_ppm'])


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def stage_settings(cfg):
    sec = cfg['stage_mode'] if cfg.has_section('stage_mode') else {}

    def g(k, d):
        v = sec.get(k, '') if sec else ''
        return float(v) if str(v).strip() else d
    return dict(scale_u_ppm=g('scale_u_ppm', 500.0),
                scale_correction_ppm=g('scale_correction_ppm', 0.0),
                rotation_u_deg=g('rotation_u_deg', 0.1),
                min_step_um=g('min_step_um', 20.0))


def run_stage(files, cfg, s, out_dir, T=None, rot_deg=0, table=None, workers=1, load_image=None,
              factor=keyence.TAG17_FACTOR, mpp_override=None, quiet=False):
    """Analyse a stage-stepped set of images; writes results into out_dir and returns them."""
    say = (lambda *a: None) if quiet else print
    if s['dims'] != 2:
        raise SystemExit("[!] stage mode supports 2D gratings only")
    sm = stage_settings(cfg)
    axis = 'x' if rot_deg % 180 == 0 else 'y'
    p_al = s['period_x'] if axis == 'x' else s['period_y']
    p_pe = s['period_y'] if axis == 'x' else s['period_x']
    metas = [image_meta(f, table, factor, mpp_override) for f in files]
    missing = [m['file'] for m in metas if m['stage_x_um'] is None or m['stage_y_um'] is None]
    if missing:
        raise SystemExit(f"[!] no stage position for {', '.join(missing[:5])}; "
                         f"give --stage-table")
    d_stage, straight = assign_passes(metas, sm['min_step_um'])
    ctx = dict(s=s, p_al=p_al, p_pe=p_pe, load_image=load_image)
    say(f"  {len(metas)} images, {len(set(m['pass'] for m in metas))} passes, travel "
        f"{np.ptp([[m['stage_x_um'], m['stage_y_um']] for m in metas], axis=0)} um (x, y)")
    recs, tmpl, rest = [], None, list(metas)
    while rest and tmpl is None:
        m = rest.pop(0)
        rec, tm = process_image(m, ctx, None)
        recs.append(rec)
        say(f"  {m['file']}: " + ("template" if rec['ok'] else rec['flags'][-1]))
        if rec['ok']:
            tmpl = tm
    if rest:
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                more = list(pool.map(_worker, [(m, ctx, tmpl) for m in rest]))
        else:
            more = [process_image(m, ctx, tmpl)[0] for m in rest]
        for r in more:
            say(f"  {r['file']}: pass {r['pass']} {r['direction']}, " +
                (f"period {r['period_px']:.3f} px" if r['ok'] else r['flags'][-1]))
        recs += more
    ok = [r for r in recs if r['ok']]
    if len(ok) < 4:
        raise SystemExit("[!] fewer than 4 images could be measured")
    res = analyse(ok, s, sm, d_stage, T)
    res.update(axis=axis, nominal_period_um=p_al, travel_straightness=straight,
               deviation_from_nominal_ppm=(res['period_20C_um'] / p_al - 1) * 1e6,
               n_failed=len(recs) - len(ok), images=recs)
    os.makedirs(out_dir, exist_ok=True)
    write_stops(os.path.join(out_dir, 'stops.csv'), recs)
    plot_residuals(os.path.join(out_dir, f'residuals_{axis}.png'), ok, res)
    return res


STOP_COLS = ['file', 'pass', 'direction', 'captured', 'stage_x_um', 'stage_y_um', 'mpp', 'ok',
             'used', 'n1', 'n2', 'count_frac', 'residual_along_um', 'residual_across_um',
             'offset_x_um', 'offset_y_um', 'period_px', 'axes_angle_deg', 'fit_rms',
             'repeat_reading', 'flags']


def write_stops(path, recs):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(STOP_COLS)
        for r in recs:
            res = r.get('residual_um')
            off = r.get('offset_px')
            row = dict(r, residual_along_um=res[0] if res is not None else '',
                       residual_across_um=res[1] if res is not None else '',
                       offset_x_um=off[0] * r['mpp'] if off is not None else '',
                       offset_y_um=off[1] * r['mpp'] if off is not None else '',
                       flags='; '.join(r.get('flags', [])))
            w.writerow([(f"{row[c]:.6g}" if isinstance(row.get(c), float) else row.get(c, ''))
                        for c in STOP_COLS])


def plot_residuals(path, recs, res):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(9, 4), dpi=110)
    cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#6250d6']
    passes = sorted({r['pass'] for r in recs}, key=lambda p: int(p) if p.isdigit() else p)
    for k, p in enumerate(passes):
        rr = [r for r in recs if r['pass'] == p]
        n = [r['n1'] for r in rr]
        e = [np.hypot(*r['residual_um']) * np.sign(r['residual_um'][0]) * 1000 for r in rr]
        ax.plot(n, e, 'o', color=cols[k % len(cols)], label=f"pass {p} ({rr[0]['direction']})")
    ax.axhline(0, color='#52514e', lw=1)
    ax.set_xlabel('period number along the travel')
    ax.set_ylabel('residual (nm)')
    ax.set_title(f"Stage mode: {res['period_20C_um']:.4f} um, fit sigma "
                 f"{res['fit_sigma_um'] * 1000:.0f} nm", loc='left', fontsize=11)
    ax.grid(color='#e0dfdb')
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- synthetic test run

def make_synthetic(out_dir, period_um=113.73, grating='all2d', n_stops=10, step_um=2000.0,
                   alpha_deg=0.4, mpp_true=1.0294, keyence_err_ppm=1600.0, stage_err_ppm=0.0,
                   cam_axes=((-1, 0), (0, 1)), cam_rot_deg=0.3, backlash_um=3.0,
                   stage_noise_um=0.5, noise=True, seed=7, width=2880, height=2160):
    """Render a forward + reverse stage run of a grating with a known period.

    The reported stage positions are rounded to 1 um; the true sample displacement is the
    reported one times (1 + stage_err_ppm), plus per-stop noise and a backlash on reverse
    moves. The um/px written to the table is the true one times (1 + keyence_err_ppm).
    Returns the truth dict; images and stage_table.csv go to out_dir."""
    import tifffile
    import synth
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    cfg = synth.Synth(grating=grating, period_x_um=period_um, period_y_um=period_um,
                      feature_um=max(6.0, period_um / 14), seed=seed)
    fcell, fxc, fyc = synth.make_cell(cfg)
    Nc = fcell.shape[0]
    Tc = np.array(cam_axes, float)
    Rc = rot(np.radians(cam_rot_deg)) @ Tc            # stage -> image axes
    ang = np.radians(alpha_deg)
    cx, cy = (width - 1) / 2, (height - 1) / 2
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    ox, oy = (xx - cx) * mpp_true, (yy - cy) * mpp_true
    pos = [(i, 'fwd') for i in range(n_stops)] + [(i, 'rev') for i in reversed(range(n_stops))]
    rows, t0 = [], datetime(2026, 12, 1, 9, 0, 0)
    for k, (i, d) in enumerate(pos):
        S_rep = np.array([1000.0 + i * step_um, 5000.0])
        S_true = S_rep * (1 + stage_err_ppm * 1e-6) + rng.uniform(-stage_noise_um, stage_noise_um, 2)
        if d == 'rev' and i < n_stops - 1:   # after the first reverse move, not at the turnaround
            S_true = S_true + np.array([backlash_um, 0.0])
        c = Rc @ S_true                                 # stage displacement in image axes
        gx, gy = ox + c[0], oy + c[1]                   # sample coordinate under each pixel
        p_ = np.cos(ang) * gx + np.sin(ang) * gy
        q_ = -np.sin(ang) * gx + np.cos(ang) * gy
        coords = [np.mod(q_ / period_um, 1.0) * Nc, np.mod(p_ / period_um, 1.0) * Nc]
        fv = ndi.map_coordinates(fcell, coords, order=1, mode='grid-wrap')
        gv = np.hypot(ndi.map_coordinates(fxc, coords, order=1, mode='grid-wrap'),
                      ndi.map_coordinates(fyc, coords, order=1, mode='grid-wrap'))
        b = np.clip(fv / np.maximum(gv, 1e-6) / mpp_true + 0.5, 0.0, 1.0)
        sd = 1.6 / mpp_true
        I_g = 1.0 - 0.10 * ndi.gaussian_gradient_magnitude(b, sd) * sd / 0.3989 \
            + 0.08 * ndi.gaussian_laplace(b, sd) * sd * sd
        img = 28000.0 * I_g
        if noise:
            img = img + rng.normal(0, 1, img.shape) * np.sqrt(np.maximum(img, 0) + 25)
        name = f"synthetic_{d}_{k:02d}.tif"
        tifffile.imwrite(os.path.join(out_dir, name),
                         np.clip(np.rint(img), 0, 65535).astype(np.uint16), compression='zlib')
        rows.append(dict(file=name, stage_x_um=f"{np.round(S_rep[0]):.0f}",
                         stage_y_um=f"{np.round(S_rep[1]):.0f}",
                         um_per_px=f"{mpp_true * (1 + keyence_err_ppm * 1e-6):.8f}",
                         captured=(t0.replace(minute=k)).isoformat(timespec='seconds')))
    with open(os.path.join(out_dir, 'stage_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    truth = dict(period_um=period_um, expected_um=period_um / (1 + stage_err_ppm * 1e-6),
                 stage_err_ppm=stage_err_ppm, keyence_err_ppm=keyence_err_ppm,
                 cam_rot_deg=cam_rot_deg, backlash_um=backlash_um, grating=grating)
    with open(os.path.join(out_dir, 'truth.json'), 'w') as f:
        json.dump(truth, f, indent=2)
    return truth
