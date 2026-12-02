# Argus camera model and lattice fits.
#
# A diffraction order (m, n) leaves the grating with direction cosines
#     (alpha, beta) = (alpha0, beta0) + m * g1 + n * g2,   |g1| = lambda / period_x,  |g2| = lambda / period_y
# which are exactly linear in the orders; (alpha0, beta0) is the zero-order direction (grating tilt).
#
# Camera: pinhole (f*tan(theta)) with Brown-Conrady distortion, in the OpenCV convention:
#     t = (alpha, beta) / gamma,  gamma = sqrt(1 - alpha^2 - beta^2)    normalised image coordinates
#     r^2 = tx^2 + ty^2
#     xd = tx (1 + k1 r^2 + k2 r^4 + k3 r^6) + 2 p1 tx ty + p2 (r^2 + 2 tx^2)
#     yd = ty (1 + k1 r^2 + k2 r^4 + k3 r^6) + p1 (r^2 + 2 ty^2) + 2 p2 tx ty
#     pixel = principal point + F * (xd, yd)                              (fx = fy = F, no skew)
# Directions in t are measured from the lens axis. The fit finds where the reference's zero order
# lies relative to that axis (the axis offset), which also places the centre of the distortion.
# Which terms are fitted is set in config.ini (distortion = k1, k1 p1 p2, ...). Over the few degrees
# a Fourier lens covers, the higher radial terms (k2, k3) are poorly determined and extrapolate
# badly beyond the reference spots, so k1 is the default.
#
# Reference fit: g1, g2 known (period from config), orthogonal, rotated by phi. Fit F, the principal
#                point, phi, the axis offset and the distortion coefficients.
# Multi-image reference fit (fit_reference_multi): the same reference shot at several rotations
#                about the beam. One camera (F, principal point, axis offset, distortion) is shared;
#                each image has its own rotation phi_i and a small zero-order offset (substrate
#                wedge, which turns with the grating), relative to the first image. Rotations fill
#                in the field around the lens axis, so the distortion is sampled at more azimuths
#                and spot errors that turn with the grating separate from those fixed to the lens.
# Fixed camera:  a calibration file (save_calibration) holds the principal point and distortion; a
#                later single-image reference fit then fits only F, rotation and axis offset, and
#                the file's covariance carries into the sample's calibration uncertainty.
# Sample fit:    camera fixed from the reference. Fit (alpha0, beta0) relative to the reference's zero
#                order and the free vectors g1, g2 (which absorb rotation and any non-orthogonality).
#                |g| gives the sample period.
#
# The wavelength used here cancels: F calibrated with lambda scales with lambda, and the sample's
# |g| is measured on that same scale, so the sample period comes out in units of the reference
# period and the reported angles are those at the report wavelength.

import re
from dataclasses import dataclass, field

import json

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import Delaunay

from spots import outer_order

T_SCALE = 0.04                 # typical |t|; coefficients are fitted in units scaled by this
FD_REL_STEP = 1e-6
CENTROID_FLOOR_PX = 0.005      # minimum per-spot position error used for weighting
COVERAGE_MARGIN = 1.02         # sample spots this far beyond the reference hull count as extrapolated
ADEQUATE_RMS_RATIO = 1.5       # an alternative model fitting worse than this (x the main rms) is not counted


@dataclass(frozen=True)
class DistortionModel:
    """Which Brown-Conrady terms are fitted: radial k1..k<n_k>, and p1, p2 if tangential."""
    n_k: int = 1
    tangential: bool = False

    @classmethod
    def parse(cls, text):
        names = text.replace(',', ' ').lower().split()
        ks = sorted(int(n[1]) for n in names if re.fullmatch(r'k[1-3]', n))
        ps = sorted(n for n in names if re.fullmatch(r'p[12]', n))
        if (len(ks) + len(ps) != len(names) or not ks or ks != list(range(1, len(ks) + 1))
                or ps not in ([], ['p1', 'p2'])):
            raise ValueError(f"distortion = '{text}': use the radial terms k1 (k2, k3) in order, "
                             "optionally with p1 p2; e.g. 'k1' or 'k1 p1 p2'")
        return cls(len(ks), bool(ps))

    @property
    def name(self):
        return ' '.join([f'k{i}' for i in range(1, self.n_k + 1)] + (['p1', 'p2'] if self.tangential else []))

    @property
    def n_coef(self):
        return self.n_k + (2 if self.tangential else 0)

    def alternative(self):
        """The model compared against for the distortion-model uncertainty: tangential terms toggled."""
        return DistortionModel(self.n_k, not self.tangential)


def project(dc, F, pp, axis, k, p):
    """Direction cosines (N, 2), relative to the reference zero order, to pixel positions (N, 2)."""
    d = axis + dc
    t = d / np.sqrt(1 - (d ** 2).sum(axis=1, keepdims=True))
    u = t / T_SCALE
    x, y = u[:, 0], u[:, 1]
    r2 = x * x + y * y
    radial = 1 + sum(ki * r2 ** (i + 1) for i, ki in enumerate(k))
    xd = x * radial + 2 * p[0] * x * y + p[1] * (r2 + 2 * x * x)
    yd = y * radial + p[0] * (r2 + 2 * y * y) + 2 * p[1] * x * y
    return pp + F * T_SCALE * np.c_[xd, yd]


def _rot(phi):
    return np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])


def _weighted_fit(fun, p0, sig):
    """least_squares on (model - data)/sigma; returns params, covariance (Birge-scaled), chi2_red."""
    fit = least_squares(lambda p: (fun(p) / sig).ravel(), p0, method='lm', x_scale='jac')
    dof = max(fit.fun.size - len(p0), 1)
    chi2_red = float((fit.fun ** 2).sum() / dof)
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * max(chi2_red, 1.0)
    return fit.x, cov, chi2_red


def _free_fit(fun, p_full, free, sig):
    """_weighted_fit over the entries of p_full where free is True; the others stay fixed.
    Returns the full parameter vector and a full-size covariance (zero rows for fixed entries)."""
    p_full = np.asarray(p_full, float)
    if free is None or free.all():
        return _weighted_fit(fun, p_full, sig)

    def f(q):
        p = p_full.copy()
        p[free] = q
        return fun(p)
    q, cov_q, chi2 = _weighted_fit(f, p_full[free], sig)
    p = p_full.copy()
    p[free] = q
    cov = np.zeros((len(p), len(p)))
    cov[np.ix_(free, free)] = cov_q
    return p, cov, chi2


def _spot_arrays(spots):
    orders = np.array([[s.m, s.n] for s in spots], float)
    pos = np.array([[s.x, s.y] for s in spots])
    sig = np.maximum(np.array([[s.x_err, s.y_err] for s in spots]), CENTROID_FLOOR_PX)
    return orders, pos, sig


@dataclass
class Camera:
    F: float                   # focal length in pixels
    pp: np.ndarray             # principal point (lens axis on the sensor), px
    axis: np.ndarray           # reference zero-order direction relative to the lens axis (dir. cosines)
    k: np.ndarray              # radial coefficients, in fitted (T_SCALE) units
    p: np.ndarray              # tangential p1, p2, in fitted units; zeros when not fitted
    model: DistortionModel

    def project(self, dc):
        return project(dc, self.F, self.pp, self.axis, self.k, self.p)

    @property
    def c(self):
        """Pixel position of the reference zero-order direction."""
        return self.project(np.zeros((1, 2)))[0]

    @property
    def k_opencv(self):
        return self.k / T_SCALE ** (2 * np.arange(1, len(self.k) + 1))

    @property
    def p_opencv(self):
        return self.p / T_SCALE


@dataclass
class ReferenceFit:
    camera: Camera
    phi: float                 # grating rotation on the sensor, rad
    params: np.ndarray         # (F, ppx, ppy, phi, axis_a, axis_b, k..., p1, p2)
    cov: np.ndarray
    residuals: np.ndarray      # (N, 2) model - measured, px
    chi2_red: float
    g1: np.ndarray
    g2: np.ndarray
    loo_rms: float = np.nan    # leave-one-out prediction rms, px (multi-image: each image held out)
    extrapolation_rms: float = np.nan  # outer ring predicted from a fit to the spots inside it, px
    t_extent: np.ndarray = None  # max |tx|, |ty| covered by the reference spots
    t_points: np.ndarray = None  # (N, 2) tan-directions of the reference spots, for the coverage hull
    positions: np.ndarray = None  # (N, 2) measured spot positions, px, in residual order
    n_camera: int = None       # leading entries of params that define the camera
    fixed_from: str = None     # calibration file holding the principal point and distortion
    images: list = None        # multi-image fit: per-image results
    y_ratio_ppm: float = None  # multi-image fit: period_y / period_x - 1 seen by the camera, ppm
    u_y_ratio_ppm: float = None
    grating_fixed_rms: float = None  # residual that turns with the grating (mean per order), px
    grating_fixed_expected: float = None  # what that mean would be from noise alone, px

    @property
    def model(self):
        return self.camera.model

    @property
    def F(self):
        return self.camera.F

    @property
    def c(self):
        return self.camera.c

    @property
    def u_F(self):
        return float(np.sqrt(self.cov[0, 0]))


def _camera_from_params(p, model):
    i = 6 + model.n_k
    tang = np.asarray(p[i:i + 2]) if model.tangential else np.zeros(2)
    return Camera(F=p[0], pp=np.asarray(p[1:3]), axis=np.asarray(p[4:6]), k=np.asarray(p[6:i]),
                  p=tang, model=model)


def _reference_model(orders, steps, model):
    def fun(p):
        dc = (orders * steps) @ _rot(p[3]).T
        return _camera_from_params(p, model).project(dc)
    return fun


def _fit_reference_spots(orders, pos, sig, steps, model, p0, free=None):
    fun = _reference_model(orders, steps, model)
    return _free_fit(lambda q: fun(q) - pos, p0, free, sig)


def _fixed_mask(n_cam, model):
    """Camera entries left free when a calibration file holds the principal point and distortion."""
    free = np.ones(n_cam, bool)
    free[[1, 2]] = False
    free[6:6 + model.n_coef] = False
    return free


def _t_of(dc):
    return dc / np.sqrt(1 - (dc ** 2).sum(axis=1, keepdims=True))


def fit_reference(pattern, sin_x, sin_y, F0, model=DistortionModel(), leave_one_out=True, fixed=None):
    """
    Calibrates the camera from the reference pattern. sin_x, sin_y are lambda/period of the
    reference along its two axes (direction-cosine step per order). With leave_one_out, also runs
    the leave-one-out and extrapolation checks. With fixed (a CameraCalibration), the principal
    point and distortion come from it and only F, rotation and axis offset are fitted.
    """
    orders, pos, sig = _spot_arrays(pattern.used)
    steps = np.array([sin_x, sin_y])
    if fixed is not None:
        model = fixed.model
    n_par = 6 + model.n_coef
    if orders.shape[0] * 2 <= n_par:
        raise RuntimeError(f"Not enough reference spots for distortion model {model.name}")
    p0 = np.r_[F0, pattern.center, np.arctan2(pattern.a1[1], pattern.a1[0]), 0.0, 0.0, 0.0]
    free = None
    if fixed is not None:
        p0 = fixed.start(F0, p0[3])
        free = _fixed_mask(n_par, model)
        # Start the axis offset from where the pattern centre lands under the fixed camera
        p0[4:6] = _axis_start(fixed, p0, pattern.center)
    else:
        base = DistortionModel(1, False)
        if model != base:
            # Larger models start from the converged k1 fit; from a cold start they can step off the sphere
            p_base, _, _ = _fit_reference_spots(orders, pos, sig, steps, base, p0)
            p0 = np.r_[p_base, np.zeros(model.n_coef - 1)]
    p, cov, chi2 = _fit_reference_spots(orders, pos, sig, steps, model, p0, free)
    if fixed is not None:
        held = ~free
        cov[np.ix_(held, held)] = fixed.cov_block

    loo = extrap = np.nan
    if leave_one_out:
        errs = []
        for j in range(len(orders)):
            keep = np.arange(len(orders)) != j
            pj, _, _ = _fit_reference_spots(orders[keep], pos[keep], sig[keep], steps, model, p, free)
            errs.append(_reference_model(orders[j:j + 1], steps, model)(pj)[0] - pos[j])
        loo = float(np.sqrt((np.array(errs) ** 2).sum(axis=1).mean()))

        # Extrapolation check: calibrate on the spots inside the outer ring, predict the outer ring
        outer = ((np.abs(orders[:, 0]) == np.abs(orders[:, 0]).max())
                 | (np.abs(orders[:, 1]) == np.abs(orders[:, 1]).max()))
        if outer.any() and (~outer).sum() >= n_par:
            pi, _, _ = _fit_reference_spots(orders[~outer], pos[~outer], sig[~outer], steps, model, p,
                                            free)
            e = _reference_model(orders[outer], steps, model)(pi) - pos[outer]
            extrap = float(np.sqrt((e ** 2).sum(axis=1).mean()))

    t = _t_of((orders * steps) @ _rot(p[3]).T)
    R = _rot(p[3])
    return ReferenceFit(camera=_camera_from_params(p, model), phi=p[3], params=p, cov=cov,
                        residuals=_reference_model(orders, steps, model)(p) - pos, chi2_red=chi2,
                        g1=R @ [sin_x, 0.0], g2=R @ [0.0, sin_y], loo_rms=loo,
                        extrapolation_rms=extrap, t_extent=np.abs(t).max(axis=0), t_points=t,
                        positions=pos, n_camera=len(p),
                        fixed_from=fixed.path if fixed is not None else None)


def _axis_start(fixed, p0, center):
    """Axis offset (direction cosines) that puts the zero order at `center` under the fixed camera."""
    cam = _camera_from_params(p0, fixed.model)
    a = np.zeros(2)
    for _ in range(50):
        d = center - project(np.zeros((1, 2)), cam.F, cam.pp, a, cam.k, cam.p)[0]
        a = a + d / cam.F
        if np.hypot(*d) < 1e-3:
            break
    return a


# --- Several images of the reference at different rotations ---------------------------------

@dataclass
class RefImage:
    """One reference image in a multi-image calibration."""
    label: str
    nominal_deg: float
    orders: np.ndarray
    pos: np.ndarray
    sig: np.ndarray
    outer: np.ndarray          # spots in the pattern's outer ring
    flipped: bool = False      # labels turned by 180 deg to follow the nominal rotation


def ref_image(pattern, label, nominal_deg, flipped=False):
    orders, pos, sig = _spot_arrays(pattern.used)
    outer = ((np.abs(orders[:, 0]) == outer_order(pattern.nx))
             | (np.abs(orders[:, 1]) == outer_order(pattern.ny)))
    return RefImage(label, nominal_deg, orders, pos, sig, outer, flipped)


def _pose(p, i, n_cam):
    """Rotation and zero-order offset of image i; image 0 uses the camera block's rotation."""
    if i == 0:
        return p[3], np.zeros(2)
    j = n_cam + 3 * (i - 1)
    return p[j], np.asarray(p[j + 1:j + 3])


def _multi_model(images, steps, model, n_cam, y_ratio=False):
    """Pixel positions of every image's spots (optionally only the spots in masks)."""
    def fun(p, masks=None):
        cam = _camera_from_params(p[:n_cam], model)
        s = steps * np.array([1.0, 1.0 + p[-1]]) if y_ratio else steps
        out = []
        for i, im in enumerate(images):
            phi, d = _pose(p, i, n_cam)
            o = im.orders if masks is None else im.orders[masks[i]]
            out.append(cam.project(d + (o * s) @ _rot(phi).T))
        return np.concatenate(out)
    return fun


def _fit_multi(images, steps, model, p0, free=None, masks=None, y_ratio=False):
    n_cam = 6 + model.n_coef
    fun = _multi_model(images, steps, model, n_cam, y_ratio)
    pick = (lambda a, i: a) if masks is None else (lambda a, i: a[masks[i]])
    pos = np.concatenate([pick(im.pos, i) for i, im in enumerate(images)])
    sig = np.concatenate([pick(im.sig, i) for i, im in enumerate(images)])
    if free is not None and len(free) < len(p0):
        free = np.r_[free, np.ones(len(p0) - len(free), bool)]
    return _free_fit(lambda q: fun(q, masks) - pos, p0, free, sig)


def _fit_pose(camera, im, steps, phi0, d0):
    """Rotation and zero-order offset of one image with the camera held fixed."""
    def fun(q):
        return camera.project(q[1:3] + (im.orders * steps) @ _rot(q[0]).T) - im.pos
    q, _, _ = _weighted_fit(fun, np.r_[phi0, d0], im.sig)
    return q, fun(q)


def _rms_px(res):
    return float(np.sqrt((res ** 2).sum(axis=1).mean()))


def fit_reference_multi(images, single_fits, sin_x, sin_y, model=DistortionModel(), fixed=None,
                        checks=True):
    """
    One camera from several images of the reference grating at different rotations about the
    beam. images: RefImage list (the first is the anchor); single_fits: a k1 fit_reference result
    per image, the starting point. Returns a ReferenceFit whose camera serves the sample fit as
    usual, with per-image results in .images.
    """
    steps = np.array([sin_x, sin_y])
    if fixed is not None:
        model = fixed.model
    n_cam = 6 + model.n_coef
    free = _fixed_mask(n_cam, model) if fixed is not None else None
    k1 = DistortionModel(1, False)

    def start(fits, mdl, src=0):
        # Camera block from image src's single fit (with the anchor's rotation); poses from each
        # image's own single fit
        base = np.array(fits[src].params[:fits[src].n_camera], float)
        base[3] = fits[0].params[3]
        n = 6 + mdl.n_coef
        p = base[:n] if len(base) >= n else np.r_[base, np.zeros(n - len(base))]
        for f in fits[1:]:
            p = np.r_[p, f.phi, (f.c - fits[0].c) / fits[0].F]
        return p

    def fit_all(imgs, fits, masks=None):
        # A single-image fit can settle in a false minimum (principal point and k1 trading off),
        # so the camera block is started from the anchor and from the best-fitting single image,
        # and the better joint fit is kept
        rms = [np.sqrt((f.residuals ** 2).sum(axis=1).mean()) for f in fits]
        best = None
        for src in dict.fromkeys([0, int(np.argmin(rms))]):
            if fixed is None and model != k1:
                pb, _, _ = _fit_multi(imgs, steps, k1, start(fits, k1, src), masks=masks)
                p0 = np.r_[pb[:7], np.zeros(model.n_coef - 1), pb[7:]]
            else:
                p0 = start(fits, model, src)
            res = _fit_multi(imgs, steps, model, p0, free, masks)
            if best is None or res[2] < best[2]:
                best = res
        return best

    p, cov, chi2 = fit_all(images, single_fits)
    fun = _multi_model(images, steps, model, n_cam)
    pos = np.concatenate([im.pos for im in images])
    residuals = fun(p) - pos
    camera = _camera_from_params(p[:n_cam], model)
    if fixed is not None:
        held = np.r_[~free, np.zeros(len(p) - n_cam, bool)]
        cov[np.ix_(held, held)] = fixed.cov_block

    # Per-image results
    out_images, t_pts, at = [], [], 0
    for i, im in enumerate(images):
        phi, d = _pose(p, i, n_cam)
        r = residuals[at:at + len(im.pos)]
        at += len(im.pos)
        t_pts.append(_t_of(d + (im.orders * steps) @ _rot(phi).T))
        out_images.append(dict(label=im.label, nominal_deg=im.nominal_deg, flipped=im.flipped,
                               rotation_deg=float(np.degrees(phi)),
                               zero_order_offset_mrad=(d * 1e3).tolist(), spots_used=len(im.pos),
                               rms_px=_rms_px(r), residuals=r, held_out_rms_px=None))
    t_pts = np.concatenate(t_pts)

    loo = extrap = np.nan
    y_ratio = u_y = None
    if checks and len(images) >= 2:
        # Each image held out: calibrate on the others, fit only its pose, see how well it fits
        errs = []
        for i, im in enumerate(images):
            others = [j for j in range(len(images)) if j != i]
            pj, _, _ = fit_all([images[j] for j in others], [single_fits[j] for j in others])
            cam_j = _camera_from_params(pj[:n_cam], model)
            phi_i, d_i = _pose(p, i, n_cam)
            # the held-out fit measures zero-order offsets from the first remaining image
            _, r = _fit_pose(cam_j, im, steps, phi_i, d_i - _pose(p, others[0], n_cam)[1])
            out_images[i]['held_out_rms_px'] = _rms_px(r)
            errs.append(r)
        loo = _rms_px(np.concatenate(errs))

        # Outer rings of all images predicted from a fit to the spots inside them
        masks = [~im.outer for im in images]
        if all(m.sum() >= 3 for m in masks) and any(im.outer.any() for im in images):
            pi, _, _ = fit_all(images, single_fits, masks)
            outer = [im.outer for im in images]
            e = fun(pi, outer) - np.concatenate([im.pos[im.outer] for im in images])
            extrap = _rms_px(e)

        # The period ratio y/x as the camera sees it, when the rotations make it observable
        distinct = {round(im.nominal_deg % 180, 3) for im in images}
        if len(distinct) >= 2:
            py, cy, _ = _fit_multi(images, steps, model, np.r_[p, 0.0], free, y_ratio=True)
            # the fitted scale is on lambda/period; the period ratio is its inverse
            y_ratio = float((1 / (1 + py[-1]) - 1) * 1e6)
            u_y = float(np.sqrt(cy[-1, -1]) / (1 + py[-1]) ** 2 * 1e6)

    # Residual that turns with the grating: rotate each image's residual into the grating frame
    # and average per order over the images that measured it
    per_order = {}
    for i, (im, info) in enumerate(zip(images, out_images)):
        phi, _ = _pose(p, i, n_cam)
        rg = info['residuals'] @ _rot(-phi).T
        for (m, n), v in zip(im.orders.astype(int), rg):
            per_order.setdefault((m, n), []).append(v)
    multi = [np.array(v) for v in per_order.values() if len(v) >= 2]
    g_rms = g_exp = None
    if multi:
        g_rms = _rms_px(np.array([v.mean(axis=0) for v in multi]))
        total2 = (residuals ** 2).sum(axis=1).mean()
        g_exp = float(np.sqrt(np.mean([total2 / len(v) for v in multi])))

    R = _rot(p[3])
    return ReferenceFit(camera=camera, phi=p[3], params=p, cov=cov, residuals=residuals,
                        chi2_red=chi2, g1=R @ [sin_x, 0.0], g2=R @ [0.0, sin_y], loo_rms=loo,
                        extrapolation_rms=extrap, t_extent=np.abs(t_pts).max(axis=0),
                        t_points=t_pts, positions=pos, n_camera=n_cam,
                        fixed_from=fixed.path if fixed is not None else None, images=out_images,
                        y_ratio_ppm=y_ratio, u_y_ratio_ppm=u_y, grating_fixed_rms=g_rms,
                        grating_fixed_expected=g_exp)


# --- Camera calibration file ----------------------------------------------------------------

@dataclass
class CameraCalibration:
    """Principal point and distortion held fixed in later reference fits."""
    model: DistortionModel
    F: float
    pp: np.ndarray
    k: np.ndarray              # fitted (T_SCALE) units
    p: np.ndarray              # fitted units
    cov_block: np.ndarray      # covariance of (ppx, ppy, k..., p1, p2), fitted units
    path: str = None
    info: dict = None

    def start(self, F0, phi0):
        """A reference parameter vector with this camera and the given F and rotation."""
        tang = self.p if self.model.tangential else []
        return np.r_[F0, self.pp, phi0, 0.0, 0.0, self.k, tang].astype(float)


def save_calibration(path, ref_fit, info):
    """Writes the camera of a reference fit: principal point, distortion and their covariance."""
    model, n_cam = ref_fit.model, ref_fit.n_camera
    held = ~_fixed_mask(n_cam, model)
    cam = ref_fit.camera
    data = dict(info, T_SCALE=T_SCALE, distortion_terms=model.name, F_px=float(cam.F),
                principal_point_px=cam.pp.tolist(), k_fitted=cam.k.tolist(),
                p_fitted=cam.p.tolist() if model.tangential else [],
                k_opencv=cam.k_opencv.tolist(),
                p_opencv=cam.p_opencv.tolist() if model.tangential else [],
                covariance_names=['ppx', 'ppy'] + [f'k{i}' for i in range(1, model.n_k + 1)]
                + (['p1', 'p2'] if model.tangential else []),
                covariance=ref_fit.cov[:n_cam, :n_cam][np.ix_(held, held)].tolist())
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def load_calibration(path):
    with open(path) as f:
        d = json.load(f)
    if abs(d['T_SCALE'] - T_SCALE) > 1e-12:
        raise ValueError(f"{path}: written with T_SCALE {d['T_SCALE']}, this code uses {T_SCALE}")
    model = DistortionModel.parse(d['distortion_terms'])
    return CameraCalibration(model=model, F=d['F_px'], pp=np.array(d['principal_point_px']),
                             k=np.array(d['k_fitted']), p=np.array(d['p_fitted'] or [0.0, 0.0]),
                             cov_block=np.array(d['covariance']), path=path, info=d)


@dataclass
class SampleFit:
    zero_dir: np.ndarray       # (alpha0, beta0), zero-order direction relative to the reference's
    g1: np.ndarray             # direction-cosine step per order along the grid x axis
    g2: np.ndarray             # along the grid y axis
    cov: np.ndarray            # covariance of (alpha0, beta0, g1x, g1y, g2x, g2y), this fit only
    residuals: np.ndarray
    chi2_red: float
    camera: Camera
    u_g_calib: np.ndarray = field(default_factory=lambda: np.zeros(2))   # |g1|,|g2| from the camera
    n_extrapolated: int = 0    # used spots outside the field the reference calibrated
    t_extent: np.ndarray = None  # max |tx|, |ty| reached by the sample spots

    @property
    def c(self):
        """Pixel position of the sample's zero-order direction."""
        return self.camera.project(self.zero_dir[np.newaxis])[0]

    @property
    def mags(self):
        return np.array([np.hypot(*self.g1), np.hypot(*self.g2)])


def _fit_lattice(orders, pos, sig, camera, p0):
    def model(p):
        dc = p[:2] + orders[:, :1] * p[2:4] + orders[:, 1:] * p[4:6]
        return camera.project(dc) - pos
    p, cov, chi2 = _weighted_fit(model, p0, sig)
    return p, cov, chi2, model(p)


def fit_sample(pattern, ref):
    """Measures the sample lattice in direction cosines using the reference camera calibration."""
    orders, pos, sig = _spot_arrays(pattern.used)
    cam = ref.camera
    # Starting lattice: the pixel lattice vectors span one grid step (2 orders for even counts)
    step_x = 2 if pattern.nx % 2 == 0 else 1
    step_y = 2 if pattern.ny % 2 == 0 else 1
    p0 = np.r_[(pattern.center - cam.c) / cam.F, pattern.a1 / (cam.F * step_x),
               pattern.a2 / (cam.F * step_y)]
    p, cov, chi2, res = _fit_lattice(orders, pos, sig, cam, p0)
    fit = SampleFit(zero_dir=p[:2], g1=p[2:4], g2=p[4:6], cov=cov, residuals=res, chi2_red=chi2,
                    camera=cam)

    t = _t_of(p[:2] + orders[:, :1] * p[2:4] + orders[:, 1:] * p[4:6])
    fit.n_extrapolated = int(outside_coverage(t, ref.t_points).sum())
    fit.t_extent = np.abs(t).max(axis=0)

    # Propagate the reference calibration's covariance into |g1|, |g2| by finite differences
    def mags(ref_params):
        q, *_ = _fit_lattice(orders, pos, sig, _camera_from_params(ref_params, cam.model), p)
        return np.array([np.hypot(*q[2:4]), np.hypot(*q[4:6])])
    base = fit.mags
    jac = np.zeros((2, len(ref.params)))
    for k in range(ref.n_camera or len(ref.params)):
        if k == 3 or ref.cov[k, k] == 0:
            continue           # the rotation does not enter the camera; held entries have no spread
        dp = np.zeros(len(ref.params))
        dp[k] = FD_REL_STEP * max(abs(ref.params[k]), 1.0)
        jac[:, k] = (mags(ref.params + dp) - base) / dp[k]
    fit.u_g_calib = np.sqrt(np.diag(jac @ ref.cov @ jac.T))
    return fit


def outside_coverage(t, t_ref, margin=None):
    """True for directions outside the hull of the reference spots (grown by the margin)."""
    margin = COVERAGE_MARGIN if margin is None else margin
    c = t_ref.mean(axis=0)
    return Delaunay(t_ref).find_simplex(c + (t - c) / margin) < 0


def magnitude_uncertainty(g, cov2):
    """Standard uncertainty of |g| from the 2x2 covariance of g."""
    unit = g / np.hypot(*g)
    return float(np.sqrt(unit @ cov2 @ unit))


@dataclass
class AxisResult:
    axis: str
    count: int                 # spots along this axis
    sin_step: float            # lambda / period
    u_rel: float               # relative standard uncertainty of sin_step
    period_um: float
    sep_pm1_deg: float         # angle between orders -1 and +1
    adjacent_deg: float        # angle between neighbouring spots at the centre
    outer_order: int
    full_deg: float            # angle between the outermost spots
    u_sep_pm1_deg: float
    u_adjacent_deg: float
    u_full_deg: float


def axis_result(axis, count, sin_step, u_rel, wavelength_nm):
    """Angles along one grating axis, in the plane containing that axis and the optical axis."""
    def angle(order):
        return 2 * np.degrees(np.arcsin(order * sin_step))

    def u_angle(order):
        return 2 * np.degrees(order * sin_step * u_rel / np.sqrt(1 - (order * sin_step) ** 2))

    m_out = outer_order(count)
    even = count % 2 == 0
    sep, u_sep = angle(1), u_angle(1)
    return AxisResult(axis=axis, count=count, sin_step=sin_step, u_rel=u_rel,
                      period_um=wavelength_nm * 1e-3 / sin_step,
                      sep_pm1_deg=sep, u_sep_pm1_deg=u_sep,
                      adjacent_deg=sep if even else sep / 2,
                      u_adjacent_deg=u_sep if even else u_sep / 2,
                      outer_order=m_out, full_deg=angle(m_out), u_full_deg=u_angle(m_out))
