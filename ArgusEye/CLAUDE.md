# Argus – DOE diffraction-angle metrology station (Neurophos)

Context handoff from the Claude (Cowork) design conversation, 2026-11-03. Owner: Daniel Dominguez.

## Goal
Measure the diffraction angle of 1310 nm 9 × 5-spot DOEs.
- Nominal spot spacing 0.66° (both axes), tolerance ±0.001° (≈ ±1500 ppm).
- Measurement target: ≤ 150 ppm (k = 2) on the angle; reference-grating calibration target ≤ 50 ppm (k = 2).
- DOE period ≈ 113.7 µm. DOE orders: m_x = −4..+4 (9 spots), m_y = −2..+2 (5 spots), zero order present.
- The 0.66° spec is in air at 1310 nm (user, 2026-11-18). ArgusEye already reports at 1310.0 nm in air from the period. The measurement λ only has to be stable between reference and DUT shots, so no Ciddor correction is needed for the reported angle.
- Production use case (2026-11-18): first batch is < 20 POC1 9×5 DOEs, measured by the user.
  - One 9×5 from the batch is characterized on the Keyence (X and Y) and becomes the reference; the rest are measured against it (same design).
  - Priority: few measurements and few part swaps per DUT.
  - Error budget from the same-design MS-460 test: ~60 ppm X / ~100 ppm Y (k=1) excluding the reference period.

## Method (substitution with a Fourier lens)
- Collimated 1310 nm beam → grating at the front focal plane of the lens → camera at the back focal plane.
- Spot position x = f · tan θ. Orders are separated by sin θ_m = mλ/Λ.
- A reference grating (Holo/Or, Λ ≈ 242.12 µm, 1D, 8 spots at odd orders ±1, ±3, ±5, ±7, first order ≈ 0.31°) is swapped in A–B–A with the DOE on a kinematic base. The ratio of spot spacings gives Λ_DOE / Λ_ref, so the camera scale (f / pixel) cancels.
- Result: θ_DOE from Λ_DOE = Λ_ref × (ratio), sin θ = λ/Λ, with λ from the wavemeter.
- 2D affine fit of the full spot grid (pitch, rotation, centre); camera roll ±3° is fine.
- A–B–A swaps, ~5 cycles; Allan deviation picks frames per reading.
- Air-index (Ciddor) correction with T, P, RH; λ is reported in vacuum by the meter.

## Hardware
- Source: Thorlabs S3FC1310 (DFB, 1.5 mW, FC/PC), 99:1 tap TN1310R1F1, VOA50-FC.
- Wavelength: Bristol 771A-NIR laser spectrum analyzer (1% tap port).
- Collimator: Thorlabs F220FC-C (f = 11.23 mm) in LMR1.
- Fourier lens: Thorlabs AC254-060-C, f = 60 mm; tube SM1V05 + SM1L05/L10 + SM1A9 (C-mount).
- Camera: LUCID Triton TRI013S-WC (Sony IMX990 InGaAs, 1280 × 1024, 5 µm pixels, GigE, Arena SDK). Use 12/16-bit mono, fixed gain/exposure, no auto features, jumbo frames.
- Grating holders: post + gimbal on KB kinematic base; Newport CONEX-LDS autocollimator via pellicle for tilt checks (not yet received).

## Expected image content
- DOE: 45 spots on a ~5.5 × 2.8 mm grid; spacing ≈ f·tan(0.66°) ≈ 0.691 mm ≈ 138 px.
- Reference: 8 spots in a row, spacing between adjacent lit orders ≈ 2 × 0.325 mm ≈ 130 px (orders ±1, ±3, ±5, ±7 at 0.325 mm × m).
- Centroid target ≈ 0.03–0.04 px per spot.

## Analysis script requirements (first task)
1. Load camera frames (Arena-saved TIFF/PNG/raw, 16-bit). Stack and average N frames, with dark/background subtraction.
2. Detect spots (threshold + connected components), then refine centroids sub-pixel:
   intensity-weighted centroid in an ROI with background removal, or a 2D Gaussian fit. Report per-spot SNR and saturation flags.
3. Index spots to orders (m_x, m_y) using the expected grid.
4. Fit the affine grid x = c + m·a1 + n·a2 (least squares). Output pitch, rotation, residuals and pitch uncertainty.
5. For A–B–A data, compute the ratio of DOE pitch to reference pitch (accounting for the reference's odd-order indexing), the drift-corrected mean, and the standard deviation.
6. Convert to angle using λ from the Bristol log and Λ_ref. Report θ, uncertainty and a pass/fail against 0.66° ± 0.001°.
7. Log everything (CSV/JSON) with timestamps; make plots of residuals and Allan deviation.

## Implementation status (2026-11-03)
Bare-bones single-pair analysis is built: `ArgusEye.py` (CLI, report, outputs), `spots.py` (detection, indexing, centroids), `lattice.py` (camera model and fits), `sources.py` (Frame + stub hooks for Arena capture, Bristol λ, T/P/RH, Ciddor), `config.ini`. Run with `.venv\Scripts\python.exe ArgusEye.py`.
- Current parts: reference Holo/Or MS-460 (8 × 6, odd orders, nominal 0.62° separation used until it is characterized), sample Holo/Or MS-500 (6 × 4). The 9 × 5 Neurophos DOE is handled (odd counts include the zero order) but not yet measured.
- Separation angle = angle between neighbouring spots (−1/+1 for even counts, 0/+1 for odd counts); also reports −1↔+1 and the full angle between outermost spots, per axis (2·asin(m·λ/Λ)).
- Camera model (2026-11-12): pinhole f·tanθ + Brown–Conrady distortion, OpenCV convention, single F (fx = fy). Fits F, principal point, rotation, the reference zero order's offset from the lens axis, and the terms in `[detection] distortion` (default `k1`). Chosen over the earlier degree-3 2D polynomial on the 11-frame MS-460 set: k1 alone (7 params) predicts left-out spots at 0.093 px vs 0.100 px for the polynomial (18 params). Calibrated on the inner spots only, it predicts the outer ring at 0.10 px vs 0.24 px for the polynomial; degree 4 and k2 diverge. This matters because the MS-500 (±2.9°) and the 9×5 DOE (±2.6°) reach beyond the reference field (±2.2° in x). Distortion-model uncertainty = shift when p1 p2 are toggled, counted only if that model fits (rms ≤ 1.5× main), /√3. The earlier ±1-degree rule counted an inadequate degree-2 fit and inflated the term to ~1300 ppm.
- Earlier first-image notes: strong off-centre distortion and oversized spots (σ ≈ 13 px vs ~2.5 px expected) in the first images suggest the camera is not at the back focal plane and/or the beam is off-centre on the lens.
- Angles are reported at 1310 nm in air; λ cancels in the substitution, no air-index correction yet. Pass/fail only when a spec is set per sample in config.ini.
- Reference period (2026-11-12): `[reference] period_file` reads KeyMaster's `grating_period.json` (priority over `period_um`, then `separation_deg`). KeyMaster x = ArgusEye x (the reference's 8-spot direction); y = x while `y_measured` is false. `traceable: false` (or the nominal separation) flags every result INTERIM. Current file: Keyence-calibration value 244.244 µm, u = 5025 ppm (k = 1); a traceable stage-micrometer value (~30 ppm, k = 2) will replace it in the same format.
- Images (2026-11-12): Arena Mono16 .raw + .raw.json sidecar (12-bit data in the top bits), in `Images/`, gitignored. Naming `<part>_<Ref|Smp>_<yyyymmdd-hhmm>_<nn|dark>.raw`; config paths accept wildcards. First set: MS-460 reference, 11 frames + 1 dark (`MS-460-2-N-A_Ref_20261112-1642_*`): frame-to-frame spot jitter ≈ 0.008 px; the 0.078 px fit residual is a fixed per-spot pattern (repeatable to 0.003 px), not noise.
- MS-500 result (2026-11-12, `MS-500-1-Y-A_Smp_20261112-1725_*`, 11 frames + dark): −1/+1 = 1.15348° X, 1.15382° Y at 1310 nm (period 130.14 / 130.11 µm), interim (KeyMaster period not traceable). Datasheet: 0.93° at the 1064 nm design wavelength = 1.1450° at 1310 nm, so we measure +0.74% (≈1.5σ of the 5025 ppm reference period).
  - Open issue: the sample fits the reference camera at 0.35 px rms (reference 0.085 px). The residuals are symmetric and radial: the sample sees more barrel than the reference (joint-fit k1 −5.0 vs −4.5). A joint camera fit moves the result +620 ppm X / +310 ppm Y, and this is not in the uncertainty budget yet. Suspected cause: a different axial position of the patterned surface (substrate thickness / pattern side / holder), which changes where each order crosses the lens. Tilt is aligned by iris retro-reflection (~0.1°, i.e. ~1 ppm) and is unlikely to be the cause.
  - Dark level fell 187 → 75 counts between sets with no exposure/gain change, likely sensor temperature (warm-up). Each set has its own dark.
- Next steps (pending user decisions):
  1. Measure the MS-500 on the Keyence via KeyMaster; also the MS-460's y axis if possible. Compare the period ratio MS-500/MS-460, where the Keyence scale cancels. ArgusEye ratio: 0.53284 X / 0.53268 Y with the reference-only camera; the joint fit gives 0.53317 / 0.53285.
  2. Proposed, not yet approved:
     - a `[sample] period_file` comparison;
     - the joint-fit check added to the report and the uncertainty budget;
     - `spec_wavelength_nm`, to scale datasheet specs to 1310 nm;
     - reporting the zero-order leak strength.
  3. Bench work:
     - match the axial position of both gratings, then take two reference shots ~2 mm apart to measure the k1 sensitivity;
     - give the camera a 30–60 min warm-up;
     - log the camera temperature, if Arena exposes DeviceTemperature.
- Alignment mode (2026-11-16): `ArgusEye.py --align [--ref …] [--shift-mm δ]` fits the reference only. It reports the spot size (focus), F with its frame-to-frame uncertainty, and the pattern centre vs the sensor centre, and appends each run to `output/align_log.csv`.
  - With `--shift-mm` (grating moved δ toward the lens since the previous run), it gives the camera offset from the back focal plane, Δz = (ΔF/F)·f²/δ, plus the SM1V05 correction (0.635 mm/turn).
  - Rationale: F_apparent = f + Δz(1 − d/f). At the back focal plane, the scale doesn't depend on the grating position. Off it, a reference/sample position difference δ biases the result by about Δz·δ/f², which is the likely cause of the MS-500 mismatch.
  - Verified on synthetic data: an imposed 280 ppm change gave Δz 0.200 mm.
  - Bench results (2026-11-16, MS-460, 5 mm grating moves):
    - test 1: camera 3.4 mm short of the back focal plane; lens tube rebuilt;
    - test 2: 0.40 mm beyond;
    - test 3 (`Images/185mm_*`, `180mm_*`): 0.058 mm short (ΔF +81 ppm), F = 59.97 mm, spot σ 3.6 px;
    - test 4 (`Images/111626-1638/`, after a 0.09-turn lengthening): 0.008 mm beyond (±0.002; ΔF −10 ppm), F = 59.983 mm, spot σ 3.7 px, fit rms 0.13 px, zero order 30 px left of and 73 px above the sensor centre. The 0.066 mm move matched the 0.058 mm intended. Position accepted; the remaining 0.01 turn is below hand resolution.
  - Residual sensitivity is Δz/f², now ≈ 2 ppm per mm of reference/DOE position difference (was ~16 ppm/mm at test 3). Still keep both parts at the same position.
  - Tube scan (2026-11-18, `Images/111826/`, MS-460 fixed; −1, −½, 0, +½, +1 turn, + = shorter tube, 0.635 mm/turn):
    - Spot σ on the 10 spots unsaturated in every set: 4.81, 4.51, 4.15, 3.84, 3.50 px, still falling at +1. A Gaussian-beam fit puts best focus about 1.6–2.1 mm closer to the lens than the back focal plane (+2.5 to +3.3 turns), so the beam into the lens is slightly converging. That is consistent with a fixed collimator aligned at a longer wavelength (~60 µm fibre offset in the F220FC). It costs spot size, not scale: the back-focal-plane test does not depend on collimation. The camera stays at the mark.
    - F against tube setting (clean sets −1, −½, 0: 11995.5, 11996.2, 11998.2 px) gives ≈ −354 ppm per mm of Δz, so (1 − d/f) ≈ −0.021: the grating sits ≈ 1.3 mm beyond the front focal plane, i.e. nearly image-side telecentric (≈ 0.4 ppm per µm of focus drift).
    - F at the mark is 11998.2 px against 11996.6 on 11/16 (+133 ppm), between sessions; the cause is unknown (wavelength, temperature or tube reset). The reference must be measured in the same session as the DOE.
    - The +½ and +1 sets saturated (20 and 38 spots clipped at 65504). Keep peaks ≤ ~80%: spots brighten toward focus.
    - Dark medians ranged 1344–2496 counts within 4 minutes; check that the sensor temperature is stable.
    - Bristol (NuView) log `NuView log 1.csv` held timestamps only, with no wavelength column; the user read ~1308.4 nm off the screen.  - Fix (2026-11-18): saturation is now judged on the raw per-pixel maximum before dark subtraction (`Frame.raw_peak`, `Spot.raw_peak`). Before this, a dark of ~1800 counts hid clipped spots (raw 65504 read as 97% < 98%).
- MS-500 re-measurement (2026-11-18, `Images/111826-1638/`):
  - Setup: interleaved MS460-Seq1, MS500-Seq1, … Seq3 (16:22–16:36), 10 frames + 1 dark each, camera at the back-focal-plane mark.
  - Wavelength: Bristol `NuView log 1.csv`, now with a wavelength column; the laser was retuned to 1310.893 nm (vacuum) and held within 0.8 pm (< 1 ppm) all session. Reference F rose 59.983 → 60.091 mm (+1800 ppm) since 11/16, which matches the +1900 ppm λ change from 1308.4 nm: the camera and Bristol agree.
  - Result (k1, diagonal pairs): X 1.14520 / 1.14512 / 1.14511°, Y 1.14605 / 1.14589 / 1.14587°.
    - X = 1.1451° is +100 ppm vs the datasheet 1.14502°; Y is +800 ppm (Y uses the x period, since KeyMaster y is not measured).
    - Against 11/12 (1.15348°), X fell 7300 ppm, which confirms the back-focal-plane offset as the cause of that mismatch.
    - Across all 9 ref × sample pairings: X 1.14506–1.14525°. Reference re-seats move X ~90 ppm and sample re-seats ~40 ppm.
  - Open issue, now the largest after the reference period:
    - MS-500 fit rms is 0.70–0.76 px (11/12: 0.35 px) against 0.11 px for the reference. The residual is a fixed per-column pattern (left columns +, right −, same sign as 11/12) that repeats across all 3 sets.
    - Distortion models k1 p1 p2, k1 k2 p1 p2 and k1 k2 k3 p1 p2 don't remove it (sample rms 0.57–0.73 px).
    - A joint camera fit (scratch `smpmodel1118.py`, pair 2) gives X 1.1464°, Y 1.1466°: +1100 ppm X / +600 ppm Y vs the reference-only camera, with both fits at ~0.25 px. Neither camera fits both parts, so the MS-500 and MS-460 spots don't see the same mapping.
    - Proposed discriminator: rotate the MS-500 180° in its mount. If the residual pattern flips, it belongs to the part (or its axial position); if it stays, it belongs to the optics.
  - One MS-500 Seq1 spot saturated; Seq2/3 clean.
  - Next: the rotation test, plus measuring each holder's plate-to-pattern distance.
- Second MS-460 as the DUT (2026-11-18, `Images/111826-1718/`; DUT1, Ref1, DUT2, Ref2; Bristol logged only from 17:16, 1310.8927 nm ±0.15 pm, consistent with 16:2x):
  - The DUT fits like the reference: 0.112–0.116 px rms against 0.112, all 48 spots used. Its residuals correlate 0.65 with the reference's (a shared camera pattern), even though the DUT is rotated +0.93° (spots moved up to 10 px).
  - Ratio DUT/reference period: X 1.00000 (−26 to +13 ppm over the 4 pairings), Y +120 to +240 ppm. The setup and holders are sound for a same-field part.
  - Peaks reached 62 100 of 65 504 (95%); keep exposure ≤ ~80%.
  - Follow-up on the MS-500 (111826-1638): fitting only |m| ≤ 3 columns (inside the calibrated field) halves the sample rms to 0.33 px and moves the result to X 1.1469° / Y 1.1469° (X +1560 ppm vs all spots; X and Y now agree). So the outer ±5 columns, extrapolated beyond the reference field (±2.2°), drive most of the misfit and the X/Y split. The remaining 0.33 px is still 3× the reference.
  - The datasheet value (0.93° at 1064 nm, two significant figures) only constrains the MS-500 to ~±5000 ppm. The earlier "+100 ppm vs datasheet" agreement is not evidence.
  - Implication for the 9×5 DOE (±2.6° in x): the reference field must cover it. Options:
    - a reference with wider spots, or the MS-460 measured at a second position or rotated 45°;
    - a Keyence (KeyMaster) period for the MS-500 to check the extrapolation.
- Multi-rotation calibration (built 2026-11-20, tested on synthetic data only; real images expected after Thanksgiving):
  - `ArgusEye.py --ref-rotations <folder|files|globs> [--sample …]`. File names carry `Rot<deg>` (and `Seq<n>` for repeats); darks contain `Dark` and belong to their Rot/Seq group, or borrow one from the same rotation. In a folder, files without `Rot` are skipped.
  - One camera is fitted to all images (`lattice.fit_reference_multi`): shared F, principal point, axis offset and distortion; per image a rotation and a zero-order offset (substrate wedge). The image nearest 0° is the anchor whose labels define the grating axes.
  - Indexing works at any rotation (`spots._lattice_vectors` and both nx/ny assignments tried). Later images are indexed with the anchor's zero order as `center_hint`, so a pattern that loses an outer row off the sensor can't slide one order onto the faint ±9 orders.
  - A pattern repeats itself after 180°. `resolve_rotations` takes the image's rotation sense (mount and camera may mirror it) from images at non-multiples of 90°, then flips labels (`spots.flip_labels`) to follow each nominal. With only multiples of 90°, the sense is undetermined (noted); the camera fit is unaffected.
  - Report: per-image fitted rotation, rms, held-out-image rms (calibrate on the others, fit only its pose), zero-order offset; period ratio y/x seen by the camera (observable with ≥ 2 rotations mod 180°); residual that turns with the grating (mean per order in the grating frame, vs the noise-only level); outer-ring extrapolation check; field covered.
  - Writes `camera_calibration.json` (principal point, distortion, their covariance). `[camera] calibration_file` (or `--calibration-file`, `none` to ignore) holds those fixed in later single-reference fits: only F, rotation and axis offset are fitted, and the file covariance enters the camera-calibration term. The distortion-model alternative is then not evaluated.
  - The coverage check for sample spots now uses the convex hull of the reference spot directions (`lattice.outside_coverage`), not an x/y box. The 11/18 MS-460 DUT now shows 3 spots outside (corners of a part rotated 1°) instead of 1.
  - Synthetic test (`scratchpad synth_rot.py`, 8 rotations, true model k1 p1 p2, mirrored sense, wedge, 0.05 px grating-fixed errors, y period +300 ppm):
    - all labels resolved; held-out rms 0.074 px vs fit 0.069;
    - y/x ratio +282 ± 11 ppm;
    - grating-fixed residual 0.069 px vs 0.025 noise-only;
    - with the true periods, the 9×5 came out at 0.66001° / 0.66000° (joint fit) vs 0.66001° / 0.65999° from the 0° image alone, with the camera term 8/6 ppm vs 22/25;
    - calibration file + 0° image reproduces the joint result.
  - Limits: rotations don't extend the calibrated radius (max 2.66° = the reference corners); the 9×5 corners at 2.95° are still extrapolated. Sensor height (1024 px, zero order ~73 px above centre) puts some corner spots off the sensor at 45°.
  - Shooting plan: reference at 0, 45, …, 315° in one session, 10 frames + 1 dark each. Name like `MS460-Rot045-Seq1-…`; peaks ≤ 80%; tilt re-checked by retro-reflection after each turn; optionally a second 0° (`Rot000-Seq2`) at the end as a drift check.
- Session 2026-12-01 (new roll mount, `Images/MS-460-*-120126-*`):
  - Reference period: KeyMaster stage mode (`KeyMaster/output/20261201_MS-460-2-N-A_Ref_xy_stage`), X 243.900 / Y 243.899 um, 500 ppm (k=1) from the uncalibrated stage, interim. 1412 ppm shorter than the 11/12 Keyence value, so earlier angles rise ~1412 ppm. KeyMaster ratio MS-1148 / MS-460 = 0.466214 X / 0.466201 Y (+/-35 ppm, k=2, stage scale cancels): the test for ArgusEye's MS-1148 result.
  - Back-focal-plane check (5 mm grating moves, Bristol logged): 0.158 mm beyond (8-bit set, no wavelength) -> 0.072 mm short after a 1/4 turn -> 0.024 mm short (accepted, ~7 ppm per mm of seating difference). Laser 1309.63 nm, drift < 1 ppm per set.
  - Stray light: an edge-diffraction fringe pattern (1-5% of a spot peak) appeared once and merged with spots; gone with the apparatus boxed. Detection now drops blobs > 4x the median spot radius (`spots.EXTENDED_BLOB_FACTOR`).
  - 8-rotation calibration (`Images/MS-460-Ref-120126-1756-RotationCalibration`, dial 74..344 deg in 45 deg steps, names like `185mm_74deg`): k1 p1 p2 fits 361 spots at 0.077 px (k1 alone 0.112), held-out 0.078, outer ring predicted to 0.097 px; y/x period ratio +1 +/- 18 ppm (KeyMaster -2.5 ppm); grating-fixed residual 0.021 px vs 0.028 noise-only; no wedge, beam stable. The 29 deg set turned ~10.8 deg more than the dial step (fitted, harmless). Saved as `calibration/camera_calibration_20261201.json`; config now uses it and `distortion = k1 p1 p2`. Valid while the lens and camera are untouched.
  - Synthetic 9x5 at 0.66000 deg through this camera, against the 254 deg shot (ppm, k=1, excl. reference period): one shot + k1 57/55 (error +79/-18); calibration file + one shot 39/34 (+23/+23); joint 8 rotations 57/16 (+2/+2; its 55 ppm X distortion-model term counts the clearly worse k1 alternative, over-cautious).
  - Fixes: rotation names may be `<n>deg` (`ROT_RE`); grid window scored by pattern spots minus faint (< 30% of a typical spot, `BRIGHT_SPOT_FRACTION`) so a row off the sensor no longer slides the labels onto the faint +/-9 orders (this had mislabelled 344 deg and, via the centre hint, other angles); pattern spots < 30% of the median flux are dropped (partly off the sensor); the joint fit starts its camera from both the anchor and the best single-image fit and keeps the better (single k1 fits of rotated images can sit in a false minimum).
  - Next: MS-1148 Sample 1 vs the MS-460 (254 deg on the dial), rail 185 mm, then compare the period ratio with KeyMaster.
- MS-1148 Sample 1 on Argus (2026-12-02, `Images/MS-1148_S1/`, Mono12Packed .raw, Bristol `NuView log 5/6.csv`, 1309.627 nm):
  - First 4 pairings (MS1148 Seq1/3/5 vs MS460 Ref Seq2/4) repeat to +/-5 ppm but miss KeyMaster's ratio by +700 ppm X / +400 ppm Y, sample rms 0.19 px vs reference 0.07, and the answer depends on which spots are used (inner |m|<=2: +260/+150 ppm). Cause: the MS-1148 was mounted backwards, so its pattern sat ~3 mm (substrate thickness) from the MS-460's plane.
  - Mechanism: the grating is the aperture stop, so the lens distortion changes with its axial position (stop shift). The same MS-460 at 180 mm vs the 185 mm calibration: rms 0.206 px vs 0.069, period error +1170 / +1010 ppm, i.e. ~200 ppm per mm. The earlier "~7 ppm per mm of seating difference" (scale only) is wrong in practice: every part's pattern must face the same way as the reference's and sit on its plane to ~0.1 mm. Very likely also the cause of the MS-500 mismatch (11/12, 11/18).
  - Flipped (MS1148 Flipped Seq6/8 vs MS460 Ref Seq7): sample rms 0.076 px (reference 0.071); X 0.66008 deg (113.712 um), Y 0.66014 deg (113.702 um), PASS vs 0.66 +/- 0.001; ratio vs KeyMaster X +16/+25 ppm, Y -32/-42 ppm (target +/-35 ppm k=2); KeyMaster direct 113.710 / 113.706 um. ArgusEye's own terms ~47/55 ppm (k=1); total 500 ppm from the stage-mode reference period (interim).
  - Added: `SAMPLE_RMS_WARN_RATIO = 1.5` warning (sample rms vs reference rms; 2.5x on the backwards sets, 1.07 flipped), `diagnostics.position_warning` in results.json; `--sample-name`; GigE Mono12Packed reader (`sources._unpack_mono12packed`, verified: correct decode is smooth, PFNC decode noisy); `[sample]` set to MS-1148-1-N-S 9 x 5, spec 0.66 +/- 0.001.
  - `PROCEDURE.md`: technician procedure (naming with `_Img` / `_DarkFrame` prefixes, checklist, sequence Ref + 5 DUTs + Ref, acceptance limits, BFP check and rotation calibration). Grating side faces the camera for both the MS-460 and the MS-1148 (user, 2026-12-02); the user calls the patterned surface the "grating" side.
- 2026-11-16 fixes:
  - images given on the command line no longer pick up the config's dark frames;
  - a dark whose bit depth differs from the images is rejected;
  - identical (re-saved) frames raise a warning.
- Deferred: A–B–A sequencing, Allan deviation, live acquisition, dark frames from capture, tilt checks.

## Related Keyence task (later)
Comparator measurement of the reference period: certified scale (Edmund #59-276, 25 µm divisions, NIST certificate) stacked chrome-down over the grating, ~50 µm gap. Step along a 22 mm diameter, locate the grating pattern against the nearest certified tick near the image centre, and fit the period. Correct the soda-lime scale (≈ 9 ppm/°C) to its calibration temperature and report Λ at 20 °C (fused silica 0.55 ppm/°C). Target ≈ 30 ppm (k = 2).
