# Argus operating procedure

How to measure the diffraction angle of POC1 9 × 5 DOEs (Holo/Or MS-1148) on the Argus bench with ArgusEye.

Contents:
1. Terms
2. Folders and file names
3. Pre-run checklist
4. Camera settings
5. Taking one image set
6. Loading the reference
7. Loading a DUT
8. Session sequence
9. Running ArgusEye
10. Accepting a result
11. Recording a result
12. Troubleshooting
13. Maintenance A: back-focal-plane check
14. Maintenance B: rotation calibration
15. End of session

---

## 1. Terms

| Term | Meaning |
|---|---|
| Reference | Holo/Or MS-460-2-N-A grating, in the roll mount. Never removed from its holder. |
| DUT | The DOE being measured (POC1 9 × 5, Holo/Or MS-1148). |
| Set | 10 image frames plus 1 dark frame, taken one after the other with nothing changed. |
| Dark frame | A frame taken with the beam blocked, at the same exposure. |
| Session | All sets taken in one sitting, saved in one folder. |
| ArgusEye folder | The `ArgusEye` folder of the optical-scripts repository on the Argus PC. All commands are run from it. |

---

## 2. Folders and file names

**Session folder:** `ArgusEye\Images\<yymmdd>_<description>`, for example `ArgusEye\Images\261203_POC1-batch1`. Make a new folder for every session.

**File-name prefix:** type this into Arena's file name box. Arena adds its own date, time and image number after it.

| Set | Prefix for the 10 frames | Prefix for the dark frame |
|---|---|---|
| Reference, nth time in the session | `MS460_Ref_Seq<n>_Img` | `MS460_Ref_Seq<n>_DarkFrame` |
| DUT, nth set of that DUT | `<DUT-ID>_Smp_Seq<n>_Img` | `<DUT-ID>_Smp_Seq<n>_DarkFrame` |
| Rotation calibration (section 14) | `MS460_Cal_<dial>deg_Img` | `MS460_Cal_<dial>deg_DarkFrame` |

Rules:
- `<DUT-ID>` is the part's ID without spaces or underscores, e.g. `MS1148-S07`.
- `<n>` starts at 1 and goes up by one each time that part is shot in the session. Never reuse a number. If a set is bad, shoot it again with the next number.
- Keep every `.raw.json` file next to its `.raw` file. Do not rename either.
- Save the Bristol wavelength log (NuView CSV) into the session folder at the end of the session.

---

## 3. Pre-run checklist

Do all items before taking the first set. If an item fails, fix it before going on.

- [ ] Laser (S3FC1310) on for at least 30 minutes.
- [ ] Camera powered for at least 30 minutes.
- [ ] Nothing on the lens tube, camera, collimator or rail touched since the last session. If anything was touched, do section 13 and then section 14 first.
- [ ] `ArgusEye\config.ini` has a `calibration_file =` line naming a file that exists in `ArgusEye\calibration\`.
- [ ] Reference holder is seated on the rail at **185 mm**, roll dial at **254°**.
- [ ] Bristol 771 connected. NuView shows a wavelength near 1309.6 nm and logging is started.
- [ ] Light-tight box in place and closed.
- [ ] Gloves on. Parts are handled by their edges only.
- [ ] Session folder created (section 2).

---

## 4. Camera settings (Arena)

Set these once per session and do not change them during the session, except the exposure (see below).

| Setting | Value |
|---|---|
| Pixel format | Mono16 (Mono12Packed is also accepted) |
| Exposure auto | Off |
| Gain auto | Off; gain fixed at the usual value |
| Any other auto feature | Off |
| Save format | `.raw` |

**Exposure:**
- Set it so that the brightest spot is **at most 80 % of full scale**:
  - at most **52 000** counts in Mono16;
  - at most **3 270** counts in Mono12Packed.
- Check the peak with Arena's pixel readout or histogram on the live image.
- Set one exposure for the reference and one for the DUTs. Then keep each fixed for the whole session.
- If ArgusEye reports a saturated spot, lower the exposure and shoot the set again.

---

## 5. Taking one image set

1. Close the box. Wait 30 s.
2. Save **10 frames** with the `_Img` prefix.
3. Block the beam at the collimator output with the beam block. Do not touch anything else.
4. Save **1 frame** with the `_DarkFrame` prefix.
5. Remove the beam block. Close the box.

---

## 6. Loading the reference

The reference stays in its roll mount. Swap the whole holder on the kinematic base. Never take the grating out of the holder.

1. Lift the DUT holder off the kinematic base and set it aside.
2. Seat the reference holder on the kinematic base. Press it down onto all three contact points.
3. Check that the roll dial reads **254°**.
4. Close the box.

---

## 7. Loading a DUT

1. Find the patterned side of the DUT:
   - hold it under the room light at a glancing angle;
   - the patterned side looks faintly hazy or rainbow-tinted, and the plain side reflects cleanly.
2. Put the DUT in the DUT holder with the **patterned side facing the `[TBD: LASER or CAMERA]`**. This must be the same way the reference's pattern faces.
3. Seat the DUT flat against the holder's seat. Tighten the retaining ring finger-tight only.
4. Seat the DUT holder on the kinematic base. Press it down onto all three contact points.
5. Close the box. On the live image, check that:
   - all 45 spots are on the sensor;
   - the 9-spot rows run left to right;
   - the rows are level.
6. Do not touch the tip/tilt knobs on either holder.

---

## 8. Session sequence

One set per DUT, with a reference set before the first DUT, after every 5 DUTs and at the end.

| Step | Part | Prefix |
|---|---|---|
| 1 | Reference | `MS460_Ref_Seq1_…` |
| 2–6 | DUT 1 to DUT 5 | `<DUT-ID>_Smp_Seq1_…` |
| 7 | Reference | `MS460_Ref_Seq2_…` |
| 8–12 | DUT 6 to DUT 10 | `<DUT-ID>_Smp_Seq1_…` |
| 13 | Reference | `MS460_Ref_Seq3_…` |
| … | continue the same way | |
| last | Reference | `MS460_Ref_Seq<n>_…` |

The block of DUTs between two reference sets is checked in section 10. If the check fails, shoot the whole block again.

---

## 9. Running ArgusEye

Open PowerShell and go to the ArgusEye folder:

```
cd C:\Users\<user>\optical-scripts\ArgusEye
```

### 9.1 Check a reference set

Do this for every reference set.

```
.venv\Scripts\python.exe ArgusEye.py --align --ref "Images\<session>\MS460_Ref_Seq<n>_Img*.raw" --ref-dark "Images\<session>\MS460_Ref_Seq<n>_DarkFrame*.raw"
```

From the output, write down:
- `F = ….. px`;
- `brightest peak …% of full scale`;
- `fit rms … px`.

### 9.2 Measure a DUT

Use the reference set taken **just before** the DUT's block.

```
.venv\Scripts\python.exe ArgusEye.py --ref "Images\<session>\MS460_Ref_Seq<n>_Img*.raw" --ref-dark "Images\<session>\MS460_Ref_Seq<n>_DarkFrame*.raw" --sample "Images\<session>\<DUT-ID>_Smp_Seq<m>_Img*.raw" --sample-dark "Images\<session>\<DUT-ID>_Smp_Seq<m>_DarkFrame*.raw" --sample-name <DUT-ID>
```

- The result is printed in the window.
- It is also saved in `ArgusEye\output\<date>_<time>_<DUT-ID>\`:
  - `results.json`;
  - spot tables (`.csv`);
  - plots (`.png`).

---

## 10. Accepting a result

A result is accepted only if every line below passes. If a check fails, follow section 12.

**Reference set** (section 9.1 output):

| Check | Pass |
|---|---|
| `spots used` | 48/48 |
| `brightest peak` | at most 80 % |
| `fit rms` | at most 0.10 px |

**Reference block check:**

| Check | Pass |
|---|---|
| F of the reference set before the block minus F of the reference set after the block | at most 0.2 px apart |

**DUT result** (section 9.2 output):

| Check | Pass |
|---|---|
| Reference `spots used` | 48/48 |
| Reference `fit rms` | at most 0.10 px |
| Sample `spots used` | 45/45, with no `excluded` and no `missing` |
| Sample `fit rms` | at most 0.10 px |
| `*** WARNING` line | not present |
| `reference self-check` | X and Y each between −50 and +50 ppm |
| `sample rotation` vs `reference …` (same line) | the two angles within 1.0° of each other |

**Wavelength** (end of session):

| Check | Pass |
|---|---|
| Bristol log, highest minus lowest wavelength during the session | at most 0.005 nm |

---

## 11. Recording a result

Record each accepted DUT result in the DOE measurement log with these fields:

| Field | Where it comes from |
|---|---|
| DUT ID | the part |
| Date | the session folder name |
| Session folder | `Images\<session>` |
| Reference set used | `MS460_Ref_Seq<n>` |
| Results folder | `output\<date>_<time>_<DUT-ID>` |
| Separation X (deg) ± (k=1) | `neighbouring-spot separation (deg)`, X column |
| Separation Y (deg) ± (k=1) | `neighbouring-spot separation (deg)`, Y column |
| Spec X / Spec Y | `spec (neighbouring spots)` line: PASS or FAIL, with the deviation |
| Interim | Yes if the output shows `*** INTERIM RESULT ***` |
| Notes | anything unusual |

If the output shows `*** INTERIM RESULT ***`, write "interim" next to the result. Pass/fail is not final until the reference period is traceable.

---

## 12. Troubleshooting

| Symptom | Action |
|---|---|
| `*** WARNING: the sample fits …x worse than the reference` | The DUT is probably backwards or not seated. Check its pattern side (section 7, step 2), re-seat it and shoot the set again. |
| A spot `excluded (saturated)`, or brightest peak above 80 % | Lower the exposure by about 15 %, then shoot the set again. |
| Sample `missing` spots | The pattern is partly off the sensor or the DUT is rotated. Re-seat it with the rows level and shoot again. |
| Sample rotation more than 1° from the reference's | Re-seat the DUT with the 9-spot rows level and shoot again. |
| Reference `spots used` below 48/48 | Check the roll dial reads 254°. Re-seat the reference holder and shoot again. |
| Reference `fit rms` above 0.10 px | Re-seat the reference and shoot again. If it is still above 0.10 px, do section 13, then section 14. |
| `reference self-check` outside ±50 ppm | Do section 13, then section 14. |
| F before and after a block more than 0.2 px apart | Shoot the whole block again, with new reference sets before and after it. If it happens again, check the wavelength log and the box. |
| Faint vertical stripes on the image, or spots merging with streaks | Stray light. Close the box fully. Check that nothing (iris, card, cable) is in the beam. Shoot again. |
| Error `no rotation in the file name` | A file name in the calibration folder is wrong. Fix the prefix (section 2) and run again. |
| Error about the pixel format or file size | Set the pixel format to Mono16 (section 4) and shoot again. Keep the `.raw.json` files. |
| Wavelength range above 0.005 nm | Note it in the log. Repeat the session once the laser is stable. |

---

## 13. Maintenance A: back-focal-plane check

Do this:
- after anything on the lens tube, camera or collimator was touched;
- whenever section 12 sends you here.

It uses the reference only.

1. Set the reference holder on the rail at **180 mm**. Take one set with prefix `MS460_BFP180_Img` and `MS460_BFP180_DarkFrame`.
2. Move the reference holder to **185 mm**, which is 5 mm closer to the lens. Take one set with prefix `MS460_BFP185_Img` and `MS460_BFP185_DarkFrame`.
3. Run:
   ```
   .venv\Scripts\python.exe ArgusEye.py --align --ref "Images\<session>\MS460_BFP180_Img*.raw" --ref-dark "Images\<session>\MS460_BFP180_DarkFrame*.raw"
   .venv\Scripts\python.exe ArgusEye.py --align --ref "Images\<session>\MS460_BFP185_Img*.raw" --ref-dark "Images\<session>\MS460_BFP185_DarkFrame*.raw" --shift-mm 5
   ```
4. Read the line `the camera is … mm short of / beyond the back focal plane`.
   - **0.05 mm or less: pass.** Leave the reference at 185 mm and go to section 14.
   - **More than 0.05 mm:** turn the lens tube (SM1V05) as the next line says (`lengthen` or `shorten`, by the stated number of turns). Then repeat steps 1–4 with new prefixes, e.g. `MS460_BFP180b`.
5. After any lens-tube adjustment, section 14 is required.

---

## 14. Maintenance B: rotation calibration

Do this after section 13 whenever:
- the lens tube, camera or collimator was touched;
- or section 12 sends you here.

1. Make a new folder `ArgusEye\Images\<yymmdd>_RotationCalibration`. Save only calibration sets in it.
2. Reference holder on the rail at **185 mm**. Exposure as in section 4.
3. Take one set at each roll dial setting, in this order:

   | Dial | Prefix |
   |---|---|
   | 254° | `MS460_Cal_254deg_Img` / `MS460_Cal_254deg_DarkFrame` |
   | 299° | `MS460_Cal_299deg_Img` / `MS460_Cal_299deg_DarkFrame` |
   | 344° | `MS460_Cal_344deg_Img` / `MS460_Cal_344deg_DarkFrame` |
   | 29° | `MS460_Cal_29deg_Img` / `MS460_Cal_29deg_DarkFrame` |
   | 74° | `MS460_Cal_74deg_Img` / `MS460_Cal_74deg_DarkFrame` |
   | 119° | `MS460_Cal_119deg_Img` / `MS460_Cal_119deg_DarkFrame` |
   | 164° | `MS460_Cal_164deg_Img` / `MS460_Cal_164deg_DarkFrame` |
   | 209° | `MS460_Cal_209deg_Img` / `MS460_Cal_209deg_DarkFrame` |

   Set each dial reading within ±2°. At some settings a few corner spots fall off the sensor; that is expected.
4. Return the dial to **254°**.
5. Run:
   ```
   .venv\Scripts\python.exe ArgusEye.py --ref-rotations "Images\<yymmdd>_RotationCalibration" --calibration-file none
   ```
6. Check the output:

   | Line | Pass |
   |---|---|
   | `at 8 rotations` | 8 |
   | `fit rms` (top line) | at most 0.10 px |
   | `held-out image rms` | at most 0.12 px |
   | `rms px` column, every image | at most 0.15 px |
   | `period ratio y/x seen by the camera` | between −50 and +50 ppm |

   If any check fails, shoot all 8 sets again into a new folder.
7. When it passes:
   - copy `camera_calibration.json` from the output folder named in the last line (`Results written to …`) to `ArgusEye\calibration\camera_calibration_<yyyymmdd>.json`;
   - in `ArgusEye\config.ini`, change the `calibration_file =` line to `calibration\camera_calibration_<yyyymmdd>.json`;
   - tell the Argus owner, so the new file is added to GitHub.

---

## 15. End of session

1. Stop NuView logging. Save the CSV into the session folder.
2. Check the wavelength range (section 10).
3. Put the reference holder back on the kinematic base, dial at 254°.
4. Store the DUTs in their cases, patterned side up, labelled.
5. Close the box. Leave the lens tube, camera and rail untouched.
