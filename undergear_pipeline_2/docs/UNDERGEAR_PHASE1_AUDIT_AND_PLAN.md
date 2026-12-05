# UnderGear Pipeline 2: audit of the legacy wagon pipeline and integration plan (Phase 1)

Status: **approved on 2026-12-05 with the decisions in section 6.** No code was changed in Phase 1. Old repository read at commit `816a895` (read-only clone).
Pipeline 2 audited at `a51f008`. Nothing here was run on GCP; GCP facts come from the results you reported.

---

## 1. Summary

1. **The old repository solves a different problem.**
   - It is a four-camera *wagon* inspection system covering doors, OCR, damage and load. It uses Ultralytics YOLO on CPU, one frame per call, in fp32. It has no RF-DETR, no bogie or wheel logic, and no single-camera undergear view.
   - Its trackers follow inter-wagon gaps (1-D), doors and roof damage.
   - Most of it cannot transfer. What can transfer is ideas and visual design, not modules.
2. **In most areas, Pipeline 2 is already stronger.**
   - The old pipeline has no atomic writes, no resume, no SIGTERM handling, no batching, no out-of-memory handling and no H.264 output. Its snapshot scorer has no rejection gate, keeps only one frame, and keeps no record of replaced frames.
   - Its trackers start every track at zero velocity. Two of them use greedy or same-frame tricks. Its door identity merger never runs (wrong arguments, error swallowed). The module you named, `snapshot_selector.py`, is dead code that nothing imports.
   - Replacing Pipeline 2 modules with old ones would make things worse.
3. **The old repository is better at:**
   - the PDF's visual design;
   - track validation that records a reason for every rejection;
   - a few seam checks in its fragment stitcher;
   - evidence provenance checks;
   - per-stage timing;
   - a pre-flight check.
   These are worth adapting.
4. **The main problem is not the report or the video.**
   - The 15-second GCP run had wheels in 3.94 % of frames, and every one of the 13 axles became an INCOMPLETE bogie. No two axles were paired.
   - A richer PDF would show 13 pages of single wheels. The cause must be found first, from the data already on the VM. That is a new **Phase 0** (section 4). Some later phases depend on its answer.
5. **Benchmark bug, confirmed in code.**
   - `do_benchmark` chooses `fastest` only among rows at the precision set in the config (`fp32` in `gcp_gpu.yaml`). The fp16 rows were measured but never compared.
   - The fix (Phase 1b) adds a fastest-overall result, a fastest result at the configured precision, and a measured fp16-vs-fp32 detection-consistency check. It does **not** change the production config.

---

## 2. Architecture comparison

| Aspect | Old: `final_version_wagon` | Pipeline 2 |
|---|---|---|
| Purpose | Count wagons and inspect doors, OCR numbers, damage and load | Count bogies from wheels only; inventory undergear components per bogie |
| Cameras | 4 (left/right side, left/right top); master/support clocks with time offsets | 1 side-view phone video, 120 fps |
| Detector | Ultralytics YOLO, one frame per call, fp32, CPU; EasyOCR | RF-DETR Small (1.12.1) through its own API; batched; fp32/fp16 on GPU; checkpoint checked tensor by tensor |
| Decoding | One `cv2` decode per camera; features run at frame strides 2-3 | Background decoder with a bounded queue; stride 1 (stride > 1 refused for fast trains) |
| Tracking | 1-D gap tracker (greedy, x only); 6-D Kalman door/damage trackers (legacy mode only) | One shared 6-D Kalman + Hungarian core with separate wheel and component trackers; velocity seeded from train motion |
| Grouping | Wagons from gap events, multi-camera fusion, rosters | Bogies from wheel tracks only, using odometry in train coordinates and dynamic-programming axle pairing |
| Association | Per wagon by master timestamp (`timeline_evidence`) | Components to finished bogies by train position, bogie-relative slots and co-visibility; CONFIRMED-only assignment |
| Snapshots | Top-1 per bucket; soft weighted score; no gates | Top-K per track; hard gates; occlusion, sharpness, exposure and stability terms; replacement log; NO_VALID_SNAPSHOT |
| Storage | Plain writes; JSON per camera; no resume | Atomic writes; digest-keyed stage cache; chunked gzip detection cache; resume |
| Video | `cv2` + `mp4v`; overlays from `overlay.json`; no label avoidance | ffmpeg H.264 (NVENC, else libx264); label avoidance; audio kept; frame count checked |
| PDF | ReportLab; landscape A4; navy/teal brand; KPI cards; evidence grids | ReportLab; portrait; summary page, one section per CONFIRMED bogie, appendix table for the rest |
| Validation | `validate_ec2.py` pre-flight; canonical audit (tests only) | `validate_gcp.py` gated stages with human review; mutation check; output re-read |

**Data flow in Pipeline 2 (unchanged by this plan):**
`video → detect (cache) → wheel detections → wheel tracks → odometry → axles → bogies (final)` →
`component detections → component tracks → association to final bogies` → `wagons (estimate only)` →
`snapshots → render → JSON/CSV/PDF → output checks`. The plan adds nothing that flows backwards.

---

## 3. Feature reuse matrix

Verdicts: **Reuse** = take the old design largely as is; **Adapt** = take the idea and rewrite it for Pipeline 2; **Keep** = Pipeline 2's own version stays; **N/A** = does not apply.

| # | Feature | Old implementation | Pipeline 2 now | Technical difference | Verdict | Files affected | Risks / regression tests |
|---|---|---|---|---|---|---|---|
| T1 | Motion model | Door/damage: 6-D constant-velocity Kalman starting at **v = 0**; noise switches between 0.01 and 0.5 at 2 px/frame. Gap: 1-D, v = 0 | 6-D Kalman, noise scaled to object size, v seeded from odometry or neighbouring tracks | At 50-80 px/frame, v = 0 puts the first prediction a whole step behind. That is why the old repo needs a stitcher | **Keep** | – | – |
| T2 | Assignment | Door: Hungarian on 0.5·distance + 0.5·(1 − IoU), + histogram; gates 150 px, IoU 0.1. Gap: greedy, x only, 80 px | Hungarian on distance + IoU + size + confidence + appearance; gates relative to object size; class-group gate | Pipeline 2 gates scale with the object; the old ones are pixels tuned at 15 fps | **Keep** | – | – |
| T3 | Direction / residual gate | Door: reject a detection more than 10 px *behind* the prediction when \|vx\| > 2 | None; gates are symmetric | Cheap guard against picking up the previous wheel | **Adapt** (as a size-relative gate, only if Phase 0 shows wrong matches) | `tracking/core.py`, `config/schema.py` | Nearby wheels, change of direction, train stopping; mutation test |
| T4 | Lifecycle | 3 hits to confirm; 30-frame max age (0.25 s at 120 fps); 8-frame wait before a new ID (discards observations) | 3 hits; max age 0.25 s confirmed / **0.04 s tentative** (≈ 5 frames) | Pipeline 2's short tentative life may drop wheels that are detected in bursts with gaps. To be checked in Phase 0 | **Keep**, then decide from Phase 0 data | `config/default.yaml` (only if justified) | Sparse-burst wheel test; false-positive test |
| T5 | Fragment recovery | Offline stitcher with checks: no time overlap; same dominant direction; B must be *ahead*; jump ≤ 3.5× predicted and ≤ 0.30·W; speed from a **local reference using only long tracks** (short fragments under-measure speed about 2×); every refusal recorded | `merge_by_motion`: each fragment's own velocity, required to agree within 30 %; `merge_by_position` uses odometry | Wheel tracks here average about 6 observations, so their own velocity estimates are poor; odometry or long-track speed is better. The "ahead" check is missing | **Adapt**: velocity from odometry or long tracks; the ahead check; record refused merges with reasons | `tracking/core.py`, `tracking/wheel_tracker.py`, `tracking/component_tracker.py` | Two nearby wheels must not merge; short fragments must merge; mutation for each new check |
| T6 | Duplicate removal | Gap: time overlap ≥ 30 % and close *start* positions (fragile) | Co-visibility test: tracks seen apart in the same frame are never merged; duplicates merged by IoU in shared frames | Pipeline 2 compares at shared times, the old one at start positions | **Keep** | – | – |
| T7 | False-positive validation | Gap validation gates: persistence; continuity; confidence; displacement (static / low motion); speed band; **monotonic fraction ≥ 0.6 and path efficiency**; direction consensus; local-median speed; train stop only if corroborated; hard/soft split; **reason and measured values stored for every rejection** | `reject_motion_outliers` (local median, 50 %); static-wheel rejection; flags on rejected tracks | The old one is more thorough and better audited | **Adapt**: monotonic/path-efficiency and displacement gates, per-gate reasons and values in `rejected_tracks` | `tracking/core.py`, `reporting/tables.py` | Static false wheel, jittering false wheel, slowing train, stopped train; each gate must have a test that fails without it |
| T8 | Re-identification | Door revival from a box frozen at deletion (only works for a stopped train); same-frame histograms | Appearance histogram in the cost; position-based re-linking in train coordinates | Old method does not suit a moving train | **Keep** | – | – |
| T9 | Track quality / best frame | hits/span, mean confidence; damage best frame avoids gap frames, with a backup | Quality from hits/coverage; snapshot top-K | – | **Keep** | – | – |
| S1 | Snapshot scoring | Live: (area 3.5 + raw area 0.5 + **horizontal-only centre 2.5** + conf 1.0 + quality 0.5) × edge penalty 0.3 within 8 %. Damage: confidence only. No gates | Weighted terms plus hard gates; occlusion; exposure both ways; stability; top-K; replacement log | Old is weaker. One idea is worth having: horizontal-only centring for a side camera | **Keep** + **Adapt** one term (horizontal centring), weight validated on synthetic data | `snapshot/selector.py`, `config/schema.py` | Edge-cut wheel must lose to a centred one; partial-occlusion test |
| S2 | Crop | 15 % box growth + 8-12 px pad; shift-to-fit with minimum context (dead code) | Crop with fixed padding | Context crop helps a reader place the part | **Adapt**: save a *context* image (shift-to-fit, ≥ N × box) next to the tight crop | `snapshot/selector.py` | Crop inside the frame; box at the image corner |
| S3 | Evidence provenance | Camera id in file names; metadata checked on read; no cross-camera fallback; tests decode tinted images back out of the PDF | Snapshot file per track id; manifest | Single camera, but the same principle applies to track ids | **Adapt**: PDF loader checks that each image's sidecar names the same track, class and bogie; PDF test like the old "tinted image" test | `snapshot/selector.py`, `reporting/pdf_report.py`, tests | A swapped image must fail the build |
| S4 | Snapshot dedup | Damage: same class and (centre distance < 100 px or IoU ≥ 0.2) | One snapshot per track, after track merging | Old dedup works across tracks, which is risky (two real springs side by side) | **Keep** (identity comes from tracking) | – | Two adjacent same-class components must both appear |
| R1 | PDF visual design | Landscape A4; NAVY_DARK `#0B1D3A`, NAVY_MID `#162D50`, TEAL `#1A8A7D`, slate backgrounds; banner; KPI cards; alternating rows with issue highlighting; state-tinted info box; 2-column aspect-preserving grid with captions; placeholder cells; logo on every page | Portrait; simple tables; gallery per CONFIRMED bogie | Old looks much more professional | **Reuse design** (rewrite code) | `reporting/pdf_report.py` → new `reporting/_brand.py`, `reporting/pages.py` | Page count = 1 + bogies + index; image paths; status colours |
| R2 | Page per bogie | Page per anomalous wagon (2×2 camera grid) | Section per CONFIRMED bogie; others in an appendix table | You asked for a page for *every* bogie | **Adapt** | `reporting/pdf_report.py` | One page per bogie for all statuses; long galleries continue onto a second page |
| R3 | Old PDF bugs | Off-by-one columns; images distorted to fixed sizes; image errors swallowed; no page numbers; "date/time" is report time in IST; `⚠` missing in Helvetica | – | Must not be copied | **N/A** (avoid) | – | Tests: aspect ratio kept; page X of Y; capture time vs report time |
| V1 | Video overlays | Door/damage boxes; filled label bar (Hershey, black/white text); confidence below the box; velocity arrow; HUD text block | Boxes, class, ID, bogie bracket and ID at the top, label avoidance, rejected tracks in debug mode | Old style is clearer for labels; old code has colour bugs and no label clamping | **Adapt style**: filled label bars, consistent class colours, HUD (frame, time, bogies in view, counts); wheel IDs listed under each bogie bracket; component → bogie tag only for ASSIGNED | `rendering/annotator.py` | Rendered IDs match the JSON; no association drawn that the JSON lacks; stable per-ID colour |
| V2 | Video I/O | `mp4v`, no audio, thread per camera | ffmpeg H.264, NVENC/libx264 fallback, audio copy | – | **Keep** | – | – |
| A1 | Association | Observation → wagon by master timestamp; recorded reason and boundary policy | Position along the train + slots + co-visibility; CONFIRMED-only; candidate stored for UNCERTAIN | Pipeline 2 is geometric and stricter | **Keep**; **Adapt** the explicit policy record (a `policy` field per association) | `association/engine.py`, `reporting/tables.py` | Components never assigned to UNCERTAIN/INCOMPLETE bogies |
| O1 | Stage timing | `StageTimer`, `timings.json`, inference call counts | Log lines only | Useful for GCP tuning | **Adapt** (`stage_timings` in the manifest) | `pipeline.py`, `storage/store.py` | Manifest schema test |
| O2 | Pre-flight | `validate_ec2.py`: video opens and decodes, model loads, class names, output writable | `validate_gcp.py env`/`checkpoint` stages, plus checks at run start | Mostly covered; output-writable probe and first-frame decode are cheap additions | **Adapt** (small) | `main.py` or `pipeline.py` | Unwritable output fails fast |
| O3 | Digest guard between stages | Roster SHA-256 asserted after each stage | Digest-keyed stage cache | Covered | **Keep** | – | – |
| O4 | Partial-failure isolation | Feature crash gives a placeholder and "completed_partial" | Exit 2 (partial) / 3 (output failed) | Covered | **Keep** | – | – |
| O5 | Cloud delivery | S3 upload, HTTP retry, email; hard-coded bucket | `sync_to_gcs.sh` | S3 does not fit GCP | **N/A** | – | – |
| O6 | Parallel inference | Threads per camera/feature; no batching | GPU batching, OOM halving, prefetch | Covered | **Keep** | – | – |
| O7 | fp16 safety | One CPU measurement noted in a comment (fp16 167× slower, 0 detections) | fp16 refused on CPU; no fp16-vs-fp32 detection comparison | The comparison is needed before fp16 can be recommended | **Adapt** as a benchmark check (B1) | `scripts/validate_gcp.py` | See B1 |
| B1 | Benchmark choice | Manual choice from a table | `fastest` limited to the configured precision (bug) | – | **Fix** | `scripts/validate_gcp.py`, tests | Your T4 numbers as a test: fastest overall must be fp16 b8; fastest at fp32 must be fp32 b8 |
| X1 | Wagon counting, doors, OCR, load, damage, gap validation for wagons, multi-camera fusion, time alignment, rosters | Large modules | Wagon *estimate* from bogie spacing | Different domain | **N/A** | – | – |

**Better in Pipeline 2:** T1, T2, T6, T8, S1 (scoring), S4, V2, A1 (rules), O3, O4, O6, and all storage and resume.
**Better in the old repo:** R1, T7, T5 (seam checks), S3, O1.
**Missing in Pipeline 2:** a page per bogie for every status, the professional report design, a context crop, per-gate rejection reasons, stage timings, and an fp16 consistency check.
**Cannot safely transfer:** the old trackers as code, door revival, the door identity merger, the old fixed-pixel thresholds (tuned at 15 fps, 848-960 px), and X1.
**Duplicates to consolidate:** none in Pipeline 2. The old repo's three trackers are not brought in, so there is still one tracking core.

---

## 4. Phase 0 (new, before any change): why 13 INCOMPLETE and 0 confirmed

**How it happens in the code.** An axle becomes a lone INCOMPLETE bogie when *no* neighbouring axle passes all three of these checks (`bogie/reconstruction.py:93-98`):
- (a) a wheel width is known (`bogie_reconstruction.wheel_width_px`, the median of boxes not cut at the left/right edge);
- (b) both axles are in the same odometry segment;
- (c) their spacing is 1.6-4.2 wheel widths.

A spacing that is merely outside the reference would give UNCERTAIN, and being too close gives UNCERTAIN. So **all 13 failed (a), (b) or (c)**.

| Candidate cause | Evidence so far | Deciding data |
|---|---|---|
| Detector recall for wheels | 190 wheel detections ≥ 0.2 in 1,801 frames. The same checkpoint found wheels in only 185 of 3,842 frames on an earlier video | Watch the annotated video around wheel passages; count frames where a wheel is visible but not boxed |
| Class threshold (wheel 0.35) | 190 detections at ≥ 0.2 vs 83 kept. 107 were dropped as below threshold or duplicates | `detection_stats.below_threshold.wheel` vs `.duplicates.wheel` |
| Video rotation | You report 1214 × 2160 (portrait). If the frame the model sees is portrait while training images were landscape, or the other way round, recall drops | `video.rotation`, decoded size, and one annotated frame |
| Wheel width unknown, check (a) | Most wheel boxes may be cut at an edge | `bogie_reconstruction.wheel_width_px` is null |
| Odometry segments, check (b) | 3.9 % coverage; a new segment starts after 2.5 s without wheels | `odometry.segments`, `frames_unavailable_pct`; axle segment numbers |
| Spacing limits, check (c) | 1.6-4.2 came from one earlier video | Consecutive axle spacing in wheel widths (printed below) |
| Tracker drops sparse wheels | Tentative tracks die after about 5 frames without a match; 7 wheel tracks rejected | `rejected_tracks` with their flags; observation counts |

**Read-only diagnostic for the VM:** see [PHASE0_DIAGNOSTIC.md](PHASE0_DIAGNOSTIC.md).

Possible outcomes:
- **Detector recall:** no code change fixes it. Options are a lower wheel threshold *tested against manual counts*, or more wheel labels and retraining.
- **Rotation:** fix the input orientation.
- **(a)/(b)/(c):** a targeted reconstruction or odometry change, with tests.

---

## 5. Phased implementation plan

Each phase ends with: full `pytest`, `scripts/mutation_check.py` (new safeguards get new mutants), `python -m compileall`, and a diff review. Nothing is committed until you approve.

**Phase 1b: benchmark selection (small, independent)**
- `do_benchmark` will report:
  - `fastest_overall` across all stable precision/batch rows;
  - `fastest_at_configured_precision`;
  - `fp16_consistency`: a per-frame comparison of fp16 vs fp32 detections on the same frames (matched by class and IoU ≥ 0.9; counts, unmatched boxes, maximum confidence difference).
- fp16 is called "consistent" only within stated tolerances.
- The stability check runs for every precision, not only the configured one.
- The config is not changed; the report gives a recommendation.
- Tests: your T4 table as fixed input; an unstable fp16 row must be excluded; inconsistent fp16 must not be recommended.

**Phase 2: tracking and snapshots** (only items T5, T7 and S1-S3; T3/T4 only if Phase 0 points at them)
- Fragment merging uses odometry or long-track speed instead of each fragment's own velocity; add the "ahead in the travel direction" check; record refused merges with reasons.
- Validation gates (displacement, monotonic fraction, path efficiency) with reasons and measured values on each rejected track.
- Snapshots: a horizontal-centring term; a context image next to the tight crop; a sidecar JSON per snapshot (track id, class, bogie id, frame, timestamp, confidence, score breakdown); every replaced candidate kept in `candidates/` with the log (already partly present).
- Tests: occlusion gap, short fragments, two nearby wheels never merged, a static or jittering false wheel rejected with a reason, an edge-cut vs centred snapshot, two adjacent same-class components both kept. The wheel-only proof test stays.

**Phase 3: association and reconstruction**
- No change to the pairing rules unless Phase 0 points there.
- Add an explicit association `policy` record per component: `assigned_confirmed`, `candidate_of_uncertain`, `none_incomplete`, `unassigned`.
- Tests: components are never assigned to UNCERTAIN/INCOMPLETE bogies; association runs only after bogies are final (call-order test).

**Phase 4: PDF** (new design, landscape A4, old palette and layout, rewritten code)
1. **Cover / train summary:**
   - Banner, then train id, video name, duration, fps, resolution, capture time and processing time.
   - KPI cards: confirmed, uncertain, incomplete, estimated wagons (shown only when estimated, otherwise "not estimated").
   - Component statistics by class (assigned / uncertain / unassigned); wheel coverage, with a warning when low; unverified class IDs 3 and 4, from validation.
2. **One page per bogie, every status:**
   - Status-tinted header with id, status, wheel-track ids, the reconstruction evidence (spacing, reference, reasons) and counts.
   - A 2-column aspect-preserving grid: one cell per unique track. Each cell shows the best snapshot, class, track id, confidence, frame, timestamp and selection score.
   - "No valid snapshot" placeholder cells.
   - A long grid continues on a page marked "(continued)".
   - UNCERTAIN pages show candidate components in a separate, clearly labelled "possible, not assigned" block. INCOMPLETE pages show only wheel evidence and say why.
3. **Inspection index:** every bogie with status, wheel-track evidence, number of associated components, number of snapshots available, and missing-evidence warnings.
4. **Footer** on every page: train id, video name, "page X of Y".

The current appendix table is folded into these pages. `train_summary.json` and the CSVs are unchanged.

Tests:
- page count = 1 + bogies + index pages;
- several components of the same class on one bogie;
- every status gets a page;
- missing-snapshot placeholder;
- no image appears on two bogie pages;
- each embedded image matches its sidecar (track/bogie), checked by reading the PDF back;
- aspect ratio is preserved.

**Phase 5: annotated video**
- Filled label bars in the class colour with readable text (scale from frame height), confidence on wheel and component labels, consistent per-class colours, and label avoidance (kept).
- Wheel labels are `W012`.
- Component labels: `<class> C034 → B003` only when ASSIGNED, `?B003` when UNCERTAIN, nothing otherwise.
- Bogie bracket with id, status colour and its wheel ids.
- A small HUD with frame number, time, bogies in view and running counts.
- Inputs are the saved tracks, bogies and associations only; the renderer never detects or decides.
- Tests:
  - drawn ids match `train_summary.json`;
  - no association is drawn that the JSON lacks;
  - an id keeps its colour across frames;
  - frame count unchanged;
  - codec fallback unchanged.

**Phase 6: infrastructure**
- `stage_timings` in the manifest (seconds per stage, frames per second, inference batches).
- Pre-flight: output folder writable and the first frame decodes, before the long run.
- Tests for both.

**Phase 7: end to end**
- Synthetic end-to-end run through `main.py` (existing generator, extended with several components per bogie, all three statuses and a missing snapshot), checking video, PDF, JSON and CSV together.
- Then the GCP commands for you: `pytest`, mutation check, `validate_gcp.py benchmark` again, and the short segment again, compared with the current run.

---

## 6. Approved decisions (2026-12-05)

1. **Phase 0 comes first** for tracking, wheel association and bogie reconstruction. No tracking threshold, reconstruction
   rule or production setting changes before its results are reviewed. Phases 1b (benchmark), 4 (PDF) and 5 (video) may
   proceed independently.
2. **UNCERTAIN and INCOMPLETE bogies** show their actual wheel evidence. Possible components are listed separately under
   "Not Assigned" and are never shown as confirmed associations.
3. **No logo.** Professional UnderGear branding (the old palette and layout, UnderGear titles).
4. **Times are stored in UTC** and shown in the report in IST (Asia/Kolkata).
5. **Landscape A4** pages.

Further requirements:
- One dedicated page for every bogie, including INCOMPLETE ones.
- Every unique associated component shows its best available snapshot, with component ID, class, confidence, source frame
  and timestamp.
- Missing-snapshot and unverified-evidence warnings are kept (including class IDs 3 and 4).
- CONFIRMED, UNCERTAIN and INCOMPLETE bogies stay clearly separated.
- Wheel-only bogie creation and wheel-only odometry are preserved.

## 7. Risks and limitations

- If wheel recall is the cause, no software change in this plan will produce confirmed bogies. The report and video will just show the problem more clearly.
- Classes 3 and 4 had zero detections, so their snapshot and report paths can only be tested synthetically.
- The old thresholds are tuned for 15 fps and 848-960 px. Anything adopted is rescaled to seconds or object size and tested, not copied.
- Every new tracking gate can remove true wheels. Each one gets a test where it must *not* reject a real but sparse wheel.
- fp16 is recommended only if the consistency check passes on the real video on GCP.
