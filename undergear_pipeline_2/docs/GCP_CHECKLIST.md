# GCP validation checklist

Run on the VM after [GCP_SETUP.md](GCP_SETUP.md). `scripts/validate_gcp.py` runs one stage at a time, refuses a stage until
all earlier ones are PASS, never falls back to CPU, and writes every result to
`/mnt/undergear/validation/validation_report.md`. Changing the video, checkpoint, class names, resolution, antialias or
precision makes earlier results outdated.

```bash
source /mnt/undergear/env.sh
cd /mnt/undergear/UNDER-GEAR/undergear_pipeline_2
export VIDEO=/mnt/undergear/input/train.mov
V="python scripts/validate_gcp.py"
```

### [ ] 0. Synthetic tests and mutation check
```bash
python -m pytest tests -q
python scripts/mutation_check.py
```
Expect no failures (GPU tests are skipped) and every mutant caught.

### [ ] 1. Environment
```bash
$V env --video $VIDEO
```
Checks GPU, driver, VRAM, CUDA build, a real CUDA computation, all pinned versions and the video encoder.

### [ ] 2. Checkpoint
```bash
$V checkpoint --video $VIDEO
UNDERGEAR_CHECKPOINT=/mnt/undergear/weights/weights_wheel.pt python -m pytest tests/test_gpu.py -m gpu -v
```
Builds RF-DETR Small, loads `weights_wheel.pt` with `strict=True`, compares every tensor and runs a CUDA forward pass.
The checkpoint predates rfdetr's `_kp_active_mask` buffer. That one key is accepted only if the model's copy is the empty
mask of a detection-only model; the report lists it under `schema_buffers_rebuilt`. Any other missing key still fails.
**If this fails, stop.** Send the message; do not disable the check. If only the `fp16` GPU test fails, stay on `fp32`.

### [ ] 3. Class IDs (a person decides)
```bash
$V classes --video $VIDEO
```
Open `/mnt/undergear/validation/class_check/`: one contact sheet per raw ID, single crops in `crops/`. Expected:
1 `axel_box`, 2 `big_spring`, 3 `small_spring`, 4 `occulated_spring`, 5 `wheel`.

Optional comparison, which may find more wheels:
`python scripts/verify_classes.py --video $VIDEO --out /mnt/undergear/class_check_aa --antialias`.
To adopt it, set `detector.antialias: true` in `config/gcp_gpu.yaml` and start again at stage 1.

```bash
$V classes --video $VIDEO --approve "all five sheets correct"     # or --reject "raw ID 3 shows ..."
```
If the mapping is wrong or unclear, reject it and go no further. Approval is refused unless the stage is waiting for
review with the same video, checkpoint and settings, the configured mapping is exactly the one above, and every class has
detections. The stage's statistics are kept; the approved mapping, your note and `reviewed_at` (UTC) are added.

If some classes had no detections, approval says which. To approve the mapping anyway, name exactly those IDs:
`$V classes --video $VIDEO --approve "..." --accept-undetected 3,4`. They are stored as `unverified_classes` and listed
as not verified in the report, never as detected.

### [ ] 4. Inference benchmark
```bash
$V benchmark --video $VIDEO
```
Measures speed, spread, VRAM and repeatability for batch sizes 1 to 32 in fp32 and fp16. After out-of-memory the batch is
halved and retried. The result names the fastest setting overall and the fastest at the configured precision, and
compares fp16 with fp32 detections on the same frames (`fp16_consistency`). Nothing is changed automatically: put the
batch size at the configured precision into `config/gcp_gpu.yaml`. Switch precision only if `fp16_consistency` says the
detections match, and then validate again from stage 1, since precision is part of every stage's identity.

### [ ] 5. Short segment (a person decides)
```bash
$V short --video $VIDEO --start 5 --seconds 15
```
Also proves on the real detections that removing every non-wheel detection leaves the bogies identical. Open
`/mnt/undergear/output/TRAIN_001_SEGMENT/` (video and PDF) and check boxes, wheel IDs and bogie brackets. Short segments
may have no confirmed bogie: the axle spacing is learned from at least three repeats.

```bash
$V short --video $VIDEO --approve "wheel IDs stable, boxes correct"
```

### [ ] 6. Full video (a person decides)
```bash
tmux new -s undergear                      # survives a lost connection; set up the shell again inside
$V full --video $VIDEO
```
Count the bogies in the original video by eye, check each confirmed bogie, then:

```bash
$V full --video $VIDEO --approve "every confirmed bogie checked" --manual-bogies N
```
A count that differs from the confirmed bogies stays listed as a blocker.

### [ ] 7. Outputs, cache and resume
```bash
$V outputs --video $VIDEO
```
Re-reads every output, proves that a second run recomputes nothing, then interrupts a real segment run and resumes it.

### [ ] 8. Report
```bash
$V report --video $VIDEO
```
"Validated on GCP: YES" appears only if every stage passed and the manual count matches.

## Normal runs afterwards
```bash
python main.py --config config/gcp_gpu.yaml --video $VIDEO --debug-seconds 15 --start 5   # short
python main.py --config config/gcp_gpu.yaml --video $VIDEO                                 # full
```
Exit codes: 0 success, 1 error, 2 partial (unreadable source frames), 3 an output failed its check, 75 interrupted (run
the same command again).

## Expected output
```
/mnt/undergear/output/TRAIN_001/
  annotated_train.mp4   train_inspection_report.pdf   train_summary.json
  bogie_summary.csv     component_inventory.csv       processing_manifest.json
  snapshots/BOGIE_001/wheel/ ...   snapshots/UNASSIGNED/ ...
  intermediate/   logs/pipeline.log
```

## If few bogies are confirmed
- **Few wheels found** (`wheel_coverage.pct` is low): try a lower threshold for class 5, e.g. `0.25`. Detections down to
  `score_floor` are cached, so this needs no new inference. Run `short` and `full` again and check for false wheels.
  The lasting fix is more wheel labels and retraining.
- **Wheels found but bogies uncertain**: read `evidence.reasons` in `train_summary.json`. If the reference spacing is
  unavailable, measure axle spacing divided by wheel-box width and set `bogie.expected_spacing`.
