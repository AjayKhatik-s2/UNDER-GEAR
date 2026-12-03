# UnderGear Pipeline 2

One complete train video in; annotated video, bogie-wise PDF, JSON, CSV and best snapshots out.

```bash
python main.py --config config/gcp_gpu.yaml --video /mnt/undergear/input/train.mov
```

Run the same command again to resume. Start with [docs/GCP_SETUP.md](docs/GCP_SETUP.md), then
[docs/GCP_CHECKLIST.md](docs/GCP_CHECKLIST.md).

## Validation status
- **Synthetic and mocked tests**: `python -m pytest tests -q`.
- **Mutation check**: `python scripts/mutation_check.py` breaks safeguards in a temporary copy; every one must be caught.
- **Not validated yet**: real checkpoint loading, class IDs, CUDA, NVENC, speed, accuracy and full-video behaviour.
  These are checked on the GCP instance with `scripts/validate_gcp.py`.

## How it works
1. **Detect**: RF-DETR through its own API. The variant is identified from tensor shapes, and every loaded tensor is
   compared with the file. Raw detections are cached in chunks.
2. **Wheels**: Kalman filter and Hungarian assignment, then fragment and duplicate merging.
3. **Odometry**: train motion from wheel tracks only. It gives each wheel a fixed position along the train, because the
   two axles of a bogie may never be in view together.
4. **Bogies**: wheels only. Neighbouring axles are paired by an optimiser and get CONFIRMED, UNCERTAIN or INCOMPLETE.
   Only CONFIRMED is counted. Code and tests enforce that no other component has any influence.
5. **Components**: tracked separately, then assigned to finished bogies, or left UNCERTAIN or UNASSIGNED.
6. **Wagons**: estimated only if bogie spacings alternate clearly.
7. **Snapshots, video, reports**, then checks that read every output back.

## Main settings (`config/default.yaml`)
| Setting | Meaning |
|---|---|
| `detector.classes` | Raw class ID to name, threshold, colour, expected slots along a bogie |
| `detector.device`, `batch_size`, `resolution`, `precision`, `antialias` | GPU inference |
| `bogie.view` | `side` (one wheel per axle visible) or `four_wheel` (two) |
| `bogie.min_spacing`, `max_spacing`, `expected_spacing` | Axle spacing in wheel-box widths |
| `swap_groups` | Classes that may be confused on one object |
| `video_processing.stride` | Process every Nth frame; 1 is safest |

All options and their limits are in `config/schema.py`. Unknown keys are errors.

## Replaying detections
`detector.backend: replay` with `replay_file` runs every later stage on a JSON file
`{"frame": [[class_id, confidence, x1, y1, x2, y2], ...]}`. The report states that no model was run.

## Known limitations
- **Wheel detection decides the bogie count.** In earlier auto-labels from a similar video, wheels were found in only 185
  of 3,842 frames. With such input most bogies will not be confirmed.
- A bogie is confirmed only if the train shows at least three matching axle spacings, or `expected_spacing` is set.
- Bogies are modelled with two axles. Three-axle bogies, as on many locomotives, will not be confirmed correctly.
- Wagon estimation uses bogie spacing only. Visual gaps between wagons are not analysed.
- Expected component slots come from box positions in one earlier video and may need adjusting.
- Interrupted snapshot or render stages start again from their beginning. Detection resumes from its last saved chunk.
- Variable-frame-rate video keeps its frame count and average rate; original timestamps are in the manifest.

## Not in this repository
Model weights, videos, datasets, outputs, credentials and virtual environments are excluded by `.gitignore`. On the VM, put
the checkpoint at `$UNDERGEAR_DATA_ROOT/weights/weights_wheel.pt` and videos in `$UNDERGEAR_DATA_ROOT/input/`.
