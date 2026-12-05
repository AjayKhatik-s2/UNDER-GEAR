# Phase 0: read-only diagnostic of the short-segment run

Purpose: find out why the 15-second GCP segment produced 13 INCOMPLETE bogies and none confirmed, before any change to
tracking, reconstruction or configuration.

What these commands do:
- They read the finished run in `/mnt/undergear/output/TRAIN_001_SEGMENT/`.
- They write only to a new folder, `/mnt/undergear/diag/phase0/`.
- They run no model, change no setting, and leave the outputs and the input video untouched.

## 1. Set up
```bash
source /mnt/undergear/env.sh
RUN=/mnt/undergear/output/TRAIN_001_SEGMENT
VIDEO=/mnt/undergear/input/train.mov
D=/mnt/undergear/diag/phase0
mkdir -p $D
ls -la $RUN
```

## 2. Video orientation as stored in the file
```bash
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,avg_frame_rate:stream_side_data=rotation:stream_tags=rotate \
  -of json $VIDEO | tee $D/ffprobe.json
```

## 3. Detection, tracking, odometry and pairing figures
```bash
python - <<'EOF' 2>&1 | tee /mnt/undergear/diag/phase0/summary.txt
import json
s = json.load(open('/mnt/undergear/output/TRAIN_001_SEGMENT/train_summary.json'))
v, seg = s['video'], s['segment']
print('video', {k: v.get(k) for k in ('width', 'height', 'fps', 'rotation', 'frame_count', 'codec')})
print('segment', seg)
print('detector', s['detector'])
print('detection_stats', json.dumps(s['detection_stats'], indent=1))
print('wheel_coverage', s['wheel_coverage'])
print('tracking', s['tracking'])
print('odometry', s['odometry'])
print('bogie_reconstruction', s['bogie_reconstruction'])
print('warnings', s['warnings'])
w, fps = s['bogie_reconstruction']['wheel_width_px'], v['fps']
print('\n# consecutive axles (pairing needs: wheel width known, same segment, 1.6-4.2 wheel widths)')
ax = sorted((a for b in s['bogies'] for a in b['axles']), key=lambda a: (a['segment'], a['s']))
for a, b in zip(ax, ax[1:]):
    d = b['s'] - a['s']
    print(a['axle_id'], '->', b['axle_id'], '| segments', a['segment'], b['segment'], '| px', round(d),
          '| wheel widths', round(d / w, 2) if w else None, '| seconds', round((b['frame'] - a['frame']) / fps, 2))
print('\n# confirmed wheel tracks: id, first, last, observations, mean confidence')
for t in s['wheel_tracks']:
    print(t['track_id'], t['first_frame'], t['last_frame'], t['observation_count'], t['mean_confidence'])
print('\n# rejected wheel tracks')
for t in s['rejected_tracks']:
    if t['class_name'] == 'wheel':
        print(t)
print('\n# bogies')
for b in s['bogies']:
    print(b['bogie_id'], b['status'], b['wheel_ids'], b['evidence'].get('reasons'))
EOF
```

## 4. Relevant log lines
```bash
grep -iE "wheel|odometry|bogie|reference|segment|warn|rotation|detections kept" $RUN/logs/pipeline.log \
  | tee $D/log_excerpt.txt | head -150
```

## 5. Still frames
For the first four wheel tracks and two frames without a tracked wheel, this saves:
- the annotated frame;
- the same frame from the original video.

```bash
python - <<'EOF'
import json, subprocess
run, d = '/mnt/undergear/output/TRAIN_001_SEGMENT', '/mnt/undergear/diag/phase0'
s = json.load(open(f'{run}/train_summary.json'))
fps, start = s['video']['fps'], s['segment']['start']
picks = [((t['first_frame'] + t['last_frame']) // 2, t['track_id']) for t in s['wheel_tracks'][:4]]
tracked = {f for t in s['wheel_tracks'] for f in range(t['first_frame'], t['last_frame'] + 1)}
free = [f for f in range(start + 60, s['segment']['stop'] - 60, 90) if f not in tracked]
picks += [(f, 'no_tracked_wheel') for f in free[:2]]
for f, tag in picks:
    for src, t0, name in ((f'{run}/annotated_train.mp4', (f - start) / fps, 'annotated'),
                          ('/mnt/undergear/input/train.mov', f / fps, 'original')):
        out = f'{d}/frame_{f:06d}_{tag}_{name}.jpg'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t0:.4f}', '-i', src, '-frames:v', '1',
                        '-vf', 'scale=-2:1080', out], check=True)
        print(out)
EOF
ls -la $D
```

## 6. Send back
- `summary.txt`, `ffprobe.json`, `log_excerpt.txt`;
- the `frame_*.jpg` files. They are scaled to 1080 px high; at least one annotated and one original frame showing a
  clearly visible wheel.

To copy them to your computer, run this where `gcloud` is logged in:
`gcloud compute scp --recurse undergear-gpu:/mnt/undergear/diag/phase0 ./phase0 --zone=$ZONE`.

The frame times are frame numbers divided by the average fps. With variable frame rate they can be a few frames off,
which is enough for inspection.
