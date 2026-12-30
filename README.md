<div align="center">
  <img src="assets/readme/icu-cover.png" alt="ICU: Every Second Counts" width="760">

  <h1>HumanFall: Fall & Cardiac Distress Detection</h1>

  <p><strong>Multi-person fall detection and hand-to-chest distress alerts for schools, nursing homes and hospitals.</strong></p>
</div>

> [!NOTE]
> A prototype that helps caregivers notice possible emergencies sooner. Every alert is a prompt for a person to check, not a diagnosis.

<img src="assets/readme/dashboard.png" alt="Dashboard: live feed with a confirmed fall alert, the people table and the alert history" width="100%">

## What it does

- Tracks every person in view with a persistent ID (YOLO pose + a configurable tracker with ReID).
- Tells a **fall** apart from **lying down on purpose**. It looks at how the person got down (a skeleton-sequence model trained on fall datasets, with a rule-based fallback) and where they ended up (a bed or couch from an object detector, or a manual zone).
- Escalates alerts over time. A suspected fall becomes a confirmed alert if the person doesn't get back up, and someone lying motionless on the floor for too long also raises an alert.
- Keeps a person's history when the tracker gives them a new ID mid-fall or while on the ground.
- Raises a **possible cardiac distress** alert when someone stands or sits still with a hand held to the chest for 3 s. A camera cannot confirm the cause, so the alert asks the caregiver to check.
- Shows everything on a live dashboard: annotated feed, per-person state, alert history with snapshots.

## Why skeletons, not raw video or a VLM

The fall datasets total a few thousand short clips. A video model trained on that little data learns the rooms instead of the movement. This was measured: an R(2+1)-D video model trained on the same clips reached 0.39 fall recall on validation, against 0.8 for the skeleton models (`scripts/train_video.py`).

A skeleton carries no background or clothing, is tied to one tracked person, costs almost nothing per extra person, and keeps no faces. Video models and VLMs are stronger at context (bed vs. floor, blankets), so context comes from the object detector here. A local VLM can be added later to check flagged events only.

## Quick start

```bash
uv venv --system-site-packages .venv   # reuses an existing CUDA torch install
uv pip install -r requirements.txt     # if this replaces torch with a CPU build, uninstall torch/torchvision from the venv
```

The trained action model (`models/action_best.pt`) is in the repository. The YOLO and ReID weights download on first run.

### Dashboard

```bash
python app.py                                   # webcam 0, http://127.0.0.1:5000
python app.py --source data/samples/fall-01-cam0.mp4 --set "source.crop=[320,0,320,240]"
python app.py --source rtsp://camera/stream --location "Ward B, room 12"
```

Video files play in real time. Cameras and streams reconnect automatically if they drop. `--host 0.0.0.0` makes the dashboard reachable from other devices on the network. It has no login, so only do that on a trusted network.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Dashboard |
| `GET` | `/video_feed` | Annotated MJPEG stream |
| `GET` | `/api/status` | Monitor status, FPS and the people currently tracked |
| `GET` / `DELETE` | `/api/events` | Event history (newest first) / clear it |
| `GET` | `/api/stream` | Server-sent events: `status`, `event`, `cleared` |
| `GET` | `/snapshots/<file>` | Snapshot of a warning or critical event |

### Command line (batch, evaluation)

```bash
python run.py --source 0                                    # webcam
python run.py --source data/samples/fall-01-cam0.mp4 --set "source.crop=[320,0,320,240]"
```

Both entry points write `runs/<timestamp>/`: `annotated.mp4`, `events.jsonl`, snapshots of every warning or critical event, and the config that was used. Any setting in `configs/default.yaml` can be overridden with `--set key.sub=value`.

## Events

| Kind | Level | Meaning |
|---|---|---|
| `fall_suspected` | warning | fast transition to the floor |
| `fall_confirmed` | critical | still down `alerts.confirm_s` (5 s) after a suspected fall |
| `recovered` | warning | got back up after a fall (log for staff) |
| `lying_floor` / `resting` | info | lay down slowly on the floor / on a bed or couch |
| `motionless` | critical | lying still on the floor for `alerts.floor_still_s` |
| `distress` / `distress_cleared` | critical / info | hand held to the chest while upright and staying in place (`distress` section) |
| `track_lost` | warning | lost sight of a person who is down |

The distress rule needs the whole torso visible, and the person must stay roughly in place (`distress.max_travel`). Holding a bag strap or a phone at the chest while walking past does not count. On the URFD clips and the crowd clip below it raised no alerts.

## Trackers and ReID (`configs/default.yaml` → `tracker`)

| backend | trackers | ReID |
|---|---|---|
| `boxmot` (default) | botsort, strongsort, deepocsort, boosttrack, hybridsort, bytetrack, ocsort, … | osnet_x0_25 / osnet_x1_0 / osnet_ain / lmbn_n / resnet50 … (`tracker.reid.model`) |
| `ultralytics` | botsort, bytetrack | `auto` (reuses the detector's own features) or a weights path |

```bash
python run.py --source video.mp4 --set tracker.name=strongsort tracker.reid.model=osnet_x1_0_msmt17
python run.py --source video.mp4 --set tracker.backend=ultralytics tracker.name=botsort tracker.reid.model=auto
```

The libraries' default tracker thresholds are tuned for pedestrians and drop people lying on the floor. The `tracker.params` section lowers them for each tracker.

Crowd benchmark (`python scripts/bench_trackers.py data/crowd/MOT17-09-SDP.webm`, 17.5 s, about 5 people visible). The clip has no ground truth, so fewer unique IDs and longer tracks mean fewer identity switches:

| Config | Unique IDs | Mean track life | FPS |
|---|---|---|---|
| **boxmot strongsort + osnet_x1_0** (default) | **18** | **7.9 s** | 18.8 |
| boxmot deepocsort + lmbn_n | 25 | 4.3 s | 9.8 |
| boxmot bytetrack (no ReID) | 27 | 4.0 s | 52.8 |
| boxmot botsort + osnet_x0_25 / x1_0 | 33 | 3.3 s | 11–13 |
| ultralytics bytetrack | 35 | 3.2 s | 33.5 |
| ultralytics botsort + auto ReID | 40 | 2.9 s | 34.3 |

## Datasets and training

Labels come from [OmniFall](https://huggingface.co/datasets/simplexsigil2/omnifall), which annotates several fall datasets with one taxonomy (fall / fallen / lie_down / lying / sit_down / ...). URFD is not part of OmniFall. It is kept as a fully unseen test set (other room, other camera, other people) and is never used for training or model selection.

```bash
python scripts/download_datasets.py GMDCSA24 mcfd le2i              # needs ffmpeg + ffprobe on PATH
python scripts/extract_keypoints.py --dataset mcfd                 # pose once, cache .npz (GPU)
python scripts/fetch_upfall.py --trials 1 --cameras 1              # UP-Fall subset from Google Drive
python scripts/extract_keypoints.py --dir data/urfd --name urfd --crop 320 0 320 240
python scripts/train_action.py --datasets GMDCSA24 up_fall mcfd le2i --epochs 20
```

`train_action.py` trains four architectures (LSTM, TCN, Transformer, ST-GCN) on the same 2 s windows: 15 FPS, normalized keypoints + velocities + box shape. It selects the best one on the validation split and writes `models/<run>/action_best.pt`. Copy that file to `models/action_best.pt` to use it live. Augmentation: horizontal flip, scale, speed change, keypoint and frame dropout.

Classes: upright, sit, other (bend, pick up, kneel, crawl), lie_down, lying, fall, fallen, stand_up. The live monitor uses P(fall) + P(fallen) to decide whether a transition to the floor was a fall.

Training data of the current model: GMDCSA24, MCFD (multi-camera, 192 videos), Le2i (190 videos) and 57 UP-Fall recordings. Google Drive's download quota stopped the rest of UP-Fall. `fetch_upfall.py` resumes where it stopped.

## Evaluation

```bash
python scripts/eval_clips.py data/urfd --out runs/eval_urfd --set "source.crop=[320,0,320,240]"
```

URFD: 30 fall clips and 40 daily-activity clips. A clip counts as detected if a `fall_suspected` or `fall_confirmed` event fires.

| Version | Recall | Precision | Specificity | Notes |
|---|---|---|---|---|
| Rule-based v1 | 0.533 | 0.593 | 0.725 | |
| Rule-based v2 | 0.567 | 0.586 | 0.700 | tracker thresholds for people lying down |
| ST-GCN (GMDCSA24), BoT-SORT | 0.800 | 0.750 | 0.800 | learned model replaces the rules |
| ST-GCN (GMDCSA24), StrongSORT | 0.633 | 0.679 | 0.775 | new ID mid-fall loses the pre-fall history |
| ST-GCN (GMDCSA24), StrongSORT + mid-fall hand-over | 0.867 | 0.743 | 0.775 | |
| ST-GCN (GMDCSA24), BoT-SORT + mid-fall hand-over | 0.867 | 0.765 | 0.800 | |
| ST-GCN (GMDCSA24 + 31 UP-Fall), StrongSORT + hand-over | 0.900 | 0.771 | 0.800 | previous model (`models/run_r2`) |
| ST-GCN, + "other" activities as negatives | 0.900 | 0.750 | 0.775 | one clip difference: within noise |
| **LSTM (GMDCSA24 + UP-Fall + MCFD + Le2i), StrongSORT + hand-over** | **0.867** | **0.867** | **0.900** | current `models/action_best.pt` (`models/run_r4`) |

Adding MCFD and Le2i halved the false alarms (8 → 4), and false alarms that reach a confirmed (critical) alert went from 3 to 1 (adl-35, which resolves when the person gets up). The remaining false alarms are URFD adl-32 to 35: people lying down on the floor on purpose (crawling, looking under furniture). The training data still has little intentional lying on the floor. The trade-off is one more missed fall: fall-14, which the new model reads as a slow lie-down on the floor. That path still raises a critical `motionless` alert if the person stays still. fall-03, 21 and 27 are missed by both models.

Frame-level URFD results of the four architectures in round 4 (fall recall / fall-vs-lying / false-fall rate on upright frames): LSTM 0.85 / 0.75 / 0.12, TCN 0.77 / 0.73 / 0.05, Transformer 0.59 / 0.68 / 0.04, ST-GCN 0.76 / 0.78 / 0.07.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use synthetic skeletons and need no camera, GPU or model weights. They cover fast fall → confirmed alert, fall then getting up, slow lie-down on the floor, lying in a bed zone, a new track ID mid-fall, hand-on-chest distress (held, brief, walking, disabled), and the dashboard API.

## Limits

- Pose quality drops with occlusion, low light, loose clothing, unusual camera angles and mobility aids.
- Intentional lying on the floor can still look like a fall (see Evaluation).
- The hand-to-chest rule only sees a gesture. It cannot detect a heart attack without one, and other reasons to hold the chest also trigger it.
- The event history in the dashboard is kept in memory. The `events.jsonl` file of each run is the persistent log.
- A real deployment needs representative data from the target rooms, a privacy review, authentication, resilient alert delivery and human escalation procedures.

## Layout

```
app.py                   dashboard entry point
run.py                   command-line entry point
configs/default.yaml     all settings
scripts/eval_clips.py    clip-level evaluation
scripts/bench_trackers.py  tracker/ReID comparison on a crowd clip
scripts/extract_keypoints.py, fetch_upfall.py, download_datasets.py   data
scripts/train_action.py  train and compare lstm / tcn / transformer / stgcn
scripts/train_video.py   video-model baseline (R(2+1)D)
src/humanfall/
  action_model.py        window features, the four architectures, live ActionRecognizer
  tracking.py            pose model and tracker/ReID backends
  features.py            body geometry from keypoints (shared with training)
  context.py             furniture detection and manual rest zones
  monitor.py             per-person state machine: fall vs. resting, recovery, inactivity, distress
  visualize.py           overlay drawing
  pipeline.py            per-frame pipeline and the batch loop
  web/                   Flask dashboard: stream worker, state, templates, static files
tests/                   monitor and dashboard tests
notebooks/               the original experiments (historical)
```

---

<div align="center">
  <strong>ICU</strong><br>
  Every Second Counts
</div>
