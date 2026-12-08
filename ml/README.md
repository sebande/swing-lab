# Swing Lab ML

Offline tools that turn pro swing clips into pose data and, later, train the swing-position model.
See `docs/training-toolkit.md` for the overall plan.

## Setup (Apple silicon Mac)

```
brew install uv ffmpeg
cd ml
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

GolfDB (annotations + 160x160 clips) goes in `ml/external/golfdb/` and is not committed.
`ml/data/`, `ml/models/` and `ml/.venv/` are git-ignored too.

## Scripts

- `extract_poses.py`: runs MediaPipe Pose Landmarker (heavy) on GolfDB clips for the players you name and
  saves one `.npz` per swing in `data/poses/` with 33 image and world landmarks per frame, a detection mask,
  and GolfDB's 8 event frames. Left-handed players are mirrored so every reference looks right-handed.
  Skeleton preview videos go in `data/poses/preview/`.
- `build_reference.py`: turns one player's pose files into a reference swing at `data/reference/<player>_<view>.json`:
  10 body angles and offsets at each of the 8 swing positions (mean and spread across swings), a time-normalized
  curve per phase for DTW comparison, and tempo (backswing : downswing ratio).
  It also saves the player's average skeleton through all 8 positions (the pink "pro ghost" in the replay)
  and each clip's event frames, so the app can play your local copy of the pro's clip in sync with your swing.
  The clip list holds only file names and frame numbers; GolfDB video is never committed or uploaded.
