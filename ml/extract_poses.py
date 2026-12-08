"""Extract MediaPipe pose landmarks from GolfDB clips for chosen golfers.

Each clip becomes one .npz file of joint coordinates plus GolfDB's 8 swing-event
frames, so the pro reference needs only numbers, not video.

Usage (from the ml/ folder, with the .venv active):
    python extract_poses.py --players "FRED COUPLES" "JUSTIN THOMAS" "PHIL MICKELSON"
"""
import argparse
import os
import sys
import urllib.request

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")
EVENT_NAMES = ["address", "toe_up", "mid_backswing", "top",
               "mid_downswing", "impact", "mid_follow_through", "finish"]
# GolfDB doesn't record handedness. These players are mirrored so every
# reference swing looks right-handed.
LEFTIES = {"PHIL MICKELSON", "BUBBA WATSON", "BRIAN HARMAN", "MIKE WEIR"}
UPSCALE = 3  # GolfDB clips are 160x160; MediaPipe finds people more reliably at 480x480.
SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
            (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12)]


def get_model(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading pose model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def make_landmarker(model_path):
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def draw(frame, lm, ok):
    h, w = frame.shape[:2]
    if ok:
        pts = [(int(p[0] * w), int(p[1] * h)) for p in lm]
        for a, b in SKELETON:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
        for x, y in pts[11:29]:
            cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
    return frame


def process_clip(row, video_path, model_path, out_dir, preview_dir):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    mirror = row["player"] in LEFTIES
    image_lm, world_lm, detected, previews = [], [], [], []
    with make_landmarker(model_path) as lmk:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            big = cv2.resize(frame, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)
            res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                       int(round(i * 1000.0 / fps)))
            found = bool(res.pose_landmarks)
            if found:
                p = res.pose_landmarks[0]
                wl = res.pose_world_landmarks[0]
                image_lm.append([[q.x, q.y, q.z, q.visibility] for q in p])
                world_lm.append([[q.x, q.y, q.z] for q in wl])
            else:
                image_lm.append(np.full((33, 4), np.nan))
                world_lm.append(np.full((33, 3), np.nan))
            detected.append(found)
            if preview_dir:
                previews.append(draw(big.copy(), image_lm[-1], found))
            i += 1
    cap.release()

    ev = np.array(row["events"], dtype=int)
    events = ev[1:9] - ev[0]  # clip starts at GolfDB's first (pre-address) frame
    name = f"{row['player'].replace(' ', '_').lower()}_{row['view']}_{row['club']}_{row['id']}"
    np.savez_compressed(
        os.path.join(out_dir, name + ".npz"),
        image_landmarks=np.array(image_lm, dtype=np.float32),
        world_landmarks=np.array(world_lm, dtype=np.float32),
        detected=np.array(detected),
        events=events,
        event_names=np.array(EVENT_NAMES),
        fps=fps,
        mirrored=mirror,
        golfdb_id=int(row["id"]),
        player=row["player"], view=row["view"], club=row["club"], slow=int(row["slow"]),
    )
    if preview_dir and previews:
        h, w = previews[0].shape[:2]
        vw = cv2.VideoWriter(os.path.join(preview_dir, name + ".mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 30), (w, h))
        for f in previews:
            vw.write(f)
        vw.release()
    return name, len(detected), int(np.sum(detected))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--players", nargs="+", required=True, help='e.g. "FRED COUPLES"')
    ap.add_argument("--views", nargs="+", default=["face-on", "down-the-line"])
    ap.add_argument("--golfdb", default=os.path.join(HERE, "external", "golfdb", "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "poses"))
    ap.add_argument("--model", default=os.path.join(HERE, "models", "pose_landmarker_heavy.task"))
    ap.add_argument("--no-preview", action="store_true", help="skip the skeleton preview videos")
    args = ap.parse_args()

    df = pd.read_pickle(os.path.join(args.golfdb, "golfDB.pkl"))
    players = [p.upper() for p in args.players]
    sel = df[df["player"].isin(players) & df["view"].isin(args.views)]
    if sel.empty:
        sys.exit("No swings match those players and views.")
    os.makedirs(args.out, exist_ok=True)
    preview_dir = None if args.no_preview else os.path.join(args.out, "preview")
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)
    model = get_model(args.model)

    print(f"{len(sel)} swings to process\n")
    print(f"{'clip':55s} {'frames':>6s} {'pose found':>10s}")
    total = found = 0
    for _, row in sel.iterrows():
        vp = os.path.join(args.golfdb, "videos_160", f"{row['id']}.mp4")
        if not os.path.exists(vp):
            print(f"missing video for id {row['id']}, skipped")
            continue
        name, n, k = process_clip(row, vp, model, args.out, preview_dir)
        total += n
        found += k
        print(f"{name:55s} {n:6d} {100.0 * k / max(n, 1):9.0f}%")
    print(f"\nPose found in {found} of {total} frames ({100.0 * found / max(total, 1):.0f}%).")
    print(f"Saved to {args.out}" + (f" (skeleton previews in {preview_dir})" if preview_dir else ""))


if __name__ == "__main__":
    main()
