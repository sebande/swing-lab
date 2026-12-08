"""Build a pro reference swing from the pose files made by extract_poses.py.

For each swing it computes body angles every frame, then averages across the
player's swings: the value at each of the 8 swing positions (mean and spread),
a time-normalized curve per phase for later DTW comparison, tempo, and an
average skeleton through the whole swing (the "pro ghost" the web app draws
over your replay). It also lists each clip's event frames so the app can play
your own local copy of the pro's GolfDB clip in sync with your swing.

Usage (from ml/, .venv active):
    python build_reference.py --player "FRED COUPLES" --view face-on --clubs driver fairway
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import savgol_filter

HERE = os.path.dirname(os.path.abspath(__file__))
EVENTS = ["address", "toe_up", "mid_backswing", "top",
          "mid_downswing", "impact", "mid_follow_through", "finish"]
SAMPLES_PER_PHASE = 20

# MediaPipe landmark indices. Golfer is right-handed (lefties were mirrored),
# so the lead side is the golfer's left.
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28

FEATURES = {
    "spine_tilt_deg": "Spine lean from vertical (hips to shoulders)",
    "shoulder_tilt_deg": "Shoulder line tilt from horizontal",
    "hip_tilt_deg": "Hip line tilt from horizontal",
    "lead_arm_deg": "Lead elbow angle (180 = straight)",
    "trail_arm_deg": "Trail elbow angle",
    "lead_knee_deg": "Lead knee angle (180 = straight)",
    "trail_knee_deg": "Trail knee angle",
    "head_shift": "Head sideways move since address, in torso lengths",
    "hip_shift": "Hip sideways move since address, in torso lengths",
    "hands_height": "Hands height above hips, in torso lengths",
}


def fill_gaps(xy):
    """Linearly interpolate frames where no pose was found."""
    out = xy.copy()
    t = np.arange(len(xy))
    flat = out.reshape(len(xy), -1)
    for j in range(flat.shape[1]):
        good = ~np.isnan(flat[:, j])
        if good.sum() >= 2:
            flat[:, j] = np.interp(t, t[good], flat[good, j])
    return flat.reshape(out.shape)


def smooth(xy):
    n = len(xy)
    win = min(9, n if n % 2 else n - 1)
    return savgol_filter(xy, win, 2, axis=0) if win >= 5 else xy


def joint_angle(a, b, c):
    """Angle at b in degrees, per frame."""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def line_tilt(p_left, p_right):
    d = p_left - p_right
    return np.degrees(np.arctan2(-d[:, 1], d[:, 0]))  # image y points down


def features(xy, address):
    sh_mid = (xy[:, L_SH] + xy[:, R_SH]) / 2
    hip_mid = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    torso = np.linalg.norm(sh_mid[address] - hip_mid[address]) + 1e-9
    spine = sh_mid - hip_mid
    hands = (xy[:, L_WR] + xy[:, R_WR]) / 2
    return {
        "spine_tilt_deg": np.degrees(np.arctan2(spine[:, 0], -spine[:, 1])),
        "shoulder_tilt_deg": line_tilt(xy[:, L_SH], xy[:, R_SH]),
        "hip_tilt_deg": line_tilt(xy[:, L_HIP], xy[:, R_HIP]),
        "lead_arm_deg": joint_angle(xy[:, L_SH], xy[:, L_EL], xy[:, L_WR]),
        "trail_arm_deg": joint_angle(xy[:, R_SH], xy[:, R_EL], xy[:, R_WR]),
        "lead_knee_deg": joint_angle(xy[:, L_HIP], xy[:, L_KN], xy[:, L_AN]),
        "trail_knee_deg": joint_angle(xy[:, R_HIP], xy[:, R_KN], xy[:, R_AN]),
        "head_shift": (xy[:, NOSE, 0] - xy[address, NOSE, 0]) / torso,
        "hip_shift": (hip_mid[:, 0] - hip_mid[address, 0]) / torso,
        "hands_height": (hip_mid[:, 1] - hands[:, 1]) / torso,
    }


# Joints kept for the pro ghost: nose, shoulders, elbows, wrists, hips, knees, ankles.
GHOST_JOINTS = [NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]


def ghost(xy, ev):
    """Skeleton in torso units around the address hip centre, resampled per phase.

    Returns an array (7 phases * SAMPLES_PER_PHASE, joints, 2). y points down,
    like image coordinates. Clips are square, so x and y share one scale.
    """
    hip0 = (xy[ev[0], L_HIP] + xy[ev[0], R_HIP]) / 2
    sh0 = (xy[ev[0], L_SH] + xy[ev[0], R_SH]) / 2
    torso = np.linalg.norm(sh0 - hip0) + 1e-9
    norm = (xy[:, GHOST_JOINTS] - hip0) / torso
    out = []
    for i in range(7):
        seg = norm[ev[i]:ev[i + 1] + 1]
        out.append(np.stack([np.stack([resample(seg[:, j, k], SAMPLES_PER_PHASE) for k in range(2)], -1)
                             for j in range(len(GHOST_JOINTS))], 1))
    return np.concatenate(out)


def resample(seg, n):
    if len(seg) < 2:
        return np.full(n, seg[0] if len(seg) else np.nan)
    return np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg)


def _no_nan(x):
    if isinstance(x, dict):
        return {k: _no_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_no_nan(v) for v in x]
    if isinstance(x, float) and np.isnan(x):
        return None
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", required=True)
    ap.add_argument("--view", default="face-on", choices=["face-on", "down-the-line"])
    ap.add_argument("--clubs", nargs="+", default=["driver"])
    ap.add_argument("--poses", default=os.path.join(HERE, "data", "poses"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "reference"))
    ap.add_argument("--min-detected", type=float, default=0.8,
                    help="skip swings where pose was found in fewer frames than this")
    args = ap.parse_args()

    stem = args.player.replace(" ", "_").lower()
    files = []
    for club in args.clubs:
        files += sorted(glob.glob(os.path.join(args.poses, f"{stem}_{args.view}_{club}_*.npz")))
    if not files:
        sys.exit(f"No pose files for {args.player} {args.view} {args.clubs} in {args.poses}")

    at_events = {f: [] for f in FEATURES}
    curves = {f: [] for f in FEATURES}
    tempos, used, ghosts, clips = [], [], [], []
    for path in files:
        d = np.load(path)
        det = d["detected"]
        if det.mean() < args.min_detected:
            print(f"skip {os.path.basename(path)}: pose found in only {det.mean():.0%} of frames")
            continue
        ev = d["events"].astype(int)
        xy = smooth(fill_gaps(d["image_landmarks"][:, :, :2].astype(float)))
        feats = features(xy, ev[0])
        for f, series in feats.items():
            at_events[f].append(series[ev])
            curves[f].append(np.concatenate(
                [resample(series[ev[i]:ev[i + 1] + 1], SAMPLES_PER_PHASE) for i in range(7)]))
        back, down = ev[3] - ev[0], ev[5] - ev[3]
        tempos.append({"backswing_s": back / float(d["fps"]), "downswing_s": down / float(d["fps"]),
                       "ratio": back / max(down, 1), "slow_motion": bool(d["slow"])})
        used.append(os.path.basename(path))
        ghosts.append(ghost(xy, ev))
        gid = int(d["golfdb_id"]) if "golfdb_id" in d.files else int(os.path.basename(path).rsplit("_", 1)[1].split(".")[0])
        clips.append({"file": f"{gid}.mp4", "events": ev.tolist(), "fps": float(d["fps"]),
                      "mirrored": bool(d["mirrored"]), "slow_motion": bool(d["slow"])})

    if not used:
        sys.exit("No usable swings.")

    ref = {
        "player": args.player, "view": args.view, "clubs": args.clubs, "handedness": "right",
        "swings_used": used, "events": EVENTS, "feature_descriptions": FEATURES,
        "samples_per_phase": SAMPLES_PER_PHASE,
        "at_events": {f: {"mean": np.nanmean(v, 0).round(3).tolist(), "std": np.nanstd(v, 0).round(3).tolist()}
                      for f, v in at_events.items()},
        "phase_curves": {f: np.nanmean(v, 0).round(3).tolist() for f, v in curves.items()},
        "tempo": {
            "ratio_mean": round(float(np.mean([t["ratio"] for t in tempos])), 2),
            "ratio_std": round(float(np.std([t["ratio"] for t in tempos])), 2),
            # Real seconds only make sense for real-time (non slow-mo) clips.
            "backswing_s": round(float(np.mean([t["backswing_s"] for t in tempos if not t["slow_motion"]] or [np.nan])), 2),
            "downswing_s": round(float(np.mean([t["downswing_s"] for t in tempos if not t["slow_motion"]] or [np.nan])), 2),
        },
    }
    ref["skeleton"] = {
        "joints": GHOST_JOINTS, "samples_per_phase": SAMPLES_PER_PHASE,
        "units": "torso lengths from the address hip centre; y down; right-handed",
        "frames": np.nanmean(ghosts, 0).round(3).tolist(),
    }
    # Event frames of each clip in GolfDB's videos_160 folder. Only numbers: the video stays on your computer.
    ref["clips"] = clips
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{stem}_{args.view}.json")
    with open(out_path, "w") as fh:
        json.dump(_no_nan(ref), fh, indent=1)  # NaN isn't valid JSON for the web app

    print(f"{args.player}, {args.view}, {'/'.join(args.clubs)}: {len(used)} swings used\n")
    short = ["address", "top", "impact", "finish"]
    idx = [EVENTS.index(e) for e in short]
    print(f"{'feature':20s}" + "".join(f"{e:>16s}" for e in short))
    for f in FEATURES:
        m, s = ref["at_events"][f]["mean"], ref["at_events"][f]["std"]
        print(f"{f:20s}" + "".join(f"{m[i]:>10.1f} ±{s[i]:<4.1f}" for i in idx))
    t = ref["tempo"]
    print(f"\nTempo (backswing : downswing) = {t['ratio_mean']} : 1  (± {t['ratio_std']})")
    if not np.isnan(t["backswing_s"]):
        print(f"Real-time clips: backswing {t['backswing_s']} s, downswing {t['downswing_s']} s")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
