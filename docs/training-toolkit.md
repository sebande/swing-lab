# Golf Swing ML: Training Toolkit and Build Order

Dec 8, 2026 · @Sebastian

You do not need to train a giant model on hours of raw video. Use a pretrained pose model to turn every swing (pro and yours) into joint coordinates, train one small model that finds the 8 swing positions, and compare swings position by position with dynamic time warping. That whole stack is free software, runs on an Apple silicon Mac, and should cost under about $25 in cloud GPU time if you rent any at all.

## The stack at a glance

| Job | Tool (version as of Dec 2026) | Cost |
| --- | --- | --- |
| Cut clips, fix frame rate | [ffmpeg](https://ffmpeg.org) | Free |
| Swing-position labels to start from | [GolfDB](https://github.com/wmcnally/golfdb) (1,400 swings, 8 events, CC BY-NC 4.0) | Free, non-commercial only |
| Label your own swings | [CVAT](https://cvat.ai/pricing/cloud) self-hosted, or its free cloud tier | Free (Solo cloud plan $23 to $33 a month if you outgrow it) |
| Pose from pro footage, offline | [rtmlib](https://pypi.org/project/rtmlib) 0.0.16 (RTMPose / RTMW, Apache 2.0) plus MediaPipe Pose Landmarker | Free |
| Pose live on iPhone | [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/index) iOS SDK (33 landmarks), or Apple Vision | Free |
| Training | Python 3.12, [PyTorch 2.14](https://pytorch.org/blog/pytorch-2-14-release/) with the Apple silicon (MPS) backend | Free |
| Extra GPU when needed | [RunPod](https://www.runpod.io/gpu-cloud/pricing) RTX 4090 at $0.89 an hour | About $5 to $25 total |
| Quick fault classifier, no code | [Create ML](https://developer.apple.com/documentation/createml/creating-an-action-classifier-model) Action Classifier (in Xcode) | Free |
| Convert to iPhone format | [coremltools](https://pypi.org/project/coremltools/) 9.0 | Free |
| Run on your own phone | Xcode plus an Apple Developer account | Free (7-day app installs) or $99 a year |

## Getting pro footage

You need far less pro footage than you think: 10 to 20 clean swings per golfer, per camera angle, beats hours of broadcast video. The model only learns from the joint coordinates, so what matters is a full-body view, a steady camera, and a known angle (face-on or down-the-line).

**What to collect per golfer**

- Face-on and down-the-line views kept in separate sets. Never mix angles in one reference.
- Slow-motion range or practice footage, ideally 60 fps or higher. Broadcast shots that cut away mid-swing are useless.
- The same club type you are training with (driver and irons have different reference swings).

**Rights, from clearest to riskiest** (this is a practical summary, not legal advice)

1. **Your own swings.** No issues. This is also the data your later models need most.
2. **GolfDB clips.** The authors distribute 1,400 labeled clips for research under CC BY-NC 4.0. Fine for a personal tool. Not allowed in anything you sell.
3. **Licensed footage.** PGA TOUR footage is licensed through its archive partners and [Getty Images' PGA TOUR collection](https://www.gettyimages.com/pga-tour). This is the only clean route if the app ever becomes a product.
4. **YouTube downloads.** [YouTube's Terms of Service](https://www.youtube.com/terms) forbid downloading content without YouTube's or the rights holder's written permission, and forbid scrapers. Tools like yt-dlp work technically but break those terms. Whether private, non-commercial analysis is fair use under copyright is a separate and unsettled question.

**How to keep the risk small either way:** run pose extraction once, keep only the joint-coordinate files, and delete the video. Never ship pro video, thumbnails, or player names inside the app. If you ever sell it, replace any pro reference built from unlicensed footage with licensed footage or with swings from a coach who consents.

## Trimming and labeling

The one label that matters is the frame number of each of the 8 swing positions GolfDB uses: Address, Toe-up, Mid-backswing, Top, Mid-downswing, Impact, Mid-follow-through, and Finish. That is 8 integers per swing, so labeling is fast.

- **Trim with ffmpeg.** Cut each swing to about 1 second before takeaway through 1 second after finish, and convert to a constant frame rate (for example `ffmpeg -i in.mov -ss 00:00:12.4 -to 00:00:15.6 -r 60 -an swing_001.mp4`). Variable frame rate from phone video breaks timing measurements.
- **Start from GolfDB.** Its 1,400 clips already carry the 8 event labels, and its [SwingNet baseline](https://github.com/wmcnally/golfdb) (MobileNetV2 plus a bidirectional LSTM) reached 76.1% of events detected within a few frames in the paper. Use it to pre-label your own swings, then correct the labels instead of starting from zero.
- **Label your own swings in CVAT.** Its video tool steps frame by frame and exports tags with frame numbers. Self-hosting with Docker is free with no limits. The free cloud tier allows only 1 project and 3 tasks, which is enough for a first batch of about 100 swings if you put many clips in one task.
- **Optional: fault tags.** Once the 8 positions are labeled, add yes/no tags per swing for faults you care about (over the top, early extension, sway). You need about 50 examples per tag before a classifier is worth training.
- **Keep a single CSV** with one row per swing: file, golfer, camera angle, club, fps, the 8 event frames, and any fault tags. Every later step reads from it.

## Pose extraction

Use MediaPipe Pose Landmarker for both the pro reference and the live camera, so both sides use the same skeleton. Add RTMPose as an offline accuracy check. Do not train a pose model yourself; all three options below come pretrained.

| Option | Keypoints | Where it runs | Best use here |
| --- | --- | --- | --- |
| [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/index) (Lite, Full, Heavy) | 33, plus 3D world coordinates in meters | Python, Web, iOS, Android | Main pipeline: same model on Mac, browser prototype, and iPhone |
| [RTMPose / RTMW via rtmlib 0.0.16](https://pypi.org/project/rtmlib) | 17 or 26 body, 133 whole-body (hands, feet), RTMW3D for 3D | Python on CPU, CUDA, or Mac (MPS); ONNX | Offline cross-check on blurry downswing frames; hand and club-grip detail |
| Apple Vision 2D body pose | 19 | iPhone, Mac | Live tracking with no third-party SDK; also what Create ML uses internally |
| [Apple Vision 3D body pose](https://developer.apple.com/documentation/vision/detecthumanbodypose3drequest.md) | 17 in 3D, camera-relative | iOS 18+ (Swift API), uses depth when available | Later: true 3D hip and shoulder turn from one camera |

**Rules that save you weeks**

- Pick one skeleton per comparison. A pro pose from RTMPose and your pose from MediaPipe will disagree by a few pixels at every joint, which looks like a swing fault when it is not.
- Run MediaPipe in its Video mode offline (processes every frame in order) and Live stream mode on the phone (drops frames when busy).
- Normalize every skeleton before comparing: center on the hip midpoint, scale by torso length, and convert to joint angles (spine tilt, lead-arm angle, hip and shoulder rotation, knee flex). Angles do not care how tall you or Fred Couples are.
- Smooth keypoints with a light filter (a One Euro filter or Savitzky-Golay) before computing speed or timing.

Rough throughput: 5 hours of 30 fps video is about 540,000 frames. MediaPipe on an M-series Mac or RTMPose on a rented RTX 4090 should get through that in one to a few hours (an estimate, not a benchmark).

## Model approach

Build in three layers, and only the second one needs real training. Comparison against a pro is a measurement problem, not a learning problem, so DTW on joint angles does it without any training data.

| Layer | Method | Training needed | What you get |
| --- | --- | --- | --- |
| 1. Compare to a pro | Dynamic time warping (DTW) on normalized joint-angle sequences, run separately inside each swing phase | None | Per-phase similarity score, which joint deviates most, and where |
| 2. Find the swing positions | Small temporal network (1D convolution or GRU) over pose sequences, trained on GolfDB plus your labeled swings | Yes, small | The 8 event frames, which give tempo (backswing to downswing ratio), auto-trim, and phase boundaries for layer 1 |
| 3. Name the fault | Create ML Action Classifier, or a small PyTorch classifier on the same pose features | Yes, needs about 50 labeled swings per fault | Labels like "over the top" or "early extension" with a confidence |

**Why phase-by-phase DTW instead of one DTW over the whole swing:** plain DTW will happily stretch your backswing to match a pro's downswing. Anchoring on the 8 detected events first, then warping only within each phase, keeps comparisons honest. A 2025 study ([Dynamic Golf Swing Analysis Framework](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12656346/)) used MediaPipe poses split into 7 phases and found phase-wise trajectory comparison agreed with coaches (kappa 0.71) better than whole-swing DTW with cosine similarity.

**Why a pose-based event detector instead of SwingNet on raw pixels:** it is far smaller (a few thousand numbers per swing instead of full frames), should train on a laptop in minutes, ignores lighting and clothing, and converts to Core ML cleanly. Keep SwingNet as a labeling helper and a baseline to beat.

**Tempo for free:** once layer 2 finds Address, Top, and Impact, the backswing-to-downswing ratio is just frame counts. Many tour players land near 3:1, which gives you a timing target with no extra model.

## Training setup and hardware

Train on your Mac. Pose-sequence models are tiny, so an Apple silicon Mac with 16 GB of memory or more handles layers 2 and 3 without a cloud GPU. Rent a GPU only for bulk RTMPose extraction or if you fine-tune SwingNet on raw video.

**Software (pin these in one environment)**

- Python 3.12 via `uv` or Miniforge. Avoid 3.15 for now: PyTorch 2.14 ships 3.15 wheels only off PyPI, and `torch.compile` does not work on 3.15.
- PyTorch 2.14 with `device="mps"` for training on the Mac GPU.
- `mediapipe`, `rtmlib`, `opencv-python`, `numpy`, `pandas`, `scipy` (filters), and `tslearn` or `dtaidistance` for DTW.
- A **separate export environment** with coremltools 9.0 and PyTorch 2.7. Coremltools 9.0 lists PyTorch 2.7 as its tested version, so newer PyTorch may hit unsupported ops during conversion. Save trained weights, then load and convert them in this environment.
- Xcode (free) for Create ML and the iPhone app.

**Mac vs. cloud**

| Task | Mac (Apple silicon) | Cloud GPU |
| --- | --- | --- |
| MediaPipe pose extraction | Fine | Not needed |
| RTMPose on hours of video | Works, slower | RunPod RTX 4090, $0.89 an hour |
| Train pose-sequence event detector | Minutes | Not needed |
| Create ML action classifier | Mac only | Not available |
| Fine-tune SwingNet on raw video | Hours, workable | RTX 4090 or L40S ($1.09 an hour), a few hours |

RunPod prices are from its [pricing page](https://www.runpod.io/gpu-cloud/pricing) (A100 80 GB is $2.09 an hour, H100 $2.89 and up; you do not need either). A realistic total cloud bill for this project is $5 to $25.

## Export to iPhone

There are three routes onto the phone, and you will likely use all three. None of them needs a server: everything runs on the device.

- **Pose model:** use the MediaPipe Pose Landmarker iOS SDK directly (installed with CocoaPods), or Apple Vision, which is built in. No conversion needed.
- **Your PyTorch models (event detector, fault classifier):** convert with [coremltools 9.0](https://github.com/apple/coremltools/releases). Trace the model with `torch.jit.trace` or `torch.export`, call `ct.convert(..., convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17)`, and save a `.mlpackage`. Convert from PyTorch, not ONNX; coremltools no longer converts ONNX models. Use a fixed input window (for example 120 frames by 33 joints by 3 values) so the model runs on the Neural Engine.
- **Create ML models:** the Action Classifier exports a Core ML file straight from its Output tab. It expects poses from Apple Vision, so if you use it, run Vision on the phone instead of MediaPipe for that model's input.

**Check before you ship it to yourself:** coremltools 9.0 includes model comparison tools (added in 8.3) to confirm the Core ML output matches PyTorch on the same input. Then drag the `.mlpackage` into Xcode, which generates a Swift class, and use Xcode's Core ML performance report to confirm it runs in a few milliseconds per window.

**Laptop mirroring:** the phone does all the inference; it only needs to send keypoints, scores, and replay video to the laptop over the local network (for example with a WebSocket or AirPlay). That stays separate from the training stack.

## Build order

Each step produces something you can use on the range before the next one starts.

1. **Set up the Mac (1 evening).** Install Xcode, Python 3.12, PyTorch 2.14, MediaPipe, rtmlib, ffmpeg, and the separate coremltools 9.0 export environment. Create the swing CSV.
2. **Film yourself (1 range session).** 30 to 50 swings, face-on and down-the-line, 120 or 240 fps slow-mo, phone on a tripod at hip height.
3. **Build the pro references (1 to 2 weekends).** Gather 10 to 20 swings per golfer per angle, trim with ffmpeg, extract poses with MediaPipe, save keypoints, and delete the video.
4. **Mark the 8 positions by hand on the pro swings and 30 of yours** in CVAT, using SwingNet pre-labels to speed it up.
5. **Ship layer 1: DTW comparison (no training).** Normalize to joint angles, align on your hand-marked positions, and report per-phase differences and tempo. This already gives you useful feedback.
6. **Train layer 2: the event detector.** Pre-train on GolfDB poses, fine-tune on your labeled swings, and aim for most events within 2 to 3 frames at 60 fps. Now step 5 runs automatically.
7. **Export to Core ML** and check the output matches PyTorch.
8. **Build the iPhone app:** live MediaPipe tracking, the event detector, DTW against the stored pro keypoints, and streaming to the laptop.
9. **Add layer 3 later:** once you have about 50 tagged swings per fault, train a Create ML Action Classifier or a PyTorch classifier for named faults.

## Sources

- [GolfDB repository and README](https://github.com/wmcnally/golfdb)
- [GolfDB paper (CVPR Workshops 2019)](https://arxiv.org/pdf/1903.06528)
- [MediaPipe Pose Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/index)
- [rtmlib on PyPI](https://pypi.org/project/rtmlib)
- [Apple Vision DetectHumanBodyPose3DRequest](https://developer.apple.com/documentation/vision/detecthumanbodypose3drequest.md)
- [Create ML: Creating an Action Classifier Model](https://developer.apple.com/documentation/createml/creating-an-action-classifier-model)
- [coremltools releases](https://github.com/apple/coremltools/releases) and [PyPI history](https://pypi.org/project/coremltools/)
- [PyTorch 2.14 release notes](https://pytorch.org/blog/pytorch-2-14-release/)
- [RunPod GPU pricing](https://www.runpod.io/gpu-cloud/pricing)
- [CVAT cloud pricing](https://cvat.ai/pricing/cloud)
- [YouTube Terms of Service](https://www.youtube.com/terms)
- [Dynamic Golf Swing Analysis Framework Based on Efficient Similarity Assessment](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12656346/)
