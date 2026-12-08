# Swing Lab

Turning into Fred Couples: a browser golf swing tracker that watches you through a camera, catches each swing, and gives instant slow-motion replays and tempo feedback. It is the first step toward an iPhone app that compares your swing with pros you want to emulate (Fred Couples, Justin Thomas and others).

**Live app:** https://sebande.github.io/swing-lab/ (once GitHub Pages is on, see below)

## What it does

- **Live body tracking.** Google's MediaPipe Pose Landmarker (33 body points) runs entirely in your browser. Nothing is uploaded anywhere.
- **Automatic swing detection** from hand height: address, takeaway, top and impact.
- **Slow-motion replay** of every swing, looping at 1×, ½×, ¼× or ⅒×, with frame-by-frame stepping and the hand path drawn on top.
- **Tempo** as a backswing to downswing ratio, compared with the 3:1 that many tour players land near. Optionally spoken aloud after each swing.
- **Swing metrics:** head movement, hip sway, spine angle, shoulder turn and lead-arm angle, with "what went right" and "what to work on" notes.
- **Session history** of every swing's numbers, kept in your browser's local storage. The last three swings keep their video for replay.
- **Analyze a video:** pick a recorded clip instead of using the live camera.

## How to run it

The camera only works from an `https://` address or from `localhost`, so pick one of these:

1. **GitHub Pages (easiest, works on your phone too).** Open https://sebande.github.io/swing-lab/ in Chrome or Safari.
2. **Locally on your Mac.** From this folder run:

   ```sh
   python3 -m http.server 8000
   ```

   then open http://localhost:8000 in Chrome.

Opening `index.html` straight from Finder (a `file://` address) also works, but then the pose model downloads from Google's CDN instead of the copy in `vendor/`.

Press **Start camera**, allow camera access, and stand back so your whole body, club and feet are in frame. The pose model (about 25 MB) loads the first time and is cached after that.

### Turning on GitHub Pages

1. Go to the repo's **Settings > Pages**.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
3. Pick branch **main** and folder **/ (root)**, then **Save**.
4. After a minute or two the site is live at https://sebande.github.io/swing-lab/.

The empty `.nojekyll` file tells Pages to serve the files as they are.

## Camera setup

- **Face-on:** camera at chest height, square to you, about 8 to 10 feet away, ball in the middle of the frame. Best for tempo, head movement and hip sway.
- **Down the line:** camera behind you on your target line, aimed at your hands, about 8 to 10 feet back. Best for posture and spine angle through impact.
- Set the **Camera** menu to match the view you are using, and set **Golfer** to right- or left-handed.
- **Light and clothes:** light in front of you, not behind. Fitted clothes help the tracker find your joints.
- **Frame rate matters:** timing is accurate to about one camera frame, so 60 fps beats 30.

### iPhone as the camera, laptop as the big screen (Continuity Camera)

On a Mac (macOS Ventura or later, iPhone on iOS 16 or later, both signed in to the same Apple ID with Wi-Fi and Bluetooth on):

1. Put the iPhone on a tripod, in landscape, pointed at where you swing.
2. Open the app on the Mac in Chrome or Safari and press **Start camera**.
3. Choose the iPhone from the camera list next to the Start button.

The iPhone becomes the camera and the laptop screen shows the live view and replays. Use **Fullscreen** for a bigger picture.

### Using the phone on its own

Open the Pages URL in Safari on the iPhone, press **Start camera**, and pick the back camera from the camera list. Everything runs on the phone.

## Controls

- **Analyze last swing** (or press the **A** key): swings are caught automatically, but if one is missed, press this within 5 seconds and the app analyzes the last few seconds of motion.
- **Debug** panel: shows a red line of your hand height over the last 4 seconds, with a grey line at shoulder height. A real swing shows a clear rise and drop. If swings are not being detected, open this to see whether the tracker sees your hands move.
- **Replay:** Space plays or pauses, the left and right arrow keys step one frame.
- **Mirror** flips the live view. **Speak tempo** reads the ratio aloud after each swing.

## Notes and limits

- Turn and arm angles come from the model's 3D estimate from a single camera, so treat them as rough.
- Slow-motion clips recorded on the phone play back slowed, so their timing reads long. Use regular-speed video for **Analyze a video**.

## Files

```
index.html                     the whole app (HTML, CSS and JavaScript in one file)
vendor/vision_bundle.js        MediaPipe Tasks Vision 1.2.3
vendor/wasm/                   MediaPipe WebAssembly runtime
vendor/pose_landmarker_full.b64.txt  Pose Landmarker (full) model, base64-encoded
docs/training-toolkit.md       plan for training models on pro swings and moving to an iPhone app
```

The app loads MediaPipe and the model from `vendor/` when served over http or https, and falls back to the jsDelivr and Google CDNs otherwise.

## What's next

See [docs/training-toolkit.md](docs/training-toolkit.md) for the plan: build pro swing references from pose data, compare swings phase by phase with dynamic time warping, train a small swing-position detector, and move it all to an iPhone app with Core ML.
