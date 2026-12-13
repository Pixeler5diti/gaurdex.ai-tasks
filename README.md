# Conveyor belt monitor (Task 1)

Gives a plant manager three live numbers from one camera:

1. **How many objects have passed**
2. **The speed of each object**
3. **The speed of the belt itself**

Classical computer vision only: no trained model, no GPU. It runs at about 60 FPS on a laptop CPU, so it suits an edge device.

**Demo video:** [annotated.mp4](annotated.mp4) (the system running on my footage, with the live overlay)

## Files

| File | What it is |
|---|---|
| `belt_monitor.py` | The whole system (one script) |
| `annotated.mp4` | The script running on my video, with the live overlay |
| `belt3_output_log.txt` | Terminal output of that run |
| `make_test_video.py` | Optional: makes a synthetic belt video with a known answer, for testing |

## Setup

Python 3.9+ and two libraries:

```
python3 -m venv venv
source venv/bin/activate
pip install opencv-python numpy
```

## Run

```
python belt_monitor.py --video 1000005839.mp4 --out annotated.mp4 --blob --roi 0.12,0.9 --line 0.92 --open 15 --show
```

`--show` opens a live window (press `q` to quit). Use `--video 0` for a live webcam.

| Option | Meaning |
|---|---|
| `--video` | Video file, or `0` for a webcam |
| `--out` | Annotated output video |
| `--roi y0,y1` | Band of the frame (fractions of height) that holds the belt |
| `--blob` | Top-down footage: detect objects as blobs. Without it, `--roi` uses a side-view mode |
| `--line` | Counting line position, as a fraction of the frame along the belt direction |
| `--axis x\|y` | Direction the belt moves in the image (default `x`) |
| `--open` | Blob mode: size (px) of the filter that removes thin belt stripes |
| `--stab` | Use the top fraction of the frame (static scene) to cancel camera shake |
| `--px_per_cm` | Calibration, to show cm/s instead of px/s |
| `--stop_thr` | Belt speed (px/s) below which the belt counts as stopped |

## How it works

1. **Detect.** The belt colour is measured every frame (median colour), and pixels that differ from it are objects. Brightness counts little, so soft shadows and lighting changes matter less.
2. **Separate touching objects.** A blob is split where two objects pinch together (distance transform). A long object such as a banana stays in one piece. A grey metal object touching a coloured one is split by colour, since metal has almost no colour.
3. **Track.** Each object gets an ID, using constant-velocity prediction and nearest matching.
4. **Count.** An object is counted once, when it crosses the counting line. A stopped or jittering belt cannot cause a recount.
5. **Object speed.** From the tracked movement over about a quarter of a second.
6. **Belt speed.** From the motion of the belt surface itself (phase correlation, with objects masked out). If the belt has no texture, it falls back to the median object speed. It shows `STOPPED` when the speed drops below the threshold.
7. **Distinct objects seen.** A second figure: track IDs that are really the same object (pieces of one object, or a brief loss) are merged, then counted.

The overlay shows `Passed line`, `Seen`, `Belt` speed and FPS, plus an ID and speed on every object.

## Result on my video (`1000005839.mp4`)

```
track IDs created: 18  ->  distinct objects seen (duplicates merged): 9
FINAL COUNT: 9
belt: stopped 16% of the time; while moving median 41.4 px/s, max 162.7 px/s
```

The video has 9 objects (2 oranges, banana, candle, steel bottle, ketchup packet, mustard bottle, Kurkure packet, noodle pack). The system found all 9 and counted all 9 crossing the line. The belt was pulled by hand, so its speed changes and it stops, which the belt number follows live.

## Limitations

- **Tuned on one clip.** The counting line, `--open` value and grey-metal rule were set on my video. Other footage may need `--line`, `--roi` or `--open` adjusted.
- **Touching objects with no shape pinch and similar colours** (for example two coloured packs side by side) can still merge into one blob. The grey-metal rule only helps for metal-looking objects.
- **The "Seen" figure is an estimate.** It can briefly overshoot while the video plays and is reliable at the end of the run.
- **Strong overlap** (objects covering each other by half or more) is not separated. On my synthetic test video, which has such a pair, the count is 11 of 12.
- **Speeds are in px/s** unless `--px_per_cm` is given.
- **Belt speed** needs a textured belt. On a plain belt it uses the objects' speed instead.
- A side-view clip I tried earlier (a black cloth, handheld camera) works with the side-view mode but counts less reliably.
