# Gesture Mouse

Drive the real mouse pointer with your index finger. It starts watch-only:
press Space in its window to take control, and lower your hand to let go.

## Try it — no coding needed (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/).
   During install, tick **"Add python.exe to PATH"**.
2. On this page, click **Code → Download ZIP**, then unzip it.
3. Double-click **`Start.bat`**. The first run sets everything up (a few
   minutes, once); after that it opens straight away.

You need a webcam. Everything runs on your computer — nothing is uploaded.

## Setup for developers (any OS)

```
git clone https://github.com/MarianudayA/gesture-mouse.git
cd gesture-mouse
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py hand_landmarker.task
python p02_gesture_mouse/gesture_mouse.py
```

Tests: `pip install pytest && pytest -q`

## About

    python p02_gesture_mouse/gesture_mouse.py          # safe: shows intent only
    python p02_gesture_mouse/gesture_mouse.py --live   # actually moves the mouse

Hand vocabulary:

    index up ................. move the pointer
    pinch thumb + index ...... press and hold the left button
                               (quick pinch = click, hold and move = drag)
    pinch thumb + middle ..... right click
    index + middle up ........ scroll: raise or lower both fingers
    open palm ................ park — releases everything, pointer stays put

Two things make this usable rather than a demo. The pointer is driven by a One
Euro filter, which smooths hard when your hand is still and barely at all when
it moves fast, so the pointer neither jitters nor lags. And the middle
rectangle of the camera view maps to the whole screen, so a small hand movement
crosses the display and you never have to reach the edge of frame.

Keys:  q / ESC quit  |  space take control or let go  |  d debug overlay

Keys only work while the app's window is in front. If you have clicked into
another program, lower your hand to stop, then click the app's window.

## The interface

<img src="p02_gesture_mouse/output/ui.png" width="640" alt="Project 2 — Gesture Mouse on screen">

Captured with `--shot`, which renders the real display over a
synthetic backdrop — no camera, and nobody's room in the frame.
Point it at a live session with `--camera 0 --shot mine.png`.

## Run

```
python p02_gesture_mouse/gesture_mouse.py
```

<details><summary>Options</summary>

```
usage: gesture_mouse.py [-h] [--camera CAMERA] [--width WIDTH]
                        [--height HEIGHT] [--live] [--smoothing CUTOFF]
                        [--debug] [--selftest N] [--shot PATH]

Control the mouse with hand gestures

options:
  -h, --help          show this help message and exit
  --camera CAMERA
  --width WIDTH
  --height HEIGHT
  --live              actually move the mouse
  --smoothing CUTOFF  One Euro min cutoff; lower is smoother, higher is
                      snappier
  --debug
  --selftest N        render N frames headlessly and exit
  --shot PATH         save one composed frame, overlay included, to PATH and
                      exit
```

</details>

## Files

| File | Role |
| --- | --- |
| `gesture_mouse.py` | Project 2 — Gesture Mouse |

## License

MIT — see [LICENSE](LICENSE).
