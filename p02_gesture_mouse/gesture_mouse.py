"""Project 2 -- Gesture Mouse.

Drive the real mouse pointer with your index finger. It starts watch-only:
press Space in its window to take control, and lower your hand to let go.

    python p02_gesture_mouse/gesture_mouse.py          # safe: shows intent only
    python p02_gesture_mouse/gesture_mouse.py --live   # actually moves the mouse

Hand vocabulary:

    index up ................. move the pointer
    pinch thumb + index ...... press and hold the left button
                               (quick pinch = click, hold and move = drag)
    pinch thumb + middle ..... right click
    index + middle up ........ scroll: raise or lower both fingers
    open palm ................ park -- releases everything, pointer stays put

Two things make this usable rather than a demo. The pointer is driven by a One
Euro filter, which smooths hard when your hand is still and barely at all when
it moves fast, so the pointer neither jitters nor lags. And the middle
rectangle of the camera view maps to the whole screen, so a small hand movement
crosses the display and you never have to reach the edge of frame.

Keys:  q / ESC quit  |  space take control or let go  |  d debug overlay

Keys only work while the app's window is in front. If you have clicked into
another program, lower your hand to stop, then click the app's window.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.camera import CameraStream  # noqa: E402
from common.filters import OneEuro, Schmitt  # noqa: E402
from common.hands import INDEX_TIP, MIDDLE_TIP, HandTracker  # noqa: E402
from common.hud import (AMBER, BLUE, FpsMeter, GREEN, GREY, RED, WHITE, lines, panel, save_shot,  # noqa: E402
                        status_bar, text)

# Fraction of the frame trimmed off each side to form the active region.
MARGIN_X, MARGIN_Y = 0.22, 0.16

# Pinch thresholds in palm-widths: closes below `low`, opens above `high`.
PINCH_ON, PINCH_OFF = 0.30, 0.42

CLICK_MAX_SECONDS = 0.4    # a press shorter than this reads as a click
SETTLE_SECONDS = 0.12      # freeze the pointer briefly after a press
SCROLL_DEADZONE = 0.35     # palm-widths of travel before scrolling starts
SCROLL_GAIN = 14.0         # scroll notches per palm-width beyond the dead zone

MOVE, SCROLL, PARKED, IDLE = "move", "scroll", "parked", "idle"


class Mouse:
    """Mouse actions, with a disarmed mode that only records what it would do.

    Disarmed is the default: a pointer that runs away before the gestures are
    tuned is hard to recover from, since you need the mouse to fix it.
    """

    def __init__(self, live: bool = False):
        import pyautogui

        pyautogui.FAILSAFE = False   # a corner-hit failsafe would fire constantly
        pyautogui.PAUSE = 0          # the default 0.1s per call would halve our FPS
        self._gui = pyautogui
        self.width, self.height = pyautogui.size()
        self.live = live
        self.pressed = False
        self.log: list[str] = []

    def _note(self, msg: str) -> None:
        suffix = "" if self.live else "  (watch only)"
        self.log.append(f"{time.strftime('%H:%M:%S')}  {msg}{suffix}")
        del self.log[:-5]

    def arm(self, live: bool) -> None:
        if self.pressed and not live:
            self.release()
        self.live = live

    def move_to(self, x: float, y: float) -> None:
        x = float(np.clip(x, 0, self.width - 1))
        y = float(np.clip(y, 0, self.height - 1))
        if self.live:
            self._gui.moveTo(x, y, _pause=False)

    def press(self) -> None:
        if self.pressed:
            return
        self.pressed = True
        if self.live:
            self._gui.mouseDown()

    def release(self, held: float = 0.0) -> None:
        if not self.pressed:
            return
        self.pressed = False
        if self.live:
            self._gui.mouseUp()
        self._note("click" if held < CLICK_MAX_SECONDS else f"drag {held:.1f}s")

    def right_click(self) -> None:
        if self.live:
            self._gui.rightClick()
        self._note("right click")

    def scroll(self, notches: int) -> None:
        if notches and self.live:
            self._gui.scroll(notches)


class Region:
    """Maps the active rectangle inside the frame onto the whole screen."""

    def __init__(self, frame_w: int, frame_h: int, screen_w: int, screen_h: int):
        self.x0 = frame_w * MARGIN_X
        self.y0 = frame_h * MARGIN_Y
        self.x1 = frame_w * (1 - MARGIN_X)
        self.y1 = frame_h * (1 - MARGIN_Y)
        self.screen_w = screen_w
        self.screen_h = screen_h

    def to_screen(self, pt) -> tuple[float, float]:
        u = (pt[0] - self.x0) / max(1e-6, self.x1 - self.x0)
        v = (pt[1] - self.y0) / max(1e-6, self.y1 - self.y0)
        return (float(np.clip(u, 0, 1)) * (self.screen_w - 1),
                float(np.clip(v, 0, 1)) * (self.screen_h - 1))

    def draw(self, frame, color=GREY) -> None:
        cv2.rectangle(frame, (int(self.x0), int(self.y0)),
                      (int(self.x1), int(self.y1)), color, 1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Control the mouse with hand gestures")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--live", action="store_true", help="actually move the mouse")
    ap.add_argument("--smoothing", type=float, default=1.4, metavar="CUTOFF",
                    help="One Euro min cutoff; lower is smoother, higher is snappier")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selftest", type=int, default=0, metavar="N",
                    help="render N frames headlessly and exit")
    ap.add_argument("--shot", metavar="PATH",
                    help="save one composed frame, overlay included, to PATH and exit")
    args = ap.parse_args(argv)
    # --shot reuses the selftest path, which builds exactly the frame imshow
    # would receive; 30 frames lets meters and state text settle first.
    if args.shot:
        args.selftest = args.selftest or 30
        if "camera" in vars(args):
            args.camera = -1     # synthetic backdrop: no webcam, nobody's room
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    mouse = Mouse(live=args.live)
    debug = args.debug
    fps_meter = FpsMeter()

    smooth_x = OneEuro(min_cutoff=args.smoothing, beta=0.02)
    smooth_y = OneEuro(min_cutoff=args.smoothing, beta=0.02)
    left = Schmitt(PINCH_ON, PINCH_OFF)
    right = Schmitt(PINCH_ON, PINCH_OFF)

    press_started = 0.0
    scroll_anchor = None
    scroll_carry = 0.0
    mode = IDLE
    region = None

    help_text = [
        "index up ......... move",
        "thumb+index ...... click, drag",
        "thumb+middle ..... right click",
        "index+middle ..... scroll",
        "open palm ........ pause",
    ]

    with CameraStream(args.camera, args.width, args.height) as cam, \
            HandTracker(max_hands=1) as tracker:
        window = "Gesture Mouse"
        if not args.selftest:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1120, 630)

        rendered = 0
        while True:
            frame = cam.read()
            if frame is None:
                continue
            h, w = frame.shape[:2]
            if region is None:
                region = Region(w, h, mouse.width, mouse.height)

            fps = fps_meter.tick()
            hands = tracker.process(frame)
            hand = hands[0] if hands else None

            if hand is None:
                # No hand means no control at all -- this is the escape hatch.
                mouse.release(time.time() - press_started)
                left.reset()
                right.reset()
                smooth_x.reset()
                smooth_y.reset()
                scroll_anchor = None
                mode = IDLE
            else:
                fingers = hand.fingers_up()
                index_up, middle_up = fingers[1], fingers[2]
                parked = all(fingers)

                left_pinch = left(hand.pinch(INDEX_TIP))
                right(hand.pinch(MIDDLE_TIP))

                if parked:
                    mouse.release(time.time() - press_started)
                    scroll_anchor = None
                    mode = PARKED
                elif index_up and middle_up and not left_pinch:
                    mode = SCROLL
                    # Opening a pinch can land straight here; without this the
                    # button would stay held down.
                    mouse.release(time.time() - press_started)
                    tip = (hand.pts[INDEX_TIP] + hand.pts[MIDDLE_TIP]) / 2
                    if scroll_anchor is None:
                        scroll_anchor = float(tip[1])
                        scroll_carry = 0.0
                    travel = (scroll_anchor - tip[1]) / hand.palm_size
                    if abs(travel) > SCROLL_DEADZONE:
                        excess = travel - np.sign(travel) * SCROLL_DEADZONE
                        scroll_carry += excess * SCROLL_GAIN / max(fps, 1.0)
                        notches = int(scroll_carry)
                        if notches:
                            mouse.scroll(notches)
                            scroll_carry -= notches
                else:
                    mode = MOVE
                    scroll_anchor = None

                    if right.rose:
                        mouse.right_click()
                    if left.rose:
                        press_started = time.time()
                        mouse.press()
                    if left.fell:
                        mouse.release(time.time() - press_started)

                    # Let the hand settle after a press, so a click does not
                    # drag the pointer a few pixels as the fingers close.
                    settling = (mouse.pressed
                                and time.time() - press_started < SETTLE_SECONDS)
                    if index_up and not settling:
                        sx, sy = region.to_screen(hand.pts[INDEX_TIP])
                        mouse.move_to(smooth_x(sx, fps), smooth_y(sy, fps))

                tracker.draw(frame, hand, GREEN if mode == MOVE else AMBER)

            region.draw(frame, GREEN if mode == MOVE else GREY)

            panel(frame, 0, 0, w, 54, alpha=0.45)
            armed = mouse.live
            text(frame, mode.upper(), (16, 36), 0.9, GREEN if armed else GREY, 2)
            text(frame, "LIVE - lower your hand to stop" if armed
                 else "WATCH ONLY - press space to take control",
                 (200, 36), 0.7, RED if armed else AMBER)
            if mouse.pressed:
                text(frame, "BUTTON DOWN", (w - 220, 36), 0.7, BLUE)

            if hand is None:
                for i, (s, sc) in enumerate((
                        ("raise a hand and point one finger up", 0.9),
                        ("the box is your whole screen", 0.6))):
                    tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)[0][0]
                    text(frame, s, ((w - tw) // 2, h // 2 + i * 36), sc, WHITE)

            if mode == SCROLL and scroll_anchor is not None:
                cv2.line(frame, (int(w * 0.5), int(scroll_anchor)),
                         (int(w * 0.5) + 40, int(scroll_anchor)), AMBER, 2)

            if debug and hand is not None:
                lines(frame, [
                    f"pinch index  {hand.pinch(INDEX_TIP):.2f}",
                    f"pinch middle {hand.pinch(MIDDLE_TIP):.2f}",
                    f"palm px      {hand.palm_size:.0f}",
                ], x=16, y=h - 150, scale=0.5, line_h=20, color=GREY)

            lines(frame, help_text, x=w - 265, y=90, scale=0.6, line_h=26)
            if mouse.log:
                lines(frame, mouse.log, x=16, y=h - 60 - 20 * len(mouse.log),
                      scale=0.5, line_h=20, color=GREY)
            status_bar(frame, fps,
                       f"space {'let go' if armed else 'take control'}   d debug")

            rendered += 1
            if args.selftest:
                if rendered >= args.selftest:
                    print(f"selftest ok: {rendered} frames, {fps:.1f} FPS, "
                          f"screen {mouse.width}x{mouse.height}, mode={mode}")
                    if args.shot:
                        save_shot(args.shot, frame)
                    break
                continue

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                mouse.arm(not mouse.live)
            if key == ord("d"):
                debug = not debug
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    mouse.arm(False)
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
