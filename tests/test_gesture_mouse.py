"""Tests for the gesture-mouse mapping and click/drag logic.

None of this needs a camera: the pointer maths and the button state machine are
plain functions over numbers, which is exactly why they live in their own
classes.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "p02_gesture_mouse"))

import gesture_mouse  # noqa: E402
from gesture_mouse import MARGIN_X, MARGIN_Y, Mouse, Region  # noqa: E402

FRAME_W, FRAME_H = 1280, 720
SCREEN_W, SCREEN_H = 1920, 1080


@pytest.fixture
def region():
    return Region(FRAME_W, FRAME_H, SCREEN_W, SCREEN_H)


def test_frame_centre_maps_to_screen_centre(region):
    x, y = region.to_screen((FRAME_W / 2, FRAME_H / 2))
    assert x == pytest.approx((SCREEN_W - 1) / 2)
    assert y == pytest.approx((SCREEN_H - 1) / 2)


def test_active_region_corners_span_the_whole_screen(region):
    assert region.to_screen((FRAME_W * MARGIN_X, FRAME_H * MARGIN_Y)) == (0.0, 0.0)
    far = region.to_screen((FRAME_W * (1 - MARGIN_X), FRAME_H * (1 - MARGIN_Y)))
    assert far == pytest.approx((SCREEN_W - 1, SCREEN_H - 1))


def test_outside_the_region_clamps_rather_than_overshooting(region):
    """Reaching past the box must pin the pointer to the edge, not fly off it."""
    assert region.to_screen((-500, -500)) == (0.0, 0.0)
    assert region.to_screen((FRAME_W + 500, FRAME_H + 500)) == pytest.approx(
        (SCREEN_W - 1, SCREEN_H - 1))


def test_region_is_smaller_than_the_frame(region):
    """The whole point is that a small hand movement crosses the screen."""
    assert region.x1 - region.x0 < FRAME_W
    assert region.y1 - region.y0 < FRAME_H


def test_dry_run_mouse_records_intent_without_acting():
    mouse = Mouse(live=False)
    mouse.press()
    assert mouse.pressed
    mouse.release(held=0.1)
    assert not mouse.pressed
    assert "click" in mouse.log[-1]
    assert "watch only" in mouse.log[-1]


def test_long_hold_is_a_drag_not_a_click():
    mouse = Mouse(live=False)
    mouse.press()
    mouse.release(held=1.5)
    assert "drag" in mouse.log[-1]


def test_release_without_press_is_a_no_op():
    mouse = Mouse(live=False)
    mouse.release(held=0.1)
    assert mouse.log == []


def test_press_is_idempotent():
    """Holding a pinch across frames must not stack up button presses."""
    mouse = Mouse(live=False)
    for _ in range(10):
        mouse.press()
    mouse.release(held=0.2)
    assert len(mouse.log) == 1


def test_disarming_releases_a_held_button():
    """Otherwise the button stays down after control is handed back."""
    mouse = Mouse(live=False)
    mouse.press()
    mouse.arm(False)
    assert not mouse.pressed


def test_opening_a_pinch_into_a_scroll_releases_the_button(monkeypatch):
    """Two fingers up right after a pinch must not leave the button held."""
    made = []

    class SpyMouse(Mouse):
        def __init__(self, live=False):
            super().__init__(live=False)
            made.append(self)

    class FakeHand:
        pts = np.full((21, 2), 300.0)
        palm_size = 100.0

        def __init__(self, middle_up, pinch):
            self.middle_up, self.gap = middle_up, pinch

        def fingers_up(self):
            return [False, True, self.middle_up, False, False]

        def pinch(self, tip):
            return self.gap if tip == gesture_mouse.INDEX_TIP else 1.0

    hands = iter([FakeHand(False, 0.1), FakeHand(True, 1.0)])

    class FakeTracker:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def process(self, frame): return [next(hands)]
        def draw(self, *args): pass

    monkeypatch.setattr(gesture_mouse, "Mouse", SpyMouse)
    monkeypatch.setattr(gesture_mouse, "HandTracker", FakeTracker)
    # main() disarms on exit, which would release the button and hide the bug.
    monkeypatch.setattr(SpyMouse, "arm", lambda self, live: None)
    # CI's headless OpenCV has no window functions.
    monkeypatch.setattr(gesture_mouse.cv2, "destroyAllWindows", lambda: None)
    gesture_mouse.main(["--camera", "-1", "--selftest", "2"])
    assert not made[0].pressed
    assert "click" in made[0].log[-1]


def test_log_stays_short():
    mouse = Mouse(live=False)
    for _ in range(20):
        mouse.press()
        mouse.release(held=0.1)
    assert len(mouse.log) <= 5


def test_screen_size_is_sane():
    mouse = Mouse(live=False)
    assert mouse.width > 0 and mouse.height > 0
