"""Unit tests for the gesture logic using synthetic hand landmarks (no camera needed)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from controller import GestureController, classify, finger_states  # noqa: E402

# knuckle x-positions for index..pinky, palm upright, wrist at the bottom
KNUCKLE_X = {"index": -0.06, "middle": -0.02, "ring": 0.02, "pinky": 0.06}
BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def hand(up=(), thumb=False, pinch=False, at=(0.5, 0.6), scale=1.0):
    """Build 21 landmarks. `up` lists extended fingers; folded fingers curl back toward the palm."""
    lm = np.zeros((21, 2))
    lm[0] = (0, 0.2)                                       # wrist (y grows downward)
    for f, b in BASE.items():
        x = KNUCKLE_X[f]
        lm[b] = (x, 0.0)                                   # MCP
        if f in up:
            lm[b + 1:b + 4] = [(x, -0.06), (x, -0.10), (x, -0.14)]
        else:
            lm[b + 1:b + 4] = [(x, -0.04), (x, 0.0), (x, 0.03)]
    if thumb:
        lm[1:5] = [(-0.08, 0.15), (-0.12, 0.10), (-0.15, 0.06), (-0.19, 0.02)]
    else:
        lm[1:5] = [(-0.07, 0.15), (-0.08, 0.10), (-0.06, 0.07), (-0.03, 0.06)]
    if pinch:
        lm[4] = lm[8] + (0.005, 0.005)                     # thumb tip touching index tip
    return lm * scale + np.asarray(at)


@pytest.mark.parametrize("up,mode", [
    (("index",), "MOUSE"),
    (("index", "middle"), "SCROLL"),
    (("index", "middle", "ring"), "VOLUME"),
    ((), "PAUSED"),
    (("pinky",), "PAUSED"),
])
def test_classify(up, mode):
    assert classify(hand(up)) == mode


def test_open_palm_is_slides():
    assert classify(hand(("index", "middle", "ring", "pinky"), thumb=True)) == "SLIDES"


def test_finger_states_rotation_invariant():
    lm = hand(("index", "middle"))
    c = lm.mean(axis=0)
    rot = np.array([[0, -1], [1, 0]])                      # rotate hand 90 degrees
    f = finger_states((lm - c) @ rot.T + c)
    assert f["index"] and f["middle"] and not f["ring"] and not f["pinky"]


def run(ctrl, frames, t0=0.0, dt=1 / 30):
    out = []
    for i, lm in enumerate(frames):
        out.append(ctrl.update(lm, t0 + i * dt))
    return out


def test_mode_needs_consistent_frames():
    c = GestureController(mode_frames=3)
    modes = [m for m, _ in run(c, [hand(("index",))] * 3)]
    assert modes == ["PAUSED", "PAUSED", "MOUSE"]


def test_mouse_moves_and_clicks_once_per_pinch():
    c = GestureController()
    res = run(c, [hand(("index",))] * 4 + [hand(("index",), pinch=True)] * 4 + [hand(("index",))] * 4)
    actions = [a for _, acts in res for a in acts]
    assert any(a[0] == "move" for a in actions)
    assert sum(a[0] == "click" for a in actions) == 1


def test_scroll_direction_follows_hand():
    c = GestureController()
    frames = [hand(("index", "middle"), at=(0.5, 0.7 - 0.02 * i)) for i in range(10)]   # hand rising
    amounts = [a[1] for _, acts in run(c, frames) for a in acts if a[0] == "scroll"]
    assert amounts and all(v > 0 for v in amounts)


def test_volume_steps():
    c = GestureController(volume_step=0.04)
    frames = [hand(("index", "middle", "ring"), at=(0.5, 0.7))] * 4 + \
             [hand(("index", "middle", "ring"), at=(0.5, 0.7 + 0.03 * i)) for i in range(1, 6)]  # hand drops 0.15
    vols = [a[1] for _, acts in run(c, frames) for a in acts if a[0] == "volume"]
    assert vols == ["down"] * 3


@pytest.mark.parametrize("direction,key", [(1, "right"), (-1, "left")])
def test_swipe_fires_one_slide_change(direction, key):
    c = GestureController()
    palm = ("index", "middle", "ring", "pinky")
    frames = [hand(palm, thumb=True, at=(0.5, 0.6))] * 4 + \
             [hand(palm, thumb=True, at=(0.5 + direction * 0.05 * i, 0.6)) for i in range(1, 8)]
    keys = [a[1] for _, acts in run(c, frames) for a in acts if a[0] == "key"]
    assert keys == [key]


def test_fist_and_no_hand_do_nothing():
    c = GestureController()
    res = run(c, [hand(("index",))] * 5 + [hand(())] * 5 + [None] * 5)
    assert res[-1] == ("PAUSED", [])
    assert all(acts == [] for _, acts in res[8:])


def test_no_click_when_switching_from_mouse_to_fist():
    """Regression: during the mode-switch frames a fist's tucked thumb looked like a pinch."""
    c = GestureController()
    fist_with_thumb_on_index = hand((), pinch=True)
    res = run(c, [hand(("index",))] * 6 + [fist_with_thumb_on_index] * 6)
    assert not any(a[0] == "click" for _, acts in res for a in acts)


def test_no_scroll_spike_when_switching_to_palm():
    """Regression: the open palm's different centre was read as a huge scroll before the mode switched."""
    c = GestureController()
    two = [hand(("index", "middle"), at=(0.5, 0.6))] * 6
    palm = [hand(("index", "middle", "ring", "pinky"), thumb=True, at=(0.3, 0.3))] * 6
    scrolls = [a[1] for _, acts in run(c, two + palm) for a in acts if a[0] == "scroll"]
    assert scrolls == []
