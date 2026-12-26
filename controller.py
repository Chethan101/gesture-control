"""Gesture -> laptop action logic. Pure Python/NumPy: no camera, no OS calls, so it is unit-testable.

Input each frame: 21 hand landmarks (MediaPipe order) in normalised [0, 1] image coords, or None.
Output each frame: the current mode and a list of actions for the executor to perform.

Gesture grammar (finger pattern decides the mode):
    index only            -> MOUSE   : cursor follows index fingertip; pinch thumb+index = left click
    index + middle        -> SCROLL  : move hand up/down to scroll
    index + middle + ring -> VOLUME  : move hand up/down to change volume
    open palm (4 fingers) -> SLIDES  : swipe left/right = previous/next slide (arrow keys)
    fist / anything else  -> PAUSED  : nothing happens (safety: make a fist to stop)
"""
from collections import deque

import numpy as np

WRIST, THUMB_IP, THUMB_TIP, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 3, 4, 5, 9, 17
TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
PIPS = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}

MODES = {  # (index, middle, ring) extended, pinky folded
    (True, False, False): "MOUSE",
    (True, True, False): "SCROLL",
    (True, True, True): "VOLUME",
}


def _d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def finger_states(lm):
    """Which fingers are extended: (index, middle, ring, pinky) plus thumb.

    A finger counts as extended when its tip is clearly farther from the wrist than its middle
    joint, which works at any hand rotation. The thumb is extended when its tip is farther from
    the pinky knuckle than its own IP joint is.
    """
    fingers = {f: _d(lm[TIPS[f]], lm[WRIST]) > 1.1 * _d(lm[PIPS[f]], lm[WRIST]) for f in TIPS}
    fingers["thumb"] = _d(lm[THUMB_TIP], lm[PINKY_MCP]) > 1.15 * _d(lm[THUMB_IP], lm[PINKY_MCP])
    return fingers


def classify(lm):
    f = finger_states(lm)
    if all(f[k] for k in TIPS):          # four fingers up = open palm (thumb is unreliable to detect)
        return "SLIDES"
    if f["pinky"]:
        return "PAUSED"
    # thumb is ignored for the other modes: people hold it differently and it is used for pinching
    return MODES.get((f["index"], f["middle"], f["ring"]), "PAUSED")


class GestureController:
    def __init__(self, smoothing=0.35, active_box=(0.15, 0.15, 0.85, 0.75), pinch_ratio=0.32,
                 swipe_dist=0.22, swipe_window=0.4, cooldown=0.8, scroll_gain=1500, volume_step=0.04,
                 mode_frames=3, max_jump=0.04):
        self.smoothing, self.box, self.pinch_ratio = smoothing, active_box, pinch_ratio
        self.swipe_dist, self.swipe_window, self.cooldown = swipe_dist, swipe_window, cooldown
        self.scroll_gain, self.volume_step, self.mode_frames = scroll_gain, volume_step, mode_frames
        self.max_jump = max_jump
        self.mode, self._candidate, self._candidate_n = "PAUSED", None, 0
        self._cursor = None
        self._pinched = False
        self._last_y = None
        self._vol_anchor = None
        self._trail = deque()          # (t, x) palm positions for swipe detection
        self._last_fire = -1e9

    def _set_mode(self, m):
        """Require a few consistent frames before switching mode, so one bad frame can't fire actions."""
        if m == self._candidate:
            self._candidate_n += 1
        else:
            self._candidate, self._candidate_n = m, 1
        if self._candidate_n >= self.mode_frames and m != self.mode:
            self.mode = m
            self._last_y = self._vol_anchor = self._cursor = None
            self._trail.clear()
            self._pinched = False

    def update(self, lm, t):
        """lm: (21, 2) array in [0, 1] (mirrored, as the user sees it) or None. t: seconds."""
        if lm is None:
            self._set_mode("PAUSED")
            return self.mode, []
        lm = np.asarray(lm, dtype=float)[:, :2]
        gesture = classify(lm)
        self._set_mode(gesture)
        if gesture != self.mode:
            # hand is mid-change between gestures: do nothing, and forget motion history so the
            # next real frame doesn't see a huge jump (this caused false clicks / scroll spikes)
            self._last_y = None
            self._pinched = True
            return self.mode, []
        palm = lm[[WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP]].mean(axis=0)
        hand_size = _d(lm[WRIST], lm[MIDDLE_MCP]) or 1e-6
        actions = []

        if self.mode == "MOUSE":
            x0, y0, x1, y1 = self.box
            tip = lm[TIPS["index"]]
            target = np.clip([(tip[0] - x0) / (x1 - x0), (tip[1] - y0) / (y1 - y0)], 0, 1)
            self._cursor = target if self._cursor is None else \
                self.smoothing * target + (1 - self.smoothing) * self._cursor
            actions.append(("move", float(self._cursor[0]), float(self._cursor[1])))
            pinched = _d(lm[THUMB_TIP], lm[TIPS["index"]]) / hand_size < self.pinch_ratio
            if pinched and not self._pinched and t - self._last_fire > self.cooldown / 2:
                actions.append(("click",))
                self._last_fire = t
            self._pinched = pinched

        elif self.mode == "SCROLL":
            y = palm[1]
            if self._last_y is not None and abs(self._last_y - y) < self.max_jump:   # skip tracking glitches
                amount = int(round((self._last_y - y) * self.scroll_gain))   # hand up -> scroll up
                if amount:
                    actions.append(("scroll", amount))
            self._last_y = y

        elif self.mode == "VOLUME":
            y = palm[1]
            if self._vol_anchor is None:
                self._vol_anchor = y
            while self._vol_anchor - y > self.volume_step:      # hand moved up one step
                actions.append(("volume", "up")); self._vol_anchor -= self.volume_step
            while y - self._vol_anchor > self.volume_step:
                actions.append(("volume", "down")); self._vol_anchor += self.volume_step

        elif self.mode == "SLIDES":
            self._trail.append((t, palm[0]))
            while self._trail and t - self._trail[0][0] > self.swipe_window:
                self._trail.popleft()
            dx = self._trail[-1][1] - self._trail[0][1]
            if abs(dx) > self.swipe_dist and t - self._last_fire > self.cooldown:
                actions.append(("key", "right" if dx > 0 else "left"))
                self._last_fire = t
                self._trail.clear()

        return self.mode, actions
