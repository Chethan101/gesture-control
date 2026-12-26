"""Touch-free laptop control with hand gestures from the webcam.

  python app.py               # live: controls your mouse, scrolling, volume and slides
  python app.py --dry-run     # live camera, but only shows/prints actions (safe for rehearsal)
  python app.py --source clip.mp4 --dry-run --no-display --output out.mp4

Hand detection and 21-point hand landmarks: OpenCV Zoo MediaPipe palm + handpose models
(https://github.com/opencv/opencv_zoo, Apache 2.0). Gesture logic: controller.py.
"""
import argparse
import os
import sys
import time

import cv2 as cv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "models"))
from mp_handpose import MPHandPose  # noqa: E402
from mp_palmdet import MPPalmDet  # noqa: E402

from controller import GestureController  # noqa: E402

MODE_COLOURS = {"MOUSE": (255, 160, 40), "SCROLL": (60, 200, 255), "VOLUME": (200, 90, 255),
                "SLIDES": (80, 220, 120), "PAUSED": (140, 140, 140)}
LEGEND = [("MOUSE", "1 finger: move, pinch = click"), ("SCROLL", "2 fingers: move up/down"),
          ("VOLUME", "3 fingers: move up/down"), ("SLIDES", "open palm: swipe left/right"),
          ("PAUSED", "fist: pause (safety)")]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


class Executor:
    """Turns controller actions into real mouse / keyboard events (or just logs them in dry-run)."""

    def __init__(self, dry_run):
        self.dry_run = dry_run
        if not dry_run:
            import pyautogui                      # imported lazily: needs a desktop session
            pyautogui.PAUSE = 0
            pyautogui.FAILSAFE = True             # slam the real mouse into a screen corner to abort
            self.gui = pyautogui
            self.w, self.h = pyautogui.size()

    def run(self, action):
        kind = action[0]
        if kind == "move":
            if not self.dry_run:                  # stay 5 px off the edges so we never trip FAILSAFE
                x = min(max(action[1] * self.w, 5), self.w - 5)
                y = min(max(action[2] * self.h, 5), self.h - 5)
                self.gui.moveTo(x, y, _pause=False)
            return None                           # too frequent to be worth showing
        if kind == "click":
            text = "left click"
            if not self.dry_run: self.gui.click()
        elif kind == "scroll":
            text = f"scroll {'up' if action[1] > 0 else 'down'} {abs(action[1])}"
            if not self.dry_run: self.gui.scroll(action[1])
        elif kind == "volume":
            text = f"volume {action[1]}"
            if not self.dry_run: self.gui.press("volumeup" if action[1] == "up" else "volumedown")
        elif kind == "key":
            text = "next slide" if action[1] == "right" else "previous slide"
            if not self.dry_run: self.gui.press(action[1])
        else:
            return None
        return text


def draw_hud(frame, mode, landmarks, last_action, fps, dry_run):
    h, w = frame.shape[:2]
    col = MODE_COLOURS[mode]
    if landmarks is not None:
        pts = landmarks.astype(int)
        for a, b in BONES:
            cv.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 2)
        for p in pts:
            cv.circle(frame, tuple(p), 4, col, -1)
    cv.rectangle(frame, (0, 0), (w, 40), (20, 20, 20), -1)
    cv.putText(frame, mode, (12, 29), cv.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    if last_action:
        cv.putText(frame, "-> " + last_action, (170, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    tag = f"{fps:4.0f} fps" + ("  DRY RUN" if dry_run else "")
    cv.putText(frame, tag, (w - 190, 27), cv.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    y0 = h - 22 * len(LEGEND) - 10                # legend, current mode highlighted
    overlay = frame.copy()
    cv.rectangle(overlay, (0, y0 - 18), (330, h), (20, 20, 20), -1)
    cv.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    for i, (m, txt) in enumerate(LEGEND):
        c = MODE_COLOURS[m] if m == mode else (170, 170, 170)
        cv.putText(frame, txt, (10, y0 + 22 * i), cv.FONT_HERSHEY_SIMPLEX, 0.5, c, 2 if m == mode else 1)
    return frame


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or video file")
    ap.add_argument("--dry-run", action="store_true", help="don't control the laptop, just show actions")
    ap.add_argument("--mirror", choices=["auto", "on", "off"], default="auto", help="flip image (auto: on for webcam)")
    ap.add_argument("--scroll-gain", type=float, default=1500, help="raise if scrolling feels slow")
    ap.add_argument("--output", help="save annotated video")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args(argv)

    palm_det = MPPalmDet(os.path.join(HERE, "models", "palm_detection_mediapipe_2023feb.onnx"),
                         nmsThreshold=0.3, scoreThreshold=0.6)
    pose_det = MPHandPose(os.path.join(HERE, "models", "handpose_estimation_mediapipe_2023feb.onnx"),
                          confThreshold=0.8)
    ctrl = GestureController(scroll_gain=a.scroll_gain)
    ex = Executor(a.dry_run)

    is_cam = a.source.isdigit()
    mirror = a.mirror == "on" or (a.mirror == "auto" and is_cam)
    cap = cv.VideoCapture(int(a.source) if is_cam else a.source)
    if not cap.isOpened():
        sys.exit(f"Cannot open {a.source!r}. For a webcam, check camera permission or try --source 1.")
    if is_cam:
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)

    writer, n, last_action, last_action_t, fps, t_prev = None, 0, "", 0.0, 0.0, time.time()
    log = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mirror:
            frame = cv.flip(frame, 1)
        h, w = frame.shape[:2]
        t = time.time() if is_cam else n / (cap.get(cv.CAP_PROP_FPS) or 30)   # video: use its own clock

        best = None                               # most confident hand only
        for palm in palm_det.infer(frame):
            hp = pose_det.infer(frame, palm)
            if hp is not None and (best is None or hp[-1] > best[-1]):
                best = hp
        pts = best[4:67].reshape(21, 3)[:, :2] if best is not None else None
        mode, actions = ctrl.update(pts / [w, h] if pts is not None else None, t)

        for act in actions:
            text = ex.run(act)
            if text:
                last_action, last_action_t = text, time.time()
                log.append((round(t, 2), mode, text))
                print(f"[{t:6.2f}s] {mode:7s} {text}")
        if time.time() - last_action_t > 1.5:
            last_action = ""

        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6); t_prev = now
        out = draw_hud(frame, mode, pts, last_action, fps, a.dry_run)
        n += 1
        if a.output:
            if writer is None:
                writer = cv.VideoWriter(a.output, cv.VideoWriter_fourcc(*"mp4v"), cap.get(cv.CAP_PROP_FPS) or 30, (w, h))
            writer.write(out)
        if not a.no_display:
            cv.imshow("Gesture Control  (q = quit)", out)
            if cv.waitKey(1) & 0xFF == ord("q"):
                break
        if a.max_frames and n >= a.max_frames:
            break
    cap.release()
    if writer:
        writer.release()
    cv.destroyAllWindows()
    print(f"{n} frames, {len(log)} actions")
    return log


if __name__ == "__main__":
    main()
