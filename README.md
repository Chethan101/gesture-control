# Gesture Control: touch-free laptop control with hand gestures

Control the mouse, scrolling, volume and presentation slides with hand gestures in front of the webcam.
No special hardware, no GPU, no internet needed at run time.

**Problem it solves:** touch-free control when hands are dirty or gloved (kitchens, labs, hospitals),
presenting without a clicker, and accessibility for people who struggle with a mouse or touchpad.

## Gestures
| Hand | Mode | What it does |
|---|---|---|
| ☝ index finger | MOUSE | cursor follows your fingertip; **pinch** thumb + index = left click |
| ✌ two fingers | SCROLL | move hand up/down to scroll |
| three fingers | VOLUME | move hand up/down to change volume |
| ✋ open palm | SLIDES | swipe right = next slide, left = previous (arrow keys) |
| ✊ fist | PAUSED | nothing happens: the safety "stop" gesture |

## Run in the browser (localhost link, recommended for the demo)
1. Open the `gesture-control` folder in VS Code (File → Open Folder).
2. Open the terminal (Ctrl + `) and run: `python start_web.py`
   (or press **F5** and choose "Gesture Control (browser, localhost:8000)").
3. Your browser opens **http://localhost:8000**. Click **Start camera** and allow camera access.
4. Swipe an open palm to move through the built-in project slides, point and pinch to click the buttons,
   and use two fingers to scroll the list. Stop the server with Ctrl+C.

Works offline: the MediaPipe library, its WebAssembly files and the hand model are bundled in `web/`.
If it is slow or the camera view freezes, open http://localhost:8000/#cpu instead (some graphics drivers misbehave).
The browser version controls the demo page only; browsers are not allowed to move your real mouse.

## Run the desktop version (controls the real mouse, scrolling, volume and slides)
```bash
pip install -r requirements.txt
python app.py --dry-run      # practise: shows actions on screen, does NOT control the laptop
python app.py                # real control. Press q in the window to quit
```
Open a PowerPoint/PDF in full screen, then use the open-palm swipe to change slides.
Emergency stop: make a fist, press `q`, or push your real mouse into a screen corner.

## How it works (pipeline)
```
webcam frame -> palm detector (SSD, ONNX) -> hand-landmark model (21 points) -> finger states
            -> gesture/mode (controller.py) -> actions -> pyautogui (mouse / keyboard)
```
1. **Palm detection + 21 hand landmarks:** MediaPipe models run through OpenCV's DNN module,
   taken from the public [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (Apache 2.0, see `models/LICENSE`).
2. **Finger states:** a finger is "up" if its tip is farther from the wrist than its middle joint.
   This works at any hand rotation.
3. **Mode:** the pattern of raised fingers picks the mode. A mode only switches after 3 consistent
   frames, and no action fires while the hand is changing shape. This prevents false clicks.
4. **Actions:** the cursor uses exponential smoothing to remove jitter, and a central "active box"
   maps to the whole screen so you don't need to reach the camera edges. Click uses pinch distance
   relative to hand size, so it works near and far. A swipe needs horizontal travel within 0.4 s, with a cooldown.

## Testing
```bash
python -m pytest tests -q        # 16 unit tests on the gesture logic with synthetic hands
```
The tests cover every mode, rotation invariance, one click per pinch, scroll direction, volume steps, swipe
direction, and two regression tests for bugs found during testing: a false click when switching to a fist,
and a scroll spike when switching to an open palm.

## Limitations / future work
- One hand at a time; needs reasonable lighting.
- Volume keys work on Windows and macOS; on Linux they depend on the desktop environment.
- Scroll speed differs between operating systems: tune with `--scroll-gain`.
- Future: custom gestures, two-hand zoom, a trained classifier instead of rules.
