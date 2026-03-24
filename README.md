<p align="center">
  <img src="https://commons.wikimedia.org/wiki/Special:Redirect/file/Iconoir_open-select-hand-gesture.svg" width="112" alt="Camera Gesture Mouse project mark">
</p>

<h1 align="center">Camera Gesture Mouse</h1>

<p align="center">
  A Windows-first Python desktop application that turns a webcam feed into live mouse control using MediaPipe hand landmarks, gesture interpretation, mode-aware smoothing, and OS-level cursor output.
</p>

## Overview

This repository contains a real-time hand-tracking pipeline for controlling the system mouse without touching a physical mouse.

The current implementation is not a mockup and not a folder scaffold. It already includes:

- webcam capture
- live MediaPipe Hand Landmarker inference
- index-fingertip cursor driving
- left click gesture detection
- right click gesture detection
- double-click continuation timing
- drag start and drag release handling
- mode-aware cursor smoothing
- runtime debug overlay rendering
- defensive shutdown logic to avoid leaving the mouse button stuck down

The application is currently built around a single-hand control model and a desktop preview window.

## Current Gesture Model

The gesture engine currently maps hand behavior to mouse behavior like this:

- Cursor move: index fingertip drives the cursor
- Left click: thumb + middle finger pinch
- Right click: thumb + ring finger pinch
- Double click: a second valid left-click gesture inside the configured double-click window
- Drag start: sustained thumb + middle finger hold
- Drag release: pinch release or safe hand-loss recovery
- Quit: press `q` in the preview window

These mappings are based on the code in the current Phase 5 implementation. The README does not claim gestures that the code does not implement.

## Architecture

The project is split into small modules so camera input, gesture logic, smoothing, mouse output, and UI overlay stay separate.

### Runtime flow

1. `src/main.py` starts the application and builds the runtime graph.
2. `src/core/camera.py` opens the webcam and returns prepared frames.
3. `src/core/hand_tracker.py` sends frames to MediaPipe Hand Landmarker in `LIVE_STREAM` mode.
4. `src/core/state.py` stores the latest tracker, cursor, and click snapshots.
5. `src/core/gesture_engine.py` interprets landmarks into cursor intent and click/drag intent.
6. `src/core/smoothing.py` reduces jitter and applies mode-specific movement behavior.
7. `src/core/mouse_controller.py` sends movement, clicks, and drag button events to the OS.
8. `src/ui/overlay.py` draws the live debugging overlay on top of the camera frame.

### Key design decisions

- Gesture interpretation does not emit mouse events directly.
- Mouse output does not know anything about hand landmarks.
- Smoothing does not decide gestures.
- Shared state is separated from camera, tracker, and UI code.
- Shutdown is defensive because input-control software must fail safely.

## Repository Layout

```text
Camera-gesture-mouse/
|- assets/
|  |- models/
|  |  |- hand_landmarker.task
|- src/
|  |- config/
|  |  |- settings.py
|  |- core/
|  |  |- camera.py
|  |  |- gesture_engine.py
|  |  |- hand_tracker.py
|  |  |- mouse_controller.py
|  |  |- smoothing.py
|  |  |- state.py
|  |- ui/
|  |  |- overlay.py
|  |- utils/
|  |  |- logger.py
|  |  |- math_utils.py
|  |- main.py
|- tests/
|- requirements.txt
|- .gitignore
|- plan.md
|- README.md
```

## Requirements

The current project is designed as a desktop Python application with webcam access and OS mouse control.

Required at runtime:

- Python 3.11 or newer
- a working webcam
- Windows desktop session with permission to control the mouse
- the MediaPipe task model file at `assets/models/hand_landmarker.task`

Primary runtime libraries used by the application:

- `mediapipe`
- `opencv-python`
- `opencv-contrib-python`
- `numpy`
- `pynput`
- `tkinter` from the Python standard library

## Installation

Clone the repository and create an isolated Python environment.

```powershell
git clone <your-repository-url>
cd Camera-gesture-mouse
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Model Asset

The hand tracker requires a local MediaPipe task model file.

Expected path:

```text
assets/models/hand_landmarker.task
```

The current code resolves that path in `src/config/settings.py` and fails fast if the file is missing. That is intentional. A hand-tracking application should stop immediately when its required model is unavailable instead of failing later in a confusing way.

## Running The Application

Run the project from the repository root so the `src` package resolves correctly.

```powershell
python -m src.main
```

What happens when the app starts:

- the logger is initialized
- the webcam is opened
- the MediaPipe hand landmarker is created
- the preview window is created
- frames are processed in a continuous loop
- cursor and click intent are derived from the latest hand snapshot
- the debug overlay is rendered on top of the live camera image

Press `q` in the preview window to exit.

## Configuration

Most tuning lives in [src/config/settings.py](./src/config/settings.py).

This file controls:

- camera resolution and mirroring
- hand-tracker confidence thresholds
- active control region size
- cursor smoothing and jump limiting
- precision-mode, drag-mode, and menu-mode tuning
- click thresholds and debounce windows
- double-click timing
- drag hold timing
- overlay visibility flags
- log level
- resolved asset and project paths

## Debug Overlay

The live overlay is not decoration. It is a development tool.

The current renderer can show:

- detected hand landmarks and connections
- handedness labels
- the active cursor control region
- raw and clamped control points
- cursor status and movement mode
- action-lock, menu-mode, and post-action hold state
- left and right pinch distances
- drag state
- double-click timing state
- stability anchor information
- FPS

This matters because gesture software is difficult to tune when you cannot see what the system thinks is happening.

## Current Limitations

The code explicitly does not claim features that are still out of scope.

Current limitations include:

- no scroll support
- no multi-hand arbitration
- no calibration UI
- no multi-monitor routing logic
- no packaged installer
- minimal automated test coverage

This is a real implementation, but it is still an active engineering project.

## Notes On Stability

This project already includes several defensive behaviors meant to make pointer control less chaotic:

- active-region mapping instead of mapping the entire frame directly to the screen
- exponential smoothing
- dead-zone filtering
- jump limiting
- action-lock handling
- hand-loss timeout handling
- forced left-button release during shutdown if drag is active

Those safeguards exist because hand tracking is noisy. Without them, the cursor would feel unstable and drag operations could leave the OS input state in a bad state.

## Development Status

The codebase is currently organized around an internal phase-based implementation style. The active entrypoint and comments indicate a Phase 5 application state focused on movement refinement, click behavior, drag handling, and overlay visibility.

The repository also includes `plan.md`, which appears to track implementation planning separate from the executable code.

## Testing

A `tests/` package exists, but the repository does not currently present meaningful automated test coverage for the runtime behavior. Gesture recognition, camera timing, and OS mouse interaction are still primarily integration concerns in the current state of the project.

## References

The hand-tracking implementation is built on MediaPipe Hand Landmarker for Python.

- MediaPipe Hand Landmarker Python guide: <https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python>
- MediaPipe Hand Landmarker overview: <https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/index>
