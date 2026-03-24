"""
File: src/config/settings.py

Purpose:
- Centralize all configuration required for the camera-gesture-mouse project.
- Keep tuneable values out of runtime logic files.
- Provide typed, immutable settings objects for the application.

Current Scope:
- Phase 1 camera loop and hand tracking configuration
- Phase 2 cursor movement configuration
- Phase 4 gesture-click configuration:
  - Left click via thumb-middle pinch
  - Right click via thumb-pinky pinch
  - Double-click timing for repeated left-click pinch cycles
- Phase 5 interaction-refinement configuration:
  - Precision mode
  - Action lock
  - Post-action stabilization
  - Menu navigation mode
  - Drag control
- Overlay/display configuration
- Logging configuration
- Project and model paths

Out of Scope:
- Scroll configuration
- Phase 6+ behavior
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PathSettings:
    """Resolved project paths used by the application."""

    project_root: Path
    src_root: Path
    assets_root: Path
    models_root: Path
    hand_landmarker_model_path: Path


@dataclass(frozen=True, slots=True)
class CameraSettings:
    """Webcam and frame-display configuration."""

    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    mirror_frame: bool = True
    window_name: str = "Camera Gesture Mouse Control"
    quit_key: str = "q"


@dataclass(frozen=True, slots=True)
class HandTrackerSettings:
    """MediaPipe Hand Landmarker configuration."""

    running_mode: str = "LIVE_STREAM"
    max_num_hands: int = 1
    min_hand_detection_confidence: float = 0.50
    min_hand_presence_confidence: float = 0.50
    min_tracking_confidence: float = 0.50


@dataclass(frozen=True, slots=True)
class CursorControlSettings:
    """
    Cursor-movement configuration.

    Design notes:
    - control_landmark_index=8 targets the index fingertip.
    - active_region_padding ratios define the inner control box inside the
      camera frame. Movement is mapped from that box to the full screen.
    - The base smoothing/dead-zone/jump settings remain the travel-mode defaults.
    - Phase 5 adds mode-specific tuning for precision, menu navigation, and drag.
    """

    enabled: bool = True
    control_landmark_index: int = 8

    active_region_padding_x_ratio: float = 0.18
    active_region_padding_y_ratio: float = 0.18

    # Base / travel-mode tuning
    smoothing_alpha: float = 0.35
    dead_zone_radius_pixels: float = 8.0
    max_cursor_jump_pixels: float = 160.0
    hand_loss_timeout_ms: int = 250
    clamp_to_screen_bounds: bool = True
    travel_gain_scale: float = 1.0

    # Phase 5 precision-mode tuning
    precision_gain_scale: float = 0.42
    precision_smoothing_alpha: float = 0.20
    precision_dead_zone_radius_pixels: float = 4.0
    precision_max_cursor_jump_pixels: float = 72.0
    precision_speed_threshold_pixels_per_second: float = 650.0
    precision_recovery_delay_ms: int = 140

    # Phase 5 menu-navigation tuning
    menu_mode_gain_scale: float = 0.28
    menu_mode_smoothing_alpha: float = 0.18
    menu_mode_dead_zone_radius_pixels: float = 3.5
    menu_mode_max_cursor_jump_pixels: float = 48.0
    menu_mode_timeout_ms: int = 1800

    # Phase 5 drag-mode tuning
    drag_gain_scale: float = 0.36
    drag_smoothing_alpha: float = 0.16
    drag_dead_zone_radius_pixels: float = 3.0
    drag_max_cursor_jump_pixels: float = 56.0


@dataclass(frozen=True, slots=True)
class ClickControlSettings:
    """
    Click-gesture configuration.

    Design notes:
    - thumb_tip_landmark_index=4 is shared across click gestures.
    - left_click_finger_landmark_index=12 targets the middle fingertip.
    - right_click_finger_landmark_index=20 targets the pinky fingertip.
    - hand-scale anchors define the reference distance used to normalize
      pinch distances, so thresholds do not depend purely on camera distance.
    - Separate start/release thresholds create hysteresis.
      This prevents state flapping near one boundary.
    - Debounce times prevent one-frame near-pinches from firing clicks.
    - click_cooldown_ms is a short anti-spam guard after any click.
    - double_click_window_ms defines how quickly a second valid left-click
      gesture must happen for the OS to interpret the pair as a double click.
    - drag_start_hold_ms defines when the left-action channel stops being a
      click candidate and becomes a drag candidate.
    """

    enabled: bool = True

    thumb_tip_landmark_index: int = 4
    left_click_finger_landmark_index: int = 12
    right_click_finger_landmark_index: int = 20

    hand_scale_anchor_a_index: int = 0
    hand_scale_anchor_b_index: int = 9

    left_pinch_start_threshold: float = 0.30
    left_pinch_release_threshold: float = 0.36
    left_pinch_debounce_ms: int = 90

    right_pinch_start_threshold: float = 0.30
    right_pinch_release_threshold: float = 0.36
    right_pinch_debounce_ms: int = 90

    click_cooldown_ms: int = 120
    double_click_window_ms: int = 320

    block_ambiguous_multi_pinch: bool = True
    left_dominance_margin: float = 0.05
    right_dominance_margin: float = 0.05

    # Phase 5 drag control
    drag_enabled: bool = True
    drag_start_hold_ms: int = 220
    drag_active_release_threshold: float = 0.42
    drag_release_grace_ms: int = 60


@dataclass(frozen=True, slots=True)
class InteractionControlSettings:
    """
    Phase 5 interaction-refinement configuration.

    Design notes:
    - action lock prevents movement from fighting action commitment.
    - stability gating requires the cursor to remain locally stable before
      click or drag commitment is allowed.
    - post-action holds keep the system from becoming chaotic immediately
      after a committed action.
    """

    action_lock_enabled: bool = True
    action_lock_freeze_cursor: bool = True
    action_lock_damping_factor: float = 0.08

    stability_radius_pixels: float = 14.0
    stability_dwell_ms: int = 90

    post_left_click_hold_ms: int = 120
    post_right_click_hold_ms: int = 180
    post_drag_release_hold_ms: int = 140

    menu_mode_enabled: bool = True
    suppress_actions_during_post_hold: bool = True


@dataclass(frozen=True, slots=True)
class KeyboardCommandSettings:
    """Closed-palm keyboard-command gesture configuration."""

    enabled: bool = True
    dwell_ms: int = 700
    cooldown_ms: int = 1500
    require_stability_gate: bool = True
    use_trigger_zone: bool = False
    trigger_zone_padding_x_ratio: float = 0.30
    trigger_zone_top_ratio: float = 0.22
    command_executable: str = "osk.exe"


@dataclass(frozen=True, slots=True)
class OverlaySettings:
    """Debug overlay configuration for the preview window."""

    show_landmarks: bool = True
    show_connections: bool = True
    show_handedness: bool = True
    show_status_text: bool = True
    show_fps: bool = True

    # Phase 2 movement-debug visuals
    show_control_region: bool = True
    show_control_points: bool = True
    show_cursor_debug_text: bool = True

    # Phase 4 click-debug visuals
    show_click_debug_text: bool = True

    show_left_pinch_points: bool = True
    show_left_pinch_line: bool = True

    show_right_pinch_points: bool = True
    show_right_pinch_line: bool = True

    show_double_click_debug_text: bool = True
    show_ambiguous_gesture_debug_text: bool = True

    # Phase 5 interaction-debug visuals
    show_interaction_mode_debug_text: bool = True
    show_drag_debug_text: bool = True
    show_menu_mode_debug_text: bool = True
    show_action_lock_debug_text: bool = True
    show_stability_debug_text: bool = True
    show_dominant_channel_debug_text: bool = True
    show_drag_persistence_debug_text: bool = True
    show_keyboard_debug_text: bool = True


@dataclass(frozen=True, slots=True)
class LoggingSettings:
    """Application logging configuration."""

    logger_name: str = "camera_gesture_mouse"
    log_level: str = "INFO"


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Top-level immutable application settings container."""

    paths: PathSettings
    camera: CameraSettings
    hand_tracker: HandTrackerSettings
    cursor_control: CursorControlSettings
    click_control: ClickControlSettings
    interaction_control: InteractionControlSettings
    keyboard_command: KeyboardCommandSettings
    overlay: OverlaySettings
    logging: LoggingSettings


def _build_path_settings() -> PathSettings:
    """
    Resolve important project paths from this file location.

    Why this exists:
    - It prevents fragile relative-string paths scattered across the codebase.
    - It gives every module one reliable source of truth for file locations.
    """
    project_root = Path(__file__).resolve().parents[2]
    src_root = project_root / "src"
    assets_root = project_root / "assets"
    models_root = assets_root / "models"
    hand_landmarker_model_path = models_root / "hand_landmarker.task"

    return PathSettings(
        project_root=project_root,
        src_root=src_root,
        assets_root=assets_root,
        models_root=models_root,
        hand_landmarker_model_path=hand_landmarker_model_path,
    )


def get_settings() -> AppSettings:
    """
    Build and return the immutable application settings object.

    Why this function exists:
    - It keeps settings creation in one place.
    - It makes later changes safer because runtime modules consume one object
      instead of importing many scattered constants.
    """
    return AppSettings(
        paths=_build_path_settings(),
        camera=CameraSettings(),
        hand_tracker=HandTrackerSettings(),
        cursor_control=CursorControlSettings(),
        click_control=ClickControlSettings(),
        interaction_control=InteractionControlSettings(),
        keyboard_command=KeyboardCommandSettings(),
        overlay=OverlaySettings(),
        logging=LoggingSettings(),
    )
