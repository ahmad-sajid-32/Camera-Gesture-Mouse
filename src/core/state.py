"""
File: src/core/state.py

Purpose:
- Hold shared runtime state for the camera-gesture-mouse project.
- Provide a safe place for the MediaPipe async callback to store the latest
  tracking result.
- Provide a safe place for Phase 2 cursor-control logic to store the latest
  movement-related state.
- Provide a safe place for Phase 5 interaction logic to store the latest
  click, drag, menu-mode, and stabilization-related state.
- Keep state handling separate from camera, tracker, smoothing, mouse control,
  and UI logic.

Current Scope:
- Latest processed frame timestamp
- Latest hand-tracking result
- Latest handedness label
- Whether a hand is currently detected
- Phase 2 cursor-control status
- Latest raw fingertip point
- Latest mapped target point
- Latest smoothed cursor point
- Last hand-seen timestamp
- Movement mode and interaction mode
- Action-lock, menu-mode, and post-action-hold state
- Cursor speed and stability dwell state
- Phase 5 click state
- Latest left/right normalized pinch distances
- Latest thumb-tip, middle-tip, and ring-tip points
- Left/right pinch debounce timing
- Last left-click, right-click, and double-click timestamps
- Drag priming and drag-active state
- Left-button-down bookkeeping
- Ambiguous gesture state
- Per-frame emitted action signal

Out of Scope:
- Scroll state
- Multi-hand ownership arbitration state
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from src.utils.math_utils import Point2D


@dataclass(slots=True)
class TrackerSnapshot:
    """
    Immutable-style snapshot of the latest tracker output.

    Why this exists:
    - The tracker callback and the render loop run at different times.
    - The app needs one small object that describes the latest known tracker state.
    - Keeping this separate makes the app easier to debug and reason about.
    """

    frame_timestamp_ms: int = -1
    hand_detected: bool = False
    handedness_label: str = "No Hand"
    result: Any = None


@dataclass(slots=True)
class CursorControlSnapshot:
    """
    Immutable-style snapshot of the latest cursor and interaction state.

    What this stores:
    - Whether cursor control is currently active
    - A human-readable control status
    - The latest raw fingertip point in frame space
    - The latest mapped target point in screen space
    - The latest smoothed cursor point in screen space
    - The last timestamp when a hand was actually seen
    - The current movement mode and interaction mode
    - Whether action lock, menu mode, or post-action hold are active
    - Latest cursor-speed estimate
    - Stability anchor point and dwell time

    Why this exists:
    - Cursor movement and interaction refinement are separate from raw tracker state.
    - The main loop and overlay will need movement-specific debug information.
    """

    frame_timestamp_ms: int = -1
    control_active: bool = False
    control_status: str = "Idle"

    raw_fingertip_point: Point2D | None = None
    mapped_target_point: Point2D | None = None
    smoothed_cursor_point: Point2D | None = None

    last_hand_seen_timestamp_ms: int = -1

    movement_mode: str = "TravelMode"
    interaction_mode: str = "FreeMove"

    action_lock_active: bool = False
    menu_mode_active: bool = False
    post_action_hold_active: bool = False

    cursor_speed_pixels_per_second: float = 0.0
    stability_anchor_point: Point2D | None = None
    stability_elapsed_ms: int = 0


@dataclass(slots=True)
class ClickSnapshot:
    """
    Immutable-style snapshot of the latest click and drag-control state.

    What this stores:
    - Independent left and right gesture states
    - Whether the left and right pinch channels are active
    - Latest normalized pinch distances for left, right, and ring-reference channels
    - Thumb, middle, ring, and pinky fingertip points in frame space
    - Left and right pinch start timestamps
    - Left and right pinch debounce elapsed times
    - Last emitted left-click, right-click, and double-click timestamps
    - Whether a double-click second tap is currently armed
    - Remaining double-click window time
    - Whether the current frame is ambiguous
    - Dominant-channel evaluation results
    - Which action, if any, was emitted on this frame
    - Drag priming and drag-active state
    - Drag release-grace state while drag remains sticky
    - Keyboard-command candidate and cooldown state
    - Drag start timestamp and drag reference point
    - Whether the left button-down event has already been emitted
    - Last action timestamp and last menu activation timestamp

    Why this exists:
    - Phase 5 click logic is stateful, time-based, multi-channel, and now also
      includes drag control.
    - The overlay and main loop need explicit click/drag debug information.
    """

    frame_timestamp_ms: int = -1

    left_click_state: str = "Idle"
    right_click_state: str = "Idle"

    left_pinch_active: bool = False
    right_pinch_active: bool = False

    left_normalized_pinch_distance: float | None = None
    right_normalized_pinch_distance: float | None = None
    ring_normalized_pinch_distance: float | None = None

    thumb_tip_point: Point2D | None = None
    middle_tip_point: Point2D | None = None
    ring_tip_point: Point2D | None = None
    pinky_tip_point: Point2D | None = None

    left_pinch_start_timestamp_ms: int = -1
    right_pinch_start_timestamp_ms: int = -1

    left_pinch_debounce_elapsed_ms: int = 0
    right_pinch_debounce_elapsed_ms: int = 0

    last_left_click_timestamp_ms: int = -1
    last_right_click_timestamp_ms: int = -1
    last_double_click_timestamp_ms: int = -1

    double_click_armed: bool = False
    double_click_window_remaining_ms: int = 0

    ambiguous_gesture_detected: bool = False
    dominant_channel: str = "None"
    left_dominance_margin_satisfied: bool = False
    right_dominance_margin_satisfied: bool = False

    action_triggered_this_frame: str = "None"
    last_action_emitted: str = "None"

    drag_primed: bool = False
    drag_active: bool = False
    drag_release_candidate_active: bool = False
    drag_release_elapsed_ms: int = 0
    drag_start_timestamp_ms: int = -1
    drag_reference_point: Point2D | None = None
    left_button_down_emitted: bool = False
    keyboard_gesture_active: bool = False
    keyboard_candidate: bool = False
    keyboard_dwell_elapsed_ms: int = 0
    keyboard_cooldown_remaining_ms: int = 0
    last_keyboard_trigger_timestamp_ms: int = -1

    last_action_timestamp_ms: int = -1
    last_menu_activation_timestamp_ms: int = -1


@dataclass(slots=True)
class AppState:
    """
    Shared application state for Phase 1, Phase 2, Phase 4, and Phase 5.

    What this stores:
    - The last frame timestamp submitted to the tracker
    - The latest tracker snapshot returned by the async callback
    - The latest cursor-control snapshot produced by movement/interactions logic
    - The latest click-control snapshot produced by click/drag logic

    Why a lock is required:
    - MediaPipe LIVE_STREAM mode uses an async callback.
    - That means one part of the app writes state while another reads it.
    - Without a lock, reads and writes can overlap and produce inconsistent data.
    """

    last_submitted_timestamp_ms: int = -1
    latest_snapshot: TrackerSnapshot = field(default_factory=TrackerSnapshot)
    latest_cursor_snapshot: CursorControlSnapshot = field(
        default_factory=CursorControlSnapshot
    )
    latest_click_snapshot: ClickSnapshot = field(default_factory=ClickSnapshot)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def next_timestamp_ms(self, current_timestamp_ms: int) -> int:
        """
        Return a timestamp that is guaranteed to be strictly increasing.

        Why this exists:
        - MediaPipe detect_async() requires monotonically increasing timestamps.
        - If the timestamp goes backward or stays the same, the tracker can fail.

        How it works:
        - If the incoming timestamp is greater than the last submitted one, use it.
        - If not, force the next timestamp to be last_submitted + 1.

        Args:
            current_timestamp_ms:
                The timestamp measured by the main loop.

        Returns:
            A safe timestamp value for tracker submission.
        """
        with self._lock:
            if current_timestamp_ms <= self.last_submitted_timestamp_ms:
                current_timestamp_ms = self.last_submitted_timestamp_ms + 1

            self.last_submitted_timestamp_ms = current_timestamp_ms
            return current_timestamp_ms

    def update_tracker_result(self, frame_timestamp_ms: int, result: Any) -> None:
        """
        Store the latest tracker result from the MediaPipe callback.

        Args:
            frame_timestamp_ms:
                The timestamp attached to the processed frame.
            result:
                The raw MediaPipe Hand Landmarker result object.

        What this method decides:
        - Whether a hand is currently detected
        - What handedness label should be shown in the UI

        Why the handedness extraction is defensive:
        - The exact internal shape of nested result data can vary.
        - The app should not crash just because handedness is missing or empty.
        """
        hand_detected = bool(
            result is not None
            and hasattr(result, "hand_landmarks")
            and result.hand_landmarks
        )

        handedness_label = self._extract_handedness_label(result)

        snapshot = TrackerSnapshot(
            frame_timestamp_ms=frame_timestamp_ms,
            hand_detected=hand_detected,
            handedness_label=handedness_label if hand_detected else "No Hand",
            result=result,
        )

        with self._lock:
            self.latest_snapshot = snapshot

    def get_latest_snapshot(self) -> TrackerSnapshot:
        """
        Return the latest tracker snapshot.

        Why this returns the snapshot object:
        - The renderer needs a clean view of the latest known state.
        - Returning one object is simpler and safer than exposing many mutable fields.
        """
        with self._lock:
            return self.latest_snapshot

    def update_cursor_control(
        self,
        frame_timestamp_ms: int,
        raw_fingertip_point: Point2D | None,
        mapped_target_point: Point2D | None,
        smoothed_cursor_point: Point2D | None,
        control_active: bool,
        movement_mode: str = "TravelMode",
        interaction_mode: str = "FreeMove",
        action_lock_active: bool = False,
        menu_mode_active: bool = False,
        post_action_hold_active: bool = False,
        cursor_speed_pixels_per_second: float = 0.0,
        stability_anchor_point: Point2D | None = None,
        stability_elapsed_ms: int = 0,
    ) -> None:
        """
        Store the latest cursor-control and interaction state.

        Args:
            frame_timestamp_ms:
                The timestamp associated with the current movement update.
            raw_fingertip_point:
                Fingertip point in frame-space coordinates.
            mapped_target_point:
                Cursor target point after mapping into screen space.
            smoothed_cursor_point:
                Final cursor point after smoothing/jump limiting/dead-zone logic.
            control_active:
                Whether cursor movement is currently active.
            movement_mode:
                Current movement mode, such as TravelMode, PrecisionMode,
                MenuNavigationMode, or DragMode.
            interaction_mode:
                Current interaction state-machine mode.
            action_lock_active:
                Whether movement should currently be frozen or heavily damped.
            menu_mode_active:
                Whether right-click menu navigation mode is currently active.
            post_action_hold_active:
                Whether a short post-action stabilization hold is active.
            cursor_speed_pixels_per_second:
                Latest cursor-speed estimate used for refinement logic.
            stability_anchor_point:
                Point used as the current stability dwell anchor.
            stability_elapsed_ms:
                How long the cursor has remained near the current stability anchor.

        Important rule:
        - This method stores movement and interaction state only.
        - It does not decide gestures, clicks, or drag behavior.
        """
        with self._lock:
            previous_last_hand_seen = (
                self.latest_cursor_snapshot.last_hand_seen_timestamp_ms
            )

            if raw_fingertip_point is not None:
                last_hand_seen_timestamp_ms = frame_timestamp_ms
            else:
                last_hand_seen_timestamp_ms = previous_last_hand_seen

            control_status = self._derive_control_status(
                raw_fingertip_point=raw_fingertip_point,
                smoothed_cursor_point=smoothed_cursor_point,
                control_active=control_active,
                previous_last_hand_seen_timestamp_ms=previous_last_hand_seen,
                movement_mode=movement_mode,
                interaction_mode=interaction_mode,
                action_lock_active=action_lock_active,
                menu_mode_active=menu_mode_active,
                post_action_hold_active=post_action_hold_active,
            )

            self.latest_cursor_snapshot = CursorControlSnapshot(
                frame_timestamp_ms=frame_timestamp_ms,
                control_active=control_active,
                control_status=control_status,
                raw_fingertip_point=raw_fingertip_point,
                mapped_target_point=mapped_target_point,
                smoothed_cursor_point=smoothed_cursor_point,
                last_hand_seen_timestamp_ms=last_hand_seen_timestamp_ms,
                movement_mode=movement_mode,
                interaction_mode=interaction_mode,
                action_lock_active=action_lock_active,
                menu_mode_active=menu_mode_active,
                post_action_hold_active=post_action_hold_active,
                cursor_speed_pixels_per_second=max(
                    0.0, cursor_speed_pixels_per_second
                ),
                stability_anchor_point=stability_anchor_point,
                stability_elapsed_ms=max(0, stability_elapsed_ms),
            )

    def get_latest_cursor_snapshot(self) -> CursorControlSnapshot:
        """
        Return the latest cursor-control snapshot.

        Why this exists:
        - Rendering and movement orchestration need read access to the most
          recent movement state without exposing mutable internals.
        """
        with self._lock:
            return self.latest_cursor_snapshot

    def reset_cursor_control(self, frame_timestamp_ms: int = -1) -> None:
        """
        Reset cursor-control state.

        Why this exists:
        - Hand loss, timeout, or future safety logic may need to clear movement
          state immediately.
        - Resetting state should not require rebuilding the whole AppState object.
        """
        with self._lock:
            previous_last_hand_seen = (
                self.latest_cursor_snapshot.last_hand_seen_timestamp_ms
            )

            self.latest_cursor_snapshot = CursorControlSnapshot(
                frame_timestamp_ms=frame_timestamp_ms,
                control_active=False,
                control_status="Idle",
                raw_fingertip_point=None,
                mapped_target_point=None,
                smoothed_cursor_point=None,
                last_hand_seen_timestamp_ms=previous_last_hand_seen,
                movement_mode="TravelMode",
                interaction_mode="FreeMove",
                action_lock_active=False,
                menu_mode_active=False,
                post_action_hold_active=False,
                cursor_speed_pixels_per_second=0.0,
                stability_anchor_point=None,
                stability_elapsed_ms=0,
            )

    def update_click_state(
        self,
        frame_timestamp_ms: int,
        left_click_state: str,
        right_click_state: str,
        left_pinch_active: bool,
        right_pinch_active: bool,
        left_normalized_pinch_distance: float | None,
        right_normalized_pinch_distance: float | None,
        ring_normalized_pinch_distance: float | None,
        thumb_tip_point: Point2D | None,
        middle_tip_point: Point2D | None,
        ring_tip_point: Point2D | None,
        pinky_tip_point: Point2D | None,
        left_pinch_start_timestamp_ms: int,
        right_pinch_start_timestamp_ms: int,
        left_pinch_debounce_elapsed_ms: int,
        right_pinch_debounce_elapsed_ms: int,
        last_left_click_timestamp_ms: int,
        last_right_click_timestamp_ms: int,
        last_double_click_timestamp_ms: int,
        double_click_armed: bool,
        double_click_window_remaining_ms: int,
        ambiguous_gesture_detected: bool,
        dominant_channel: str,
        left_dominance_margin_satisfied: bool,
        right_dominance_margin_satisfied: bool,
        action_triggered_this_frame: str,
        last_action_emitted: str,
        drag_primed: bool = False,
        drag_active: bool = False,
        drag_release_candidate_active: bool = False,
        drag_release_elapsed_ms: int = 0,
        drag_start_timestamp_ms: int = -1,
        drag_reference_point: Point2D | None = None,
        left_button_down_emitted: bool = False,
        keyboard_gesture_active: bool = False,
        keyboard_candidate: bool = False,
        keyboard_dwell_elapsed_ms: int = 0,
        keyboard_cooldown_remaining_ms: int = 0,
        last_keyboard_trigger_timestamp_ms: int = -1,
        last_action_timestamp_ms: int = -1,
        last_menu_activation_timestamp_ms: int = -1,
    ) -> None:
        """
        Store the latest click and drag-control state.

        Args:
            frame_timestamp_ms:
                The timestamp associated with the current click update.
            left_click_state:
                Current left-click state-machine label.
            right_click_state:
                Current right-click state-machine label.
            left_pinch_active:
                Whether the left-click pinch channel is active.
            right_pinch_active:
                Whether the right-click pinch channel is active.
            left_normalized_pinch_distance:
                Current left pinch distance after normalization.
            right_normalized_pinch_distance:
                Current right pinch distance after normalization.
            ring_normalized_pinch_distance:
                Current thumb-ring reference distance used for dominance checks.
            thumb_tip_point:
                Thumb-tip point in frame-space coordinates.
            middle_tip_point:
                Middle-fingertip point in frame-space coordinates.
            ring_tip_point:
                Ring-fingertip point in frame-space coordinates for comparison-only logic.
            pinky_tip_point:
                Pinky-fingertip point in frame-space coordinates for the right-action lane.
            left_pinch_start_timestamp_ms:
                Timestamp when the current left pinch candidate began, or -1.
            right_pinch_start_timestamp_ms:
                Timestamp when the current right pinch candidate began, or -1.
            left_pinch_debounce_elapsed_ms:
                How long the current left pinch candidate has been held.
            right_pinch_debounce_elapsed_ms:
                How long the current right pinch candidate has been held.
            last_left_click_timestamp_ms:
                Timestamp of the most recent emitted left click, or -1.
            last_right_click_timestamp_ms:
                Timestamp of the most recent emitted right click, or -1.
            last_double_click_timestamp_ms:
                Timestamp of the most recent emitted double-click second tap, or -1.
            double_click_armed:
                Whether a new left-click gesture could complete a double click.
            double_click_window_remaining_ms:
                Remaining time in the double-click window.
            ambiguous_gesture_detected:
                Whether the current frame contains conflicting click gestures.
            dominant_channel:
                Human-readable dominant-channel label for debug visibility.
            left_dominance_margin_satisfied:
                Whether the middle-finger lane clearly dominates competing lanes.
            right_dominance_margin_satisfied:
                Whether the pinky lane clearly dominates the middle-finger lane.
            action_triggered_this_frame:
                Which action, if any, was triggered on this frame.
            last_action_emitted:
                The most recent action that was emitted overall.
            drag_primed:
                Whether the left-action channel is currently primed for drag.
            drag_active:
                Whether drag is currently active.
            drag_release_candidate_active:
                Whether drag is currently inside its release-grace window.
            drag_release_elapsed_ms:
                How long the active drag release candidate has been held.
            drag_start_timestamp_ms:
                Timestamp at which drag started, or -1.
            drag_reference_point:
                Reference point captured when drag started.
            left_button_down_emitted:
                Whether the left button-down event has already been emitted.
            keyboard_gesture_active:
                Whether the closed-palm keyboard gesture is currently detected.
            keyboard_candidate:
                Whether the keyboard gesture is currently accumulating dwell time.
            keyboard_dwell_elapsed_ms:
                How long the current keyboard candidate has been held.
            keyboard_cooldown_remaining_ms:
                Remaining cooldown before the keyboard command may fire again.
            last_keyboard_trigger_timestamp_ms:
                Timestamp when the keyboard command was last emitted.
            last_action_timestamp_ms:
                Timestamp of the most recent emitted action of any type.
            last_menu_activation_timestamp_ms:
                Timestamp when menu-navigation mode was last activated.

        Important rule:
        - This method stores click and drag state only.
        - It does not emit mouse clicks or button down/up events itself.
        """
        with self._lock:
            self.latest_click_snapshot = ClickSnapshot(
                frame_timestamp_ms=frame_timestamp_ms,
                left_click_state=left_click_state,
                right_click_state=right_click_state,
                left_pinch_active=left_pinch_active,
                right_pinch_active=right_pinch_active,
                left_normalized_pinch_distance=left_normalized_pinch_distance,
                right_normalized_pinch_distance=right_normalized_pinch_distance,
                ring_normalized_pinch_distance=ring_normalized_pinch_distance,
                thumb_tip_point=thumb_tip_point,
                middle_tip_point=middle_tip_point,
                ring_tip_point=ring_tip_point,
                pinky_tip_point=pinky_tip_point,
                left_pinch_start_timestamp_ms=left_pinch_start_timestamp_ms,
                right_pinch_start_timestamp_ms=right_pinch_start_timestamp_ms,
                left_pinch_debounce_elapsed_ms=max(0, left_pinch_debounce_elapsed_ms),
                right_pinch_debounce_elapsed_ms=max(0, right_pinch_debounce_elapsed_ms),
                last_left_click_timestamp_ms=last_left_click_timestamp_ms,
                last_right_click_timestamp_ms=last_right_click_timestamp_ms,
                last_double_click_timestamp_ms=last_double_click_timestamp_ms,
                double_click_armed=double_click_armed,
                double_click_window_remaining_ms=max(
                    0, double_click_window_remaining_ms
                ),
                ambiguous_gesture_detected=ambiguous_gesture_detected,
                dominant_channel=dominant_channel,
                left_dominance_margin_satisfied=left_dominance_margin_satisfied,
                right_dominance_margin_satisfied=right_dominance_margin_satisfied,
                action_triggered_this_frame=action_triggered_this_frame,
                last_action_emitted=last_action_emitted,
                drag_primed=drag_primed,
                drag_active=drag_active,
                drag_release_candidate_active=drag_release_candidate_active,
                drag_release_elapsed_ms=max(0, drag_release_elapsed_ms),
                drag_start_timestamp_ms=drag_start_timestamp_ms,
                drag_reference_point=drag_reference_point,
                left_button_down_emitted=left_button_down_emitted,
                keyboard_gesture_active=keyboard_gesture_active,
                keyboard_candidate=keyboard_candidate,
                keyboard_dwell_elapsed_ms=max(0, keyboard_dwell_elapsed_ms),
                keyboard_cooldown_remaining_ms=max(0, keyboard_cooldown_remaining_ms),
                last_keyboard_trigger_timestamp_ms=last_keyboard_trigger_timestamp_ms,
                last_action_timestamp_ms=last_action_timestamp_ms,
                last_menu_activation_timestamp_ms=last_menu_activation_timestamp_ms,
            )

    def get_latest_click_snapshot(self) -> ClickSnapshot:
        """
        Return the latest click-control snapshot.

        Why this exists:
        - Rendering and click orchestration need read access to the latest
          click/drag state without exposing mutable internals.
        """
        with self._lock:
            return self.latest_click_snapshot

    def reset_click_state(self, frame_timestamp_ms: int = -1) -> None:
        """
        Reset click-control state.

        Why this exists:
        - Hand loss or future safety logic may need to clear pinch/click/drag state.
        - Resetting click state should not require rebuilding the whole AppState object.

        Preserved fields:
        - last_left_click_timestamp_ms
        - last_right_click_timestamp_ms
        - last_double_click_timestamp_ms
        - last_action_emitted
        - last_action_timestamp_ms
        - last_menu_activation_timestamp_ms
        - last_keyboard_trigger_timestamp_ms

        Those are preserved because cooldown, menu-mode timing, and double-click
        timing may still need historical timestamps after a reset.
        """
        with self._lock:
            previous_snapshot = self.latest_click_snapshot

            self.latest_click_snapshot = ClickSnapshot(
                frame_timestamp_ms=frame_timestamp_ms,
                left_click_state="Idle",
                right_click_state="Idle",
                left_pinch_active=False,
                right_pinch_active=False,
                left_normalized_pinch_distance=None,
                right_normalized_pinch_distance=None,
                ring_normalized_pinch_distance=None,
                thumb_tip_point=None,
                middle_tip_point=None,
                ring_tip_point=None,
                pinky_tip_point=None,
                left_pinch_start_timestamp_ms=-1,
                right_pinch_start_timestamp_ms=-1,
                left_pinch_debounce_elapsed_ms=0,
                right_pinch_debounce_elapsed_ms=0,
                last_left_click_timestamp_ms=previous_snapshot.last_left_click_timestamp_ms,
                last_right_click_timestamp_ms=previous_snapshot.last_right_click_timestamp_ms,
                last_double_click_timestamp_ms=previous_snapshot.last_double_click_timestamp_ms,
                double_click_armed=False,
                double_click_window_remaining_ms=0,
                ambiguous_gesture_detected=False,
                dominant_channel="None",
                left_dominance_margin_satisfied=False,
                right_dominance_margin_satisfied=False,
                action_triggered_this_frame="None",
                last_action_emitted=previous_snapshot.last_action_emitted,
                drag_primed=False,
                drag_active=False,
                drag_release_candidate_active=False,
                drag_release_elapsed_ms=0,
                drag_start_timestamp_ms=-1,
                drag_reference_point=None,
                left_button_down_emitted=False,
                keyboard_gesture_active=False,
                keyboard_candidate=False,
                keyboard_dwell_elapsed_ms=0,
                keyboard_cooldown_remaining_ms=0,
                last_keyboard_trigger_timestamp_ms=previous_snapshot.last_keyboard_trigger_timestamp_ms,
                last_action_timestamp_ms=previous_snapshot.last_action_timestamp_ms,
                last_menu_activation_timestamp_ms=previous_snapshot.last_menu_activation_timestamp_ms,
            )

    @staticmethod
    def _extract_handedness_label(result: Any) -> str:
        """
        Safely extract the first handedness label from a MediaPipe result.

        Expected happy-path shape:
        - result.handedness -> list
        - first item -> list of category objects
        - first category -> has .category_name

        Fallback:
        - Return 'Unknown' when the expected structure is missing.
        """
        if result is None or not hasattr(result, "handedness") or not result.handedness:
            return "Unknown"

        first_hand = result.handedness[0]
        if not first_hand:
            return "Unknown"

        first_category = first_hand[0]
        category_name = getattr(first_category, "category_name", None)

        if not category_name:
            return "Unknown"

        return str(category_name)

    @staticmethod
    def _derive_control_status(
        raw_fingertip_point: Point2D | None,
        smoothed_cursor_point: Point2D | None,
        control_active: bool,
        previous_last_hand_seen_timestamp_ms: int,
        movement_mode: str,
        interaction_mode: str,
        action_lock_active: bool,
        menu_mode_active: bool,
        post_action_hold_active: bool,
    ) -> str:
        """
        Derive a small human-readable cursor/interactions status.

        Status priority:
        - Hand lost
        - Action lock
        - Menu navigation
        - Post-action hold
        - Explicit interaction mode
        - Active movement mode
        - Idle / hand detected fallback
        """
        if raw_fingertip_point is None:
            if previous_last_hand_seen_timestamp_ms >= 0:
                return "Hand Lost"
            return "Idle"

        if action_lock_active:
            return "Action Locked"

        if menu_mode_active:
            return "Menu Navigation"

        if post_action_hold_active:
            return "Post Action Hold"

        if interaction_mode not in {"", "FreeMove"}:
            return interaction_mode

        if control_active and smoothed_cursor_point is not None:
            if movement_mode == "PrecisionMode":
                return "Precision Move"
            if movement_mode == "DragMode":
                return "Drag Move"
            if movement_mode == "MenuNavigationMode":
                return "Menu Navigation"
            return "Cursor Control Active"

        return "Hand Detected"
