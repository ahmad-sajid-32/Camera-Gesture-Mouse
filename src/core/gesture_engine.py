"""
File: src/core/gesture_engine.py

Purpose:
- Interpret Phase 2 cursor-movement intent from the latest hand-tracking result.
- Interpret Phase 5 interaction intent from the latest hand-tracking result.
- Extract required control landmarks from the detected hand.
- Build the active control region inside the camera frame.
- Map fingertip movement from camera space into screen space.
- Decide whether cursor control should remain active or stop safely when the
  hand is lost.
- Decide whether thumb-middle and thumb-pinky pinches are valid click gestures.
- Decide whether a second valid left-click gesture falls inside the configured
  double-click time window.
- Decide when action lock, menu mode, post-action hold, drag, and keyboard
  command gestures should apply.

Current Scope:
- Single-hand cursor movement only
- Index fingertip extraction through configurable landmark index
- Active control region generation
- Camera-space to screen-space mapping
- Hand-loss timeout handling
- Left click via thumb-middle pinch
- Right click via thumb-pinky pinch
- Double-click timing support
- Drag start / drag active / drag release support
- Closed-palm keyboard command support
- Ambiguity blocking
- Stability gating
- Precision-mode, menu-mode, and action-lock intent generation only

Out of Scope:
- Scroll logic
- Multi-hand control arbitration
- Mouse event emission
- Smoothing execution
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config.settings import AppSettings
from src.core.state import ClickSnapshot, CursorControlSnapshot, TrackerSnapshot
from src.utils.math_utils import (
    Point2D,
    Rect,
    build_active_region,
    clamp_point_to_rect,
    distance_between_points,
    map_point_from_rect_to_rect,
    normalized_to_pixel_coordinates,
)


@dataclass(frozen=True, slots=True)
class CursorIntent:
    """
    Result of one cursor-interpretation step.

    Why this exists:
    - The main loop needs more than one value.
    - Later files need access to the active region, raw fingertip point,
      clamped control point, mapped screen target, and interaction state.
    - Returning one structured object is safer than returning loose tuples.
    """

    frame_timestamp_ms: int
    hand_detected: bool
    control_active: bool
    timed_out: bool
    status: str

    active_region: Rect
    raw_fingertip_point: Point2D | None
    clamped_control_point: Point2D | None
    mapped_screen_point: Point2D | None

    handedness_label: str

    movement_mode: str
    interaction_mode: str

    action_lock_active: bool
    menu_mode_active: bool
    post_action_hold_active: bool

    cursor_speed_pixels_per_second: float
    stability_anchor_point: Point2D | None
    stability_elapsed_ms: int


@dataclass(frozen=True, slots=True)
class ClickIntent:
    """
    Result of one click/drag-interpretation step.

    Why this exists:
    - Click and drag logic are stateful and time-based.
    - The main loop and overlay need one clean object that describes the latest
      left/right pinch, click, drag, and menu activation interpretation.

    Important rule:
    - This object describes whether an action should fire.
    - It does not emit the mouse event itself.
    """

    frame_timestamp_ms: int
    status: str

    left_click_state: str
    right_click_state: str

    left_pinch_active: bool
    right_pinch_active: bool

    left_normalized_pinch_distance: float | None
    right_normalized_pinch_distance: float | None
    ring_normalized_pinch_distance: float | None

    thumb_tip_point: Point2D | None
    middle_tip_point: Point2D | None
    ring_tip_point: Point2D | None
    pinky_tip_point: Point2D | None

    left_pinch_start_timestamp_ms: int
    right_pinch_start_timestamp_ms: int

    left_pinch_debounce_elapsed_ms: int
    right_pinch_debounce_elapsed_ms: int

    last_left_click_timestamp_ms: int
    last_right_click_timestamp_ms: int
    last_double_click_timestamp_ms: int

    double_click_armed: bool
    double_click_window_remaining_ms: int

    ambiguous_gesture_detected: bool
    dominant_channel: str
    left_dominance_margin_satisfied: bool
    right_dominance_margin_satisfied: bool

    action_triggered_this_frame: str
    last_action_emitted: str

    drag_primed: bool
    drag_active: bool
    drag_release_candidate_active: bool
    drag_release_elapsed_ms: int
    drag_start_timestamp_ms: int
    drag_reference_point: Point2D | None
    left_button_down_emitted: bool
    keyboard_gesture_active: bool
    keyboard_candidate: bool
    keyboard_dwell_elapsed_ms: int
    keyboard_cooldown_remaining_ms: int
    last_keyboard_trigger_timestamp_ms: int

    last_action_timestamp_ms: int
    last_menu_activation_timestamp_ms: int


@dataclass(frozen=True, slots=True)
class _ChannelEvaluation:
    """
    Internal result for one pinch channel.

    This is used to avoid duplicating the same debounce and state-machine logic
    for the right-click channel.
    """

    state: str
    pinch_active: bool
    pinch_start_timestamp_ms: int
    pinch_debounce_elapsed_ms: int
    click_ready_on_release: bool
    released_this_frame: bool


class GestureEngine:
    """
    Interpret cursor movement and click/drag intent from the latest tracker snapshot.

    Design rule:
    - This class decides where the cursor should try to go.
    - This class decides whether a click/drag action should be triggered.
    - It does not smooth movement.
    - It does not move the OS cursor.
    - It does not emit mouse events directly.
    """

    def __init__(self, settings: AppSettings) -> None:
        """
        Initialize the interpretation engine.

        Args:
            settings:
                Central immutable application settings.
        """
        self._settings = settings
        self._cursor_settings = settings.cursor_control
        self._click_settings = settings.click_control
        self._interaction_settings = settings.interaction_control
        self._keyboard_settings = settings.keyboard_command

    def build_cursor_intent(
        self,
        tracker_snapshot: TrackerSnapshot,
        previous_cursor_snapshot: CursorControlSnapshot,
        previous_click_snapshot: ClickSnapshot,
        frame_width: int,
        frame_height: int,
        screen_bounds: Rect,
        current_timestamp_ms: int,
    ) -> CursorIntent:
        """
        Build the current cursor intent from the latest tracker snapshot.

        Args:
            tracker_snapshot:
                Latest tracker output from shared state.
            previous_cursor_snapshot:
                The previous cursor/interactions snapshot from shared state.
            previous_click_snapshot:
                The previous click/drag snapshot from shared state.
            frame_width:
                Current camera frame width in pixels.
            frame_height:
                Current camera frame height in pixels.
            screen_bounds:
                Resolved screen bounds used for camera-to-screen mapping.
            current_timestamp_ms:
                Current main-loop timestamp in milliseconds.

        Returns:
            CursorIntent describing whether control is active and, if so,
            which screen-space point should be targeted.

        Core rules:
        - If no valid fingertip is available, do not emit a mapped target point.
        - If the hand has been missing longer than the configured timeout,
          mark the result as timed out and inactive.
        - If a fingertip is available, clamp it to the active region and map it
          into screen space.
        - Movement/interaction modes are derived from previous click state
          because the click state machine owns action-lock, menu mode,
          post-action hold, and drag transitions.
        """
        active_region = build_active_region(
            frame_width=frame_width,
            frame_height=frame_height,
            padding_x_ratio=self._cursor_settings.active_region_padding_x_ratio,
            padding_y_ratio=self._cursor_settings.active_region_padding_y_ratio,
        )

        raw_fingertip_point = self._extract_hand_landmark_point(
            tracker_snapshot=tracker_snapshot,
            landmark_index=self._cursor_settings.control_landmark_index,
            frame_width=frame_width,
            frame_height=frame_height,
        )

        if raw_fingertip_point is None:
            timed_out = self._has_hand_loss_timed_out(
                current_timestamp_ms=current_timestamp_ms,
                last_hand_seen_timestamp_ms=previous_cursor_snapshot.last_hand_seen_timestamp_ms,
            )

            return CursorIntent(
                frame_timestamp_ms=current_timestamp_ms,
                hand_detected=False,
                control_active=False,
                timed_out=timed_out,
                status="Hand Lost" if timed_out else "Waiting For Hand",
                active_region=active_region,
                raw_fingertip_point=None,
                clamped_control_point=None,
                mapped_screen_point=None,
                handedness_label=tracker_snapshot.handedness_label,
                movement_mode="TravelMode",
                interaction_mode="HandLost" if timed_out else "FreeMove",
                action_lock_active=False,
                menu_mode_active=False,
                post_action_hold_active=False,
                cursor_speed_pixels_per_second=0.0,
                stability_anchor_point=None,
                stability_elapsed_ms=0,
            )

        clamped_control_point = clamp_point_to_rect(
            point=raw_fingertip_point,
            rect=active_region,
        )

        mapped_screen_point = map_point_from_rect_to_rect(
            point=clamped_control_point,
            source_rect=active_region,
            target_rect=screen_bounds,
        )

        stability_anchor_point, stability_elapsed_ms = self._compute_stability_state(
            mapped_screen_point=mapped_screen_point,
            previous_cursor_snapshot=previous_cursor_snapshot,
            current_timestamp_ms=current_timestamp_ms,
        )

        menu_mode_active = self._is_menu_mode_active(
            current_timestamp_ms=current_timestamp_ms,
            previous_click_snapshot=previous_click_snapshot,
        )
        post_action_hold_active = self._is_post_action_hold_active(
            current_timestamp_ms=current_timestamp_ms,
            previous_click_snapshot=previous_click_snapshot,
        )
        action_lock_active = self._is_action_lock_active(
            previous_click_snapshot=previous_click_snapshot,
            menu_mode_active=menu_mode_active,
            post_action_hold_active=post_action_hold_active,
        )

        movement_mode, interaction_mode = self._derive_movement_and_interaction_modes(
            previous_cursor_snapshot=previous_cursor_snapshot,
            previous_click_snapshot=previous_click_snapshot,
            menu_mode_active=menu_mode_active,
            post_action_hold_active=post_action_hold_active,
            action_lock_active=action_lock_active,
            stability_elapsed_ms=stability_elapsed_ms,
        )

        return CursorIntent(
            frame_timestamp_ms=current_timestamp_ms,
            hand_detected=True,
            control_active=True,
            timed_out=False,
            status=interaction_mode,
            active_region=active_region,
            raw_fingertip_point=raw_fingertip_point,
            clamped_control_point=clamped_control_point,
            mapped_screen_point=mapped_screen_point,
            handedness_label=tracker_snapshot.handedness_label,
            movement_mode=movement_mode,
            interaction_mode=interaction_mode,
            action_lock_active=action_lock_active,
            menu_mode_active=menu_mode_active,
            post_action_hold_active=post_action_hold_active,
            cursor_speed_pixels_per_second=previous_cursor_snapshot.cursor_speed_pixels_per_second,
            stability_anchor_point=stability_anchor_point,
            stability_elapsed_ms=stability_elapsed_ms,
        )

    def build_click_intent(
        self,
        tracker_snapshot: TrackerSnapshot,
        previous_click_snapshot: ClickSnapshot,
        previous_cursor_snapshot: CursorControlSnapshot,
        frame_width: int,
        frame_height: int,
        current_timestamp_ms: int,
    ) -> ClickIntent:
        """
        Build the current click/drag intent from the latest tracker snapshot.

        Args:
            tracker_snapshot:
                Latest tracker output from shared state.
            previous_click_snapshot:
                The previous click-state snapshot from shared state.
            previous_cursor_snapshot:
                The previous cursor/interactions snapshot from shared state.
            frame_width:
                Current camera frame width in pixels.
            frame_height:
                Current camera frame height in pixels.
            current_timestamp_ms:
                Current main-loop timestamp in milliseconds.

        Returns:
            ClickIntent describing whether a left-click, right-click,
            double-click continuation, drag start, drag release, or keyboard
            command should fire.

        Core rules:
        - Left click is thumb + middle finger.
        - Right click is thumb + pinky finger.
        - Both distances are normalized by a hand-scale reference distance.
        - Hysteresis is applied through separate start and release thresholds.
        - A click is only committed after debounce time is satisfied and then
          the pinch is released.
        - Drag branches before normal left-click emission by waiting for a
          sustained left pinch hold.
        - Active drag remains sticky until release grace expires.
        - Ambiguous simultaneous pinches are blocked when configured.
        - Closed palm is treated as a separate keyboard-command gesture.
        - A second valid left-click release inside the double-click window
          becomes a double-click continuation action.
        """
        thumb_tip_point = self._extract_hand_landmark_point(
            tracker_snapshot=tracker_snapshot,
            landmark_index=self._click_settings.thumb_tip_landmark_index,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        middle_tip_point = self._extract_hand_landmark_point(
            tracker_snapshot=tracker_snapshot,
            landmark_index=self._click_settings.left_click_finger_landmark_index,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        ring_tip_point = self._extract_hand_landmark_point(
            tracker_snapshot=tracker_snapshot,
            landmark_index=16,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        pinky_tip_point = self._extract_hand_landmark_point(
            tracker_snapshot=tracker_snapshot,
            landmark_index=self._click_settings.right_click_finger_landmark_index,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        hand_scale_point_a = self._extract_hand_landmark_point(
            tracker_snapshot=tracker_snapshot,
            landmark_index=self._click_settings.hand_scale_anchor_a_index,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        hand_scale_point_b = self._extract_hand_landmark_point(
            tracker_snapshot=tracker_snapshot,
            landmark_index=self._click_settings.hand_scale_anchor_b_index,
            frame_width=frame_width,
            frame_height=frame_height,
        )

        double_click_window_remaining_ms = self._compute_double_click_window_remaining_ms(
            current_timestamp_ms=current_timestamp_ms,
            previous_click_snapshot=previous_click_snapshot,
        )
        double_click_armed = double_click_window_remaining_ms > 0

        last_left_click_timestamp_ms = previous_click_snapshot.last_left_click_timestamp_ms
        last_right_click_timestamp_ms = previous_click_snapshot.last_right_click_timestamp_ms
        last_double_click_timestamp_ms = previous_click_snapshot.last_double_click_timestamp_ms
        last_action_timestamp_ms = previous_click_snapshot.last_action_timestamp_ms
        last_menu_activation_timestamp_ms = (
            previous_click_snapshot.last_menu_activation_timestamp_ms
        )
        last_keyboard_trigger_timestamp_ms = (
            previous_click_snapshot.last_keyboard_trigger_timestamp_ms
        )
        last_action_emitted = previous_click_snapshot.last_action_emitted
        keyboard_cooldown_remaining_ms = self._compute_keyboard_cooldown_remaining_ms(
            current_timestamp_ms=current_timestamp_ms,
            last_keyboard_trigger_timestamp_ms=last_keyboard_trigger_timestamp_ms,
        )

        if (
            thumb_tip_point is None
            or hand_scale_point_a is None
            or hand_scale_point_b is None
        ):
            return self._build_no_hand_click_intent(
                current_timestamp_ms=current_timestamp_ms,
                previous_click_snapshot=previous_click_snapshot,
                thumb_tip_point=thumb_tip_point,
                middle_tip_point=middle_tip_point,
                ring_tip_point=ring_tip_point,
                pinky_tip_point=pinky_tip_point,
                double_click_armed=double_click_armed,
                double_click_window_remaining_ms=double_click_window_remaining_ms,
                keyboard_cooldown_remaining_ms=keyboard_cooldown_remaining_ms,
            )

        hand_scale_distance = distance_between_points(
            hand_scale_point_a,
            hand_scale_point_b,
        )

        if hand_scale_distance <= 0:
            return ClickIntent(
                frame_timestamp_ms=current_timestamp_ms,
                status="Invalid Hand Scale",
                left_click_state="Idle",
                right_click_state="Idle",
                left_pinch_active=False,
                right_pinch_active=False,
                left_normalized_pinch_distance=None,
                right_normalized_pinch_distance=None,
                ring_normalized_pinch_distance=None,
                thumb_tip_point=thumb_tip_point,
                middle_tip_point=middle_tip_point,
                ring_tip_point=ring_tip_point,
                pinky_tip_point=pinky_tip_point,
                left_pinch_start_timestamp_ms=-1,
                right_pinch_start_timestamp_ms=-1,
                left_pinch_debounce_elapsed_ms=0,
                right_pinch_debounce_elapsed_ms=0,
                last_left_click_timestamp_ms=last_left_click_timestamp_ms,
                last_right_click_timestamp_ms=last_right_click_timestamp_ms,
                last_double_click_timestamp_ms=last_double_click_timestamp_ms,
                double_click_armed=double_click_armed,
                double_click_window_remaining_ms=double_click_window_remaining_ms,
                ambiguous_gesture_detected=False,
                dominant_channel="None",
                left_dominance_margin_satisfied=False,
                right_dominance_margin_satisfied=False,
                action_triggered_this_frame="None",
                last_action_emitted=last_action_emitted,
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
                keyboard_cooldown_remaining_ms=keyboard_cooldown_remaining_ms,
                last_keyboard_trigger_timestamp_ms=last_keyboard_trigger_timestamp_ms,
                last_action_timestamp_ms=last_action_timestamp_ms,
                last_menu_activation_timestamp_ms=last_menu_activation_timestamp_ms,
            )

        stability_gate_satisfied = self._is_stability_gate_satisfied(
            previous_cursor_snapshot=previous_cursor_snapshot
        )

        post_action_hold_active = self._is_post_action_hold_active(
            current_timestamp_ms=current_timestamp_ms,
            previous_click_snapshot=previous_click_snapshot,
        )
        suppress_actions_for_post_hold = (
            self._interaction_settings.suppress_actions_during_post_hold
            and post_action_hold_active
            and not previous_click_snapshot.drag_active
        )

        left_normalized_pinch_distance = self._compute_normalized_distance(
            point_a=thumb_tip_point,
            point_b=middle_tip_point,
            hand_scale_distance=hand_scale_distance,
        )
        right_normalized_pinch_distance = self._compute_normalized_distance(
            point_a=thumb_tip_point,
            point_b=pinky_tip_point,
            hand_scale_distance=hand_scale_distance,
        )
        ring_normalized_pinch_distance = self._compute_normalized_distance(
            point_a=thumb_tip_point,
            point_b=ring_tip_point,
            hand_scale_distance=hand_scale_distance,
        )

        left_dominance_margin_satisfied = self._is_left_channel_dominant(
            left_normalized_pinch_distance=left_normalized_pinch_distance,
            right_normalized_pinch_distance=right_normalized_pinch_distance,
            ring_normalized_pinch_distance=ring_normalized_pinch_distance,
        )
        right_dominance_margin_satisfied = self._is_right_channel_dominant(
            left_normalized_pinch_distance=left_normalized_pinch_distance,
            right_normalized_pinch_distance=right_normalized_pinch_distance,
        )
        dominant_channel = self._derive_dominant_channel(
            left_normalized_pinch_distance=left_normalized_pinch_distance,
            right_normalized_pinch_distance=right_normalized_pinch_distance,
            ring_normalized_pinch_distance=ring_normalized_pinch_distance,
            left_dominance_margin_satisfied=left_dominance_margin_satisfied,
            right_dominance_margin_satisfied=right_dominance_margin_satisfied,
        )

        left_pinch_active = (
            left_normalized_pinch_distance is not None
            and left_dominance_margin_satisfied
            and self._is_channel_pinch_active(
                normalized_pinch_distance=left_normalized_pinch_distance,
                previous_state=previous_click_snapshot.left_click_state,
                start_threshold=self._click_settings.left_pinch_start_threshold,
                release_threshold=self._click_settings.left_pinch_release_threshold,
            )
        )
        right_pinch_active = (
            right_normalized_pinch_distance is not None
            and right_dominance_margin_satisfied
            and self._is_channel_pinch_active(
                normalized_pinch_distance=right_normalized_pinch_distance,
                previous_state=previous_click_snapshot.right_click_state,
                start_threshold=self._click_settings.right_pinch_start_threshold,
                release_threshold=self._click_settings.right_pinch_release_threshold,
            )
        )

        ambiguous_gesture_detected = self._is_ambiguous_gesture_detected(
            left_normalized_pinch_distance=left_normalized_pinch_distance,
            right_normalized_pinch_distance=right_normalized_pinch_distance,
            ring_normalized_pinch_distance=ring_normalized_pinch_distance,
            previous_click_snapshot=previous_click_snapshot,
        )
        keyboard_gesture_active = self._is_closed_palm_gesture_active(
            tracker_snapshot=tracker_snapshot,
            frame_width=frame_width,
            frame_height=frame_height,
            hand_scale_distance=hand_scale_distance,
        )

        if ambiguous_gesture_detected:
            return ClickIntent(
                frame_timestamp_ms=current_timestamp_ms,
                status="Ambiguous Gesture",
                left_click_state="Ambiguous",
                right_click_state="Ambiguous",
                left_pinch_active=True,
                right_pinch_active=True,
                left_normalized_pinch_distance=left_normalized_pinch_distance,
                right_normalized_pinch_distance=right_normalized_pinch_distance,
                ring_normalized_pinch_distance=ring_normalized_pinch_distance,
                thumb_tip_point=thumb_tip_point,
                middle_tip_point=middle_tip_point,
                ring_tip_point=ring_tip_point,
                pinky_tip_point=pinky_tip_point,
                left_pinch_start_timestamp_ms=-1,
                right_pinch_start_timestamp_ms=-1,
                left_pinch_debounce_elapsed_ms=0,
                right_pinch_debounce_elapsed_ms=0,
                last_left_click_timestamp_ms=last_left_click_timestamp_ms,
                last_right_click_timestamp_ms=last_right_click_timestamp_ms,
                last_double_click_timestamp_ms=last_double_click_timestamp_ms,
                double_click_armed=double_click_armed,
                double_click_window_remaining_ms=double_click_window_remaining_ms,
                ambiguous_gesture_detected=True,
                dominant_channel=dominant_channel,
                left_dominance_margin_satisfied=left_dominance_margin_satisfied,
                right_dominance_margin_satisfied=right_dominance_margin_satisfied,
                action_triggered_this_frame="None",
                last_action_emitted=last_action_emitted,
                drag_primed=False,
                drag_active=False,
                drag_release_candidate_active=False,
                drag_release_elapsed_ms=0,
                drag_start_timestamp_ms=-1,
                drag_reference_point=None,
                left_button_down_emitted=False,
                keyboard_gesture_active=keyboard_gesture_active,
                keyboard_candidate=False,
                keyboard_dwell_elapsed_ms=0,
                keyboard_cooldown_remaining_ms=keyboard_cooldown_remaining_ms,
                last_keyboard_trigger_timestamp_ms=last_keyboard_trigger_timestamp_ms,
                last_action_timestamp_ms=last_action_timestamp_ms,
                last_menu_activation_timestamp_ms=last_menu_activation_timestamp_ms,
            )

        if suppress_actions_for_post_hold:
            return ClickIntent(
                frame_timestamp_ms=current_timestamp_ms,
                status="Post Action Hold",
                left_click_state="Idle",
                right_click_state="Idle",
                left_pinch_active=left_pinch_active,
                right_pinch_active=right_pinch_active,
                left_normalized_pinch_distance=left_normalized_pinch_distance,
                right_normalized_pinch_distance=right_normalized_pinch_distance,
                ring_normalized_pinch_distance=ring_normalized_pinch_distance,
                thumb_tip_point=thumb_tip_point,
                middle_tip_point=middle_tip_point,
                ring_tip_point=ring_tip_point,
                pinky_tip_point=pinky_tip_point,
                left_pinch_start_timestamp_ms=-1,
                right_pinch_start_timestamp_ms=-1,
                left_pinch_debounce_elapsed_ms=0,
                right_pinch_debounce_elapsed_ms=0,
                last_left_click_timestamp_ms=last_left_click_timestamp_ms,
                last_right_click_timestamp_ms=last_right_click_timestamp_ms,
                last_double_click_timestamp_ms=last_double_click_timestamp_ms,
                double_click_armed=double_click_armed,
                double_click_window_remaining_ms=double_click_window_remaining_ms,
                ambiguous_gesture_detected=False,
                dominant_channel=dominant_channel,
                left_dominance_margin_satisfied=left_dominance_margin_satisfied,
                right_dominance_margin_satisfied=right_dominance_margin_satisfied,
                action_triggered_this_frame="None",
                last_action_emitted=last_action_emitted,
                drag_primed=False,
                drag_active=False,
                drag_release_candidate_active=False,
                drag_release_elapsed_ms=0,
                drag_start_timestamp_ms=-1,
                drag_reference_point=None,
                left_button_down_emitted=False,
                keyboard_gesture_active=keyboard_gesture_active,
                keyboard_candidate=False,
                keyboard_dwell_elapsed_ms=0,
                keyboard_cooldown_remaining_ms=keyboard_cooldown_remaining_ms,
                last_keyboard_trigger_timestamp_ms=last_keyboard_trigger_timestamp_ms,
                last_action_timestamp_ms=last_action_timestamp_ms,
                last_menu_activation_timestamp_ms=last_menu_activation_timestamp_ms,
            )

        left_cooldown_remaining_ms = self._compute_click_cooldown_remaining_ms(
            current_timestamp_ms=current_timestamp_ms,
            last_click_timestamp_ms=last_left_click_timestamp_ms,
        )
        right_cooldown_remaining_ms = self._compute_click_cooldown_remaining_ms(
            current_timestamp_ms=current_timestamp_ms,
            last_click_timestamp_ms=last_right_click_timestamp_ms,
        )

        right_eval = self._evaluate_release_click_channel(
            pinch_active=right_pinch_active,
            previous_state=previous_click_snapshot.right_click_state,
            previous_pinch_start_timestamp_ms=previous_click_snapshot.right_pinch_start_timestamp_ms,
            current_timestamp_ms=current_timestamp_ms,
            debounce_ms=self._click_settings.right_pinch_debounce_ms,
            cooldown_remaining_ms=right_cooldown_remaining_ms,
        )

        action_triggered_this_frame = "None"

        left_click_state = "Idle"
        right_click_state = right_eval.state

        left_pinch_start_timestamp_ms = -1
        right_pinch_start_timestamp_ms = right_eval.pinch_start_timestamp_ms

        left_pinch_debounce_elapsed_ms = 0
        right_pinch_debounce_elapsed_ms = right_eval.pinch_debounce_elapsed_ms

        drag_primed = False
        drag_active = False
        drag_release_candidate_active = False
        drag_release_elapsed_ms = 0
        drag_start_timestamp_ms = -1
        drag_reference_point = None
        left_button_down_emitted = False
        keyboard_candidate = False
        keyboard_dwell_elapsed_ms = 0

        if previous_click_snapshot.drag_active or previous_click_snapshot.left_button_down_emitted:
            if self._is_drag_hold_active(
                left_normalized_pinch_distance=left_normalized_pinch_distance,
                left_dominance_margin_satisfied=left_dominance_margin_satisfied,
            ):
                left_click_state = "DragActive"
                drag_active = True
                drag_start_timestamp_ms = (
                    previous_click_snapshot.drag_start_timestamp_ms
                    if previous_click_snapshot.drag_start_timestamp_ms >= 0
                    else current_timestamp_ms
                )
                drag_reference_point = previous_click_snapshot.drag_reference_point
                left_button_down_emitted = previous_click_snapshot.left_button_down_emitted
            else:
                delta_ms = max(
                    0,
                    current_timestamp_ms - previous_click_snapshot.frame_timestamp_ms,
                )
                drag_release_candidate_active = True
                drag_release_elapsed_ms = (
                    previous_click_snapshot.drag_release_elapsed_ms
                    if previous_click_snapshot.drag_release_candidate_active
                    else 0
                ) + delta_ms

                if drag_release_elapsed_ms < self._click_settings.drag_release_grace_ms:
                    left_click_state = "DragReleaseGrace"
                    drag_active = True
                    drag_start_timestamp_ms = (
                        previous_click_snapshot.drag_start_timestamp_ms
                        if previous_click_snapshot.drag_start_timestamp_ms >= 0
                        else current_timestamp_ms
                    )
                    drag_reference_point = previous_click_snapshot.drag_reference_point
                    left_button_down_emitted = previous_click_snapshot.left_button_down_emitted
                else:
                    left_click_state = "Released"
                    action_triggered_this_frame = "drag_release"
                    last_action_emitted = "drag_release"
                    last_action_timestamp_ms = current_timestamp_ms
                    drag_release_candidate_active = False
                    drag_release_elapsed_ms = 0

                    double_click_armed = False
                    double_click_window_remaining_ms = 0

        else:
            (
                left_click_state,
                left_pinch_start_timestamp_ms,
                left_pinch_debounce_elapsed_ms,
                drag_primed,
                drag_active,
                drag_start_timestamp_ms,
                drag_reference_point,
                left_button_down_emitted,
                action_triggered_this_frame,
                last_action_emitted,
                last_left_click_timestamp_ms,
                last_double_click_timestamp_ms,
                double_click_armed,
                double_click_window_remaining_ms,
                last_action_timestamp_ms,
            ) = self._evaluate_left_action_channel(
                left_pinch_active=left_pinch_active,
                previous_click_snapshot=previous_click_snapshot,
                previous_cursor_snapshot=previous_cursor_snapshot,
                current_timestamp_ms=current_timestamp_ms,
                stability_gate_satisfied=stability_gate_satisfied,
                left_cooldown_remaining_ms=left_cooldown_remaining_ms,
                double_click_armed=double_click_armed,
                double_click_window_remaining_ms=double_click_window_remaining_ms,
                last_left_click_timestamp_ms=last_left_click_timestamp_ms,
                last_double_click_timestamp_ms=last_double_click_timestamp_ms,
                last_action_emitted=last_action_emitted,
                last_action_timestamp_ms=last_action_timestamp_ms,
            )

        if (
            action_triggered_this_frame == "None"
            and not drag_active
            and not drag_primed
            and right_eval.click_ready_on_release
            and right_eval.released_this_frame
        ):
            action_triggered_this_frame = "right_click"
            last_action_emitted = "right_click"
            last_right_click_timestamp_ms = current_timestamp_ms
            last_action_timestamp_ms = current_timestamp_ms

            if self._interaction_settings.menu_mode_enabled:
                last_menu_activation_timestamp_ms = current_timestamp_ms

            double_click_armed = False
            double_click_window_remaining_ms = 0

        keyboard_zone_satisfied = self._is_keyboard_command_zone_satisfied(
            tracker_snapshot=tracker_snapshot,
            frame_width=frame_width,
            frame_height=frame_height,
        )

        if (
            action_triggered_this_frame == "None"
            and not drag_active
            and not drag_primed
            and not left_pinch_active
            and not right_pinch_active
            and keyboard_gesture_active
            and keyboard_cooldown_remaining_ms == 0
            and keyboard_zone_satisfied
            and (
                not self._keyboard_settings.require_stability_gate
                or stability_gate_satisfied
            )
        ):
            keyboard_candidate = True
            if previous_click_snapshot.keyboard_candidate and previous_click_snapshot.frame_timestamp_ms >= 0:
                keyboard_dwell_elapsed_ms = (
                    previous_click_snapshot.keyboard_dwell_elapsed_ms
                    + max(
                        0,
                        current_timestamp_ms - previous_click_snapshot.frame_timestamp_ms,
                    )
                )
            else:
                keyboard_dwell_elapsed_ms = 0

            if keyboard_dwell_elapsed_ms >= self._keyboard_settings.dwell_ms:
                action_triggered_this_frame = "open_keyboard"
                last_action_emitted = "open_keyboard"
                last_action_timestamp_ms = current_timestamp_ms
                last_keyboard_trigger_timestamp_ms = current_timestamp_ms
                keyboard_cooldown_remaining_ms = self._keyboard_settings.cooldown_ms
                keyboard_candidate = False
                keyboard_dwell_elapsed_ms = self._keyboard_settings.dwell_ms
                double_click_armed = False
                double_click_window_remaining_ms = 0

        status = self._derive_click_status(
            action_triggered_this_frame=action_triggered_this_frame,
            left_state=left_click_state,
            right_state=right_click_state,
            drag_active=drag_active,
            drag_primed=drag_primed,
            double_click_armed=double_click_armed,
            ambiguous_gesture_detected=False,
            keyboard_candidate=keyboard_candidate,
            keyboard_cooldown_remaining_ms=keyboard_cooldown_remaining_ms,
        )

        return ClickIntent(
            frame_timestamp_ms=current_timestamp_ms,
            status=status,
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
            left_pinch_debounce_elapsed_ms=left_pinch_debounce_elapsed_ms,
            right_pinch_debounce_elapsed_ms=right_pinch_debounce_elapsed_ms,
            last_left_click_timestamp_ms=last_left_click_timestamp_ms,
            last_right_click_timestamp_ms=last_right_click_timestamp_ms,
            last_double_click_timestamp_ms=last_double_click_timestamp_ms,
            double_click_armed=double_click_armed,
            double_click_window_remaining_ms=double_click_window_remaining_ms,
            ambiguous_gesture_detected=False,
            dominant_channel=dominant_channel,
            left_dominance_margin_satisfied=left_dominance_margin_satisfied,
            right_dominance_margin_satisfied=right_dominance_margin_satisfied,
            action_triggered_this_frame=action_triggered_this_frame,
            last_action_emitted=last_action_emitted,
            drag_primed=drag_primed,
            drag_active=drag_active,
            drag_release_candidate_active=drag_release_candidate_active,
            drag_release_elapsed_ms=drag_release_elapsed_ms,
            drag_start_timestamp_ms=drag_start_timestamp_ms,
            drag_reference_point=drag_reference_point,
            left_button_down_emitted=left_button_down_emitted,
            keyboard_gesture_active=keyboard_gesture_active,
            keyboard_candidate=keyboard_candidate,
            keyboard_dwell_elapsed_ms=keyboard_dwell_elapsed_ms,
            keyboard_cooldown_remaining_ms=keyboard_cooldown_remaining_ms,
            last_keyboard_trigger_timestamp_ms=last_keyboard_trigger_timestamp_ms,
            last_action_timestamp_ms=last_action_timestamp_ms,
            last_menu_activation_timestamp_ms=last_menu_activation_timestamp_ms,
        )

    def _evaluate_left_action_channel(
        self,
        left_pinch_active: bool,
        previous_click_snapshot: ClickSnapshot,
        previous_cursor_snapshot: CursorControlSnapshot,
        current_timestamp_ms: int,
        stability_gate_satisfied: bool,
        left_cooldown_remaining_ms: int,
        double_click_armed: bool,
        double_click_window_remaining_ms: int,
        last_left_click_timestamp_ms: int,
        last_double_click_timestamp_ms: int,
        last_action_emitted: str,
        last_action_timestamp_ms: int,
    ) -> tuple[
        str,
        int,
        int,
        bool,
        bool,
        int,
        Point2D | None,
        bool,
        str,
        str,
        int,
        int,
        bool,
        int,
        int,
    ]:
        """
        Evaluate the left-action channel.

        Important rule:
        - Left click is committed on release after debounce and stability.
        - Drag branches before normal click emission by waiting for a sustained hold.
        """
        previous_state = previous_click_snapshot.left_click_state
        pinch_start_timestamp_ms = previous_click_snapshot.left_pinch_start_timestamp_ms
        pinch_debounce_elapsed_ms = 0
        drag_primed = False
        drag_active = False
        drag_start_timestamp_ms = -1
        drag_reference_point: Point2D | None = None
        left_button_down_emitted = False
        action_triggered_this_frame = "None"

        if not left_pinch_active:
            if previous_state == "ReadyToClick":
                if double_click_armed:
                    action_triggered_this_frame = "double_click_extra_tap"
                    last_action_emitted = "double_click_extra_tap"
                    last_left_click_timestamp_ms = current_timestamp_ms
                    last_double_click_timestamp_ms = current_timestamp_ms
                    last_action_timestamp_ms = current_timestamp_ms
                    double_click_armed = False
                    double_click_window_remaining_ms = 0
                    return (
                        "ClickTriggered",
                        -1,
                        0,
                        False,
                        False,
                        -1,
                        None,
                        False,
                        action_triggered_this_frame,
                        last_action_emitted,
                        last_left_click_timestamp_ms,
                        last_double_click_timestamp_ms,
                        double_click_armed,
                        double_click_window_remaining_ms,
                        last_action_timestamp_ms,
                    )

                action_triggered_this_frame = "left_click"
                last_action_emitted = "left_click"
                last_left_click_timestamp_ms = current_timestamp_ms
                last_action_timestamp_ms = current_timestamp_ms
                double_click_armed = True
                double_click_window_remaining_ms = (
                    self._click_settings.double_click_window_ms
                )

                return (
                    "ClickTriggered",
                    -1,
                    0,
                    False,
                    False,
                    -1,
                    None,
                    False,
                    action_triggered_this_frame,
                    last_action_emitted,
                    last_left_click_timestamp_ms,
                    last_double_click_timestamp_ms,
                    double_click_armed,
                    double_click_window_remaining_ms,
                    last_action_timestamp_ms,
                )

            if previous_state not in {"Idle", "Released"}:
                return (
                    "Released",
                    -1,
                    0,
                    False,
                    False,
                    -1,
                    None,
                    False,
                    action_triggered_this_frame,
                    last_action_emitted,
                    last_left_click_timestamp_ms,
                    last_double_click_timestamp_ms,
                    double_click_armed,
                    double_click_window_remaining_ms,
                    last_action_timestamp_ms,
                )

            return (
                "Idle",
                -1,
                0,
                False,
                False,
                -1,
                None,
                False,
                action_triggered_this_frame,
                last_action_emitted,
                last_left_click_timestamp_ms,
                last_double_click_timestamp_ms,
                double_click_armed,
                double_click_window_remaining_ms,
                last_action_timestamp_ms,
            )

        if left_cooldown_remaining_ms > 0:
            return (
                "Cooldown",
                -1,
                0,
                False,
                False,
                -1,
                None,
                False,
                action_triggered_this_frame,
                last_action_emitted,
                last_left_click_timestamp_ms,
                last_double_click_timestamp_ms,
                double_click_armed,
                double_click_window_remaining_ms,
                last_action_timestamp_ms,
            )

        if previous_state in {"PinchCandidate", "ReadyToClick", "DragPrimed"} and pinch_start_timestamp_ms >= 0:
            pinch_start_timestamp_ms = previous_click_snapshot.left_pinch_start_timestamp_ms
        else:
            pinch_start_timestamp_ms = current_timestamp_ms

        pinch_debounce_elapsed_ms = max(
            0,
            current_timestamp_ms - pinch_start_timestamp_ms,
        )

        if not stability_gate_satisfied:
            return (
                "PinchCandidate",
                pinch_start_timestamp_ms,
                pinch_debounce_elapsed_ms,
                False,
                False,
                -1,
                None,
                False,
                action_triggered_this_frame,
                last_action_emitted,
                last_left_click_timestamp_ms,
                last_double_click_timestamp_ms,
                double_click_armed,
                double_click_window_remaining_ms,
                last_action_timestamp_ms,
            )

        if (
            self._click_settings.drag_enabled
            and pinch_debounce_elapsed_ms >= self._click_settings.drag_start_hold_ms
        ):
            drag_reference_point = (
                previous_cursor_snapshot.smoothed_cursor_point
                or previous_cursor_snapshot.mapped_target_point
            )
            drag_active = True
            drag_start_timestamp_ms = current_timestamp_ms
            left_button_down_emitted = True
            action_triggered_this_frame = "drag_start"
            last_action_emitted = "drag_start"
            last_action_timestamp_ms = current_timestamp_ms
            double_click_armed = False
            double_click_window_remaining_ms = 0

            return (
                "DragActive",
                pinch_start_timestamp_ms,
                pinch_debounce_elapsed_ms,
                False,
                drag_active,
                drag_start_timestamp_ms,
                drag_reference_point,
                left_button_down_emitted,
                action_triggered_this_frame,
                last_action_emitted,
                last_left_click_timestamp_ms,
                last_double_click_timestamp_ms,
                double_click_armed,
                double_click_window_remaining_ms,
                last_action_timestamp_ms,
            )

        if pinch_debounce_elapsed_ms >= self._click_settings.left_pinch_debounce_ms:
            drag_primed = self._click_settings.drag_enabled
            return (
                "ReadyToClick",
                pinch_start_timestamp_ms,
                pinch_debounce_elapsed_ms,
                drag_primed,
                False,
                -1,
                None,
                False,
                action_triggered_this_frame,
                last_action_emitted,
                last_left_click_timestamp_ms,
                last_double_click_timestamp_ms,
                double_click_armed,
                double_click_window_remaining_ms,
                last_action_timestamp_ms,
            )

        return (
            "PinchCandidate",
            pinch_start_timestamp_ms,
            pinch_debounce_elapsed_ms,
            False,
            False,
            -1,
            None,
            False,
            action_triggered_this_frame,
            last_action_emitted,
            last_left_click_timestamp_ms,
            last_double_click_timestamp_ms,
            double_click_armed,
            double_click_window_remaining_ms,
            last_action_timestamp_ms,
        )

    def _evaluate_release_click_channel(
        self,
        pinch_active: bool,
        previous_state: str,
        previous_pinch_start_timestamp_ms: int,
        current_timestamp_ms: int,
        debounce_ms: int,
        cooldown_remaining_ms: int,
    ) -> _ChannelEvaluation:
        """
        Evaluate one release-based click channel.

        Channel rules:
        - If pinch is not active, the state returns to Idle/Released.
        - If the pinch was previously ready and is now released, the caller may
          emit the click.
        - If cooldown is active before a fresh trigger, the state becomes Cooldown.
        - Otherwise the pinch must satisfy debounce time before it becomes
          ReadyToClick and can later click on release.
        """
        if not pinch_active:
            return _ChannelEvaluation(
                state="Released" if previous_state not in {"Idle", "Released"} else "Idle",
                pinch_active=False,
                pinch_start_timestamp_ms=-1,
                pinch_debounce_elapsed_ms=0,
                click_ready_on_release=previous_state == "ReadyToClick",
                released_this_frame=previous_state not in {"Idle", "Released"},
            )

        if cooldown_remaining_ms > 0:
            return _ChannelEvaluation(
                state="Cooldown",
                pinch_active=True,
                pinch_start_timestamp_ms=-1,
                pinch_debounce_elapsed_ms=0,
                click_ready_on_release=False,
                released_this_frame=False,
            )

        pinch_start_timestamp_ms = previous_pinch_start_timestamp_ms
        if previous_state not in {"PinchCandidate", "ReadyToClick"} or pinch_start_timestamp_ms < 0:
            pinch_start_timestamp_ms = current_timestamp_ms

        pinch_debounce_elapsed_ms = max(
            0,
            current_timestamp_ms - pinch_start_timestamp_ms,
        )

        if pinch_debounce_elapsed_ms >= debounce_ms:
            return _ChannelEvaluation(
                state="ReadyToClick",
                pinch_active=True,
                pinch_start_timestamp_ms=pinch_start_timestamp_ms,
                pinch_debounce_elapsed_ms=pinch_debounce_elapsed_ms,
                click_ready_on_release=False,
                released_this_frame=False,
            )

        return _ChannelEvaluation(
            state="PinchCandidate",
            pinch_active=True,
            pinch_start_timestamp_ms=pinch_start_timestamp_ms,
            pinch_debounce_elapsed_ms=pinch_debounce_elapsed_ms,
            click_ready_on_release=False,
            released_this_frame=False,
        )

    def _build_no_hand_click_intent(
        self,
        current_timestamp_ms: int,
        previous_click_snapshot: ClickSnapshot,
        thumb_tip_point: Point2D | None,
        middle_tip_point: Point2D | None,
        ring_tip_point: Point2D | None,
        pinky_tip_point: Point2D | None,
        double_click_armed: bool,
        double_click_window_remaining_ms: int,
        keyboard_cooldown_remaining_ms: int,
    ) -> ClickIntent:
        """
        Build the click intent for missing-hand cases.

        Special rule:
        - If drag is active and the left button is already down, hand loss must
          produce a drag release intent so the system does not get stuck.
        """
        action_triggered_this_frame = "None"
        last_action_emitted = previous_click_snapshot.last_action_emitted
        last_action_timestamp_ms = previous_click_snapshot.last_action_timestamp_ms

        drag_active = False
        drag_primed = False
        left_button_down_emitted = False

        if previous_click_snapshot.drag_active or previous_click_snapshot.left_button_down_emitted:
            action_triggered_this_frame = "drag_release"
            last_action_emitted = "drag_release"
            last_action_timestamp_ms = current_timestamp_ms

        return ClickIntent(
            frame_timestamp_ms=current_timestamp_ms,
            status="No Hand",
            left_click_state="Released" if action_triggered_this_frame == "drag_release" else "Idle",
            right_click_state="Idle",
            left_pinch_active=False,
            right_pinch_active=False,
            left_normalized_pinch_distance=None,
            right_normalized_pinch_distance=None,
            ring_normalized_pinch_distance=None,
            thumb_tip_point=thumb_tip_point,
            middle_tip_point=middle_tip_point,
            ring_tip_point=ring_tip_point,
            pinky_tip_point=pinky_tip_point,
            left_pinch_start_timestamp_ms=-1,
            right_pinch_start_timestamp_ms=-1,
            left_pinch_debounce_elapsed_ms=0,
            right_pinch_debounce_elapsed_ms=0,
            last_left_click_timestamp_ms=previous_click_snapshot.last_left_click_timestamp_ms,
            last_right_click_timestamp_ms=previous_click_snapshot.last_right_click_timestamp_ms,
            last_double_click_timestamp_ms=previous_click_snapshot.last_double_click_timestamp_ms,
            double_click_armed=double_click_armed,
            double_click_window_remaining_ms=double_click_window_remaining_ms,
            ambiguous_gesture_detected=False,
            dominant_channel="None",
            left_dominance_margin_satisfied=False,
            right_dominance_margin_satisfied=False,
            action_triggered_this_frame=action_triggered_this_frame,
            last_action_emitted=last_action_emitted,
            drag_primed=drag_primed,
            drag_active=drag_active,
            drag_release_candidate_active=False,
            drag_release_elapsed_ms=0,
            drag_start_timestamp_ms=-1,
            drag_reference_point=None,
            left_button_down_emitted=left_button_down_emitted,
            keyboard_gesture_active=False,
            keyboard_candidate=False,
            keyboard_dwell_elapsed_ms=0,
            keyboard_cooldown_remaining_ms=keyboard_cooldown_remaining_ms,
            last_keyboard_trigger_timestamp_ms=previous_click_snapshot.last_keyboard_trigger_timestamp_ms,
            last_action_timestamp_ms=last_action_timestamp_ms,
            last_menu_activation_timestamp_ms=previous_click_snapshot.last_menu_activation_timestamp_ms,
        )

    def _is_left_channel_dominant(
        self,
        left_normalized_pinch_distance: float | None,
        right_normalized_pinch_distance: float | None,
        ring_normalized_pinch_distance: float | None,
    ) -> bool:
        """
        Return whether the middle-finger lane clearly dominates competing lanes.
        """
        if left_normalized_pinch_distance is None:
            return False

        return (
            self._dominates_channel(
                primary_distance=left_normalized_pinch_distance,
                competing_distance=right_normalized_pinch_distance,
                required_margin=self._click_settings.left_dominance_margin,
            )
            and self._dominates_channel(
                primary_distance=left_normalized_pinch_distance,
                competing_distance=ring_normalized_pinch_distance,
                required_margin=self._click_settings.left_dominance_margin,
            )
        )

    def _is_right_channel_dominant(
        self,
        left_normalized_pinch_distance: float | None,
        right_normalized_pinch_distance: float | None,
    ) -> bool:
        """
        Return whether the pinky lane clearly dominates the middle-finger lane.
        """
        if right_normalized_pinch_distance is None:
            return False

        return self._dominates_channel(
            primary_distance=right_normalized_pinch_distance,
            competing_distance=left_normalized_pinch_distance,
            required_margin=self._click_settings.right_dominance_margin,
        )

    @staticmethod
    def _dominates_channel(
        primary_distance: float | None,
        competing_distance: float | None,
        required_margin: float,
    ) -> bool:
        """
        Return whether one normalized pinch distance clearly beats another.
        """
        if primary_distance is None:
            return False

        if competing_distance is None:
            return True

        return primary_distance <= (competing_distance - required_margin)

    def _derive_dominant_channel(
        self,
        left_normalized_pinch_distance: float | None,
        right_normalized_pinch_distance: float | None,
        ring_normalized_pinch_distance: float | None,
        left_dominance_margin_satisfied: bool,
        right_dominance_margin_satisfied: bool,
    ) -> str:
        """
        Derive a small human-readable dominant-channel label for debug output.
        """
        if left_dominance_margin_satisfied:
            return "Left"

        if right_dominance_margin_satisfied:
            return "Right"

        candidates = {
            "Left": left_normalized_pinch_distance,
            "Right": right_normalized_pinch_distance,
            "RingRef": ring_normalized_pinch_distance,
        }
        valid_candidates = {
            label: distance
            for label, distance in candidates.items()
            if distance is not None
        }

        if not valid_candidates:
            return "None"

        return min(valid_candidates, key=valid_candidates.get)

    def _is_ambiguous_gesture_detected(
        self,
        left_normalized_pinch_distance: float | None,
        right_normalized_pinch_distance: float | None,
        ring_normalized_pinch_distance: float | None,
        previous_click_snapshot: ClickSnapshot,
    ) -> bool:
        """
        Return whether competing channels are too close to trust this frame.
        """
        if (
            not self._click_settings.block_ambiguous_multi_pinch
            or previous_click_snapshot.drag_active
        ):
            return False

        left_vs_right_is_close = (
            left_normalized_pinch_distance is not None
            and right_normalized_pinch_distance is not None
            and left_normalized_pinch_distance <= self._click_settings.left_pinch_release_threshold
            and right_normalized_pinch_distance <= self._click_settings.right_pinch_release_threshold
            and abs(left_normalized_pinch_distance - right_normalized_pinch_distance)
            < min(
                self._click_settings.left_dominance_margin,
                self._click_settings.right_dominance_margin,
            )
        )

        left_vs_ring_is_close = (
            left_normalized_pinch_distance is not None
            and ring_normalized_pinch_distance is not None
            and left_normalized_pinch_distance <= self._click_settings.left_pinch_release_threshold
            and ring_normalized_pinch_distance <= self._click_settings.left_pinch_release_threshold
            and abs(left_normalized_pinch_distance - ring_normalized_pinch_distance)
            < self._click_settings.left_dominance_margin
        )

        return left_vs_right_is_close or left_vs_ring_is_close

    def _is_drag_hold_active(
        self,
        left_normalized_pinch_distance: float | None,
        left_dominance_margin_satisfied: bool,
    ) -> bool:
        """
        Return whether the active drag channel should still be considered held.
        """
        if left_normalized_pinch_distance is None or not left_dominance_margin_satisfied:
            return False

        return (
            left_normalized_pinch_distance
            <= self._click_settings.drag_active_release_threshold
        )

    def _is_closed_palm_gesture_active(
        self,
        tracker_snapshot: TrackerSnapshot,
        frame_width: int,
        frame_height: int,
        hand_scale_distance: float,
    ) -> bool:
        """
        Return whether the current hand shape looks like a closed palm.
        """
        if not self._keyboard_settings.enabled or hand_scale_distance <= 0:
            return False

        index_tip = self._extract_hand_landmark_point(tracker_snapshot, 8, frame_width, frame_height)
        index_pip = self._extract_hand_landmark_point(tracker_snapshot, 6, frame_width, frame_height)
        middle_tip = self._extract_hand_landmark_point(tracker_snapshot, 12, frame_width, frame_height)
        middle_pip = self._extract_hand_landmark_point(tracker_snapshot, 10, frame_width, frame_height)
        ring_tip = self._extract_hand_landmark_point(tracker_snapshot, 16, frame_width, frame_height)
        ring_pip = self._extract_hand_landmark_point(tracker_snapshot, 14, frame_width, frame_height)
        pinky_tip = self._extract_hand_landmark_point(tracker_snapshot, 20, frame_width, frame_height)
        pinky_pip = self._extract_hand_landmark_point(tracker_snapshot, 18, frame_width, frame_height)
        wrist_point = self._extract_hand_landmark_point(tracker_snapshot, 0, frame_width, frame_height)
        middle_mcp = self._extract_hand_landmark_point(tracker_snapshot, 9, frame_width, frame_height)

        required_points = (
            index_tip,
            index_pip,
            middle_tip,
            middle_pip,
            ring_tip,
            ring_pip,
            pinky_tip,
            pinky_pip,
            wrist_point,
            middle_mcp,
        )
        if any(point is None for point in required_points):
            return False

        assert index_tip is not None
        assert index_pip is not None
        assert middle_tip is not None
        assert middle_pip is not None
        assert ring_tip is not None
        assert ring_pip is not None
        assert pinky_tip is not None
        assert pinky_pip is not None
        assert wrist_point is not None
        assert middle_mcp is not None

        folded_fingers = all(
            fingertip.y > pip_joint.y
            for fingertip, pip_joint in (
                (index_tip, index_pip),
                (middle_tip, middle_pip),
                (ring_tip, ring_pip),
                (pinky_tip, pinky_pip),
            )
        )
        if not folded_fingers:
            return False

        palm_center = Point2D(
            x=(wrist_point.x + middle_mcp.x) / 2.0,
            y=(wrist_point.y + middle_mcp.y) / 2.0,
        )
        average_tip_distance = (
            distance_between_points(index_tip, palm_center)
            + distance_between_points(middle_tip, palm_center)
            + distance_between_points(ring_tip, palm_center)
            + distance_between_points(pinky_tip, palm_center)
        ) / 4.0

        return average_tip_distance <= (hand_scale_distance * 1.15)

    def _is_keyboard_command_zone_satisfied(
        self,
        tracker_snapshot: TrackerSnapshot,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        """
        Return whether the optional keyboard trigger zone is satisfied.
        """
        if not self._keyboard_settings.use_trigger_zone:
            return True

        anchor_point = self._extract_hand_landmark_point(
            tracker_snapshot=tracker_snapshot,
            landmark_index=9,
            frame_width=frame_width,
            frame_height=frame_height,
        ) or self._extract_hand_landmark_point(
            tracker_snapshot=tracker_snapshot,
            landmark_index=0,
            frame_width=frame_width,
            frame_height=frame_height,
        )

        if anchor_point is None:
            return False

        trigger_zone = Rect(
            left=frame_width * self._keyboard_settings.trigger_zone_padding_x_ratio,
            top=0.0,
            right=frame_width * (1.0 - self._keyboard_settings.trigger_zone_padding_x_ratio),
            bottom=frame_height * self._keyboard_settings.trigger_zone_top_ratio,
        )

        return (
            trigger_zone.left <= anchor_point.x <= trigger_zone.right
            and trigger_zone.top <= anchor_point.y <= trigger_zone.bottom
        )

    def _compute_keyboard_cooldown_remaining_ms(
        self,
        current_timestamp_ms: int,
        last_keyboard_trigger_timestamp_ms: int,
    ) -> int:
        """
        Return the remaining keyboard-command cooldown in milliseconds.
        """
        if last_keyboard_trigger_timestamp_ms < 0:
            return 0

        elapsed_ms = current_timestamp_ms - last_keyboard_trigger_timestamp_ms
        remaining_ms = self._keyboard_settings.cooldown_ms - elapsed_ms
        return max(0, remaining_ms)

    def _extract_hand_landmark_point(
        self,
        tracker_snapshot: TrackerSnapshot,
        landmark_index: int,
        frame_width: int,
        frame_height: int,
    ) -> Point2D | None:
        """
        Extract one landmark point from the first detected hand.

        Why this is defensive:
        - The tracker result can be empty or partially missing.
        - This method should return None instead of crashing when the expected
          structure is absent.
        """
        result = tracker_snapshot.result

        if (
            result is None
            or not hasattr(result, "hand_landmarks")
            or not result.hand_landmarks
        ):
            return None

        first_hand = result.hand_landmarks[0]
        if not first_hand:
            return None

        if landmark_index < 0 or landmark_index >= len(first_hand):
            return None

        landmark = first_hand[landmark_index]
        if landmark is None:
            return None

        return normalized_to_pixel_coordinates(
            normalized_x=landmark.x,
            normalized_y=landmark.y,
            frame_width=frame_width,
            frame_height=frame_height,
        )

    def _has_hand_loss_timed_out(
        self,
        current_timestamp_ms: int,
        last_hand_seen_timestamp_ms: int,
    ) -> bool:
        """
        Return whether the hand-loss timeout window has expired.

        Behavior:
        - If no hand has ever been seen, return False.
        - If the elapsed time since the last valid hand exceeds the configured
          timeout, return True.
        """
        if last_hand_seen_timestamp_ms < 0:
            return False

        elapsed_ms = current_timestamp_ms - last_hand_seen_timestamp_ms
        return elapsed_ms > self._cursor_settings.hand_loss_timeout_ms

    def _compute_normalized_distance(
        self,
        point_a: Point2D | None,
        point_b: Point2D | None,
        hand_scale_distance: float,
    ) -> float | None:
        """
        Compute normalized distance between two points.

        Why this exists:
        - Click thresholds must not depend only on raw pixel distance.
        - Hand size on screen changes with camera distance.
        """
        if point_a is None or point_b is None or hand_scale_distance <= 0:
            return None

        return distance_between_points(point_a, point_b) / hand_scale_distance

    def _is_channel_pinch_active(
        self,
        normalized_pinch_distance: float,
        previous_state: str,
        start_threshold: float,
        release_threshold: float,
    ) -> bool:
        """
        Return whether a pinch channel should be considered active.

        Hysteresis rule:
        - Use the tighter start threshold when entering pinch from Idle.
        - Use the looser release threshold while already inside pinch-related
          states so the signal does not flap on and off near one boundary.
        """
        if previous_state in {
            "PinchCandidate",
            "ReadyToClick",
            "DragPrimed",
            "DragActive",
            "Cooldown",
        }:
            return normalized_pinch_distance <= release_threshold

        return normalized_pinch_distance <= start_threshold

    def _compute_click_cooldown_remaining_ms(
        self,
        current_timestamp_ms: int,
        last_click_timestamp_ms: int,
    ) -> int:
        """
        Return the remaining generic click cooldown in milliseconds.

        Behavior:
        - If no click has happened yet, cooldown is zero.
        - If the cooldown has fully elapsed, return zero.
        """
        if last_click_timestamp_ms < 0:
            return 0

        elapsed_ms = current_timestamp_ms - last_click_timestamp_ms
        remaining_ms = self._click_settings.click_cooldown_ms - elapsed_ms
        return max(0, remaining_ms)

    def _compute_double_click_window_remaining_ms(
        self,
        current_timestamp_ms: int,
        previous_click_snapshot: ClickSnapshot,
    ) -> int:
        """
        Return the remaining double-click window in milliseconds.

        Behavior:
        - The window is only meaningful when a previous left click armed it.
        - If the window fully elapsed, return zero.
        """
        if not previous_click_snapshot.double_click_armed:
            return 0

        if previous_click_snapshot.last_left_click_timestamp_ms < 0:
            return 0

        elapsed_ms = (
            current_timestamp_ms - previous_click_snapshot.last_left_click_timestamp_ms
        )
        remaining_ms = self._click_settings.double_click_window_ms - elapsed_ms
        return max(0, remaining_ms)

    def _compute_stability_state(
        self,
        mapped_screen_point: Point2D,
        previous_cursor_snapshot: CursorControlSnapshot,
        current_timestamp_ms: int,
    ) -> tuple[Point2D, int]:
        """
        Compute the current stability anchor and dwell duration.

        Why this exists:
        - Phase 5 action commitment requires positional stability, not only
          gesture validity.
        """
        previous_anchor = previous_cursor_snapshot.stability_anchor_point
        previous_frame_timestamp_ms = previous_cursor_snapshot.frame_timestamp_ms

        if previous_anchor is None:
            return mapped_screen_point, 0

        distance_from_anchor = distance_between_points(previous_anchor, mapped_screen_point)
        delta_ms = max(0, current_timestamp_ms - previous_frame_timestamp_ms)

        if distance_from_anchor <= self._interaction_settings.stability_radius_pixels:
            return previous_anchor, previous_cursor_snapshot.stability_elapsed_ms + delta_ms

        return mapped_screen_point, 0

    def _is_stability_gate_satisfied(
        self,
        previous_cursor_snapshot: CursorControlSnapshot,
    ) -> bool:
        """
        Return whether the stability gate is satisfied.

        Gate rule:
        - The cursor is considered stable when either:
          - its recent speed is already low enough, or
          - it has stayed inside the configured stability radius long enough.
        """
        if (
            previous_cursor_snapshot.cursor_speed_pixels_per_second
            <= self._cursor_settings.precision_speed_threshold_pixels_per_second
        ):
            return True

        return (
            previous_cursor_snapshot.stability_elapsed_ms
            >= self._interaction_settings.stability_dwell_ms
        )

    def _is_menu_mode_active(
        self,
        current_timestamp_ms: int,
        previous_click_snapshot: ClickSnapshot,
    ) -> bool:
        """
        Return whether menu-navigation mode should still be active.
        """
        if not self._interaction_settings.menu_mode_enabled:
            return False

        if previous_click_snapshot.last_menu_activation_timestamp_ms < 0:
            return False

        elapsed_ms = (
            current_timestamp_ms - previous_click_snapshot.last_menu_activation_timestamp_ms
        )
        return elapsed_ms <= self._cursor_settings.menu_mode_timeout_ms

    def _is_post_action_hold_active(
        self,
        current_timestamp_ms: int,
        previous_click_snapshot: ClickSnapshot,
    ) -> bool:
        """
        Return whether a post-action stabilization hold is active.
        """
        if previous_click_snapshot.last_action_timestamp_ms < 0:
            return False

        elapsed_ms = current_timestamp_ms - previous_click_snapshot.last_action_timestamp_ms
        last_action = previous_click_snapshot.last_action_emitted

        if last_action in {"left_click", "double_click_extra_tap"}:
            return elapsed_ms <= self._interaction_settings.post_left_click_hold_ms

        if last_action == "right_click":
            return elapsed_ms <= self._interaction_settings.post_right_click_hold_ms

        if last_action == "drag_release":
            return elapsed_ms <= self._interaction_settings.post_drag_release_hold_ms

        return False

    def _is_action_lock_active(
        self,
        previous_click_snapshot: ClickSnapshot,
        menu_mode_active: bool,
        post_action_hold_active: bool,
    ) -> bool:
        """
        Return whether action lock should be active.

        Rule:
        - Action lock is used only during priming/commit preparation.
        - It is not used during drag-active, menu-navigation, or post-action-hold.
        """
        if not self._interaction_settings.action_lock_enabled:
            return False

        if previous_click_snapshot.drag_active:
            return False

        if menu_mode_active or post_action_hold_active:
            return False

        if previous_click_snapshot.drag_primed:
            return True

        if previous_click_snapshot.left_pinch_active and previous_click_snapshot.left_click_state in {
            "PinchCandidate",
            "ReadyToClick",
        }:
            return True

        if previous_click_snapshot.right_pinch_active and previous_click_snapshot.right_click_state in {
            "PinchCandidate",
            "ReadyToClick",
        }:
            return True

        return False

    def _derive_movement_and_interaction_modes(
        self,
        previous_cursor_snapshot: CursorControlSnapshot,
        previous_click_snapshot: ClickSnapshot,
        menu_mode_active: bool,
        post_action_hold_active: bool,
        action_lock_active: bool,
        stability_elapsed_ms: int,
    ) -> tuple[str, str]:
        """
        Derive the current movement mode and interaction mode.
        """
        if previous_click_snapshot.drag_active:
            return "DragMode", "DragActive"

        if menu_mode_active:
            return "MenuNavigationMode", "MenuNavigation"

        if post_action_hold_active:
            return "PrecisionMode", "PostActionHold"

        if action_lock_active:
            if previous_click_snapshot.drag_primed:
                return "PrecisionMode", "DragPrimed"

            if previous_click_snapshot.right_pinch_active:
                return "PrecisionMode", "RightPrimed"

            if previous_click_snapshot.left_pinch_active:
                return "PrecisionMode", "LeftPrimed"

            return "PrecisionMode", "ActionLocked"

        should_use_precision = (
            previous_cursor_snapshot.cursor_speed_pixels_per_second
            <= self._cursor_settings.precision_speed_threshold_pixels_per_second
            or stability_elapsed_ms >= self._interaction_settings.stability_dwell_ms
        )

        if should_use_precision:
            return "PrecisionMode", "PrecisionMove"

        return "TravelMode", "FreeMove"

    def _derive_click_status(
        self,
        action_triggered_this_frame: str,
        left_state: str,
        right_state: str,
        drag_active: bool,
        drag_primed: bool,
        double_click_armed: bool,
        ambiguous_gesture_detected: bool,
        keyboard_candidate: bool,
        keyboard_cooldown_remaining_ms: int,
    ) -> str:
        """
        Derive a small human-readable click/drag status.
        """
        if ambiguous_gesture_detected:
            return "Ambiguous Gesture"

        if action_triggered_this_frame == "drag_start":
            return "Drag Started"

        if action_triggered_this_frame == "drag_release":
            return "Drag Released"

        if action_triggered_this_frame == "right_click":
            return "Right Click Triggered"

        if action_triggered_this_frame == "double_click_extra_tap":
            return "Double Click Triggered"

        if action_triggered_this_frame == "left_click":
            return "Left Click Triggered"

        if action_triggered_this_frame == "open_keyboard":
            return "Keyboard Opened"

        if drag_active:
            return "Drag Active"

        if drag_primed:
            return "Drag Primed"

        if left_state == "DragReleaseGrace":
            return "Drag Release Grace"

        if left_state == "PinchCandidate":
            return "Left Pinch Candidate"

        if right_state == "PinchCandidate":
            return "Right Pinch Candidate"

        if left_state == "ReadyToClick":
            return "Left Ready To Click"

        if right_state == "ReadyToClick":
            return "Right Ready To Click"

        if left_state == "Cooldown" or right_state == "Cooldown":
            return "Click Cooldown"

        if keyboard_candidate:
            return "Keyboard Candidate"

        if keyboard_cooldown_remaining_ms > 0:
            return "Keyboard Cooldown"

        if double_click_armed:
            return "Double Click Armed"

        return "Idle"
