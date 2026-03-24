"""
File: src/ui/overlay.py

Purpose:
- Render the live visual overlay on top of the camera frame.
- Draw detected hand landmarks, hand connections, handedness labels,
  and debug text for the preview window.
- Extend the Phase 1 overlay with Phase 2 cursor-movement debug visuals.
- Extend the overlay further with Phase 5 click, drag, precision-mode,
  menu-mode, and action-lock debug visuals.

Current Scope:
- Draw hand landmarks
- Draw landmark connections
- Draw handedness labels
- Draw status text
- Draw FPS text when provided
- Draw the Phase 2 active control region
- Draw the raw fingertip point and clamped control point
- Draw cursor-control debug text
- Draw Phase 5 left-pinch points and line
- Draw Phase 5 right-pinch points and line
- Draw Phase 5 click-debug text
- Draw double-click, ambiguity, drag, interaction-mode,
  menu-mode, action-lock, and stability debug text

Out of Scope:
- Scroll visualization
- Multi-hand ownership arbitration UI
- Calibration UI
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.config.settings import OverlaySettings
from src.core.state import ClickSnapshot, CursorControlSnapshot, TrackerSnapshot
from src.utils.math_utils import Point2D, Rect


class OverlayRenderer:
    """
    Render debug overlays for the camera preview.

    Design rule:
    - This class only draws on frames.
    - It does not own camera state.
    - It does not own tracker lifecycle.
    - It does not interpret gestures.
    """

    _TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
    _TEXT_SCALE = 0.7
    _TEXT_THICKNESS = 2
    _TEXT_COLOR = (255, 255, 255)
    _TEXT_LINE_TYPE = cv2.LINE_AA

    _LABEL_BG_COLOR = (0, 0, 0)
    _LABEL_PADDING_X = 8
    _LABEL_PADDING_Y = 6
    _TEXT_LINE_HEIGHT = 28
    _TOP_MARGIN = 18
    _LEFT_MARGIN = 16

    _LANDMARK_COLOR = (0, 0, 255)
    _CONNECTION_COLOR = (0, 0, 0)
    _LANDMARK_RADIUS = 5
    _LANDMARK_THICKNESS = -1
    _CONNECTION_THICKNESS = 2

    _CONTROL_REGION_COLOR = (255, 255, 0)
    _CONTROL_REGION_THICKNESS = 2

    _RAW_POINT_COLOR = (0, 255, 255)
    _RAW_POINT_RADIUS = 7

    _CONTROL_POINT_COLOR = (0, 255, 0)
    _CONTROL_POINT_RADIUS = 7

    _THUMB_POINT_COLOR = (255, 0, 255)
    _MIDDLE_POINT_COLOR = (255, 128, 0)
    _RING_POINT_COLOR = (0, 165, 255)
    _PINKY_POINT_COLOR = (255, 0, 0)

    _CLICK_POINT_RADIUS = 7

    _LEFT_PINCH_LINE_COLOR = (255, 255, 255)
    _RIGHT_PINCH_LINE_COLOR = (0, 255, 255)
    _PINCH_LINE_THICKNESS = 2

    _POINT_OUTLINE_COLOR = (0, 0, 0)
    _POINT_OUTLINE_THICKNESS = 2
    _CONTROL_LINE_COLOR = (255, 255, 255)
    _CONTROL_LINE_THICKNESS = 1

    _STABILITY_ANCHOR_COLOR = (255, 0, 0)
    _STABILITY_ANCHOR_RADIUS = 6
    _STABILITY_RING_RADIUS = 14
    _STABILITY_RING_THICKNESS = 1

    # Standard 21-point hand skeleton connection pairs.
    _HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
        (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
        (0, 5), (5, 6), (6, 7), (7, 8),         # index
        (5, 9), (9, 10), (10, 11), (11, 12),    # middle
        (9, 13), (13, 14), (14, 15), (15, 16),  # ring
        (13, 17), (17, 18), (18, 19), (19, 20), # pinky
        (0, 17),                                # palm edge
    )

    def __init__(self, settings: OverlaySettings) -> None:
        """
        Initialize the overlay renderer.

        Args:
            settings:
                Overlay-related application settings.
        """
        self._settings = settings

    def render(
        self,
        frame: np.ndarray,
        tracker_snapshot: TrackerSnapshot,
        cursor_snapshot: CursorControlSnapshot | None = None,
        click_snapshot: ClickSnapshot | None = None,
        active_region: Rect | None = None,
        control_point: Point2D | None = None,
        fps: float | None = None,
    ) -> np.ndarray:
        """
        Render the full overlay for the current frame.

        Args:
            frame:
                The current BGR camera frame.
            tracker_snapshot:
                The latest tracker snapshot from shared state.
            cursor_snapshot:
                The latest cursor-control snapshot from shared state.
            click_snapshot:
                The latest click-control snapshot from shared state.
            active_region:
                The active camera control region.
            control_point:
                The fingertip point clamped to the active control region.
            fps:
                Optional frames-per-second value to display.

        Returns:
            A copied frame with overlays drawn on top.

        Why this returns a new frame:
        - It avoids silently mutating the caller's original frame.
        - That makes later debugging simpler because the render step is explicit.
        """
        rendered_frame = frame.copy()

        if self._settings.show_landmarks or self._settings.show_connections:
            self._draw_hand_landmarks(rendered_frame, tracker_snapshot)

        if self._settings.show_handedness:
            self._draw_handedness_labels(rendered_frame, tracker_snapshot)

        if self._settings.show_control_region and active_region is not None:
            self._draw_control_region(rendered_frame, active_region)

        if self._settings.show_control_points and cursor_snapshot is not None:
            self._draw_control_points(
                frame=rendered_frame,
                raw_point=cursor_snapshot.raw_fingertip_point,
                control_point=control_point,
            )

        if click_snapshot is not None:
            self._draw_phase5_click_visuals(
                frame=rendered_frame,
                click_snapshot=click_snapshot,
            )

        if self._settings.show_stability_debug_text and cursor_snapshot is not None:
            self._draw_stability_visuals(
                frame=rendered_frame,
                cursor_snapshot=cursor_snapshot,
            )

        if self._settings.show_status_text:
            self._draw_status_panel(
                frame=rendered_frame,
                tracker_snapshot=tracker_snapshot,
                cursor_snapshot=cursor_snapshot,
                click_snapshot=click_snapshot,
                fps=fps,
            )

        return rendered_frame

    def _draw_hand_landmarks(
        self,
        frame: np.ndarray,
        tracker_snapshot: TrackerSnapshot,
    ) -> None:
        """
        Draw landmarks and landmark connections for each detected hand.

        Why this method is defensive:
        - The app must continue running even when no hand is present.
        - The tracker result may be missing or partially empty.
        """
        result = tracker_snapshot.result
        if result is None or not hasattr(result, "hand_landmarks") or not result.hand_landmarks:
            return

        frame_height, frame_width = frame.shape[:2]

        for hand_landmarks in result.hand_landmarks:
            points = self._normalized_landmarks_to_pixel_points(
                hand_landmarks=hand_landmarks,
                frame_width=frame_width,
                frame_height=frame_height,
            )

            if self._settings.show_connections:
                self._draw_connections(frame, points)

            if self._settings.show_landmarks:
                self._draw_landmark_points(frame, points)

    def _draw_handedness_labels(
        self,
        frame: np.ndarray,
        tracker_snapshot: TrackerSnapshot,
    ) -> None:
        """
        Draw a handedness label near each detected hand.

        Label placement logic:
        - Use the first landmark of each hand as a stable anchor point.
        - Offset upward slightly so the label is readable and not placed
          directly on the landmark itself.
        """
        result = tracker_snapshot.result
        if (
            result is None
            or not hasattr(result, "hand_landmarks")
            or not result.hand_landmarks
            or not hasattr(result, "handedness")
        ):
            return

        frame_height, frame_width = frame.shape[:2]

        for hand_index, hand_landmarks in enumerate(result.hand_landmarks):
            if not hand_landmarks:
                continue

            label = self._extract_handedness_label_for_hand(result, hand_index)

            anchor = hand_landmarks[0]
            anchor_x = int(anchor.x * frame_width)
            anchor_y = int(anchor.y * frame_height) - 12

            anchor_x = max(0, min(anchor_x, frame_width - 1))
            anchor_y = max(24, min(anchor_y, frame_height - 1))

            self._draw_text_with_background(
                frame=frame,
                text=label,
                origin=(anchor_x, anchor_y),
            )

    def _draw_status_panel(
        self,
        frame: np.ndarray,
        tracker_snapshot: TrackerSnapshot,
        cursor_snapshot: CursorControlSnapshot | None,
        click_snapshot: ClickSnapshot | None,
        fps: float | None,
    ) -> None:
        """
        Draw high-level debug status text in the top-left corner.

        What is shown:
        - Detection status
        - Handedness summary
        - Latest tracker timestamp
        - FPS if provided
        - Cursor/interactions debug information when available
        - Click/drag debug information when available
        """
        status_text = (
            "Status: Hand Detected"
            if tracker_snapshot.hand_detected
            else "Status: No Hand"
        )
        handedness_text = f"Handedness: {tracker_snapshot.handedness_label}"
        timestamp_text = f"Tracker Timestamp: {tracker_snapshot.frame_timestamp_ms}"

        lines = [status_text, handedness_text, timestamp_text]

        if fps is not None and self._settings.show_fps:
            lines.append(f"FPS: {fps:.2f}")

        if self._settings.show_cursor_debug_text and cursor_snapshot is not None:
            lines.extend(
                [
                    f"Cursor Status: {cursor_snapshot.control_status}",
                    f"Cursor Active: {cursor_snapshot.control_active}",
                    (
                        "Raw Fingertip: "
                        f"{self._format_point(cursor_snapshot.raw_fingertip_point)}"
                    ),
                    (
                        "Mapped Target: "
                        f"{self._format_point(cursor_snapshot.mapped_target_point)}"
                    ),
                    (
                        "Smoothed Cursor: "
                        f"{self._format_point(cursor_snapshot.smoothed_cursor_point)}"
                    ),
                    f"Last Hand Seen: {cursor_snapshot.last_hand_seen_timestamp_ms}",
                ]
            )

        if self._settings.show_interaction_mode_debug_text and cursor_snapshot is not None:
            lines.extend(
                [
                    f"Movement Mode: {cursor_snapshot.movement_mode}",
                    f"Interaction Mode: {cursor_snapshot.interaction_mode}",
                ]
            )

        if self._settings.show_action_lock_debug_text and cursor_snapshot is not None:
            lines.extend(
                [
                    f"Action Lock: {cursor_snapshot.action_lock_active}",
                    f"Post Action Hold: {cursor_snapshot.post_action_hold_active}",
                ]
            )

        if self._settings.show_menu_mode_debug_text and cursor_snapshot is not None:
            lines.append(f"Menu Mode: {cursor_snapshot.menu_mode_active}")

        if self._settings.show_stability_debug_text and cursor_snapshot is not None:
            lines.extend(
                [
                    (
                        "Cursor Speed: "
                        f"{cursor_snapshot.cursor_speed_pixels_per_second:.1f} px/s"
                    ),
                    (
                        "Stability Anchor: "
                        f"{self._format_point(cursor_snapshot.stability_anchor_point)}"
                    ),
                    f"Stability Hold: {cursor_snapshot.stability_elapsed_ms} ms",
                ]
            )

        if self._settings.show_click_debug_text and click_snapshot is not None:
            lines.extend(
                [
                    f"Left State: {click_snapshot.left_click_state}",
                    f"Right State: {click_snapshot.right_click_state}",
                    f"Left Pinch Active: {click_snapshot.left_pinch_active}",
                    f"Right Pinch Active: {click_snapshot.right_pinch_active}",
                    (
                        "Left Pinch Distance: "
                        f"{self._format_distance(click_snapshot.left_normalized_pinch_distance)}"
                    ),
                    (
                        "Right Pinch Distance: "
                        f"{self._format_distance(click_snapshot.right_normalized_pinch_distance)}"
                    ),
                    (
                        "Ring Ref Distance: "
                        f"{self._format_distance(click_snapshot.ring_normalized_pinch_distance)}"
                    ),
                    f"Action This Frame: {click_snapshot.action_triggered_this_frame}",
                    f"Last Action: {click_snapshot.last_action_emitted}",
                    f"Last Left Click: {click_snapshot.last_left_click_timestamp_ms}",
                    f"Last Right Click: {click_snapshot.last_right_click_timestamp_ms}",
                ]
            )

            if self._settings.show_dominant_channel_debug_text:
                lines.extend(
                    [
                        f"Dominant Channel: {click_snapshot.dominant_channel}",
                        (
                            "Left Dominance OK: "
                            f"{click_snapshot.left_dominance_margin_satisfied}"
                        ),
                        (
                            "Right Dominance OK: "
                            f"{click_snapshot.right_dominance_margin_satisfied}"
                        ),
                    ]
                )

            if self._settings.show_double_click_debug_text:
                lines.extend(
                    [
                        f"Double Click Armed: {click_snapshot.double_click_armed}",
                        (
                            "Double Window Remaining: "
                            f"{click_snapshot.double_click_window_remaining_ms} ms"
                        ),
                        (
                            "Last Double Click: "
                            f"{click_snapshot.last_double_click_timestamp_ms}"
                        ),
                    ]
                )

            if self._settings.show_ambiguous_gesture_debug_text:
                lines.append(
                    f"Ambiguous Gesture: {click_snapshot.ambiguous_gesture_detected}"
                )

        if self._settings.show_drag_debug_text and click_snapshot is not None:
            lines.extend(
                [
                    f"Drag Primed: {click_snapshot.drag_primed}",
                    f"Drag Active: {click_snapshot.drag_active}",
                    f"Drag Start: {click_snapshot.drag_start_timestamp_ms}",
                    (
                        "Drag Ref Point: "
                        f"{self._format_point(click_snapshot.drag_reference_point)}"
                    ),
                    f"Left Button Down: {click_snapshot.left_button_down_emitted}",
                    f"Last Action Time: {click_snapshot.last_action_timestamp_ms}",
                ]
            )

            if self._settings.show_drag_persistence_debug_text:
                lines.extend(
                    [
                        (
                            "Drag Release Candidate: "
                            f"{click_snapshot.drag_release_candidate_active}"
                        ),
                        (
                            "Drag Release Elapsed: "
                            f"{click_snapshot.drag_release_elapsed_ms} ms"
                        ),
                    ]
                )

            if self._settings.show_keyboard_debug_text:
                lines.extend(
                    [
                        (
                            "Keyboard Gesture Active: "
                            f"{click_snapshot.keyboard_gesture_active}"
                        ),
                        f"Keyboard Candidate: {click_snapshot.keyboard_candidate}",
                        (
                            "Keyboard Dwell: "
                            f"{click_snapshot.keyboard_dwell_elapsed_ms} ms"
                        ),
                        (
                            "Keyboard Cooldown: "
                            f"{click_snapshot.keyboard_cooldown_remaining_ms} ms"
                        ),
                        (
                            "Last Keyboard Trigger: "
                            f"{click_snapshot.last_keyboard_trigger_timestamp_ms}"
                        ),
                    ]
                )

        current_y = self._TOP_MARGIN + 18

        for line in lines:
            self._draw_text_with_background(
                frame=frame,
                text=line,
                origin=(self._LEFT_MARGIN, current_y),
            )
            current_y += self._TEXT_LINE_HEIGHT

    def _draw_control_region(self, frame: np.ndarray, active_region: Rect) -> None:
        """
        Draw the active control region rectangle.

        Why this matters:
        - It lets you see the camera area that maps to the full screen.
        - Without this box, it is much harder to debug edge behavior.
        """
        top_left = (int(active_region.left), int(active_region.top))
        bottom_right = (int(active_region.right), int(active_region.bottom))

        cv2.rectangle(
            frame,
            top_left,
            bottom_right,
            self._CONTROL_REGION_COLOR,
            self._CONTROL_REGION_THICKNESS,
            cv2.LINE_AA,
        )

        self._draw_text_with_background(
            frame=frame,
            text="Control Region",
            origin=(top_left[0] + 8, max(24, top_left[1] - 8)),
        )

    def _draw_control_points(
        self,
        frame: np.ndarray,
        raw_point: Point2D | None,
        control_point: Point2D | None,
    ) -> None:
        """
        Draw the raw fingertip point and the clamped control point.

        Why both points are useful:
        - The raw point shows where the fingertip was detected.
        - The control point shows where the input was clamped inside the
          control region before mapping to the screen.
        """
        if raw_point is not None:
            self._draw_point_marker(
                frame=frame,
                point=raw_point,
                color=self._RAW_POINT_COLOR,
                radius=self._RAW_POINT_RADIUS,
                label="Raw",
            )

        if control_point is not None:
            self._draw_point_marker(
                frame=frame,
                point=control_point,
                color=self._CONTROL_POINT_COLOR,
                radius=self._CONTROL_POINT_RADIUS,
                label="Control",
            )

        if raw_point is not None and control_point is not None:
            start = (int(round(raw_point.x)), int(round(raw_point.y)))
            end = (int(round(control_point.x)), int(round(control_point.y)))

            cv2.line(
                frame,
                start,
                end,
                self._CONTROL_LINE_COLOR,
                self._CONTROL_LINE_THICKNESS,
                cv2.LINE_AA,
            )

    def _draw_phase5_click_visuals(
        self,
        frame: np.ndarray,
        click_snapshot: ClickSnapshot,
    ) -> None:
        """
        Draw Phase 5 click visuals.

        What is drawn:
        - Thumb marker
        - Middle marker for left action channel
        - Pinky marker for right action channel
        - Left pinch line (thumb-middle)
        - Right pinch line (thumb-pinky)

        Why this exists:
        - You need to see the exact points and lines driving click and drag logic.
        - Without this, debugging false actions becomes guesswork.
        """
        should_draw_thumb = (
            self._settings.show_left_pinch_points
            or self._settings.show_right_pinch_points
        )

        if should_draw_thumb and click_snapshot.thumb_tip_point is not None:
            self._draw_point_marker(
                frame=frame,
                point=click_snapshot.thumb_tip_point,
                color=self._THUMB_POINT_COLOR,
                radius=self._CLICK_POINT_RADIUS,
                label="Thumb",
            )

        if (
            self._settings.show_left_pinch_points
            and click_snapshot.middle_tip_point is not None
        ):
            self._draw_point_marker(
                frame=frame,
                point=click_snapshot.middle_tip_point,
                color=self._MIDDLE_POINT_COLOR,
                radius=self._CLICK_POINT_RADIUS,
                label="Middle",
            )

        if (
            self._settings.show_right_pinch_points
            and click_snapshot.pinky_tip_point is not None
        ):
            self._draw_point_marker(
                frame=frame,
                point=click_snapshot.pinky_tip_point,
                color=self._PINKY_POINT_COLOR,
                radius=self._CLICK_POINT_RADIUS,
                label="Pinky",
            )

        if self._settings.show_left_pinch_line:
            self._draw_pinch_line(
                frame=frame,
                start_point=click_snapshot.thumb_tip_point,
                end_point=click_snapshot.middle_tip_point,
                color=self._LEFT_PINCH_LINE_COLOR,
            )

        if self._settings.show_right_pinch_line:
            self._draw_pinch_line(
                frame=frame,
                start_point=click_snapshot.thumb_tip_point,
                end_point=click_snapshot.pinky_tip_point,
                color=self._RIGHT_PINCH_LINE_COLOR,
            )

    def _draw_stability_visuals(
        self,
        frame: np.ndarray,
        cursor_snapshot: CursorControlSnapshot,
    ) -> None:
        """
        Draw stability anchor visuals for Phase 5 debugging.

        Why this exists:
        - Stability gating is a new Phase 5 behavior.
        - A visible anchor makes it easier to understand why actions
          do or do not commit.
        """
        anchor = cursor_snapshot.stability_anchor_point
        if anchor is None:
            return

        center = (int(round(anchor.x)), int(round(anchor.y)))

        cv2.circle(
            frame,
            center,
            self._STABILITY_RING_RADIUS,
            self._STABILITY_ANCHOR_COLOR,
            self._STABILITY_RING_THICKNESS,
            cv2.LINE_AA,
        )

        cv2.circle(
            frame,
            center,
            self._STABILITY_ANCHOR_RADIUS,
            self._STABILITY_ANCHOR_COLOR,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

        self._draw_text_with_background(
            frame=frame,
            text="Stable",
            origin=(center[0] + 12, max(24, center[1] - 12)),
        )

    def _draw_pinch_line(
        self,
        frame: np.ndarray,
        start_point: Point2D | None,
        end_point: Point2D | None,
        color: tuple[int, int, int],
    ) -> None:
        """
        Draw a pinch line between two points.

        Why this exists:
        - It makes pinch tightening and release visually obvious.
        - Without the line, pinch-distance debugging becomes harder.
        """
        if start_point is None or end_point is None:
            return

        start = (int(round(start_point.x)), int(round(start_point.y)))
        end = (int(round(end_point.x)), int(round(end_point.y)))

        cv2.line(
            frame,
            start,
            end,
            color,
            self._PINCH_LINE_THICKNESS,
            cv2.LINE_AA,
        )

    def _draw_point_marker(
        self,
        frame: np.ndarray,
        point: Point2D,
        color: tuple[int, int, int],
        radius: int,
        label: str,
    ) -> None:
        """
        Draw a labeled point marker.

        Why the outline exists:
        - A solid colored circle can disappear on a noisy background.
        - The black outline makes it easier to see.
        """
        center = (int(round(point.x)), int(round(point.y)))

        cv2.circle(
            frame,
            center,
            radius + 2,
            self._POINT_OUTLINE_COLOR,
            thickness=self._POINT_OUTLINE_THICKNESS,
            lineType=cv2.LINE_AA,
        )

        cv2.circle(
            frame,
            center,
            radius,
            color,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )

        self._draw_text_with_background(
            frame=frame,
            text=label,
            origin=(center[0] + 10, max(24, center[1] - 10)),
        )

    def _draw_text_with_background(
        self,
        frame: np.ndarray,
        text: str,
        origin: tuple[int, int],
    ) -> None:
        """
        Draw readable text with a solid background rectangle.

        Why this helper exists:
        - Raw white text becomes unreadable on bright camera regions.
        - A small background box keeps debug text visible.
        """
        x, y = origin

        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            self._TEXT_FONT,
            self._TEXT_SCALE,
            self._TEXT_THICKNESS,
        )

        top_left = (
            x - self._LABEL_PADDING_X,
            y - text_height - self._LABEL_PADDING_Y,
        )
        bottom_right = (
            x + text_width + self._LABEL_PADDING_X,
            y + baseline + self._LABEL_PADDING_Y,
        )

        cv2.rectangle(frame, top_left, bottom_right, self._LABEL_BG_COLOR, thickness=-1)

        cv2.putText(
            frame,
            text,
            (x, y),
            self._TEXT_FONT,
            self._TEXT_SCALE,
            self._TEXT_COLOR,
            self._TEXT_THICKNESS,
            self._TEXT_LINE_TYPE,
        )

    def _draw_connections(
        self,
        frame: np.ndarray,
        points: list[tuple[int, int]],
    ) -> None:
        """
        Draw the standard hand skeleton connections.

        Invalid connections are skipped defensively.
        """
        for start_index, end_index in self._HAND_CONNECTIONS:
            if start_index >= len(points) or end_index >= len(points):
                continue

            start_point = points[start_index]
            end_point = points[end_index]

            cv2.line(
                frame,
                start_point,
                end_point,
                self._CONNECTION_COLOR,
                self._CONNECTION_THICKNESS,
                cv2.LINE_AA,
            )

    def _draw_landmark_points(
        self,
        frame: np.ndarray,
        points: list[tuple[int, int]],
    ) -> None:
        """
        Draw visible circles for all landmark points.
        """
        for point in points:
            cv2.circle(
                frame,
                point,
                self._LANDMARK_RADIUS,
                self._LANDMARK_COLOR,
                self._LANDMARK_THICKNESS,
                cv2.LINE_AA,
            )

    @staticmethod
    def _normalized_landmarks_to_pixel_points(
        hand_landmarks: list[Any],
        frame_width: int,
        frame_height: int,
    ) -> list[tuple[int, int]]:
        """
        Convert normalized landmark coordinates into image pixel points.

        Why clamping is required:
        - Normalized values should usually be in [0, 1], but defensive clamping
          prevents drawing code from producing invalid coordinates.
        """
        points: list[tuple[int, int]] = []

        for landmark in hand_landmarks:
            x = int(landmark.x * frame_width)
            y = int(landmark.y * frame_height)

            x = max(0, min(x, frame_width - 1))
            y = max(0, min(y, frame_height - 1))

            points.append((x, y))

        return points

    @staticmethod
    def _extract_handedness_label_for_hand(result: Any, hand_index: int) -> str:
        """
        Safely extract the handedness label for one detected hand.

        Fallback behavior:
        - Return 'Unknown' if the expected handedness structure is missing.
        """
        if not hasattr(result, "handedness") or not result.handedness:
            return "Unknown"

        if hand_index >= len(result.handedness):
            return "Unknown"

        hand_categories = result.handedness[hand_index]
        if not hand_categories:
            return "Unknown"

        first_category = hand_categories[0]
        category_name = getattr(first_category, "category_name", None)

        if not category_name:
            return "Unknown"

        return str(category_name)

    @staticmethod
    def _format_point(point: Point2D | None) -> str:
        """
        Format a point for debug text.

        Why this helper exists:
        - Debug lines should not repeat formatting logic.
        """
        if point is None:
            return "None"

        return f"({point.x:.1f}, {point.y:.1f})"

    @staticmethod
    def _format_distance(distance: float | None) -> str:
        """
        Format a normalized pinch distance for debug text.
        """
        if distance is None:
            return "None"

        return f"{distance:.3f}"
