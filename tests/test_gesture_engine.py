from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from types import SimpleNamespace
import unittest

from src.config.settings import get_settings
from src.core.gesture_engine import ClickIntent, GestureEngine
from src.core.state import ClickSnapshot, CursorControlSnapshot, TrackerSnapshot


FRAME_WIDTH = 1280
FRAME_HEIGHT = 720


def make_landmark(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=0.0)


def make_base_landmarks() -> list[SimpleNamespace]:
    points = [make_landmark(0.50, 0.75) for _ in range(21)]

    configured_points = {
        0: (0.50, 0.75),  # wrist
        3: (0.36, 0.58),
        4: (0.34, 0.50),  # thumb tip
        6: (0.42, 0.34),
        8: (0.40, 0.22),
        9: (0.50, 0.55),  # hand-scale anchor
        10: (0.50, 0.34),
        12: (0.50, 0.22),  # middle tip
        14: (0.58, 0.36),
        16: (0.60, 0.28),  # ring tip
        18: (0.66, 0.40),
        20: (0.70, 0.34),  # pinky tip
    }

    for index, (x, y) in configured_points.items():
        points[index] = make_landmark(x, y)

    return points


def build_tracker_snapshot(landmarks: list[SimpleNamespace]) -> TrackerSnapshot:
    result = SimpleNamespace(
        hand_landmarks=[landmarks],
        handedness=[[SimpleNamespace(category_name="Right")]],
    )
    return TrackerSnapshot(
        frame_timestamp_ms=0,
        hand_detected=True,
        handedness_label="Right",
        result=result,
    )


def build_click_snapshot_from_intent(intent: ClickIntent) -> ClickSnapshot:
    return ClickSnapshot(
        **{
            field.name: getattr(intent, field.name)
            for field in fields(ClickSnapshot)
            if hasattr(intent, field.name)
        }
    )


class GestureEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = GestureEngine(get_settings())
        self.cursor_snapshot = CursorControlSnapshot(
            frame_timestamp_ms=0,
            cursor_speed_pixels_per_second=0.0,
            stability_elapsed_ms=500,
        )

    def test_right_click_uses_pinky_release(self) -> None:
        pinch_landmarks = make_base_landmarks()
        pinch_landmarks[4] = make_landmark(0.66, 0.34)
        pinch_landmarks[20] = make_landmark(0.68, 0.34)

        first_intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(pinch_landmarks),
            previous_click_snapshot=ClickSnapshot(
                right_click_state="PinchCandidate",
                right_pinch_start_timestamp_ms=0,
            ),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=120,
        )
        self.assertEqual(first_intent.right_click_state, "ReadyToClick")

        release_landmarks = deepcopy(pinch_landmarks)
        release_landmarks[4] = make_landmark(0.34, 0.50)
        second_intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(release_landmarks),
            previous_click_snapshot=build_click_snapshot_from_intent(first_intent),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=150,
        )

        self.assertEqual(second_intent.action_triggered_this_frame, "right_click")

    def test_ring_pinch_no_longer_triggers_right_click(self) -> None:
        ring_pinch_landmarks = make_base_landmarks()
        ring_pinch_landmarks[4] = make_landmark(0.58, 0.28)
        ring_pinch_landmarks[16] = make_landmark(0.60, 0.28)

        intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(ring_pinch_landmarks),
            previous_click_snapshot=ClickSnapshot(),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=100,
        )

        self.assertFalse(intent.right_pinch_active)
        self.assertEqual(intent.action_triggered_this_frame, "None")

    def test_left_click_commits_on_release(self) -> None:
        pinch_landmarks = make_base_landmarks()
        pinch_landmarks[4] = make_landmark(0.48, 0.22)

        first_intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(pinch_landmarks),
            previous_click_snapshot=ClickSnapshot(
                left_click_state="PinchCandidate",
                left_pinch_start_timestamp_ms=0,
            ),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=120,
        )
        self.assertEqual(first_intent.left_click_state, "ReadyToClick")

        release_landmarks = deepcopy(pinch_landmarks)
        release_landmarks[4] = make_landmark(0.34, 0.50)
        second_intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(release_landmarks),
            previous_click_snapshot=build_click_snapshot_from_intent(first_intent),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=150,
        )

        self.assertEqual(second_intent.action_triggered_this_frame, "left_click")

    def test_drag_release_grace_keeps_drag_active_before_release(self) -> None:
        no_pinch_landmarks = make_base_landmarks()

        first_intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(no_pinch_landmarks),
            previous_click_snapshot=ClickSnapshot(
                frame_timestamp_ms=0,
                left_click_state="DragActive",
                drag_active=True,
                left_button_down_emitted=True,
                drag_start_timestamp_ms=0,
            ),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=30,
        )

        self.assertTrue(first_intent.drag_active)
        self.assertEqual(first_intent.left_click_state, "DragReleaseGrace")
        self.assertEqual(first_intent.action_triggered_this_frame, "None")

        second_intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(no_pinch_landmarks),
            previous_click_snapshot=build_click_snapshot_from_intent(first_intent),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=80,
        )

        self.assertEqual(second_intent.action_triggered_this_frame, "drag_release")

    def test_closed_palm_fires_keyboard_after_dwell(self) -> None:
        closed_palm_landmarks = make_base_landmarks()
        closed_points = {
            4: (0.30, 0.62),
            6: (0.46, 0.60),
            8: (0.46, 0.67),
            10: (0.50, 0.60),
            12: (0.50, 0.67),
            14: (0.54, 0.60),
            16: (0.54, 0.67),
            18: (0.58, 0.60),
            20: (0.58, 0.67),
        }
        for index, point in closed_points.items():
            closed_palm_landmarks[index] = make_landmark(*point)

        first_intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(closed_palm_landmarks),
            previous_click_snapshot=ClickSnapshot(),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=0,
        )

        self.assertTrue(first_intent.keyboard_candidate)
        self.assertEqual(first_intent.action_triggered_this_frame, "None")

        second_intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(closed_palm_landmarks),
            previous_click_snapshot=build_click_snapshot_from_intent(first_intent),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=800,
        )

        self.assertEqual(second_intent.action_triggered_this_frame, "open_keyboard")

    def test_keyboard_cooldown_blocks_repeat_trigger(self) -> None:
        closed_palm_landmarks = make_base_landmarks()
        closed_points = {
            4: (0.30, 0.62),
            6: (0.46, 0.60),
            8: (0.46, 0.67),
            10: (0.50, 0.60),
            12: (0.50, 0.67),
            14: (0.54, 0.60),
            16: (0.54, 0.67),
            18: (0.58, 0.60),
            20: (0.58, 0.67),
        }
        for index, point in closed_points.items():
            closed_palm_landmarks[index] = make_landmark(*point)

        intent = self.engine.build_click_intent(
            tracker_snapshot=build_tracker_snapshot(closed_palm_landmarks),
            previous_click_snapshot=ClickSnapshot(
                last_keyboard_trigger_timestamp_ms=0,
            ),
            previous_cursor_snapshot=self.cursor_snapshot,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            current_timestamp_ms=200,
        )

        self.assertEqual(intent.action_triggered_this_frame, "None")
        self.assertGreater(intent.keyboard_cooldown_remaining_ms, 0)


if __name__ == "__main__":
    unittest.main()
