"""
File: src/main.py

Purpose:
- Orchestrate Phase 5 of the camera-gesture-mouse project.
- Connect configuration, logging, camera capture, hand tracking, shared state,
  cursor-intent interpretation, click-intent interpretation, mode-aware smoothing,
  OS mouse movement, left/right click emission, drag-button control, and overlay
  rendering into one executable application flow.
- Keep business logic out of the entrypoint and focus only on startup,
  main-loop execution, and shutdown.

Current Scope:
- Load application settings
- Initialize logger
- Open webcam
- Initialize MediaPipe Hand Landmarker
- Read frames continuously
- Submit frames to the tracker
- Build single-hand cursor intent from index fingertip tracking
- Apply Phase 5 mode-aware smoothing:
  - Travel mode
  - Precision mode
  - Menu navigation mode
  - Drag mode
  - Action-lock freeze/damping
- Move the OS cursor with absolute positioning
- Build Phase 5 click intent:
  - left click via thumb-middle pinch
  - right click via thumb-pinky pinch
  - double-click continuation via timed second left-click gesture
  - drag start via sustained thumb-middle hold
  - drag release on pinch release or safe hand loss
  - closed-palm keyboard command via `osk.exe`
- Emit one-shot left and right clicks
- Emit left-button down and left-button up for drag control
 - Emit system keyboard-open command
- Render Phase 1 + Phase 2 + Phase 5 overlays
- Exit cleanly on quit key or interrupt

Out of Scope:
- Scroll handling
- Multi-hand control arbitration
- Calibration UI
"""

from __future__ import annotations

import time

import cv2

from src.config.settings import AppSettings, get_settings
from src.core.camera import CameraManager
from src.core.gesture_engine import ClickIntent, CursorIntent, GestureEngine
from src.core.hand_tracker import HandTracker
from src.core.mouse_controller import MouseController
from src.core.smoothing import CursorSmoother, SmoothingProfile
from src.core.state import AppState, ClickSnapshot, CursorControlSnapshot
from src.core.system_controller import SystemController
from src.ui.overlay import OverlayRenderer
from src.utils.logger import get_logger


class Phase5Application:
    """
    Main application orchestrator for Phase 5.

    Design rule:
    - This class coordinates modules.
    - It does not own hand-tracking internals.
    - It does not own smoothing internals.
    - It does not own mouse-controller internals.
    - It does not contain gesture-state-machine internals.
    """

    def __init__(self) -> None:
        """
        Build the Phase 5 application graph.

        What gets created:
        - Immutable settings
        - Shared runtime state
        - Central logger
        - Camera manager
        - Hand tracker
        - Gesture engine
        - Cursor smoother
        - Mouse controller
        - Overlay renderer
        - Phase 5 smoothing profiles
        """
        self._settings: AppSettings = get_settings()
        self._state = AppState()

        self._logger = get_logger(
            logger_name=self._settings.logging.logger_name,
            log_level=self._settings.logging.log_level,
        )

        self._camera = CameraManager(
            settings=self._settings.camera,
            logger_name=self._settings.logging.logger_name,
            log_level=self._settings.logging.log_level,
        )

        self._tracker = HandTracker(
            settings=self._settings,
            state=self._state,
        )

        self._gesture_engine = GestureEngine(
            settings=self._settings,
        )

        self._travel_profile = SmoothingProfile(
            profile_name="TravelMode",
            smoothing_alpha=self._settings.cursor_control.smoothing_alpha,
            dead_zone_radius_pixels=self._settings.cursor_control.dead_zone_radius_pixels,
            max_cursor_jump_pixels=self._settings.cursor_control.max_cursor_jump_pixels,
            gain_scale=self._settings.cursor_control.travel_gain_scale,
        )
        self._precision_profile = SmoothingProfile(
            profile_name="PrecisionMode",
            smoothing_alpha=self._settings.cursor_control.precision_smoothing_alpha,
            dead_zone_radius_pixels=self._settings.cursor_control.precision_dead_zone_radius_pixels,
            max_cursor_jump_pixels=self._settings.cursor_control.precision_max_cursor_jump_pixels,
            gain_scale=self._settings.cursor_control.precision_gain_scale,
        )
        self._menu_profile = SmoothingProfile(
            profile_name="MenuNavigationMode",
            smoothing_alpha=self._settings.cursor_control.menu_mode_smoothing_alpha,
            dead_zone_radius_pixels=self._settings.cursor_control.menu_mode_dead_zone_radius_pixels,
            max_cursor_jump_pixels=self._settings.cursor_control.menu_mode_max_cursor_jump_pixels,
            gain_scale=self._settings.cursor_control.menu_mode_gain_scale,
        )
        self._drag_profile = SmoothingProfile(
            profile_name="DragMode",
            smoothing_alpha=self._settings.cursor_control.drag_smoothing_alpha,
            dead_zone_radius_pixels=self._settings.cursor_control.drag_dead_zone_radius_pixels,
            max_cursor_jump_pixels=self._settings.cursor_control.drag_max_cursor_jump_pixels,
            gain_scale=self._settings.cursor_control.drag_gain_scale,
        )

        self._smoother = CursorSmoother(
            smoothing_alpha=self._settings.cursor_control.smoothing_alpha,
            dead_zone_radius_pixels=self._settings.cursor_control.dead_zone_radius_pixels,
            max_cursor_jump_pixels=self._settings.cursor_control.max_cursor_jump_pixels,
            gain_scale=self._settings.cursor_control.travel_gain_scale,
        )

        self._mouse_controller = MouseController(
            settings=self._settings,
        )
        self._system_controller = SystemController(
            settings=self._settings,
        )

        self._overlay = OverlayRenderer(
            settings=self._settings.overlay,
        )

        self._previous_frame_time: float | None = None

    def run(self) -> None:
        """
        Start and run the Phase 5 application loop.

        High-level flow:
        - Initialize required systems
        - Enter the camera loop
        - Submit frames for async tracking
        - Build cursor intent from the latest tracker snapshot
        - Build click/drag intent from the latest tracker snapshot
        - Smooth and emit mouse movement according to the current movement mode
        - Emit click or drag-button actions only when the click intent says so
        - Render latest known tracking, cursor, and click state
        - Exit when the configured quit key is pressed
        - Always shut down cleanly
        """
        try:
            self._logger.info("Starting Phase 5 application.")
            self._logger.info(
                "Resolved project_root=%s",
                self._settings.paths.project_root,
            )
            self._logger.info(
                "Resolved hand_landmarker_model_path=%s",
                self._settings.paths.hand_landmarker_model_path,
            )

            self._camera.open()
            self._tracker.initialize()
            self._create_preview_window()

            self._logger.info(
                "Entering main loop. Press '%s' to quit.",
                self._settings.camera.quit_key,
            )

            while True:
                camera_frame = self._camera.read_frame()
                frame_height, frame_width = camera_frame.image.shape[:2]

                current_timestamp_ms = int(time.monotonic() * 1000)
                submitted_timestamp_ms = self._tracker.submit_frame(
                    frame_bgr=camera_frame.image,
                    frame_timestamp_ms=current_timestamp_ms,
                )

                self._logger.debug(
                    "Frame submitted to tracker with timestamp_ms=%s",
                    submitted_timestamp_ms,
                )

                tracker_snapshot = self._state.get_latest_snapshot()
                previous_cursor_snapshot = self._state.get_latest_cursor_snapshot()
                previous_click_snapshot = self._state.get_latest_click_snapshot()

                cursor_intent = self._gesture_engine.build_cursor_intent(
                    tracker_snapshot=tracker_snapshot,
                    previous_cursor_snapshot=previous_cursor_snapshot,
                    previous_click_snapshot=previous_click_snapshot,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    screen_bounds=self._mouse_controller.screen_bounds,
                    current_timestamp_ms=current_timestamp_ms,
                )

                click_intent = self._gesture_engine.build_click_intent(
                    tracker_snapshot=tracker_snapshot,
                    previous_click_snapshot=previous_click_snapshot,
                    previous_cursor_snapshot=previous_cursor_snapshot,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    current_timestamp_ms=current_timestamp_ms,
                )

                cursor_snapshot = self._process_cursor_intent(cursor_intent)
                click_snapshot = self._process_click_intent(click_intent)

                fps = self._compute_fps()

                rendered_frame = self._overlay.render(
                    frame=camera_frame.image,
                    tracker_snapshot=tracker_snapshot,
                    cursor_snapshot=cursor_snapshot,
                    click_snapshot=click_snapshot,
                    active_region=cursor_intent.active_region,
                    control_point=cursor_intent.clamped_control_point,
                    fps=fps,
                )

                cv2.imshow(self._settings.camera.window_name, rendered_frame)

                if self._should_quit():
                    self._logger.info("Quit key detected. Leaving main loop.")
                    break

        except KeyboardInterrupt:
            self._logger.info("Keyboard interrupt received. Shutting down application.")
        except Exception:
            self._logger.exception(
                "Phase 5 application terminated due to an unrecoverable error."
            )
            raise
        finally:
            self._shutdown()

    def _process_cursor_intent(self, cursor_intent: CursorIntent) -> CursorControlSnapshot:
        """
        Process the latest cursor intent.

        Behavior:
        - If control is active, smooth the mapped target using the current
          movement profile and move the cursor.
        - If the hand is temporarily missing but not timed out, stop movement
          while retaining recent hand-seen history.
        - If hand loss timed out, reset smoothing and cursor-control motion state.

        Returns:
            The latest stored cursor-control snapshot after processing.
        """
        if cursor_intent.control_active and cursor_intent.mapped_screen_point is not None:
            if not self._mouse_controller.is_enabled:
                self._mouse_controller.enable()

            smoothing_profile = self._resolve_smoothing_profile(
                cursor_intent.movement_mode
            )

            smoothing_result = self._smoother.update(
                target_point=cursor_intent.mapped_screen_point,
                profile=smoothing_profile,
                frame_timestamp_ms=cursor_intent.frame_timestamp_ms,
                action_lock_active=cursor_intent.action_lock_active,
                action_lock_freeze_cursor=self._settings.interaction_control.action_lock_freeze_cursor,
                action_lock_damping_factor=self._settings.interaction_control.action_lock_damping_factor,
            )

            move_result = self._mouse_controller.move_to(
                smoothing_result.output_point
            )

            self._state.update_cursor_control(
                frame_timestamp_ms=cursor_intent.frame_timestamp_ms,
                raw_fingertip_point=cursor_intent.raw_fingertip_point,
                mapped_target_point=cursor_intent.mapped_screen_point,
                smoothed_cursor_point=move_result.applied_position,
                control_active=True,
                movement_mode=cursor_intent.movement_mode,
                interaction_mode=cursor_intent.interaction_mode,
                action_lock_active=cursor_intent.action_lock_active,
                menu_mode_active=cursor_intent.menu_mode_active,
                post_action_hold_active=cursor_intent.post_action_hold_active,
                cursor_speed_pixels_per_second=smoothing_result.output_speed_pixels_per_second,
                stability_anchor_point=cursor_intent.stability_anchor_point,
                stability_elapsed_ms=cursor_intent.stability_elapsed_ms,
            )

            return self._state.get_latest_cursor_snapshot()

        if cursor_intent.timed_out:
            self._logger.debug(
                "Hand-loss timeout reached at timestamp_ms=%s. Resetting cursor motion state.",
                cursor_intent.frame_timestamp_ms,
            )

            self._smoother.reset()

            if self._mouse_controller.is_enabled:
                self._mouse_controller.disable()

            self._state.update_cursor_control(
                frame_timestamp_ms=cursor_intent.frame_timestamp_ms,
                raw_fingertip_point=None,
                mapped_target_point=None,
                smoothed_cursor_point=None,
                control_active=False,
                movement_mode=cursor_intent.movement_mode,
                interaction_mode=cursor_intent.interaction_mode,
                action_lock_active=False,
                menu_mode_active=False,
                post_action_hold_active=False,
                cursor_speed_pixels_per_second=0.0,
                stability_anchor_point=None,
                stability_elapsed_ms=0,
            )

            return self._state.get_latest_cursor_snapshot()

        self._state.update_cursor_control(
            frame_timestamp_ms=cursor_intent.frame_timestamp_ms,
            raw_fingertip_point=None,
            mapped_target_point=None,
            smoothed_cursor_point=None,
            control_active=False,
            movement_mode=cursor_intent.movement_mode,
            interaction_mode=cursor_intent.interaction_mode,
            action_lock_active=cursor_intent.action_lock_active,
            menu_mode_active=cursor_intent.menu_mode_active,
            post_action_hold_active=cursor_intent.post_action_hold_active,
            cursor_speed_pixels_per_second=0.0,
            stability_anchor_point=None,
            stability_elapsed_ms=0,
        )

        return self._state.get_latest_cursor_snapshot()

    def _process_click_intent(self, click_intent: ClickIntent) -> ClickSnapshot:
        """
        Process the latest click intent.

        Behavior:
        - Always store the latest click-state snapshot for overlay/debug use.
        - Emit a click action only when the click intent says so.
        - Left click and double-click continuation both emit one left click.
        - Right click emits one right click.
        - Drag start emits left-button down.
        - Drag release emits left-button up.
        - Keyboard command launches the configured system keyboard executable.
        - Do not auto-enable click outputs. If they are disabled by configuration
          or safety logic, the action is intentionally ignored.

        Returns:
            The latest stored click snapshot after processing.
        """
        action = click_intent.action_triggered_this_frame

        stored_drag_active = click_intent.drag_active
        stored_left_button_down_emitted = click_intent.left_button_down_emitted

        if action == "left_click":
            click_result = self._mouse_controller.left_click()
            self._logger.debug(
                (
                    "Processed left click intent at timestamp_ms=%s. "
                    "was_emitted=%s, was_ignored=%s"
                ),
                click_intent.frame_timestamp_ms,
                click_result.was_emitted,
                click_result.was_ignored,
            )

        elif action == "double_click_extra_tap":
            click_result = self._mouse_controller.left_click()
            self._logger.debug(
                (
                    "Processed double-click continuation at timestamp_ms=%s. "
                    "was_emitted=%s, was_ignored=%s"
                ),
                click_intent.frame_timestamp_ms,
                click_result.was_emitted,
                click_result.was_ignored,
            )

        elif action == "right_click":
            click_result = self._mouse_controller.right_click()
            self._logger.debug(
                (
                    "Processed right click intent at timestamp_ms=%s. "
                    "was_emitted=%s, was_ignored=%s"
                ),
                click_intent.frame_timestamp_ms,
                click_result.was_emitted,
                click_result.was_ignored,
            )

        elif action == "drag_start":
            button_result = self._mouse_controller.left_button_down()
            stored_drag_active = button_result.is_button_down_after_action
            stored_left_button_down_emitted = button_result.is_button_down_after_action

            self._logger.debug(
                (
                    "Processed drag start intent at timestamp_ms=%s. "
                    "was_emitted=%s, was_ignored=%s, is_button_down=%s"
                ),
                click_intent.frame_timestamp_ms,
                button_result.was_emitted,
                button_result.was_ignored,
                button_result.is_button_down_after_action,
            )

        elif action == "drag_release":
            button_result = self._mouse_controller.left_button_up()
            stored_drag_active = button_result.is_button_down_after_action
            stored_left_button_down_emitted = button_result.is_button_down_after_action

            self._logger.debug(
                (
                    "Processed drag release intent at timestamp_ms=%s. "
                    "was_emitted=%s, was_ignored=%s, is_button_down=%s"
                ),
                click_intent.frame_timestamp_ms,
                button_result.was_emitted,
                button_result.was_ignored,
                button_result.is_button_down_after_action,
            )

        elif action == "open_keyboard":
            command_result = self._system_controller.open_keyboard()
            self._logger.debug(
                (
                    "Processed keyboard command at timestamp_ms=%s. "
                    "was_emitted=%s, was_ignored=%s"
                ),
                click_intent.frame_timestamp_ms,
                command_result.was_emitted,
                command_result.was_ignored,
            )

        self._state.update_click_state(
            frame_timestamp_ms=click_intent.frame_timestamp_ms,
            left_click_state=click_intent.left_click_state,
            right_click_state=click_intent.right_click_state,
            left_pinch_active=click_intent.left_pinch_active,
            right_pinch_active=click_intent.right_pinch_active,
            left_normalized_pinch_distance=click_intent.left_normalized_pinch_distance,
            right_normalized_pinch_distance=click_intent.right_normalized_pinch_distance,
            ring_normalized_pinch_distance=click_intent.ring_normalized_pinch_distance,
            thumb_tip_point=click_intent.thumb_tip_point,
            middle_tip_point=click_intent.middle_tip_point,
            ring_tip_point=click_intent.ring_tip_point,
            pinky_tip_point=click_intent.pinky_tip_point,
            left_pinch_start_timestamp_ms=click_intent.left_pinch_start_timestamp_ms,
            right_pinch_start_timestamp_ms=click_intent.right_pinch_start_timestamp_ms,
            left_pinch_debounce_elapsed_ms=click_intent.left_pinch_debounce_elapsed_ms,
            right_pinch_debounce_elapsed_ms=click_intent.right_pinch_debounce_elapsed_ms,
            last_left_click_timestamp_ms=click_intent.last_left_click_timestamp_ms,
            last_right_click_timestamp_ms=click_intent.last_right_click_timestamp_ms,
            last_double_click_timestamp_ms=click_intent.last_double_click_timestamp_ms,
            double_click_armed=click_intent.double_click_armed,
            double_click_window_remaining_ms=click_intent.double_click_window_remaining_ms,
            ambiguous_gesture_detected=click_intent.ambiguous_gesture_detected,
            dominant_channel=click_intent.dominant_channel,
            left_dominance_margin_satisfied=click_intent.left_dominance_margin_satisfied,
            right_dominance_margin_satisfied=click_intent.right_dominance_margin_satisfied,
            action_triggered_this_frame=click_intent.action_triggered_this_frame,
            last_action_emitted=click_intent.last_action_emitted,
            drag_primed=click_intent.drag_primed,
            drag_active=stored_drag_active,
            drag_release_candidate_active=click_intent.drag_release_candidate_active,
            drag_release_elapsed_ms=click_intent.drag_release_elapsed_ms,
            drag_start_timestamp_ms=click_intent.drag_start_timestamp_ms,
            drag_reference_point=click_intent.drag_reference_point,
            left_button_down_emitted=stored_left_button_down_emitted,
            keyboard_gesture_active=click_intent.keyboard_gesture_active,
            keyboard_candidate=click_intent.keyboard_candidate,
            keyboard_dwell_elapsed_ms=click_intent.keyboard_dwell_elapsed_ms,
            keyboard_cooldown_remaining_ms=click_intent.keyboard_cooldown_remaining_ms,
            last_keyboard_trigger_timestamp_ms=click_intent.last_keyboard_trigger_timestamp_ms,
            last_action_timestamp_ms=click_intent.last_action_timestamp_ms,
            last_menu_activation_timestamp_ms=click_intent.last_menu_activation_timestamp_ms,
        )

        return self._state.get_latest_click_snapshot()

    def _resolve_smoothing_profile(self, movement_mode: str) -> SmoothingProfile:
        """
        Resolve the smoothing profile for the current movement mode.

        Why this exists:
        - Phase 5 movement quality depends on mode-aware smoothing.
        - The main loop should not hardcode profile values inline.
        """
        if movement_mode == "PrecisionMode":
            return self._precision_profile

        if movement_mode == "MenuNavigationMode":
            return self._menu_profile

        if movement_mode == "DragMode":
            return self._drag_profile

        return self._travel_profile

    def _create_preview_window(self) -> None:
        """
        Create the OpenCV preview window.

        Why this exists:
        - Window setup belongs to application orchestration, not the camera layer.
        - Separating it keeps camera.py focused on webcam responsibilities only.
        """
        self._logger.info(
            "Creating preview window with name='%s'",
            self._settings.camera.window_name,
        )

        cv2.namedWindow(self._settings.camera.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            self._settings.camera.window_name,
            self._settings.camera.frame_width,
            self._settings.camera.frame_height,
        )

    def _compute_fps(self) -> float | None:
        """
        Compute the instantaneous FPS for the preview loop.

        Why this is simple:
        - The current phase only needs lightweight visibility into loop performance.
        - A more advanced moving-average FPS counter is unnecessary at this stage.

        Returns:
            The current FPS estimate, or None for the first frame or invalid timing.
        """
        current_frame_time = time.perf_counter()

        if self._previous_frame_time is None:
            self._previous_frame_time = current_frame_time
            return None

        delta_seconds = current_frame_time - self._previous_frame_time
        self._previous_frame_time = current_frame_time

        if delta_seconds <= 0:
            return None

        return 1.0 / delta_seconds

    def _should_quit(self) -> bool:
        """
        Check whether the configured quit key was pressed.

        Why this exists:
        - It keeps input handling out of the main loop body.
        - It centralizes quit-key normalization in one place.
        """
        key_code = cv2.waitKey(1)

        if key_code == -1:
            return False

        try:
            pressed_key = chr(key_code & 0xFF).lower()
        except ValueError:
            return False

        return pressed_key == self._settings.camera.quit_key.lower()

    def _shutdown(self) -> None:
        """
        Shut down all runtime resources safely.

        Shutdown order:
        - Force-release the left button if drag is active
        - Disable right-click output
        - Disable left-click output
        - Disable movement output
        - Close hand tracker
        - Release camera
        - Destroy OpenCV windows

        Why this is defensive:
        - Cleanup code may run after partial initialization failure.
        - Shutdown must not create new crashes while handling old ones.
        """
        self._logger.info("Beginning application shutdown.")

        try:
            if self._mouse_controller.is_left_button_down:
                self._mouse_controller.force_release_left_button()
        except Exception:
            self._logger.exception("Error occurred while force-releasing left button.")

        try:
            if self._mouse_controller.are_right_clicks_enabled:
                self._mouse_controller.disable_right_clicks()
        except Exception:
            self._logger.exception("Error occurred while disabling right-click output.")

        try:
            if self._mouse_controller.are_left_clicks_enabled:
                self._mouse_controller.disable_left_clicks()
        except Exception:
            self._logger.exception("Error occurred while disabling left-click output.")

        try:
            if self._mouse_controller.is_enabled:
                self._mouse_controller.disable()
        except Exception:
            self._logger.exception("Error occurred while disabling mouse movement output.")

        try:
            self._tracker.close()
        except Exception:
            self._logger.exception("Error occurred while closing the hand tracker.")

        try:
            self._camera.release()
        except Exception:
            self._logger.exception("Error occurred while releasing the webcam.")

        try:
            cv2.destroyAllWindows()
        except Exception:
            self._logger.exception("Error occurred while destroying OpenCV windows.")

        self._logger.info("Application shutdown complete.")


def main() -> None:
    """
    Application entrypoint for Phase 5.
    """
    app = Phase5Application()
    app.run()


if __name__ == "__main__":
    main()
