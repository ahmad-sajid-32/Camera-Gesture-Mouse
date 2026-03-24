"""
File: src/core/mouse_controller.py

Purpose:
- Provide OS-level mouse cursor control for the camera-gesture-mouse project.
- Keep pointer movement, click emission, and drag-button control isolated from
  gesture interpretation, smoothing, and camera/tracker logic.
- Expose a small, safe interface for absolute cursor positioning plus Phase 5
  left-click, right-click, and drag-button output.

Current Scope:
- Initialize pynput mouse controller
- Resolve primary screen bounds
- Set absolute cursor position
- Optionally clamp output to screen bounds
- Enable/disable movement output safely
- Emit one-shot left clicks safely
- Emit one-shot right clicks safely
- Emit left-button down for drag start
- Emit left-button up for drag release
- Track whether the left button is currently held down

Out of Scope:
- Scroll actions
- Gesture interpretation
- Cursor smoothing
- Multi-monitor routing
"""

from __future__ import annotations

from dataclasses import dataclass
import tkinter as tk

from pynput.mouse import Button, Controller as PynputMouseController

from src.config.settings import AppSettings
from src.utils.logger import get_logger
from src.utils.math_utils import Point2D, Rect, clamp, clamp_point_to_rect


@dataclass(frozen=True, slots=True)
class MouseMoveResult:
    """
    Result of one cursor-move request.

    Why this exists:
    - Later overlay and state code may need visibility into what was requested
      versus what was actually applied.
    - This keeps movement output explicit instead of hidden.
    """

    requested_position: Point2D
    applied_position: Point2D
    was_clamped: bool
    was_ignored: bool


@dataclass(frozen=True, slots=True)
class MouseClickResult:
    """
    Result of one click request.

    Why this exists:
    - Click orchestration should be able to see whether the click was actually
      emitted or ignored.
    - This keeps click output explicit instead of hidden side effects.
    """

    button_name: str
    was_emitted: bool
    was_ignored: bool
    cursor_position: Point2D


@dataclass(frozen=True, slots=True)
class MouseButtonStateResult:
    """
    Result of one mouse-button press or release request.

    Why this exists:
    - Drag orchestration needs explicit visibility into whether a button-down
      or button-up signal was actually sent.
    - This keeps drag-button state transitions explicit and debuggable.
    """

    button_name: str
    action: str
    was_emitted: bool
    was_ignored: bool
    cursor_position: Point2D
    is_button_down_after_action: bool


class MouseController:
    """
    OS mouse-controller wrapper for Phase 2, Phase 4, and Phase 5.

    Design rule:
    - This class only emits cursor movement and button actions.
    - It does not decide where the cursor should go.
    - It does not decide when a click or drag should happen.
    - It does not know anything about camera frames or hand landmarks.
    """

    def __init__(self, settings: AppSettings) -> None:
        """
        Initialize the mouse controller.

        Args:
            settings:
                Central application settings.

        What gets initialized:
        - logger
        - pynput controller
        - primary screen bounds
        - movement output enabled flag
        - left-click output enabled flag
        - right-click output enabled flag
        - internal left-button-held state for drag safety
        """
        self._settings = settings
        self._logger = get_logger(
            logger_name=settings.logging.logger_name,
            log_level=settings.logging.log_level,
        )
        self._controller = PynputMouseController()
        self._screen_bounds = self._resolve_primary_screen_bounds()

        self._movement_enabled = settings.cursor_control.enabled
        self._left_click_enabled = settings.click_control.enabled
        self._right_click_enabled = settings.click_control.enabled

        self._left_button_down = False

        self._logger.info(
            (
                "Mouse controller initialized with screen_width=%s, "
                "screen_height=%s, movement_enabled=%s, "
                "left_click_enabled=%s, right_click_enabled=%s"
            ),
            int(self._screen_bounds.width),
            int(self._screen_bounds.height),
            self._movement_enabled,
            self._left_click_enabled,
            self._right_click_enabled,
        )

    @property
    def screen_bounds(self) -> Rect:
        """
        Return the resolved primary screen bounds.

        Coordinate convention:
        - left/top are 0
        - right/bottom are the maximum valid pixel coordinates
        """
        return self._screen_bounds

    @property
    def is_enabled(self) -> bool:
        """
        Return whether cursor movement output is currently enabled.

        Why this name is kept:
        - Existing movement orchestration already uses this property.
        - Keeping it avoids unnecessary breakage in dependent files.
        """
        return self._movement_enabled

    @property
    def are_left_clicks_enabled(self) -> bool:
        """
        Return whether left-click output is currently enabled.
        """
        return self._left_click_enabled

    @property
    def are_right_clicks_enabled(self) -> bool:
        """
        Return whether right-click output is currently enabled.
        """
        return self._right_click_enabled

    @property
    def is_left_button_down(self) -> bool:
        """
        Return whether the left mouse button is currently held down.

        Why this exists:
        - Phase 5 drag logic must know whether a button-down event was already
          emitted so it can avoid duplicate presses and guarantee clean release.
        """
        return self._left_button_down

    def enable(self) -> None:
        """
        Enable cursor movement output.
        """
        self._movement_enabled = True
        self._logger.info("Mouse controller movement output enabled.")

    def disable(self) -> None:
        """
        Disable cursor movement output.

        Why this exists:
        - Hand loss or future safety logic may need to stop movement instantly
          without destroying the controller object.
        """
        self._movement_enabled = False
        self._logger.info("Mouse controller movement output disabled.")

    def enable_left_clicks(self) -> None:
        """
        Enable one-shot left-click output.
        """
        self._left_click_enabled = True
        self._logger.info("Mouse controller left-click output enabled.")

    def disable_left_clicks(self) -> None:
        """
        Disable one-shot left-click output.

        Why this exists:
        - Future safety logic may need to stop left-click emission without
          disabling cursor movement or right-click emission.
        """
        self._left_click_enabled = False
        self._logger.info("Mouse controller left-click output disabled.")

    def enable_right_clicks(self) -> None:
        """
        Enable one-shot right-click output.
        """
        self._right_click_enabled = True
        self._logger.info("Mouse controller right-click output enabled.")

    def disable_right_clicks(self) -> None:
        """
        Disable one-shot right-click output.

        Why this exists:
        - Future safety logic may need to stop right-click emission without
          disabling cursor movement or left-click emission.
        """
        self._right_click_enabled = False
        self._logger.info("Mouse controller right-click output disabled.")

    def get_position(self) -> Point2D:
        """
        Return the current OS cursor position.
        """
        x, y = self._controller.position
        return Point2D(x=float(x), y=float(y))

    def move_to(self, target_position: Point2D) -> MouseMoveResult:
        """
        Move the OS cursor to an absolute position.

        Args:
            target_position:
                The desired absolute screen-space position.

        Returns:
            MouseMoveResult describing what happened.

        Behavior:
        - If movement output is disabled, the move is ignored safely.
        - If configured, the target position is clamped to screen bounds.
        - The final position is rounded to integer pixels before being sent to
          the OS mouse controller.
        """
        if not self._movement_enabled:
            self._logger.debug(
                (
                    "Mouse move ignored because movement output is currently disabled. "
                    "target_position=(%.2f, %.2f)"
                ),
                target_position.x,
                target_position.y,
            )
            return MouseMoveResult(
                requested_position=target_position,
                applied_position=self.get_position(),
                was_clamped=False,
                was_ignored=True,
            )

        applied_position = target_position
        was_clamped = False

        if self._settings.cursor_control.clamp_to_screen_bounds:
            clamped_position = clamp_point_to_rect(target_position, self._screen_bounds)
            was_clamped = clamped_position != target_position
            applied_position = clamped_position

        pixel_x = int(round(applied_position.x))
        pixel_y = int(round(applied_position.y))

        self._controller.position = (pixel_x, pixel_y)

        self._logger.debug(
            (
                "Mouse moved. requested_position=(%.2f, %.2f), "
                "applied_position=(%s, %s), was_clamped=%s"
            ),
            target_position.x,
            target_position.y,
            pixel_x,
            pixel_y,
            was_clamped,
        )

        return MouseMoveResult(
            requested_position=target_position,
            applied_position=Point2D(x=float(pixel_x), y=float(pixel_y)),
            was_clamped=was_clamped,
            was_ignored=False,
        )

    def left_click(self) -> MouseClickResult:
        """
        Emit one one-shot left click at the current cursor position.

        Returns:
            MouseClickResult describing whether the click was emitted.

        Behavior:
        - If left-click output is disabled, the click is ignored safely.
        - If the left button is already held down for drag, the click is ignored.
        - The click is emitted at the current OS cursor position.
        - This method does not decide whether a click is valid. That decision
          belongs to gesture interpretation and main-loop orchestration.
        """
        if self._left_button_down:
            current_position = self.get_position()
            self._logger.debug(
                (
                    "Left click ignored because the left button is already held down. "
                    "cursor_position=(%.2f, %.2f)"
                ),
                current_position.x,
                current_position.y,
            )
            return MouseClickResult(
                button_name="left",
                was_emitted=False,
                was_ignored=True,
                cursor_position=current_position,
            )

        return self._emit_click(
            button=Button.left,
            button_name="left",
            is_enabled=self._left_click_enabled,
        )

    def right_click(self) -> MouseClickResult:
        """
        Emit one one-shot right click at the current cursor position.

        Returns:
            MouseClickResult describing whether the click was emitted.

        Behavior:
        - If right-click output is disabled, the click is ignored safely.
        - The click is emitted at the current OS cursor position.
        - This method does not decide whether a click is valid. That decision
          belongs to gesture interpretation and main-loop orchestration.
        """
        return self._emit_click(
            button=Button.right,
            button_name="right",
            is_enabled=self._right_click_enabled,
        )

    def left_button_down(self) -> MouseButtonStateResult:
        """
        Emit a left-button press for drag start.

        Returns:
            MouseButtonStateResult describing whether the press was emitted.

        Behavior:
        - If left-click output is disabled, the press is ignored safely.
        - If the left button is already down, the press is ignored safely.
        - On success, internal held-button state is updated immediately.
        """
        current_position = self.get_position()

        if not self._left_click_enabled:
            self._logger.debug(
                (
                    "Left button down ignored because left-click output is disabled. "
                    "cursor_position=(%.2f, %.2f)"
                ),
                current_position.x,
                current_position.y,
            )
            return MouseButtonStateResult(
                button_name="left",
                action="down",
                was_emitted=False,
                was_ignored=True,
                cursor_position=current_position,
                is_button_down_after_action=self._left_button_down,
            )

        if self._left_button_down:
            self._logger.debug(
                (
                    "Left button down ignored because the left button is already down. "
                    "cursor_position=(%.2f, %.2f)"
                ),
                current_position.x,
                current_position.y,
            )
            return MouseButtonStateResult(
                button_name="left",
                action="down",
                was_emitted=False,
                was_ignored=True,
                cursor_position=current_position,
                is_button_down_after_action=True,
            )

        self._controller.press(Button.left)
        self._left_button_down = True

        updated_position = self.get_position()

        self._logger.debug(
            "Left button down emitted at cursor_position=(%.2f, %.2f)",
            updated_position.x,
            updated_position.y,
        )

        return MouseButtonStateResult(
            button_name="left",
            action="down",
            was_emitted=True,
            was_ignored=False,
            cursor_position=updated_position,
            is_button_down_after_action=True,
        )

    def left_button_up(self) -> MouseButtonStateResult:
        """
        Emit a left-button release for drag end.

        Returns:
            MouseButtonStateResult describing whether the release was emitted.

        Behavior:
        - If the left button is not currently down, the release is ignored safely.
        - On success, internal held-button state is cleared immediately.
        """
        current_position = self.get_position()

        if not self._left_button_down:
            self._logger.debug(
                (
                    "Left button up ignored because the left button is not down. "
                    "cursor_position=(%.2f, %.2f)"
                ),
                current_position.x,
                current_position.y,
            )
            return MouseButtonStateResult(
                button_name="left",
                action="up",
                was_emitted=False,
                was_ignored=True,
                cursor_position=current_position,
                is_button_down_after_action=False,
            )

        self._controller.release(Button.left)
        self._left_button_down = False

        updated_position = self.get_position()

        self._logger.debug(
            "Left button up emitted at cursor_position=(%.2f, %.2f)",
            updated_position.x,
            updated_position.y,
        )

        return MouseButtonStateResult(
            button_name="left",
            action="up",
            was_emitted=True,
            was_ignored=False,
            cursor_position=updated_position,
            is_button_down_after_action=False,
        )

    def force_release_left_button(self) -> MouseButtonStateResult:
        """
        Force a safe left-button release if the button is currently held.

        Why this exists:
        - Shutdown or hand-loss safety paths must be able to guarantee that
          drag does not leave the OS button stuck down.
        """
        return self.left_button_up()

    def _emit_click(
        self,
        button: Button,
        button_name: str,
        is_enabled: bool,
    ) -> MouseClickResult:
        """
        Emit one one-shot click for the given mouse button.

        Why this helper exists:
        - Left click and right click share the same low-level behavior.
        - Duplicating that code would make future fixes inconsistent.
        """
        current_position = self.get_position()

        if not is_enabled:
            self._logger.debug(
                (
                    "%s click ignored because %s-click output is disabled. "
                    "cursor_position=(%.2f, %.2f)"
                ),
                button_name.capitalize(),
                button_name,
                current_position.x,
                current_position.y,
            )
            return MouseClickResult(
                button_name=button_name,
                was_emitted=False,
                was_ignored=True,
                cursor_position=current_position,
            )

        self._controller.click(button, 1)

        updated_position = self.get_position()

        self._logger.debug(
            "%s click emitted at cursor_position=(%.2f, %.2f)",
            button_name.capitalize(),
            updated_position.x,
            updated_position.y,
        )

        return MouseClickResult(
            button_name=button_name,
            was_emitted=True,
            was_ignored=False,
            cursor_position=updated_position,
        )

    def _resolve_primary_screen_bounds(self) -> Rect:
        """
        Resolve the primary screen bounds using tkinter.

        Why tkinter is used:
        - It is part of the Python standard library.
        - It gives screen width and height without adding a new dependency.

        Why this fails fast:
        - Cursor control is meaningless without valid screen dimensions.
        """
        root: tk.Tk | None = None

        try:
            root = tk.Tk()
            root.withdraw()
            root.update_idletasks()

            screen_width = int(root.winfo_screenwidth())
            screen_height = int(root.winfo_screenheight())
        except Exception as exc:
            self._logger.exception("Failed to resolve primary screen bounds.")
            raise RuntimeError("Unable to resolve primary screen dimensions.") from exc
        finally:
            if root is not None:
                root.destroy()

        if screen_width <= 0 or screen_height <= 0:
            raise RuntimeError(
                "Resolved invalid screen dimensions. "
                f"width={screen_width}, height={screen_height}"
            )

        return Rect(
            left=0.0,
            top=0.0,
            right=float(screen_width - 1),
            bottom=float(screen_height - 1),
        )

    def clamp_to_screen(self, point: Point2D) -> Point2D:
        """
        Clamp a point to the resolved primary screen bounds.

        Why this public helper exists:
        - Later movement code may need explicit clamping before smoothing,
          logging, or debug rendering.
        """
        return clamp_point_to_rect(point, self._screen_bounds)

    def clamp_scalar_x(self, x: float) -> float:
        """
        Clamp a scalar x-coordinate to valid screen bounds.
        """
        return clamp(x, self._screen_bounds.left, self._screen_bounds.right)

    def clamp_scalar_y(self, y: float) -> float:
        """
        Clamp a scalar y-coordinate to valid screen bounds.
        """
        return clamp(y, self._screen_bounds.top, self._screen_bounds.bottom)