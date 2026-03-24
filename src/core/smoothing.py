"""
File: src/core/smoothing.py

Purpose:
- Provide cursor-position smoothing for the camera-gesture-mouse project.
- Reduce jitter from raw fingertip tracking.
- Apply gain scaling, action locking, jump limiting, and dead-zone filtering
  before cursor movement is emitted.
- Support Phase 5 mode-aware movement behavior for:
  - Travel mode
  - Precision mode
  - Menu navigation mode
  - Drag mode

Current Scope:
- Exponential smoothing
- Gain scaling
- Action-lock freeze or damping
- Maximum jump limiting
- Dead-zone filtering
- Resettable smoothing state
- Lightweight debug metadata for later overlay/state use
- Optional output-speed estimation

Out of Scope:
- Gesture classification
- Mouse event emission
- Screen mapping
- Hand-loss timeout logic
"""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.math_utils import (
    Point2D,
    distance_between_points,
    lerp,
    limit_point_delta,
)


@dataclass(frozen=True, slots=True)
class SmoothingProfile:
    """
    One movement-profile configuration for the cursor smoother.

    Why this exists:
    - Phase 5 needs different movement behavior for travel, precision,
      menu navigation, and drag.
    - One global smoothing configuration is no longer enough.
    """

    profile_name: str
    smoothing_alpha: float
    dead_zone_radius_pixels: float
    max_cursor_jump_pixels: float
    gain_scale: float = 1.0


@dataclass(frozen=True, slots=True)
class SmoothingResult:
    """
    Result of one smoothing step.

    Why this exists:
    - Later files need more than just the final point.
    - Debug overlays and shared state benefit from knowing whether gain scaling,
      action lock, dead-zone filtering, or jump limiting was applied.
    """

    profile_name: str
    raw_target_point: Point2D
    gain_scaled_target_point: Point2D
    controlled_target_point: Point2D
    limited_target_point: Point2D
    output_point: Point2D

    raw_distance_from_previous: float
    controlled_distance_from_previous: float
    output_distance_from_previous: float
    output_speed_pixels_per_second: float

    was_gain_scaled: bool
    was_action_lock_applied: bool
    was_jump_limited: bool
    was_dead_zone_applied: bool
    was_initialized: bool


class CursorSmoother:
    """
    Stateful cursor-position smoother.

    Processing order:
    1. Compare the raw target against the previous output point.
    2. Apply movement gain scaling for the current profile.
    3. Apply action-lock freeze or damping if needed.
    4. Limit large jumps.
    5. Apply exponential smoothing.
    6. Apply dead-zone filtering.
    7. Store the final output point as the new state.

    Why this order is correct:
    - Gain scaling must happen before jump limiting because the profile itself
      changes how large the intended movement should be.
    - Action lock must happen before jump limiting and smoothing because
      click/drag commitment should control motion aggressively.
    - Jump limiting must happen before smoothing so one bad frame does not
      pollute the filtered output.
    - Dead-zone filtering must happen after smoothing so tiny residual motion
      does not drift the cursor.
    """

    def __init__(
        self,
        smoothing_alpha: float,
        dead_zone_radius_pixels: float,
        max_cursor_jump_pixels: float,
        gain_scale: float = 1.0,
    ) -> None:
        """
        Initialize the smoother.

        Args:
            smoothing_alpha:
                Exponential smoothing factor in the range (0, 1].
                Smaller values produce smoother but slower output.
            dead_zone_radius_pixels:
                Minimum movement distance required before the cursor is allowed
                to change position.
            max_cursor_jump_pixels:
                Maximum allowed movement distance in one update step before
                the target is clamped.
            gain_scale:
                Movement gain multiplier for the default profile.
                Values below 1.0 reduce movement amplitude.
        """
        self._default_profile = SmoothingProfile(
            profile_name="Default",
            smoothing_alpha=smoothing_alpha,
            dead_zone_radius_pixels=dead_zone_radius_pixels,
            max_cursor_jump_pixels=max_cursor_jump_pixels,
            gain_scale=gain_scale,
        )
        self._validate_profile(self._default_profile)

        self._last_output_point: Point2D | None = None
        self._last_output_timestamp_ms: int | None = None

    @property
    def last_output_point(self) -> Point2D | None:
        """
        Return the last smoothed output point, if one exists.
        """
        return self._last_output_point

    @property
    def last_output_timestamp_ms(self) -> int | None:
        """
        Return the timestamp associated with the last smoothed output point,
        if one exists.
        """
        return self._last_output_timestamp_ms

    def has_state(self) -> bool:
        """
        Return whether the smoother has an initialized output point.
        """
        return self._last_output_point is not None

    def reset(self) -> None:
        """
        Clear the internal smoothing state.

        Why this exists:
        - Hand loss should be able to stop and reset movement safely.
        - Phase transitions or tracker resets should not carry stale
          cursor history forward.
        """
        self._last_output_point = None
        self._last_output_timestamp_ms = None

    def update(
        self,
        target_point: Point2D,
        profile: SmoothingProfile | None = None,
        frame_timestamp_ms: int | None = None,
        action_lock_active: bool = False,
        action_lock_freeze_cursor: bool = False,
        action_lock_damping_factor: float = 0.08,
    ) -> SmoothingResult:
        """
        Update the smoother with a new target point.

        Args:
            target_point:
                The latest mapped cursor target before smoothing.
            profile:
                Optional profile to use for this update.
                If omitted, the default profile is used.
            frame_timestamp_ms:
                Optional timestamp for output-speed estimation.
            action_lock_active:
                Whether action-lock behavior should be applied for this update.
            action_lock_freeze_cursor:
                If True, action lock freezes the cursor completely.
                If False, action lock heavily damps the motion.
            action_lock_damping_factor:
                Damping factor used when action lock is active but not frozen.
                Valid range is [0.0, 1.0].

        Returns:
            SmoothingResult describing the full smoothing step.

        First-point behavior:
        - The first point initializes the smoother directly.
        - No smoothing, gain scaling, action lock, dead-zone filtering, or jump
          limiting is applied because there is no previous point yet.
        """
        resolved_profile = profile or self._default_profile
        self._validate_profile(resolved_profile)
        self._validate_action_lock_damping_factor(action_lock_damping_factor)

        if self._last_output_point is None:
            self._last_output_point = target_point
            self._last_output_timestamp_ms = frame_timestamp_ms

            return SmoothingResult(
                profile_name=resolved_profile.profile_name,
                raw_target_point=target_point,
                gain_scaled_target_point=target_point,
                controlled_target_point=target_point,
                limited_target_point=target_point,
                output_point=target_point,
                raw_distance_from_previous=0.0,
                controlled_distance_from_previous=0.0,
                output_distance_from_previous=0.0,
                output_speed_pixels_per_second=0.0,
                was_gain_scaled=False,
                was_action_lock_applied=False,
                was_jump_limited=False,
                was_dead_zone_applied=False,
                was_initialized=True,
            )

        previous_output = self._last_output_point
        raw_distance = distance_between_points(previous_output, target_point)

        gain_scaled_target = self._apply_gain_scale(
            previous_point=previous_output,
            target_point=target_point,
            gain_scale=resolved_profile.gain_scale,
        )
        was_gain_scaled = gain_scaled_target != target_point

        controlled_target = gain_scaled_target
        was_action_lock_applied = False

        if action_lock_active:
            was_action_lock_applied = True
            if action_lock_freeze_cursor:
                controlled_target = previous_output
            else:
                controlled_target = self._apply_gain_scale(
                    previous_point=previous_output,
                    target_point=gain_scaled_target,
                    gain_scale=action_lock_damping_factor,
                )

        controlled_distance = distance_between_points(previous_output, controlled_target)

        limited_target = limit_point_delta(
            previous_point=previous_output,
            target_point=controlled_target,
            max_distance=resolved_profile.max_cursor_jump_pixels,
        )
        was_jump_limited = limited_target != controlled_target

        smoothed_point = Point2D(
            x=lerp(previous_output.x, limited_target.x, resolved_profile.smoothing_alpha),
            y=lerp(previous_output.y, limited_target.y, resolved_profile.smoothing_alpha),
        )

        output_distance = distance_between_points(previous_output, smoothed_point)

        if output_distance < resolved_profile.dead_zone_radius_pixels:
            final_output = previous_output
            was_dead_zone_applied = True
            output_distance = 0.0
        else:
            final_output = smoothed_point
            was_dead_zone_applied = False

        output_speed = self._compute_speed_pixels_per_second(
            previous_timestamp_ms=self._last_output_timestamp_ms,
            current_timestamp_ms=frame_timestamp_ms,
            output_distance_pixels=output_distance,
        )

        self._last_output_point = final_output
        self._last_output_timestamp_ms = frame_timestamp_ms

        return SmoothingResult(
            profile_name=resolved_profile.profile_name,
            raw_target_point=target_point,
            gain_scaled_target_point=gain_scaled_target,
            controlled_target_point=controlled_target,
            limited_target_point=limited_target,
            output_point=final_output,
            raw_distance_from_previous=raw_distance,
            controlled_distance_from_previous=controlled_distance,
            output_distance_from_previous=output_distance,
            output_speed_pixels_per_second=output_speed,
            was_gain_scaled=was_gain_scaled,
            was_action_lock_applied=was_action_lock_applied,
            was_jump_limited=was_jump_limited,
            was_dead_zone_applied=was_dead_zone_applied,
            was_initialized=False,
        )

    @staticmethod
    def _apply_gain_scale(
        previous_point: Point2D,
        target_point: Point2D,
        gain_scale: float,
    ) -> Point2D:
        """
        Apply movement gain scaling relative to the previous output point.

        Why this exists:
        - Precision, menu, and drag modes should move less than travel mode.
        - Scaling relative to the previous point changes movement amplitude
          without changing the target itself.
        """
        return Point2D(
            x=lerp(previous_point.x, target_point.x, gain_scale),
            y=lerp(previous_point.y, target_point.y, gain_scale),
        )

    @staticmethod
    def _compute_speed_pixels_per_second(
        previous_timestamp_ms: int | None,
        current_timestamp_ms: int | None,
        output_distance_pixels: float,
    ) -> float:
        """
        Compute output speed in pixels per second.

        Why this exists:
        - Phase 5 movement-mode selection needs a simple speed estimate.
        - If timestamps are missing or invalid, speed falls back to zero.
        """
        if previous_timestamp_ms is None or current_timestamp_ms is None:
            return 0.0

        delta_ms = current_timestamp_ms - previous_timestamp_ms
        if delta_ms <= 0:
            return 0.0

        return (output_distance_pixels * 1000.0) / float(delta_ms)

    @staticmethod
    def _validate_profile(profile: SmoothingProfile) -> None:
        """
        Validate one smoothing profile.
        """
        if not profile.profile_name:
            raise ValueError("profile_name must not be empty.")

        CursorSmoother._validate_alpha(profile.smoothing_alpha)
        CursorSmoother._validate_non_negative(
            value=profile.dead_zone_radius_pixels,
            field_name="dead_zone_radius_pixels",
        )
        CursorSmoother._validate_non_negative(
            value=profile.max_cursor_jump_pixels,
            field_name="max_cursor_jump_pixels",
        )
        CursorSmoother._validate_non_negative(
            value=profile.gain_scale,
            field_name="gain_scale",
        )

    @staticmethod
    def _validate_alpha(smoothing_alpha: float) -> None:
        """
        Validate the smoothing factor.

        Valid range:
        - greater than 0
        - less than or equal to 1
        """
        if not 0.0 < smoothing_alpha <= 1.0:
            raise ValueError(
                "smoothing_alpha must be in the range (0.0, 1.0]. "
                f"Received {smoothing_alpha}."
            )

    @staticmethod
    def _validate_non_negative(value: float, field_name: str) -> None:
        """
        Validate that a numeric tuning value is non-negative.
        """
        if value < 0:
            raise ValueError(
                f"{field_name} must be non-negative. Received {value}."
            )

    @staticmethod
    def _validate_action_lock_damping_factor(action_lock_damping_factor: float) -> None:
        """
        Validate the action-lock damping factor.

        Valid range:
        - greater than or equal to 0
        - less than or equal to 1
        """
        if not 0.0 <= action_lock_damping_factor <= 1.0:
            raise ValueError(
                "action_lock_damping_factor must be in the range [0.0, 1.0]. "
                f"Received {action_lock_damping_factor}."
            )