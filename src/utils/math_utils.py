"""
File: src/utils/math_utils.py

Purpose:
- Provide small, reusable math helpers for cursor-control logic.
- Keep coordinate conversion, clamping, distance calculation, and rectangle
  mapping out of runtime modules.
- Reduce duplication across smoothing, gesture interpretation, overlay, and
  mouse-control code.

Current Scope:
- Scalar clamping
- Linear interpolation
- Distance calculation
- Normalized-to-pixel coordinate conversion
- Active control region construction
- Point clamping and rectangle remapping

Out of Scope:
- Gesture classification
- Mouse event emission
- Frame rendering
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class Point2D:
    """
    Immutable 2D point.

    Why this exists:
    - Passing raw tuples everywhere becomes messy fast.
    - A named point object makes the code easier to read and debug.
    """

    x: float
    y: float


@dataclass(frozen=True, slots=True)
class Rect:
    """
    Immutable axis-aligned rectangle.

    Coordinates:
    - left, top = upper-left corner
    - right, bottom = lower-right corner

    Why this exists:
    - Phase 2 needs a clear control region inside the camera frame.
    - Rectangle math should be explicit, not scattered as loose numbers.
    """

    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        """Return the rectangle width."""
        return self.right - self.left

    @property
    def height(self) -> float:
        """Return the rectangle height."""
        return self.bottom - self.top

    @property
    def center(self) -> Point2D:
        """Return the center point of the rectangle."""
        return Point2D(
            x=(self.left + self.right) / 2.0,
            y=(self.top + self.bottom) / 2.0,
        )


def clamp(value: float, minimum: float, maximum: float) -> float:
    """
    Clamp a numeric value into the inclusive [minimum, maximum] range.

    Why this exists:
    - Camera and screen mapping must stay inside valid bounds.
    - One bad value should not escape the expected range.

    Raises:
        ValueError:
            If minimum is greater than maximum.
    """
    if minimum > maximum:
        raise ValueError(
            f"Invalid clamp range: minimum ({minimum}) cannot be greater than maximum ({maximum})."
        )

    return max(minimum, min(value, maximum))


def lerp(start: float, end: float, t: float) -> float:
    """
    Linearly interpolate between two values.

    Args:
        start:
            The starting value.
        end:
            The ending value.
        t:
            Interpolation factor. Usually in [0, 1].

    Returns:
        A value between start and end.

    Why this exists:
    - Smoothing logic often needs controlled movement between two positions.
    """
    return start + (end - start) * t


def distance_between_points(a: Point2D, b: Point2D) -> float:
    """
    Return Euclidean distance between two 2D points.

    Why this exists:
    - Dead-zone filtering needs point-to-point distance.
    - Jump limiting also depends on distance checks.
    """
    return math.hypot(b.x - a.x, b.y - a.y)


def normalized_to_pixel_coordinates(
    normalized_x: float,
    normalized_y: float,
    frame_width: int,
    frame_height: int,
) -> Point2D:
    """
    Convert normalized coordinates into clamped pixel coordinates.

    Expected input:
    - normalized_x and normalized_y are usually in [0, 1]

    Why clamping is still applied:
    - Real tracking outputs can become slightly out of range on edge cases.
    - Drawing and mapping code should not produce invalid screen coordinates.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(
            f"Frame dimensions must be positive. Received width={frame_width}, height={frame_height}."
        )

    x = clamp(normalized_x, 0.0, 1.0) * (frame_width - 1)
    y = clamp(normalized_y, 0.0, 1.0) * (frame_height - 1)

    return Point2D(x=x, y=y)


def build_active_region(
    frame_width: int,
    frame_height: int,
    padding_x_ratio: float,
    padding_y_ratio: float,
) -> Rect:
    """
    Build the inner active control region inside the camera frame.

    Example:
    - If padding_x_ratio is 0.18, then 18% is removed from the left and 18%
      from the right. The remaining middle area becomes the control region.

    Why this exists:
    - Mapping the entire frame directly to the full screen feels unstable.
    - An inner control region gives better precision and better edge behavior.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(
            f"Frame dimensions must be positive. Received width={frame_width}, height={frame_height}."
        )

    if not 0.0 <= padding_x_ratio < 0.5:
        raise ValueError(
            f"padding_x_ratio must be in [0.0, 0.5). Received {padding_x_ratio}."
        )

    if not 0.0 <= padding_y_ratio < 0.5:
        raise ValueError(
            f"padding_y_ratio must be in [0.0, 0.5). Received {padding_y_ratio}."
        )

    padding_x = frame_width * padding_x_ratio
    padding_y = frame_height * padding_y_ratio

    region = Rect(
        left=padding_x,
        top=padding_y,
        right=frame_width - padding_x,
        bottom=frame_height - padding_y,
    )

    if region.width <= 0 or region.height <= 0:
        raise ValueError(
            "Active region is invalid because padding consumed the full frame area."
        )

    return region


def clamp_point_to_rect(point: Point2D, rect: Rect) -> Point2D:
    """
    Clamp a point so it stays inside the rectangle.

    Why this exists:
    - Fingertip coordinates outside the active region should snap to the
      nearest valid control boundary instead of generating invalid mapping.
    """
    return Point2D(
        x=clamp(point.x, rect.left, rect.right),
        y=clamp(point.y, rect.top, rect.bottom),
    )


def remap_clamped(
    value: float,
    input_min: float,
    input_max: float,
    output_min: float,
    output_max: float,
) -> float:
    """
    Remap a value from one range to another, clamping to the input range first.

    Why this exists:
    - Cursor movement needs camera-region coordinates to map into screen-space.
    - Clamping first prevents values outside the source range from producing
      runaway output.

    Raises:
        ValueError:
            If the input range is zero-width.
    """
    if input_max == input_min:
        raise ValueError("Cannot remap value because input range width is zero.")

    clamped_value = clamp(
        value,
        minimum=min(input_min, input_max),
        maximum=max(input_min, input_max),
    )

    normalized = (clamped_value - input_min) / (input_max - input_min)
    return output_min + normalized * (output_max - output_min)


def map_point_from_rect_to_rect(
    point: Point2D,
    source_rect: Rect,
    target_rect: Rect,
) -> Point2D:
    """
    Map a point from a source rectangle into a target rectangle.

    What this is used for:
    - Mapping fingertip coordinates from the camera control region
      into full-screen cursor coordinates.
    """
    mapped_x = remap_clamped(
        value=point.x,
        input_min=source_rect.left,
        input_max=source_rect.right,
        output_min=target_rect.left,
        output_max=target_rect.right,
    )
    mapped_y = remap_clamped(
        value=point.y,
        input_min=source_rect.top,
        input_max=source_rect.bottom,
        output_min=target_rect.top,
        output_max=target_rect.bottom,
    )

    return Point2D(x=mapped_x, y=mapped_y)


def limit_point_delta(
    previous_point: Point2D,
    target_point: Point2D,
    max_distance: float,
) -> Point2D:
    """
    Limit how far a point is allowed to move in a single step.

    Why this exists:
    - One bad tracking frame should not throw the cursor across the screen.
    - This acts as a jump limiter for unstable detections.

    Behavior:
    - If the target is within max_distance, return the target unchanged.
    - If it is farther away, return a point on the line toward the target
      at exactly max_distance from the previous point.
    """
    if max_distance < 0:
        raise ValueError(
            f"max_distance must be non-negative. Received {max_distance}."
        )

    distance = distance_between_points(previous_point, target_point)

    if distance == 0 or distance <= max_distance:
        return target_point

    scale = max_distance / distance

    return Point2D(
        x=previous_point.x + (target_point.x - previous_point.x) * scale,
        y=previous_point.y + (target_point.y - previous_point.y) * scale,
    )