"""
File: src/core/camera.py

Purpose:
- Encapsulate webcam lifecycle management for Phase 1.
- Keep camera startup, frame reading, frame preparation, and shutdown
  separate from tracker and UI logic.
- Provide a small, testable surface for the rest of the application.

Phase 1 Scope:
- Open the webcam
- Apply requested frame width and height
- Read frames continuously
- Optionally mirror frames
- Cleanly release camera resources

Out of Scope:
- MediaPipe processing
- Overlay rendering
- Window event handling
- Mouse control
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.config.settings import CameraSettings
from src.utils.logger import get_logger


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """
    Container for one prepared camera frame.

    Why this exists:
    - It makes the return value explicit instead of returning raw tuples.
    - It keeps room for future expansion, such as timestamps or frame ids,
      without changing the read contract everywhere.
    """

    image: np.ndarray


class CameraManager:
    """
    Manage webcam open/read/release operations.

    Design rule:
    - This class is responsible only for camera concerns.
    - It does not know anything about hand tracking or gestures.
    """

    def __init__(self, settings: CameraSettings, logger_name: str, log_level: str) -> None:
        """
        Initialize the camera manager.

        Args:
            settings:
                Camera-related application settings.
            logger_name:
                Logical logger name from central settings.
            log_level:
                Console log level from central settings.
        """
        self._settings = settings
        self._logger = get_logger(logger_name=logger_name, log_level=log_level)
        self._capture: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        """
        Open the webcam and apply configured frame dimensions.

        Why this raises RuntimeError on failure:
        - Phase 1 should fail fast if the camera cannot be opened.
        - Continuing without a valid capture device would only create
          confusing downstream errors.
        """
        if self._capture is not None and self._capture.isOpened():
            self._logger.warning("Camera open requested, but webcam is already open.")
            return

        self._logger.info(
            "Opening webcam with camera_index=%s, frame_width=%s, frame_height=%s",
            self._settings.camera_index,
            self._settings.frame_width,
            self._settings.frame_height,
        )

        capture = cv2.VideoCapture(self._settings.camera_index)

        if not capture.isOpened():
            self._logger.error(
                "Failed to open webcam at camera_index=%s",
                self._settings.camera_index,
            )
            raise RuntimeError(
                f"Unable to open webcam at index {self._settings.camera_index}."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._settings.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._settings.frame_height)

        self._capture = capture

        actual_width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._logger.info(
            "Webcam opened successfully. Actual frame size=%sx%s",
            actual_width,
            actual_height,
        )

    def is_open(self) -> bool:
        """
        Return whether the webcam is currently open.
        """
        return self._capture is not None and self._capture.isOpened()

    def read_frame(self) -> CameraFrame:
        """
        Read and prepare the next webcam frame.

        Returns:
            CameraFrame containing the prepared image.

        Preparation performed:
        - Read one frame from OpenCV
        - Validate that the frame is not empty
        - Apply horizontal mirroring if configured

        Why this raises RuntimeError:
        - A failed frame read means the camera stream is no longer usable.
        - The main loop should stop cleanly instead of pretending the frame is valid.
        """
        if not self.is_open():
            self._logger.error("Frame read requested before webcam was opened.")
            raise RuntimeError("Cannot read frame because the webcam is not open.")

        assert self._capture is not None

        success, frame = self._capture.read()

        if not success or frame is None:
            self._logger.error("OpenCV returned a failed frame read.")
            raise RuntimeError("Failed to read frame from webcam.")

        if frame.size == 0:
            self._logger.error("OpenCV returned an empty frame.")
            raise RuntimeError("Received an empty frame from webcam.")

        prepared_frame = self._prepare_frame(frame)

        return CameraFrame(image=prepared_frame)

    def release(self) -> None:
        """
        Release webcam resources safely.

        Why this method is idempotent:
        - Shutdown code may run more than once in a guarded finally block.
        - Releasing an already released camera should not crash the app.
        """
        if self._capture is None:
            self._logger.debug("Camera release requested, but no webcam instance exists.")
            return

        if self._capture.isOpened():
            self._logger.info("Releasing webcam resources.")
            self._capture.release()
            self._logger.info("Webcam released successfully.")
        else:
            self._logger.debug("Camera release requested, but webcam was already closed.")

        self._capture = None

    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply camera-frame preparation steps required by Phase 1.

        Current behavior:
        - Optionally mirror the frame horizontally

        Why this stays private:
        - Frame preparation is an internal camera concern.
        - Other modules should receive a ready-to-use frame.
        """
        prepared = frame

        if self._settings.mirror_frame:
            prepared = cv2.flip(prepared, 1)

        return prepared