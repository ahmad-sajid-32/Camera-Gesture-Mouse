"""
File: src/core/hand_tracker.py

Purpose:
- Encapsulate MediaPipe Hand Landmarker setup and live-stream inference for Phase 1.
- Convert OpenCV camera frames into MediaPipe images.
- Submit frames to the Hand Landmarker asynchronously.
- Store callback results into shared application state.

Phase 1 Scope:
- Validate model availability
- Create Hand Landmarker in LIVE_STREAM mode
- Convert BGR frames to SRGB MediaPipe images
- Submit frames with monotonically increasing timestamps
- Store the latest result in shared state

Out of Scope:
- Gesture interpretation
- Mouse control
- Cursor smoothing
- UI drawing
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)
from mediapipe.tasks.python.vision.hand_landmarker import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarkerResult,
)

from src.config.settings import AppSettings
from src.core.state import AppState
from src.utils.logger import get_logger


class HandTracker:
    """
    Manage MediaPipe Hand Landmarker lifecycle and live-stream inference.

    Design rule:
    - This class owns only hand-tracking concerns.
    - It does not decide gestures.
    - It does not draw overlays.
    - It does not move the mouse.
    """

    def __init__(self, settings: AppSettings, state: AppState) -> None:
        """
        Initialize the hand tracker.

        Args:
            settings:
                The centralized immutable application settings.
            state:
                Shared runtime state used to store tracker outputs.
        """
        self._settings = settings
        self._state = state
        self._logger = get_logger(
            logger_name=settings.logging.logger_name,
            log_level=settings.logging.log_level,
        )
        self._landmarker: Optional[HandLandmarker] = None

    def initialize(self) -> None:
        """
        Validate configuration and create the MediaPipe Hand Landmarker.

        Why this fails fast:
        - If the model file is missing or the tracker cannot initialize,
          the application should stop immediately.
        - Starting the camera loop without a working tracker would only
          create misleading downstream behavior.
        """
        if self._landmarker is not None:
            self._logger.warning(
                "Hand tracker initialization requested, but tracker already exists."
            )
            return

        model_path = self._settings.paths.hand_landmarker_model_path
        self._validate_model_path(model_path)

        running_mode = self._resolve_running_mode(
            self._settings.hand_tracker.running_mode
        )

        options = HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_hands=self._settings.hand_tracker.max_num_hands,
            min_hand_detection_confidence=self._settings.hand_tracker.min_hand_detection_confidence,
            min_hand_presence_confidence=self._settings.hand_tracker.min_hand_presence_confidence,
            min_tracking_confidence=self._settings.hand_tracker.min_tracking_confidence,
            result_callback=self._on_result,
        )

        self._logger.info(
            "Initializing Hand Landmarker with model_path=%s, running_mode=%s, num_hands=%s",
            model_path,
            self._settings.hand_tracker.running_mode,
            self._settings.hand_tracker.max_num_hands,
        )

        try:
            self._landmarker = HandLandmarker.create_from_options(options)
        except Exception as exc:
            self._logger.exception("Failed to initialize Hand Landmarker.")
            raise RuntimeError("Failed to initialize MediaPipe Hand Landmarker.") from exc

        self._logger.info("Hand Landmarker initialized successfully.")

    def is_initialized(self) -> bool:
        """
        Return whether the Hand Landmarker is ready.
        """
        return self._landmarker is not None

    def submit_frame(self, frame_bgr: np.ndarray, frame_timestamp_ms: int) -> int:
        """
        Convert an OpenCV frame to a MediaPipe image and submit it asynchronously.

        Args:
            frame_bgr:
                The current frame from OpenCV in BGR format.
            frame_timestamp_ms:
                The measured frame timestamp in milliseconds.

        Returns:
            The safe monotonically increasing timestamp actually submitted.

        Why this method returns the submitted timestamp:
        - The caller may want visibility into the actual timestamp used
          after monotonic correction.

        Why this raises RuntimeError on failure:
        - A tracker submission failure means the core Phase 1 pipeline
          is no longer functioning correctly.
        """
        if self._landmarker is None:
            self._logger.error("Frame submission requested before tracker initialization.")
            raise RuntimeError("Cannot submit frame because the hand tracker is not initialized.")

        if frame_bgr is None:
            self._logger.error("Frame submission received a None frame.")
            raise RuntimeError("Cannot submit a None frame to the hand tracker.")

        if frame_bgr.size == 0:
            self._logger.error("Frame submission received an empty frame.")
            raise RuntimeError("Cannot submit an empty frame to the hand tracker.")

        safe_timestamp_ms = self._state.next_timestamp_ms(frame_timestamp_ms)
        mp_image = self._build_mediapipe_image(frame_bgr)

        try:
            self._landmarker.detect_async(mp_image, safe_timestamp_ms)
        except Exception as exc:
            self._logger.exception(
                "Hand tracker failed during detect_async at timestamp_ms=%s",
                safe_timestamp_ms,
            )
            raise RuntimeError("MediaPipe detect_async submission failed.") from exc

        self._logger.debug(
            "Submitted frame to Hand Landmarker at timestamp_ms=%s",
            safe_timestamp_ms,
        )
        return safe_timestamp_ms

    def close(self) -> None:
        """
        Close the Hand Landmarker safely.

        Why this method is idempotent:
        - Shutdown logic may call cleanup more than once.
        - Closing an already closed tracker should not crash the app.
        """
        if self._landmarker is None:
            self._logger.debug("Hand tracker close requested, but tracker is already closed.")
            return

        self._logger.info("Closing Hand Landmarker.")
        self._landmarker.close()
        self._landmarker = None
        self._logger.info("Hand Landmarker closed successfully.")

    def _validate_model_path(self, model_path: Path) -> None:
        """
        Validate that the required model file exists before tracker creation.
        """
        if not model_path.exists():
            self._logger.error(
                "Hand Landmarker model file does not exist at path=%s",
                model_path,
            )
            raise FileNotFoundError(
                f"Hand Landmarker model file not found: {model_path}"
            )

        if not model_path.is_file():
            self._logger.error(
                "Hand Landmarker model path is not a file: path=%s",
                model_path,
            )
            raise FileNotFoundError(
                f"Hand Landmarker model path is not a file: {model_path}"
            )

    def _resolve_running_mode(
        self,
        running_mode_name: str,
    ) -> VisionTaskRunningMode:
        """
        Convert the configured running mode name into MediaPipe's enum value.

        Phase 1 rule:
        - Only LIVE_STREAM is allowed because the project target is webcam input.
        """
        normalized = running_mode_name.strip().upper()

        if normalized != "LIVE_STREAM":
            self._logger.error(
                "Unsupported running mode for Phase 1: %s. Expected LIVE_STREAM.",
                running_mode_name,
            )
            raise ValueError(
                f"Unsupported running mode for Phase 1: {running_mode_name}. "
                "Expected LIVE_STREAM."
            )

        return VisionTaskRunningMode.LIVE_STREAM

    def _build_mediapipe_image(self, frame_bgr: np.ndarray) -> mp.Image:
        """
        Convert an OpenCV BGR frame into a MediaPipe SRGB image.

        Why color conversion is required:
        - OpenCV frames are BGR by default.
        - MediaPipe expects SRGB image input for this code path.
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    def _on_result(
        self,
        result: HandLandmarkerResult,
        output_image: mp.Image,
        timestamp_ms: int,
    ) -> None:
        """
        MediaPipe async callback for LIVE_STREAM results.

        Args:
            result:
                The hand tracking result for the processed frame.
            output_image:
                The MediaPipe image associated with the callback result.
                It is unused in Phase 1 but required by the callback signature.
            timestamp_ms:
                The timestamp of the processed frame in milliseconds.
        """
        del output_image  # Explicitly unused in Phase 1.

        self._state.update_tracker_result(
            frame_timestamp_ms=timestamp_ms,
            result=result,
        )

        snapshot = self._state.get_latest_snapshot()

        if snapshot.hand_detected:
            self._logger.debug(
                "Hand detected at timestamp_ms=%s with handedness=%s",
                timestamp_ms,
                snapshot.handedness_label,
            )
        else:
            self._logger.debug("No hand detected at timestamp_ms=%s", timestamp_ms)