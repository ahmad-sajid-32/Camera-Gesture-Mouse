"""
File: src/core/system_controller.py

Purpose:
- Provide OS-level system command execution for non-pointer gestures.
- Keep keyboard-launch behavior outside gesture interpretation and mouse output.
- Expose a small, explicit interface for Windows on-screen keyboard control.
"""

from __future__ import annotations

from dataclasses import dataclass
import subprocess

from src.config.settings import AppSettings
from src.utils.logger import get_logger


@dataclass(frozen=True, slots=True)
class SystemCommandResult:
    """Result of one system command request."""

    command_name: str
    was_emitted: bool
    was_ignored: bool


class SystemController:
    """
    Execute non-pointer system commands for gesture-driven actions.
    """

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._logger = get_logger(
            logger_name=settings.logging.logger_name,
            log_level=settings.logging.log_level,
        )

    def open_keyboard(self) -> SystemCommandResult:
        """
        Launch the configured Windows on-screen keyboard executable.
        """
        executable = self._settings.keyboard_command.command_executable.strip()
        if not executable:
            self._logger.warning(
                "Keyboard command ignored because no executable is configured."
            )
            return SystemCommandResult(
                command_name="open_keyboard",
                was_emitted=False,
                was_ignored=True,
            )

        try:
            subprocess.Popen([executable])
        except Exception:
            self._logger.exception(
                "Failed to launch keyboard executable '%s'.",
                executable,
            )
            raise

        self._logger.debug(
            "Keyboard executable launched successfully: '%s'.",
            executable,
        )
        return SystemCommandResult(
            command_name="open_keyboard",
            was_emitted=True,
            was_ignored=False,
        )
