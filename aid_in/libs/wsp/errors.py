"""Weight-space programming exception types."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .


class WeightProgramError(ValueError):
    """Raised when a weight-space program is invalid or cannot run."""

    def __init__(self, message: str, report: dict | None = None) -> None:
        """Initialize the error with a message and an optional partial report.

        Args:
            message (str): Human-readable error message.
            report (dict | None): Optional partial report that describes the failure.
        """
        super().__init__(message)
        self.report = report
        """Partial report associated with the failure."""


class ProgramGuardError(WeightProgramError):
    """Raised when a weight-space program result violates one of its guards."""
