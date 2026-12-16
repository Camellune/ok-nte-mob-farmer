"""Failures with machine-readable stage details."""


class TaskError(Exception):
    def __init__(self, code, message, status="failed", *, details=None):
        self.code, self.message, self.status = code, message, status
        self.details = details or {}
        super().__init__(message)


class Stopped(Exception):
    """Stop requested or session unavailable. Never run recovery inputs."""
