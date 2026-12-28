"""Structured persistence error types (zero I/O, zero Streamlit)."""


class StorageError(RuntimeError):
    """Structured storage failure raised by persistence and file-store helpers."""
