"""Pure-Python port of the SLANT whole-brain segmentation pipeline."""
try:
    from importlib.metadata import version as _version
    __version__ = _version("slantpy")       # single source of truth: pyproject.toml
except Exception:                           # running from a source tree that is not installed
    __version__ = "unknown"
