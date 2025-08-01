"""Common tools package for reusable utilities across projects."""

from .version_manager import VersionManager, get_version_string, increment_major

__version__ = "1.0.0"
__all__ = ["VersionManager", "get_version_string", "increment_major"]