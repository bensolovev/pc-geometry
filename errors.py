class PointCloudError(Exception):
    """Base error for point cloud processing."""


class MissingDependencyError(PointCloudError):
    """Raised when an optional dependency is required but unavailable."""


class PointCloudFormatError(PointCloudError):
    """Raised when a point cloud file has an unsupported or invalid format."""
