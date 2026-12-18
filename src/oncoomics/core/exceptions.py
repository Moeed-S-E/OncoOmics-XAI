"""Project exceptions."""


class OncoOmicsError(Exception):
    """Base class for project errors."""


class ConfigError(OncoOmicsError):
    """A configuration file is missing or invalid."""


class DataNotFoundError(OncoOmicsError, FileNotFoundError):
    """A required data file is not on disk."""


class WorkflowNotImplementedError(OncoOmicsError, NotImplementedError):
    """A planned research workflow has not been implemented yet."""
