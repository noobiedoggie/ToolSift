"""toolsift: send small models only the tools they need."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("toolsift")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0"
