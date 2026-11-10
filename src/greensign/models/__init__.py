"""Importing this package registers every available model.

Deep models need PyTorch; without it they are simply not registered, so the
classical and transport-based models still work on a minimal install.
"""
from . import svm, transport  # noqa: F401

try:
    import torch  # noqa: F401
except ImportError:
    pass
else:
    from . import deep  # noqa: F401
