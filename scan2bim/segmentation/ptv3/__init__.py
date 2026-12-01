"""Point Transformer V3 (m1 base) vendored from Pointcept (MIT License, see LICENSE).

Source: https://github.com/Pointcept/Pointcept/tree/main/pointcept/models
Only the inference path is used; Point Prompt Training norms are disabled.
"""
from .model import PointTransformerV3

__all__ = ["PointTransformerV3"]
