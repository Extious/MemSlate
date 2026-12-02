"""MemSlate v1.0: Production open-source AI memory, bi-temporal entity graph & context engine."""

from __future__ import annotations

__version__ = "1.1.0"

from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine, MemSlateError

__all__ = ["MemSlateConfig", "MemSlateEngine", "MemSlateError", "__version__"]
