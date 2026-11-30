"""MemSlate: Clean-room open-source AI memory & context engine (Supermemory v5 compatible)."""

from __future__ import annotations

__version__ = "0.1.0"

from memslate.config import MemSlateConfig
from memslate.engine import MemSlateEngine

__all__ = ["MemSlateConfig", "MemSlateEngine", "__version__"]
