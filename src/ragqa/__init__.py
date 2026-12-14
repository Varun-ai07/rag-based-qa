"""ragqa: retrieval-augmented question answering over documents.

Pipeline: load documents -> structure-aware chunking -> embeddings -> FAISS index
-> similarity retrieval -> grounded answer with citations. Evaluation of
retrieval quality is built in (:mod:`ragqa.evaluation`).
"""

from __future__ import annotations

from ragqa.config import Settings
from ragqa.pipeline import RagPipeline

__all__ = ["RagPipeline", "Settings", "__version__"]
__version__ = "1.0.0"
