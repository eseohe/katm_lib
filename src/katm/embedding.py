"""Sentence embedding module for KATM."""

from typing import List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class SentenceEmbedder:
    """Embeds texts using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        """Initialize SentenceEmbedder.

        Args:
            model_name: Name of the sentence-transformer model, or
                ``"model2vec:<name-or-dir>"`` for a static (Model2Vec) model.
            device: Device to use ('cuda', 'cpu', or None for auto-detect).
        """
        self.model_name = model_name

        # Static (Model2Vec) embeddings: "model2vec:minishlab/potion-base-8M" or
        # "static:/path/to/distilled_dir". No transformer, no torch device.
        from .flake.common import StaticEmbedder, is_static_spec
        self.is_static = is_static_spec(model_name)
        if self.is_static:
            self._static = StaticEmbedder(model_name.split(":", 1)[1])
            self.device, self._model = "cpu", None
            return

        # Auto-detect device if not specified
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self._model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts to dense embeddings.

        Args:
            texts: List of text strings to encode.
            batch_size: Batch size for encoding.

        Returns:
            numpy.ndarray of shape (N, D) where D is embedding dimension.
        """
        if not texts:
            return np.array([])
        if self.is_static:
            return self._static.encode(texts, batch_size=batch_size)

        # Encode returns a numpy array directly
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2 normalize for better clustering
        )

        return embeddings