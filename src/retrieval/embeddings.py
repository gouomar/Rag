"""Semantic embeddings: texts with a close meaning get close vectors."""

import numpy as np
import torch
from numpy.typing import NDArray
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 128  # the length used to train the model; the rest is ignored
BATCH_SIZE = 32


class Embedder:
    """The MiniLM model, on CPU."""

    def __init__(self, max_tokens: int = MAX_TOKENS) -> None:
        """Load the model, downloading it the first time."""
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).eval()

    def embed(
        self, texts: list[str], show_progress: bool = False
    ) -> NDArray[np.float32]:
        """Return one vector of length 1 per text, in the same order.

        With length 1, a dot product is the cosine similarity.
        """
        vectors = np.zeros(
            (len(texts), self.model.config.hidden_size), dtype=np.float32
        )
        # Texts of similar length go together, so little padding is wasted.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        starts = range(0, len(texts), BATCH_SIZE)
        for start in tqdm(starts, desc="Embedding", disable=not show_progress):
            batch = order[start:start + BATCH_SIZE]
            vectors[batch] = self._embed_batch([texts[i] for i in batch])
        return vectors

    def _embed_batch(self, texts: list[str]) -> NDArray[np.float32]:
        """Average the vectors of the words of each text."""
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        )
        with torch.inference_mode():
            words = self.model(**inputs).last_hidden_state
        # The mask is 0 for padding, which must not count in the average.
        mask = inputs["attention_mask"].unsqueeze(-1)
        means = (words * mask).sum(dim=1) / mask.sum(dim=1)
        unit = torch.nn.functional.normalize(means, dim=1)
        return np.asarray(unit.numpy(), dtype=np.float32)
