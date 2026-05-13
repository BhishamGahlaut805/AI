# services/embedding_service.py
import logging
import os
from typing import List

# Suppress Hugging Face and Sentence Transformers logs
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['HUGGINGFACE_HUB_VERBOSE'] = 'false'

from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

class EmbeddingService(Embeddings):
    """Sentence Transformers embedding service"""

    def __init__(self, config):
        self.config = config
        self.model_name = config.SENTENCE_TRANSFORMER_MODEL
        self.model = None
        self.dimension = config.PINECONE_DIMENSION
        self.native_dimension = None
        self.target_dimension = config.PINECONE_DIMENSION
        self.initialized = False
        self._load_model()

    def _load_model(self):
        """Load sentence transformer model with minimal logging"""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")

            # Suppress warnings during model load
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model = SentenceTransformer(
                    self.model_name,
                    device='cpu'  # Force CPU to avoid CUDA warnings
                )

            self.dimension = self.model.get_sentence_embedding_dimension()
            self.native_dimension = self.dimension
            self.initialized = True
            logger.info(f" Model loaded, dimension: {self.dimension}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def set_target_dimension(self, dimension: int):
        """Set target embedding dimension to match vector DB index."""
        try:
            parsed_dimension = int(dimension)
            if parsed_dimension > 0:
                self.target_dimension = parsed_dimension
                logger.info(
                    f"Embedding target dimension set to {self.target_dimension} "
                    f"(native: {self.native_dimension or self.dimension})"
                )
        except Exception:
            logger.warning(f"Invalid target dimension ignored: {dimension}")

    def _align_vector_dimension(self, vector: List[float]) -> List[float]:
        """Pad or truncate vectors to target dimension for Pinecone compatibility."""
        if not isinstance(vector, list):
            vector = list(vector)

        target = self.target_dimension or self.dimension
        current = len(vector)

        if target == current:
            return vector

        if current > target:
            return vector[:target]

        return vector + ([0.0] * (target - current))

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents"""
        if not self.model:
            self._load_model()

        try:
            embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            raw_embeddings = embeddings.tolist()
            return [self._align_vector_dimension(vec) for vec in raw_embeddings]
        except Exception as e:
            logger.error(f"Document embedding error: {e}")
            return []

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        if not self.model:
            self._load_model()

        try:
            embedding = self.model.encode(text, normalize_embeddings=True, show_progress_bar=False)
            return self._align_vector_dimension(embedding.tolist())
        except Exception as e:
            logger.error(f"Query embedding error: {e}")
            return []
