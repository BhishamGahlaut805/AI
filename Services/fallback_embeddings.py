# services/fallback_embeddings.py
"""
Fallback embedding service using sentence-transformers when Gemini embeddings are unavailable
"""
import os
import logging
import numpy as np
from typing import List
import hashlib
import warnings

logger = logging.getLogger(__name__)

# Hugging Face auth + noise control
HF_TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    or os.getenv("HUGGING_FACE_HUB_TOKEN")
)

if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_TOKEN

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("DISABLE_TQDM", "1")

logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

warnings.filterwarnings(
    "ignore",
    message=".*UNEXPECTED.*",
    category=UserWarning,
)

try:
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging as transformers_logging
    transformers_logging.set_verbosity_error()
    try:
        transformers_logging.disable_progress_bar()
    except Exception:
        pass
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not installed. Install with: pip install sentence-transformers")

class FallbackEmbeddings:
    """Fallback embedding service using sentence-transformers"""

    def __init__(self, model_name='all-MiniLM-L6-v2', target_dimension=768):
        self.model_name = model_name
        self.model = None
        self.model_dimension = 384  # Base dimension for all-MiniLM-L6-v2
        self.dimension = target_dimension
        self._initialize()

    def _initialize(self):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.error("sentence-transformers not available")
            return

        try:
            try:
                self.model = SentenceTransformer(self.model_name, token=HF_TOKEN)
            except TypeError:
                self.model = SentenceTransformer(self.model_name)
            logger.info(f"Initialized fallback embedding model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize fallback model: {e}")

    def embed_query(self, text: str) -> List[float]:
        """Generate embedding for query"""
        if not self.model:
            return self._dummy_embedding(text)

        try:
            embedding = self.model.encode(text)
            return self._normalize_dimension(embedding.tolist())
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return self._dummy_embedding(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple documents"""
        if not self.model:
            return [self._dummy_embedding(text) for text in texts]

        try:
            embeddings = self.model.encode(texts)
            return [self._normalize_dimension(emb.tolist()) for emb in embeddings]
        except Exception as e:
            logger.error(f"Batch embedding error: {e}")
            return [self._dummy_embedding(text) for text in texts]

    def _normalize_dimension(self, embedding: List[float]) -> List[float]:
        """Pad or truncate embeddings to target dimension"""
        if len(embedding) >= self.dimension:
            return embedding[:self.dimension]
        return embedding + [0.0] * (self.dimension - len(embedding))

    def _dummy_embedding(self, text: str) -> List[float]:
        """Generate deterministic dummy embedding based on text hash"""
        hash_obj = hashlib.md5(text.encode())
        hash_bytes = hash_obj.digest()

        # Convert hash to deterministic list of floats normalized to [-1, 1]
        embedding = []
        for i in range(min(self.dimension, len(hash_bytes) * 4)):
            if i < len(hash_bytes) * 4:
                byte_val = hash_bytes[i // 4] if i // 4 < len(hash_bytes) else 0
                val = ((byte_val >> (8 * (i % 4))) & 0xFF) / 255.0
                embedding.append(val * 2 - 1)  # Scale to [-1, 1]
            else:
                embedding.append(0.0)

        # Pad to dimension
        while len(embedding) < self.dimension:
            embedding.append(0.0)

        return embedding[:self.dimension]


class WrappedEmbeddings:
    """Wrapper to make fallback embeddings compatible with LangChain interface"""

    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
        self.dimension = getattr(embedding_model, 'dimension', 384)

    def embed_query(self, text: str) -> List[float]:
        return self.embedding_model.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embedding_model.embed_documents(texts)
