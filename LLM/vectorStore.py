# vector_store.py

from pinecone import Pinecone as PineconeClient, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from typing import List, Dict, Any, Optional
import hashlib
import logging
import time
from .config import Config

logger = logging.getLogger(__name__)

# Try to import fallback embeddings
try:
    from Services.fallback_embeddings import FallbackEmbeddings, WrappedEmbeddings
    FALLBACK_AVAILABLE = True
except ImportError:
    FALLBACK_AVAILABLE = False
    logger.warning("Fallback embeddings not available")


class VectorStoreManager:
    """Manage Pinecone vector store operations with robust embedding fallback"""

    def __init__(self, api_key: str, index_name: str):
        self.api_key = api_key
        self.index_name = index_name
        self.pc = None
        self.index = None
        self.embeddings = None
        self.vectorstore = None
        self.embedding_models = Config.EMBEDDING_MODELS
        self.use_fallback = False
        self.embedding_dimension = Config.PINECONE_DIMENSION

        self._initialize()

    def _initialize(self):
        """Initialize Pinecone connection with retry logic for embeddings"""
        try:
            # Create Pinecone client
            self.pc = PineconeClient(api_key=self.api_key)

            # Check if index exists
            existing_indexes = self.pc.list_indexes().names()

            if self.index_name not in existing_indexes:
                logger.info(f"Creating Pinecone index: {self.index_name}")
                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.embedding_dimension,
                    metric=Config.PINECONE_METRIC,
                    spec=ServerlessSpec(
                        cloud=Config.PINECONE_CLOUD,
                        region=Config.PINECONE_REGION
                    )
                )
                # Wait for index to be ready
                time.sleep(10)

            # Connect to index
            self.index = self.pc.Index(self.index_name)
            self._sync_index_dimension()

            # Initialize embeddings with retry logic
            self.embeddings = self._initialize_embeddings()

            if not self.embeddings:
                # Try fallback embeddings
                self.embeddings = self._initialize_fallback_embeddings()

            if not self.embeddings:
                raise RuntimeError("Failed to initialize any embedding model")

            # Initialize LangChain Pinecone vector store
            self.vectorstore = PineconeVectorStore(
                index=self.index,
                embedding=self.embeddings,
                text_key="text"
            )

            logger.info(f"Connected to Pinecone index: {self.index_name}")

        except Exception as e:
            logger.error(f"Error initializing Pinecone: {str(e)}")
            raise

    def _sync_index_dimension(self):
        """Read existing Pinecone index dimension and align embedding target."""
        try:
            index_info = self.pc.describe_index(self.index_name)

            index_dimension = getattr(index_info, 'dimension', None)
            if index_dimension is None and isinstance(index_info, dict):
                index_dimension = index_info.get('dimension')

            if index_dimension:
                self.embedding_dimension = int(index_dimension)
                logger.info(f"Using Pinecone index dimension: {self.embedding_dimension}")
        except Exception as e:
            logger.warning(f"Could not read index dimension for {self.index_name}: {str(e)}")

    def _initialize_embeddings(self) -> Optional[object]:
        """Initialize embeddings: sentence-transformers only (Gemini removed)."""

        # 1) Primary: sentence-transformers (aligned with EXAMPLESETUP)
        primary = self._initialize_fallback_embeddings()
        if primary:
            logger.info("Using sentence-transformers embeddings as primary provider")
            return primary

        logger.warning("No compatible sentence-transformer embedding provider available")
        return None

    def _initialize_fallback_embeddings(self) -> Optional[object]:
        """Initialize fallback embeddings using sentence-transformers"""

        if not FALLBACK_AVAILABLE:
            logger.error("Fallback embeddings not available")
            return None

        try:
            logger.info("Attempting to initialize fallback embeddings...")

            fallback = FallbackEmbeddings(
                model_name=Config.SENTENCE_TRANSFORMER_MODEL,
                target_dimension=self.embedding_dimension
            )
            wrapped = WrappedEmbeddings(fallback)
            test_vector = wrapped.embed_query("health check")

            if not test_vector:
                logger.error("Fallback embeddings produced no vector")
                return None

            self.use_fallback = True
            self.embedding_dimension = len(test_vector)
            logger.info(
                f"Initialized fallback embeddings ({'sentence-transformers' if fallback.model else 'deterministic hash'}) with dimension {self.embedding_dimension}"
            )
            return wrapped

        except Exception as e:
            logger.error(f"Fallback embedding initialization error: {str(e)}")
            return None

    def add_documents(self, documents: List[Document], namespace: str = None):
        """Add documents to vector store"""
        try:
            if not self.embeddings:
                raise RuntimeError("Embedding model not initialized")

            ids = []
            texts = []
            metadatas = []

            for doc in documents:
                content_hash = hashlib.md5(
                    doc.page_content.encode()
                ).hexdigest()
                doc_id = f"{doc.metadata.get('student_id', 'unknown')}_{content_hash}_{int(time.time())}"

                ids.append(doc_id)
                texts.append(doc.page_content)
                metadatas.append(doc.metadata)

            # Add in batches to avoid rate limits
            batch_size = 100
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                batch_metadatas = metadatas[i:i+batch_size]
                batch_ids = ids[i:i+batch_size]

                try:
                    self.vectorstore.add_texts(
                        texts=batch_texts,
                        metadatas=batch_metadatas,
                        ids=batch_ids,
                        namespace=namespace
                    )
                    logger.info(f"Added batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
                except Exception as batch_error:
                    logger.error(f"Error adding batch {i//batch_size + 1}: {batch_error}")

                    # Try smaller batch if error
                    if batch_size > 10:
                        logger.info("Retrying with smaller batch size...")
                        self._add_documents_small_batches(
                            batch_texts, batch_metadatas, batch_ids, namespace
                        )

                # Small delay between batches
                if i + batch_size < len(texts):
                    time.sleep(0.5)

            logger.info(f"Added {len(documents)} documents to namespace: {namespace}")

        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            raise

    def _add_documents_small_batches(self, texts, metadatas, ids, namespace):
        """Add documents in very small batches for error recovery"""
        small_batch_size = 10
        for j in range(0, len(texts), small_batch_size):
            try:
                self.vectorstore.add_texts(
                    texts=texts[j:j+small_batch_size],
                    metadatas=metadatas[j:j+small_batch_size],
                    ids=ids[j:j+small_batch_size],
                    namespace=namespace
                )
                time.sleep(0.2)
            except Exception as e:
                logger.error(f"Failed to add small batch: {e}")

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter: Dict = None,
        namespace: str = None
    ) -> List[Document]:
        """Perform similarity search"""
        try:
            if not self.embeddings:
                logger.error("Embedding model not initialized")
                return []

            return self.vectorstore.similarity_search(
                query=query,
                k=k,
                filter=filter,
                namespace=namespace
            )
        except Exception as e:
            logger.error(f"Error in similarity search: {str(e)}")
            return []

    def get_student_namespace(self, student_id: str) -> str:
        return f"student_{student_id}"

    def delete_student_documents(self, student_id: str):
        """Delete all documents for a student"""
        try:
            namespace = self.get_student_namespace(student_id)
            self.index.delete(delete_all=True, namespace=namespace)
            logger.info(f"Deleted all documents for student {student_id}")
        except Exception as e:
            logger.error(f"Error deleting student documents: {str(e)}")

    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics"""
        try:
            stats = self.index.describe_index_stats()
            if hasattr(stats, 'to_dict'):
                return stats.to_dict()
            return dict(stats)
        except Exception as e:
            logger.error(f"Error getting stats: {str(e)}")
            return {}
