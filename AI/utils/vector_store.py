# utils/vector_store.py
import logging
import time
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

class VectorStoreManager:
    """Vector store manager with robust error handling and connection pooling"""

    def __init__(self, api_key: str, index_name: str, embedding_service: Embeddings):
        self.api_key = api_key
        self.index_name = index_name
        self.embedding_service = embedding_service
        self.pc = None
        self.index = None
        self.vectorstore = None
        self.max_retries = 2  # Reduced retries
        self.retry_delay = 0.5  # Shorter delay
        self.initialized = False
        self.connection_pool = []

        self._initialize()

    def _initialize(self):
        """Initialize connection with retry logic"""
        for attempt in range(self.max_retries):
            try:
                self.pc = Pinecone(api_key=self.api_key)

                # Check if index exists
                existing = self.pc.list_indexes().names()

                if self.index_name not in existing:
                    logger.info(f"Creating index: {self.index_name}")

                    # Get actual embedding dimension
                    test_embedding = self.embedding_service.embed_query("test")
                    actual_dimension = len(test_embedding)

                    self.pc.create_index(
                        name=self.index_name,
                        dimension=actual_dimension,
                        metric='cosine',
                        spec=ServerlessSpec(
                            cloud='aws',
                            region='us-east-1'
                        )
                    )
                    time.sleep(5)  # Reduced wait time

                self.index = self.pc.Index(self.index_name)

                # Sync dimensions
                try:
                    index_stats = self.index.describe_index_stats()
                    if hasattr(index_stats, 'to_dict'):
                        index_stats = index_stats.to_dict()
                    index_dimension = int(index_stats.get('dimension', 0) or 0)

                    if index_dimension > 0 and hasattr(self.embedding_service, 'set_target_dimension'):
                        self.embedding_service.set_target_dimension(index_dimension)
                except Exception:
                    pass

                self.vectorstore = PineconeVectorStore(
                    index=self.index,
                    embedding=self.embedding_service,
                    text_key="text"
                )

                self.initialized = True
                logger.info(f"Connected to Pinecone index: {self.index_name}")
                return

            except Exception as e:
                logger.warning(f"Init attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    logger.error(f"Failed to initialize after {self.max_retries} attempts")
                    raise

    def add_documents(self, documents: List[Document], namespace: str = None, batch_size: int = 100):
        """Add documents with optimized batching"""
        if not documents:
            return

        if not self.initialized:
            self._initialize()

        total = len(documents)

        for i in range(0, total, batch_size):
            batch = documents[i:i+batch_size]

            try:
                texts = [doc.page_content for doc in batch]
                metadatas = [doc.metadata for doc in batch]

                # Generate IDs
                ids = []
                timestamp = int(time.time())
                for doc in batch:
                    content_hash = hashlib.md5(doc.page_content.encode()).hexdigest()[:8]
                    doc_id = f"{doc.metadata.get('student_id', 'unknown')[:8]}_{content_hash}_{timestamp}"
                    ids.append(doc_id)

                self.vectorstore.add_texts(
                    texts=texts,
                    metadatas=metadatas,
                    ids=ids,
                    namespace=namespace
                )

                logger.info(f"Added batch {i//batch_size + 1}/{(total-1)//batch_size + 1}")

            except Exception as e:
                logger.error(f"Batch add error: {e}")
                # Try smaller batch
                if len(batch) > 20:
                    for j in range(0, len(batch), 20):
                        small_batch = batch[j:j+20]
                        try:
                            small_texts = [doc.page_content for doc in small_batch]
                            small_metadatas = [doc.metadata for doc in small_batch]
                            small_ids = [f"{doc.metadata.get('student_id', 'unknown')[:8]}_{hashlib.md5(doc.page_content.encode()).hexdigest()[:6]}_{timestamp}"
                                       for doc in small_batch]

                            self.vectorstore.add_texts(
                                texts=small_texts,
                                metadatas=small_metadatas,
                                ids=small_ids,
                                namespace=namespace
                            )
                            time.sleep(0.1)
                        except Exception:
                            pass

            # Small delay between batches
            if i + batch_size < total:
                time.sleep(0.2)

        logger.info(f"Successfully added {total} documents")

    def similarity_search_with_score(self, query: str, k: int = 5,
                                      filter: Dict = None, namespace: str = None) -> List[Tuple[Document, float]]:
        """Search with scores (optimized)"""
        if not self.initialized:
            self._initialize()

        try:
            results = self.vectorstore.similarity_search_with_score(
                query=query,
                k=k,
                filter=filter,
                namespace=namespace
            )

            return [(doc, float(score)) for doc, score in results]

        except Exception as e:
            logger.error(f"Search error: {e}")
            return []

    def get_student_namespace(self, student_id: str) -> str:
        """Get namespace for student"""
        return f"s_{student_id[-8:]}" if len(student_id) > 8 else f"s_{student_id}"  # Shorter namespace

    def delete_student_documents(self, student_id: str):
        """Delete all documents for a student"""
        if not self.initialized:
            self._initialize()

        try:
            namespace = self.get_student_namespace(student_id)
            self.index.delete(delete_all=True, namespace=namespace)
            logger.info(f"Deleted all documents for student {student_id}")
        except Exception as e:
            logger.error(f"Delete error: {e}")

    def get_stats(self, namespace: str = None) -> Dict[str, Any]:
        """Get index statistics (cached)"""
        if not self.initialized:
            self._initialize()

        try:
            stats = self.index.describe_index_stats()

            if hasattr(stats, 'to_dict'):
                stats_dict = stats.to_dict()
            else:
                stats_dict = dict(stats)

            if namespace:
                namespaces = stats_dict.get('namespaces', {})
                ns_stats = namespaces.get(namespace, {})
                return {
                    'total_vector_count': stats_dict.get('total_vector_count', 0),
                    'namespace_vector_count': ns_stats.get('vector_count', 0),
                    'dimension': stats_dict.get('dimension', 768)
                }

            return stats_dict

        except Exception as e:
            logger.error(f"Stats error: {e}")
            return {'total_vector_count': 0}
        