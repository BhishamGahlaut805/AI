# services/rag_service.py
import logging
import hashlib
import json
import time
import os
import pickle
import re
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

from utils.document_processor import DocumentProcessor
from utils.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """Structured retrieval result"""
    context: str
    sources: List[Dict[str, Any]]
    relevance_scores: List[float]
    chunks_used: int
    retrieval_time_ms: int

class RAGService:
    """Enhanced RAG service with robust retrieval and caching"""

    def __init__(self, config, llm_service, embedding_service):
        self.config = config
        self.llm_service = llm_service
        self.embedding_service = embedding_service
        self.initialized = True

        self.doc_processor = DocumentProcessor(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )

        self.vector_store = VectorStoreManager(
            api_key=config.PINECONE_API_KEY,
            index_name=config.PINECONE_INDEX_NAME,
            embedding_service=embedding_service
        )

        # Caches
        self.index_state_cache = {}
        self.topic_cache = {}  # student_id -> {pdf_signature: topics}
        self.context_window_size = 3000
        self.min_relevance_score = 0.5

        # Thread pool for parallel processing
        self.executor = ThreadPoolExecutor(max_workers=4)

    def initialize_knowledge_base(self, student_id: str, selected_pdfs: List[str],
                                   rebuild: bool = False) -> Tuple[bool, Dict[str, Any]]:
        """Initialize knowledge base for selected PDFs with caching"""
        start_time = time.time()

        try:
            pdfs_folder = os.path.join(self.config.STUDENTS_DIR, student_id, 'pdfs')

            if not os.path.exists(pdfs_folder):
                return False, {'error': 'PDFs folder not found'}

            # Verify PDFs exist
            valid_pdfs = []
            for pdf_name in selected_pdfs:
                pdf_path = os.path.join(pdfs_folder, pdf_name)
                if os.path.exists(pdf_path):
                    valid_pdfs.append(pdf_name)
                else:
                    logger.warning(f"PDF not found: {pdf_name}")

            if not valid_pdfs:
                return False, {'error': 'No valid PDFs selected'}

            namespace = self.vector_store.get_student_namespace(student_id)
            current_state = self._get_index_state(student_id)

            # Generate signatures
            new_signatures = self._generate_pdf_signatures(student_id, valid_pdfs)

            # Check if indexing needed
            needs_indexing = rebuild or self._needs_indexing(student_id, new_signatures, current_state)

            if needs_indexing:
                logger.info(f"Indexing {len(valid_pdfs)} PDFs for student {student_id}")

                # Process PDFs in parallel
                documents = self._process_pdfs_parallel(student_id, pdfs_folder, valid_pdfs)

                if not documents:
                    return False, {'error': 'No content extracted'}

                # Clear existing if rebuilding
                if rebuild or current_state.get('pdf_signatures'):
                    self.vector_store.delete_student_documents(student_id)

                # Add in batches (optimized)
                self._add_documents_batched(documents, namespace)

                # Save state
                self._save_index_state(student_id, new_signatures, {
                    'total_chunks': len(documents),
                    'pdfs_processed': valid_pdfs
                })

                logger.info(f"Indexing completed in {time.time() - start_time:.2f}s")

            stats = self.vector_store.get_stats(namespace=namespace)

            metadata = {
                'pdfs_processed': valid_pdfs,
                'total_chunks': stats.get('total_vector_count', 0),
                'needs_indexing': needs_indexing,
                'indexing_time_ms': int((time.time() - start_time) * 1000) if needs_indexing else 0,
                'index_reused': not needs_indexing
            }

            return True, metadata

        except Exception as e:
            logger.error(f"Knowledge base initialization error: {e}")
            return False, {'error': str(e)}

    def _process_pdfs_parallel(self, student_id: str, pdfs_folder: str, pdfs: List[str]) -> List:
        """Process multiple PDFs in parallel for faster indexing"""
        all_documents = []
        futures = []

        for pdf_name in pdfs:
            pdf_path = os.path.join(pdfs_folder, pdf_name)
            if os.path.exists(pdf_path):
                future = self.executor.submit(
                    self.doc_processor.process_pdf,
                    pdf_path, student_id,
                    {"filename": pdf_name, "upload_date": os.path.getctime(pdf_path)}
                )
                futures.append((pdf_name, future))

        for pdf_name, future in futures:
            try:
                documents = future.result(timeout=120)  # 2 minute timeout per PDF
                all_documents.extend(documents)
                logger.info(f"Processed {pdf_name}: {len(documents)} chunks")
            except Exception as e:
                logger.error(f"Error processing {pdf_name}: {e}")

        return all_documents

    def _add_documents_batched(self, documents: List, namespace: str):
        """Add documents in optimized batches"""
        if not documents:
            return

        batch_size = 100
        total = len(documents)

        for i in range(0, total, batch_size):
            batch = documents[i:i+batch_size]
            try:
                self.vector_store.add_documents(batch, namespace=namespace)
                logger.info(f"Indexed batch {i//batch_size + 1}/{(total-1)//batch_size + 1}")
            except Exception as e:
                logger.error(f"Batch add error: {e}")
                # Try smaller batch
                if len(batch) > 10:
                    for j in range(0, len(batch), 10):
                        small_batch = batch[j:j+10]
                        try:
                            self.vector_store.add_documents(small_batch, namespace=namespace)
                            time.sleep(0.2)
                        except Exception as small_e:
                            logger.error(f"Small batch add error: {small_e}")

    def extract_topics_deep(self, student_id: str, selected_pdfs: List[str]) -> Dict[str, Any]:
        """
        Deep topic extraction using LLM from Pinecone indexed content
        This method actually uses the LLM to analyze the content and extract meaningful topics
        """
        try:
            # Generate cache key
            cache_key = self._generate_topic_cache_key(student_id, selected_pdfs)

            # Check memory cache first
            if cache_key in self.topic_cache:
                logger.info(f"Topics cache hit for {student_id}")
                return self.topic_cache[cache_key]

            # Check disk cache
            cached_topics = self._load_topic_cache(student_id, cache_key)
            if cached_topics:
                self.topic_cache[cache_key] = cached_topics
                logger.info(f"Topics disk cache hit for {student_id}")
                return cached_topics

            # Get namespace
            namespace = self.vector_store.get_student_namespace(student_id)

            # Collect content chunks from all selected PDFs
            all_content = []
            chunk_sources = []

            for pdf_name in selected_pdfs:
                # Retrieve relevant chunks - get more chunks for better coverage
                results = self.vector_store.similarity_search_with_score(
                    query=f"main topics key concepts important ideas from {pdf_name}",
                    k=20,  # Get more chunks for comprehensive analysis
                    filter={'source': pdf_name},
                    namespace=namespace
                )

                for doc, score in results:
                    if score >= 0.4:  # Lower threshold to include more content
                        all_content.append(doc.page_content)
                        chunk_sources.append({
                            'pdf': pdf_name,
                            'chunk_id': doc.metadata.get('chunk_id', 0),
                            'score': score
                        })

            if not all_content:
                logger.warning(f"No content found for PDFs: {selected_pdfs}")
                return {
                    'filtered_topics': [],
                    'removed_topics': [],
                    'confidence_scores': [],
                    'reasoning': 'No content found in PDFs'
                }

            # Combine content (limit to avoid token overflow)
            combined_content = "\n\n".join(all_content[:15])  # Use top 15 chunks
            if len(combined_content) > 8000:
                combined_content = combined_content[:8000] + "..."

            # Use LLM to extract topics
            topics_result = self.llm_service.extract_topics_from_content(
                content=combined_content,
                pdf_names=selected_pdfs
            )

            # If LLM extraction fails, fall back to chunk metadata
            if not topics_result.get('filtered_topics'):
                topics_result = self._extract_topics_from_metadata(all_content, chunk_sources)

            # Ensure we have at least some topics
            if not topics_result.get('filtered_topics'):
                # Last resort - extract from filenames
                topics_result = self._extract_topics_from_filenames(selected_pdfs)

            # Cache results
            self.topic_cache[cache_key] = topics_result
            self._save_topic_cache(student_id, cache_key, topics_result)

            logger.info(f"Extracted {len(topics_result.get('filtered_topics', []))} topics for student {student_id}")
            return topics_result

        except Exception as e:
            logger.error(f"Deep topic extraction error: {e}")
            # Fallback to simple extraction
            return self._extract_topics_from_filenames(selected_pdfs)

    def _extract_topics_from_metadata(self, content_chunks: List[str], sources: List[Dict]) -> Dict[str, Any]:
        """Extract topics from chunk metadata and content patterns"""
        topic_candidates = {}

        for chunk in content_chunks[:10]:
            # Look for capitalized phrases that might be topics
            # Pattern: Words starting with capital letters, possibly forming phrases
            pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
            matches = re.findall(pattern, chunk)

            for match in matches:
                if len(match) > 3 and len(match) < 50:
                    topic_candidates[match] = topic_candidates.get(match, 0) + 1

            # Look for common topic indicators
            lines = chunk.split('\n')
            for line in lines[:3]:  # Check first few lines
                line = line.strip()
                if line and len(line) > 5 and len(line) < 70:
                    # Check if it looks like a heading (ends with colon or is short)
                    if line.endswith(':') or len(line.split()) <= 6:
                        clean_line = line.rstrip(':').strip()
                        if clean_line not in topic_candidates:
                            topic_candidates[clean_line] = topic_candidates.get(clean_line, 0) + 2

        # Sort by frequency and get top candidates
        sorted_topics = sorted(topic_candidates.items(), key=lambda x: x[1], reverse=True)

        filtered_topics = [topic for topic, count in sorted_topics[:15]]
        confidence_scores = [min(0.5 + count * 0.1, 0.95) for _, count in sorted_topics[:15]]

        return {
            'filtered_topics': filtered_topics,
            'removed_topics': [],
            'confidence_scores': confidence_scores,
            'reasoning': 'Extracted from content patterns'
        }

    def _extract_topics_from_filenames(self, pdf_names: List[str]) -> Dict[str, Any]:
        """Extract topics from PDF filenames as last resort"""
        topics = []

        for pdf_name in pdf_names:
            # Remove extension
            base = os.path.splitext(pdf_name)[0]
            # Replace underscores and hyphens with spaces
            clean = re.sub(r'[_-]', ' ', base)
            # Split into words and filter
            words = clean.split()
            for word in words:
                # Remove common noise words
                if len(word) > 3 and word.lower() not in ['pdf', 'file', 'document', 'notes', 'lecture']:
                    # Capitalize properly
                    if word[0].isupper() or word.isupper():
                        topics.append(word)
                    else:
                        topics.append(word.capitalize())

        # Remove duplicates
        topics = list(set(topics))[:10]
        confidence_scores = [0.6] * len(topics)

        return {
            'filtered_topics': topics,
            'removed_topics': [],
            'confidence_scores': confidence_scores,
            'reasoning': 'Extracted from filenames (fallback)'
        }

    def _generate_topic_cache_key(self, student_id: str, pdfs: List[str]) -> str:
        """Generate cache key for topics"""
        content = f"{student_id}_{sorted(pdfs)}"
        return hashlib.md5(content.encode()).hexdigest()

    def _load_topic_cache(self, student_id: str, cache_key: str) -> Optional[Dict]:
        """Load topics from disk cache"""
        try:
            cache_dir = os.path.join(self.config.STUDENTS_DIR, student_id, 'cache')
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, f"topics_{cache_key}.pkl")

            if os.path.exists(cache_path):
                with open(cache_path, 'rb') as f:
                    data = pickle.load(f)
                    # Check if cache is fresh (less than 7 days old)
                    if 'cached_at' in data:
                        age = time.time() - data['cached_at']
                        if age < 7 * 24 * 3600:  # 7 days
                            return data['topics']
        except Exception as e:
            logger.warning(f"Error loading topic cache: {e}")

        return None

    def _save_topic_cache(self, student_id: str, cache_key: str, topics: Dict):
        """Save topics to disk cache"""
        try:
            cache_dir = os.path.join(self.config.STUDENTS_DIR, student_id, 'cache')
            os.makedirs(cache_dir, exist_ok=True)

            cache_path = os.path.join(cache_dir, f"topics_{cache_key}.pkl")
            with open(cache_path, 'wb') as f:
                pickle.dump({
                    'topics': topics,
                    'cached_at': time.time()
                }, f)
        except Exception as e:
            logger.warning(f"Error saving topic cache: {e}")

    def retrieve_context(self, student_id: str, query: str, topics: List[str] = None,
                         k: int = 5) -> RetrievalResult:
        """Retrieve relevant context"""
        start_time = time.time()

        try:
            namespace = self.vector_store.get_student_namespace(student_id)

            # Build search query
            search_query = query
            if topics:
                search_query = f"{query} {' '.join(topics[:3])}"

            # Search
            results = self.vector_store.similarity_search_with_score(
                query=search_query,
                k=k,
                namespace=namespace
            )

            # Process results
            docs = []
            scores = []
            sources = []

            for doc, score in results:
                if score >= self.min_relevance_score:
                    docs.append(doc.page_content)
                    scores.append(score)
                    sources.append({
                        'source': doc.metadata.get('source', 'unknown'),
                        'chunk_id': doc.metadata.get('chunk_id', 0),
                        'topics': doc.metadata.get('chunk_topics', [])[:3]
                    })

            # Combine context
            context = self._combine_context(docs)

            return RetrievalResult(
                context=context,
                sources=sources,
                relevance_scores=scores,
                chunks_used=len(docs),
                retrieval_time_ms=int((time.time() - start_time) * 1000)
            )

        except Exception as e:
            logger.error(f"Context retrieval error: {e}")
            return RetrievalResult("", [], [], 0, int((time.time() - start_time) * 1000))

    def _combine_context(self, docs: List[str]) -> str:
        """Combine document chunks into context"""
        if not docs:
            return ""

        combined = []
        total_length = 0

        for doc in docs:
            if total_length + len(doc) > self.context_window_size:
                remaining = self.context_window_size - total_length
                if remaining > 200:
                    combined.append(doc[:remaining])
                break

            combined.append(doc)
            total_length += len(doc)

        return "\n\n".join(combined)

    def _generate_pdf_signatures(self, student_id: str, pdfs: List[str]) -> Dict:
        """Generate signatures for PDFs"""
        signatures = {}
        pdfs_folder = os.path.join(self.config.STUDENTS_DIR, student_id, 'pdfs')

        for pdf_name in pdfs:
            pdf_path = os.path.join(pdfs_folder, pdf_name)
            if os.path.exists(pdf_path):
                stats = os.stat(pdf_path)
                signatures[pdf_name] = {
                    'size': stats.st_size,
                    'modified': stats.st_mtime,
                    'hash': hashlib.md5(f"{pdf_name}_{stats.st_size}_{stats.st_mtime}".encode()).hexdigest()
                }

        return signatures

    def _get_index_state(self, student_id: str) -> Dict:
        """Get index state from cache"""
        if student_id in self.index_state_cache:
            return self.index_state_cache[student_id]

        try:
            state_path = os.path.join(
                self.config.STUDENTS_DIR, student_id, 'metadata', 'index_state.json'
            )
            if os.path.exists(state_path):
                with open(state_path, 'r') as f:
                    state = json.load(f)
                    self.index_state_cache[student_id] = state
                    return state
        except Exception:
            pass

        return {'pdf_signatures': {}}

    def _save_index_state(self, student_id: str, signatures: Dict, metadata: Dict):
        """Save index state"""
        state = {
            'pdf_signatures': signatures,
            'last_indexed': datetime.now().isoformat(),
            'metadata': metadata
        }

        self.index_state_cache[student_id] = state

        try:
            metadata_dir = os.path.join(self.config.STUDENTS_DIR, student_id, 'metadata')
            os.makedirs(metadata_dir, exist_ok=True)

            state_path = os.path.join(metadata_dir, 'index_state.json')
            with open(state_path, 'w') as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save index state: {e}")

    def _needs_indexing(self, student_id: str, new_signatures: Dict, current_state: Dict) -> bool:
        """Check if indexing is needed"""
        current = current_state.get('pdf_signatures', {})

        # Quick check - if number of PDFs changed
        if len(new_signatures) != len(current):
            return True

        # Check for changes (only compare hashes)
        for pdf_name, sig in new_signatures.items():
            current_sig = current.get(pdf_name)
            if not current_sig or current_sig.get('hash') != sig['hash']:
                return True

        return False
    