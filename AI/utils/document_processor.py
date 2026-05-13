# utils/document_processor.py
import os
import hashlib
import re
import logging
from typing import List, Dict, Any, Optional
import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Process PDF documents for RAG pipeline"""

    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF"""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n--- Page {page_num + 1} ---\n{page_text}"
            return text
        except Exception as e:
            logger.error(f"PDF extraction error {pdf_path}: {e}")
            return ""

    def process_pdf(self, pdf_path: str, student_id: str,
                    metadata: Dict[str, Any] = None) -> List[Document]:
        """Process PDF into chunks with metadata"""
        try:
            text = self.extract_text_from_pdf(pdf_path)
            if not text or len(text) < 100:
                logger.warning(f"Insufficient text in {pdf_path}")
                return []

            # Base metadata
            base_metadata = {
                "source": os.path.basename(pdf_path),
                "student_id": student_id,
                "file_path": pdf_path,
                "file_hash": hashlib.md5(text.encode()).hexdigest(),
                "chunk_id": None
            }

            if metadata:
                base_metadata.update(metadata)

            # Split into chunks
            chunks = self.text_splitter.split_text(text)

            # Create documents
            documents = []
            for i, chunk in enumerate(chunks):
                if len(chunk) < 50:  # Skip very small chunks
                    continue

                doc_metadata = base_metadata.copy()
                doc_metadata["chunk_id"] = i
                doc_metadata["chunk_count"] = len(chunks)
                doc_metadata["chunk_topics"] = self._extract_topics_from_chunk(chunk)

                doc = Document(page_content=chunk, metadata=doc_metadata)
                documents.append(doc)

            logger.info(f"Processed {pdf_path} into {len(documents)} chunks")
            return documents

        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            return []

    def process_selected_pdfs(self, student_id: str, pdfs_folder: str,
                               selected_pdfs: List[str]) -> List[Document]:
        """Process selected PDFs for a student"""
        all_documents = []

        if not os.path.exists(pdfs_folder):
            logger.warning(f"PDFs folder not found: {pdfs_folder}")
            return []

        for filename in selected_pdfs:
            pdf_path = os.path.join(pdfs_folder, filename)
            if os.path.exists(pdf_path):
                metadata = {
                    "filename": filename,
                    "upload_date": os.path.getctime(pdf_path)
                }
                documents = self.process_pdf(pdf_path, student_id, metadata)
                all_documents.extend(documents)
            else:
                logger.warning(f"PDF not found: {filename}")

        logger.info(f"Processed {len(all_documents)} chunks from {len(selected_pdfs)} PDFs")
        return all_documents

    def _extract_topics_from_chunk(self, chunk_text: str) -> List[str]:
        """Extract potential topics from chunk"""
        if not chunk_text:
            return []

        topics = []

        # Look for capitalized phrases (potential topic names)
        lines = chunk_text.split('\n')
        for line in lines[:5]:
            line = line.strip()
            if len(line) < 5 or len(line) > 100:
                continue

            # Check if it looks like a heading (all caps or capitalized words)
            words = line.split()
            if len(words) <= 8:
                # Check for all caps or title case
                if all(w[0].isupper() for w in words if w):
                    topics.append(line)

        # Extract important keywords
        words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', chunk_text)
        for phrase in words[:3]:
            if len(phrase) > 3 and phrase not in topics:
                topics.append(phrase)

        return list(set(topics))[:5]
    