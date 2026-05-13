# document_processor.py
import os
import hashlib
from typing import List, Dict, Any
import re
import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import logging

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
            separators=["\n\n", "\n", " ", ""]
        )

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text()
            return text
        except Exception as e:
            logger.error(f"Error extracting text from PDF {pdf_path}: {str(e)}")
            return ""

    def process_pdf(self, pdf_path: str, student_id: str, metadata: Dict[str, Any] = None) -> List[Document]:
        """Process PDF and create chunks with metadata"""
        try:
            # Extract text
            text = self.extract_text_from_pdf(pdf_path)
            if not text:
                logger.warning(f"No text extracted from {pdf_path}")
                return []

            # Create base metadata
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
                doc_metadata = base_metadata.copy()
                doc_metadata["chunk_id"] = i
                doc_metadata["chunk_count"] = len(chunks)
                doc_metadata["chunk_topics"] = self._extract_chunk_topics(chunk)
                doc = Document(page_content=chunk, metadata=doc_metadata)
                documents.append(doc)

            logger.info(f"Processed {pdf_path} into {len(documents)} chunks")
            return documents

        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {str(e)}")
            return []

    def process_all_student_pdfs(self, student_id: str, pdfs_folder: str, selected_pdfs: List[str] = None) -> List[Document]:
        """Process all or selected PDFs for a student"""
        all_documents = []

        if not os.path.exists(pdfs_folder):
            logger.warning(f"PDFs folder not found: {pdfs_folder}")
            return []

        selected_set = set(selected_pdfs or [])

        for filename in os.listdir(pdfs_folder):
            if filename.endswith('.pdf'):
                if selected_set and filename not in selected_set:
                    continue

                pdf_path = os.path.join(pdfs_folder, filename)
                metadata = {
                    "filename": filename,
                    "upload_date": os.path.getctime(pdf_path)
                }
                documents = self.process_pdf(pdf_path, student_id, metadata)
                all_documents.extend(documents)

        if selected_set:
            logger.info(
                f"Processed {len(all_documents)} total chunks for student {student_id} from selected PDFs ({len(selected_set)})"
            )
        else:
            logger.info(f"Processed {len(all_documents)} total chunks for student {student_id}")
        return all_documents

    def _extract_chunk_topics(self, chunk_text: str) -> List[str]:
        """Extract lightweight topic hints from chunk text for metadata storage"""
        if not chunk_text:
            return []

        candidates = []
        lines = [line.strip() for line in chunk_text.splitlines() if line.strip()]

        for line in lines[:8]:
            cleaned = re.sub(r"^[\d\.\-\)\(\s]+", "", line)
            cleaned = re.sub(r"\s+", " ", cleaned).strip(':- ')

            if len(cleaned) < 4 or len(cleaned) > 70:
                continue
            if len(cleaned.split()) < 2 or len(cleaned.split()) > 7:
                continue

            candidates.append(cleaned)

        words = re.findall(r"\b[A-Za-z][A-Za-z\-]{3,}\b", chunk_text)
        frequent_words = []
        freq = {}
        for word in words:
            lower = word.lower()
            if lower in {'this', 'that', 'with', 'from', 'into', 'where', 'which', 'their', 'there', 'about', 'would', 'could', 'should'}:
                continue
            freq[lower] = freq.get(lower, 0) + 1

        for word, count in sorted(freq.items(), key=lambda item: item[1], reverse=True)[:4]:
            if count >= 2:
                frequent_words.append(word.title())

        merged = candidates + frequent_words
        deduped = []
        seen = set()
        for item in merged:
            key = item.lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)

        return deduped[:6]
