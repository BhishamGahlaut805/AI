# services/topic_extractor.py
"""
Topic extractor using GGUF quantized Mistral-7B model
"""

import PyPDF2
import re
import json
import os
from typing import List, Dict, Any
import logging
from datetime import datetime

from config import Config
from Services.gguf_service import GGUFChatService

logger = logging.getLogger(__name__)


class TopicExtractor:
    """Extract topics from PDF documents using GGUF model"""

    def __init__(self, api_key: str = None):
        """
        Initialize topic extractor.

        Args:
            api_key: Kept for compatibility
        """
        self.api_key = api_key
        self.model_path = Config.GGUF_MODEL_PATH
        self.gguf_service = GGUFChatService.get_instance(self.model_path)
        self._initialize()

    def _initialize(self):
        """Initialize the service."""
        try:
            self.gguf_service.ensure_loaded()
            logger.info("✅ Topic extractor initialized with GGUF model")
        except Exception as e:
            logger.error(f"❌ Failed to initialize: {e}")

    def extract_topics_from_text(self, text: str, source_name: str = "") -> Dict[str, Any]:
        """
        Extract topics from text.

        Args:
            text: Input text
            source_name: Source identifier

        Returns:
            Dictionary with topics and metadata
        """
        try:
            if not text or len(text.strip()) < 100:
                return {"topics": [], "error": "Insufficient text"}

            preview_text = text[:3000]

            prompt = f"""[INST] Extract educational topics from the text below.
Return ONLY JSON in this exact format:
{{
  "topics": [
    {{
      "name": "Topic Name",
      "subtopics": ["Subtopic 1", "Subtopic 2"],
      "confidence": 0.0
    }}
  ],
  "estimated_questions": 10
}}

Rules:
- Keep topic names short and syllabus-like
- Remove duplicates and near-duplicates
- Return up to 12 best topics

Text:
{preview_text}

JSON: [/INST]"""

            response = self.gguf_service.generate(prompt, max_tokens=512, temperature=0.3)

            if response:
                # Parse JSON
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    topics_data = json.loads(json_match.group())
                    normalized = self._normalize_topics(topics_data)
                    if normalized.get("topics"):
                        normalized["source_name"] = source_name
                        normalized["extracted_at"] = datetime.now().isoformat()
                        return normalized

            # Fallback to heuristic extraction
            return self._heuristic_extraction(text, source_name)

        except Exception as e:
            logger.error(f"Error extracting topics: {e}")
            return self._heuristic_extraction(text, source_name)

    def extract_topics_from_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """
        Extract topics from PDF file.

        Args:
            pdf_path: Path to PDF file

        Returns:
            Dictionary with topics and metadata
        """
        try:
            text = self._extract_text_from_pdf(pdf_path)
            if not text:
                return {"topics": [], "error": "No text extracted"}

            return self.extract_topics_from_text(
                text=text,
                source_name=os.path.basename(pdf_path)
            )
        except Exception as e:
            logger.error(f"Error extracting from PDF: {e}")
            return {"topics": [], "error": str(e)}

    def _extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file."""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(min(len(pdf_reader.pages), 15)):  # First 15 pages
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text() + "\n"
            return text
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            return ""

    def _normalize_topics(self, topics_data: Dict) -> Dict[str, Any]:
        """Normalize and deduplicate topics."""
        raw_topics = topics_data.get("topics", [])
        normalized_topics = []
        seen = set()

        for item in raw_topics:
            if not isinstance(item, dict):
                continue

            name = str(item.get("name", "")).strip()
            if not name or len(name) < 3:
                continue

            # Normalize name
            name = re.sub(r"\s+", " ", name)
            key = name.lower()

            if key in seen:
                continue
            seen.add(key)

            # Get subtopics
            subtopics = item.get("subtopics", [])
            if not isinstance(subtopics, list):
                subtopics = []

            # Get confidence
            try:
                confidence = float(item.get("confidence", 0.7))
            except:
                confidence = 0.7

            normalized_topics.append({
                "name": name,
                "subtopics": [str(s).strip() for s in subtopics if str(s).strip()],
                "confidence": max(0.1, min(1.0, confidence))
            })

        # Get estimated questions
        estimated = topics_data.get("estimated_questions", 10)

        return {
            "topics": normalized_topics[:12],
            "estimated_questions": int(estimated)
        }

    def _heuristic_extraction(self, text: str, source_name: str) -> Dict[str, Any]:
        """Heuristic fallback extraction."""
        lines = [ln.strip() for ln in text.split('\n') if ln.strip()]
        candidates = []

        # Common noise phrases to filter out
        noise = {'prepared by', 'lecture notes', 'department of', 'college of',
                'university', 'copyright', 'page', 'chapter'}

        for line in lines[:100]:
            if len(line) < 5 or len(line) > 80:
                continue

            # Clean line
            clean = re.sub(r'^[\d\.\-\s]+', '', line)
            clean = re.sub(r'\s+', ' ', clean).strip(':,-')

            if not clean or len(clean.split()) < 2:
                continue

            # Check for noise
            if any(p in clean.lower() for p in noise):
                continue

            # Check if it looks like a topic (mostly letters, proper capitalization)
            if re.match(r'^[A-Z][a-z]+(?:\s+[A-Za-z]+)*$', clean):
                candidates.append(clean)

        # Deduplicate
        unique = []
        seen = set()
        for topic in candidates:
            key = topic.lower()
            if key not in seen:
                seen.add(key)
                unique.append({
                    "name": topic,
                    "subtopics": [],
                    "confidence": 0.5
                })

        return {
            "topics": unique[:10],
            "estimated_questions": len(unique) * 2,
            "source_name": source_name,
            "extracted_at": datetime.now().isoformat(),
            "fallback": True
        }
        