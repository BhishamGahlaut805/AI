# services/llm_service.py
import logging
import json
import re
import os
import time
from typing import Optional, List, Dict, Any
from functools import lru_cache

# Suppress llama-cpp-python verbose logs
os.environ['LLAMA_CPP_LOG_LEVEL'] = 'error'

from llama_cpp import Llama
from config import Config

logger = logging.getLogger(__name__)

class LLMService:
    """Service for GGUF model interactions"""

    _instance = None

    def __new__(cls, config):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config):
        if not hasattr(self, 'initialized'):
            self.config = config
            self.model = None
            self.initialized = False
            self._load_model()

    def _load_model(self):
        """Load GGUF model with minimal logging"""
        try:
            logger.info(f"Loading GGUF model from {self.config.GGUF_MODEL_PATH}")

            self.model = Llama(
                model_path=self.config.GGUF_MODEL_PATH,
                n_ctx=self.config.CONTEXT_SIZE,
                n_threads=self.config.CPU_THREADS,
                n_gpu_layers=-1,
                verbose=False,
                logits_all=False,
                embedding=False
            )
            self.initialized = True
            logger.info("✅ Model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            raise

    def generate(self, prompt: str, max_tokens: int = None, temperature: float = None) -> str:
        """Generate text from prompt"""
        if not self.initialized:
            self._load_model()

        try:
            response = self.model.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens or self.config.MAX_TOKENS,
                temperature=temperature or self.config.TEMPERATURE,
                top_p=self.config.TOP_P,
                top_k=self.config.TOP_K,
                repeat_penalty=self.config.REPETITION_PENALTY,
                stop=["</s>", "[/INST]", "[INST]", "```"]
            )

            return response['choices'][0]['message']['content']
        except Exception as e:
            logger.error(f"Generation error: {e}")
            return ""

    def extract_topics_from_content(self, content: str, pdf_names: List[str]) -> Dict[str, Any]:
        """
        Extract meaningful topics from document content using LLM
        """
        prompt = f"""[INST] You are an expert in educational content analysis. Your task is to extract the main educational topics from the provided document content.

DOCUMENT CONTENT:
{content[:4000]}

PDF FILENAMES:
{', '.join(pdf_names)}

INSTRUCTIONS:
1. Identify 5-15 main educational topics covered in this content
2. Topics should be specific, meaningful, and suitable for generating practice questions
3. Remove any irrelevant text, headers, footers, or noise
4. Topics should be 2-5 words typically
5. Return topics in order of importance/relevance

Return a JSON object with this exact structure:
{{
    "filtered_topics": ["Topic 1", "Topic 2", "Topic 3"],
    "confidence_scores": [0.95, 0.87, 0.82],
    "reasoning": "Brief explanation of topic selection"
}}

Return ONLY valid JSON. [/INST]"""

        response = self.generate(prompt, max_tokens=800, temperature=0.3)

        try:
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())

                # Validate structure
                if 'filtered_topics' in result and isinstance(result['filtered_topics'], list):
                    # Ensure confidence scores exist
                    if 'confidence_scores' not in result:
                        result['confidence_scores'] = [0.8] * len(result['filtered_topics'])

                    return result
        except Exception as e:
            logger.error(f"Failed to parse topic extraction response: {e}")

        # Fallback to simple extraction
        return self._simple_topic_extraction(content, pdf_names)

    def _simple_topic_extraction(self, content: str, pdf_names: List[str]) -> Dict[str, Any]:
        """Simple rule-based topic extraction as fallback"""
        # Look for capitalized phrases
        pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        matches = re.findall(pattern, content)

        # Count frequencies
        topic_counts = {}
        for match in matches[:50]:
            if len(match) > 3 and len(match) < 50:
                topic_counts[match] = topic_counts.get(match, 0) + 1

        # Sort by frequency
        sorted_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)

        filtered_topics = [topic for topic, count in sorted_topics[:10]]
        confidence_scores = [min(0.5 + count * 0.05, 0.9) for _, count in sorted_topics[:10]]

        return {
            'filtered_topics': filtered_topics,
            'confidence_scores': confidence_scores,
            'reasoning': 'Simple frequency-based extraction'
        }

    def generate_questions(self, context: str, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate questions based on context"""
        prompt = self._build_question_prompt(context, query)
        response = self.generate(prompt, max_tokens=1024, temperature=0.7)

        try:
            # Extract JSON from response
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                questions = json.loads(json_match.group())
                return questions
        except Exception as e:
            logger.error(f"Failed to parse questions: {e}")

        return []

    def _build_question_prompt(self, context: str, query: Dict[str, Any]) -> str:
        """Build prompt for question generation"""
        return f"""[INST] You are an expert question generator. Based on the context, generate {query.get('count', 2)} {query.get('question_type', 'MCQ')} questions.

CONTEXT:
{context[:2000]}

REQUIREMENTS:
- Difficulty: {query.get('difficulty', 5)}/10
- Concept: {query.get('concept', 'general')}
- Type: {query.get('question_type', 'MCQ')}

Return a JSON array with questions. Each question should have:
- text: Question text
- type: "{query.get('question_type', 'MCQ')}"
- difficulty: number 1-10
- options: array of {{"id": "A", "text": "option text"}} (for MCQ/MSQ)
- correct_answer: string or array of strings
- explanation: string
- concept_area: string
- marks: number
- expected_time: seconds

Return ONLY the JSON array. [/INST]"""

    def filter_topics(self, topics: List[str], pdf_names: List[str]) -> Dict[str, Any]:
        """Filter and refine topics using LLM"""
        if not topics:
            return {
                'filtered_topics': [],
                'removed_topics': [],
                'confidence_scores': [],
                'reasoning': 'No topics to filter'
            }

        prompt = f"""[INST] You are an expert in educational content analysis. Filter and refine these topics.

TOPICS:
{json.dumps(topics[:30], indent=2)}

PDF SOURCES:
{json.dumps(pdf_names, indent=2)}

INSTRUCTIONS:
1. Remove irrelevant, gibberish, or non-educational topics
2. Remove author names, copyright notices, page numbers
3. Standardize topic names (proper capitalization)
4. Merge similar topics
5. Keep only meaningful educational topics (3-50 characters)
6. Maximum 15 topics

Return JSON:
{{
    "filtered_topics": ["Topic 1", "Topic 2"],
    "removed_topics": ["Removed 1"],
    "confidence_scores": [0.95, 0.87],
    "reasoning": "Brief explanation"
}}

Return ONLY valid JSON. [/INST]"""

        response = self.generate(prompt, max_tokens=800, temperature=0.3)

        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            logger.error(f"Failed to parse topic filter response: {e}")

        # Return rule-based fallback
        return self._rule_based_filter(topics)

    def _rule_based_filter(self, topics: List[str]) -> Dict[str, Any]:
        """Rule-based topic filtering fallback"""
        filtered = []
        removed = []
        scores = []

        noise_patterns = [
            r'^\d+$', r'copyright', r'all rights reserved', r'page \d+',
            r'dr\.', r'prof\.', r'lecture \d+', r'chapter \d+',
            r'university', r'institute', r'college', r'department of',
            r'©', r'™', r'®', r'www\.', r'http', r'\.com', r'\.org'
        ]

        for topic in topics[:30]:
            if not topic or len(topic) < 3:
                removed.append(topic)
                continue

            topic_lower = topic.lower()

            # Check noise patterns
            is_noise = any(re.search(pattern, topic_lower) for pattern in noise_patterns)
            if is_noise:
                removed.append(topic)
                continue

            # Check if it looks valid
            words = topic.split()
            if len(words) > 10:
                removed.append(topic)
                continue

            filtered.append(topic)
            scores.append(0.7)

        return {
            'filtered_topics': filtered[:15],
            'removed_topics': removed[:15],
            'confidence_scores': scores[:15],
            'reasoning': 'Rule-based filtering applied'
        }
        