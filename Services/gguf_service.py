# Services/gguf_service.py
"""
GGUF model service using llama-cpp-python for Mistral-7B Q5_K_M
Updated for compatibility with llama-cpp-python v0.2.67
"""

import logging
import os
import json
import re
import time
from typing import List, Dict, Any, Optional, Generator
from threading import Lock
from datetime import datetime

from llama_cpp import Llama
from config import Config

logger = logging.getLogger(__name__)


class GGUFChatService:
    """
    Singleton service for GGUF quantized Mistral-7B model.
    Uses llama-cpp-python for efficient CPU inference.
    Compatible with llama-cpp-python v0.2.67
    """

    _instance = None
    _instance_lock = Lock()

    def __init__(self, model_path: str = None):
        """
        Initialize GGUF service.

        Args:
            model_path: Path to GGUF model file
        """
        self.model_path = model_path or Config.GGUF_MODEL_PATH
        self.model = None
        self._load_lock = Lock()
        self.is_loaded = False
        self.load_time = None
        self._load_error = None
        self.model_info = {}

        # Create models directory if it doesn't exist
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)

        logger.info(f"📁 GGUF model path: {self.model_path}")

    @classmethod
    def get_instance(cls, model_path: str = None):
        """Get or create singleton instance."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = GGUFChatService(model_path)
            return cls._instance

    def ensure_loaded(self):
        """Load the GGUF model if not already loaded."""
        if self.is_loaded:
            return

        with self._load_lock:
            if self.is_loaded:
                return

            start_time = time.time()

            try:
                # Check if model file exists
                if not os.path.exists(self.model_path):
                    raise FileNotFoundError(
                        f"Model file not found at {self.model_path}. "
                        f"Please download it first using download_gguf_model.py"
                    )

                # Get file size
                file_size_gb = os.path.getsize(self.model_path) / (1024**3)
                logger.info(f"🔄 Loading GGUF model from: {self.model_path}")
                logger.info(f"📊 Model size: {file_size_gb:.2f} GB")
                logger.info(f"⚙️ Using {Config.CPU_THREADS} CPU threads")
                logger.info("⏳ This will take 10-30 seconds on first load...")

                # Load the model with optimized settings for CPU
                self.model = Llama(
                    model_path=self.model_path,
                    n_ctx=Config.CONTEXT_SIZE,
                    n_threads=Config.CPU_THREADS,
                    n_batch=512,  # Batch size for prompt processing
                    use_mmap=True,  # Use memory mapping for faster loading
                    use_mlock=False,  # Don't lock memory
                    verbose=False,
                    seed=42,
                    n_gpu_layers=0  # CPU only
                )

                self.is_loaded = True
                self.load_time = time.time() - start_time
                self.model_info = {
                    'path': self.model_path,
                    'size_gb': file_size_gb,
                    'context_size': Config.CONTEXT_SIZE,
                    'threads': Config.CPU_THREADS,
                    'load_time': self.load_time,
                    'version': '0.2.67'
                }

                logger.info(f"✅ Model loaded in {self.load_time:.2f} seconds")

            except Exception as e:
                self._load_error = str(e)
                logger.error(f"❌ Error loading GGUF model: {e}", exc_info=True)
                raise

    def generate(
        self,
        prompt: str,
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
        top_k: int = None,
        repeat_penalty: float = None,
        stop: List[str] = None,
        stream: bool = False
    ) -> str:
        """
        Generate text using the GGUF model.

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            repeat_penalty: Repetition penalty
            stop: Stop sequences
            stream: Whether to stream the response

        Returns:
            Generated text
        """
        try:
            self.ensure_loaded()

            # Use defaults from config if not specified
            max_tokens = max_tokens or Config.MAX_TOKENS
            temperature = temperature or Config.TEMPERATURE
            top_p = top_p or Config.TOP_P
            top_k = top_k or Config.TOP_K
            repeat_penalty = repeat_penalty or Config.REPETITION_PENALTY

            # For v0.2.67, we can use create_chat_completion
            output = self.model.create_chat_completion(
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=repeat_penalty,
                stop=stop or [],
                stream=stream
            )

            if stream:
                # Handle streaming response
                full_response = ""
                for chunk in output:
                    if chunk and 'choices' in chunk and chunk['choices']:
                        delta = chunk['choices'][0].get('delta', {})
                        content = delta.get('content', '')
                        if content:
                            full_response += content
                return full_response
            else:
                # Handle normal response
                if output and 'choices' in output and len(output['choices']) > 0:
                    return output['choices'][0]['message']['content'].strip()
                return ""

        except Exception as e:
            logger.error(f"❌ Generation error: {e}")
            return ""

    def generate_with_template(
        self,
        template: str,
        **kwargs
    ) -> str:
        """
        Generate using a template with variables.

        Args:
            template: Prompt template with {placeholders}
            **kwargs: Values for placeholders

        Returns:
            Generated text
        """
        prompt = template.format(**kwargs)
        return self.generate(prompt)

    def generate_json(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> Optional[Dict]:
        """
        Generate and parse JSON response.

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens
            temperature: Temperature

        Returns:
            Parsed JSON or None
        """
        response = self.generate(prompt, max_tokens=max_tokens, temperature=temperature)

        if not response:
            return None

        try:
            # Try to find JSON in response
            json_match = re.search(r'(\{.*\}|\[.*\])', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON: {e}")

        return None

    def generate_questions(
        self,
        context: str,
        query: Dict[str, Any]
    ) -> List[Dict]:
        """
        Generate questions using optimized prompt.

        Args:
            context: Text context
            query: Question parameters

        Returns:
            List of question dictionaries
        """
        question_type = query.get('question_type', 'MCQ')
        difficulty = query.get('difficulty', 5)
        concept = query.get('concept', 'general')
        count = query.get('count', 2)

        # Create optimized prompt for Q5_K_M model
        prompt = f"""[INST] Generate {count} {question_type} questions about {concept}.

Context:
{context[:2000]}

Requirements:
- Difficulty level (1-10): {difficulty}
- Question type: {question_type}

Return ONLY a valid JSON array with this exact structure:
[
  {{
    "text": "question text",
    "type": "{question_type}",
    "difficulty": {difficulty},
    "options": [
      {{"id": "A", "text": "option A text"}},
      {{"id": "B", "text": "option B text"}},
      {{"id": "C", "text": "option C text"}},
      {{"id": "D", "text": "option D text"}}
    ],
    "correct_answer": "A",
    "explanation": "detailed explanation",
    "concept_area": "{concept}",
    "marks": 4,
    "expected_time": 120
  }}
]

Return ONLY the JSON array, no other text. [/INST]"""

        response = self.generate(prompt, max_tokens=768, temperature=0.7)

        if not response:
            return []

        try:
            # Extract JSON array
            json_match = re.search(r'\[[\s\S]*\]', response, re.DOTALL)
            if json_match:
                questions = json.loads(json_match.group())
                return questions if isinstance(questions, list) else [questions]
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}")

        return []

    def extract_topics(self, text: str) -> List[str]:
        """
        Extract topics from text.

        Args:
            text: Input text

        Returns:
            List of topics
        """
        prompt = f"""[INST] Extract 5-10 main educational topics from this text.
Return ONLY a JSON array of strings.

Text:
{text[:2000]}

Topics JSON: [/INST]"""

        response = self.generate(prompt, max_tokens=256, temperature=0.3)

        if not response:
            return []

        try:
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                topics = json.loads(json_match.group())
                return [t for t in topics if isinstance(t, str) and len(t) > 3][:10]
        except:
            pass

        # Fallback: extract capitalized phrases
        candidates = re.findall(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', text)
        return list(set(candidates))[:10]

    def get_status(self) -> Dict:
        """Get service status."""
        return {
            'model_path': self.model_path,
            'loaded': self.is_loaded,
            'load_time': self.load_time,
            'error': self._load_error,
            'info': self.model_info
        }

    def cleanup(self):
        """Clean up model resources."""
        if self.model:
            # Delete model instance to free memory
            del self.model
            self.model = None
            self.is_loaded = False
            import gc
            gc.collect()
            logger.info("🧹 Model resources cleaned up")
            