"""
Optimized Hugging Face chat service for Mistral-7B on CPU.
Configured to use D: drive for model storage.
"""

import logging
import os
import threading
import gc
import time
from typing import List, Dict, Optional, Any
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class HFChatService:
    """Singleton service for Mistral-7B with CPU optimization."""

    _instance = None
    _instance_lock = threading.Lock()

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self._load_lock = threading.Lock()
        self._load_error: Optional[str] = None
        self.is_loaded = False
        self.load_time = None

        # Get cache directory from environment
        self.cache_dir = os.getenv('HF_CACHE_DIR', 'D:/hf_cache')

        # Set Hugging Face environment variables to use D: drive
        os.environ['HF_HOME'] = self.cache_dir
        os.environ['TRANSFORMERS_CACHE'] = os.path.join(self.cache_dir, 'transformers')
        os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(self.cache_dir, 'hub')

        logger.info(f"📁 HF cache directory: {self.cache_dir}")

    @classmethod
    def get_instance(cls, model_name: str = None):
        """Get or create singleton instance."""
        if model_name is None:
            model_name = os.getenv('HF_CHAT_MODEL', 'mistralai/Mistral-7B-Instruct-v0.2')

        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = HFChatService(model_name=model_name)
            return cls._instance

    def _get_hf_token(self) -> Optional[str]:
        """Get Hugging Face token."""
        token = (
            os.getenv("HF_TOKEN") or
            os.getenv("HUGGINGFACEHUB_API_TOKEN") or
            os.getenv("HUGGINGFACE_TOKEN")
        )
        if not token:
            logger.warning("⚠️ HF token missing. Set HF_TOKEN in .env file.")
        return token

    def ensure_loaded(self):
        """Load model if not already loaded (optimized for CPU)."""
        if self.is_loaded:
            return

        with self._load_lock:
            if self.is_loaded:
                return

            start_time = time.time()

            try:
                token = self._get_hf_token()
                if not token:
                    raise RuntimeError("HF token missing")

                logger.info(f"🔄 Loading Mistral-7B from cache: {self.cache_dir}")
                logger.info("⏳ This will take 2-5 minutes on first load...")

                # Load tokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    token=token,
                    cache_dir=self.cache_dir,
                    local_files_only=False  # Allow download if not cached
                )

                # Set padding token
                if self.tokenizer.pad_token_id is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                # Load model (optimized for CPU)
                logger.info("🔄 Loading model into memory...")

                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    token=token,
                    cache_dir=self.cache_dir,
                    torch_dtype=torch.float32,  # CPU uses float32
                    low_cpu_mem_usage=True,
                    device_map="cpu"
                )

                self.model.eval()
                self.is_loaded = True
                self.load_time = time.time() - start_time

                logger.info(f"✅ Model loaded in {self.load_time:.2f} seconds")

                # Show cache info
                cache_path = os.path.join(self.cache_dir, 'models--mistralai--Mistral-7B-Instruct-v0.2')
                if os.path.exists(cache_path):
                    size_gb = self._get_folder_size(cache_path) / (1024**3)
                    logger.info(f"💾 Model cache size: {size_gb:.2f} GB")

            except Exception as e:
                self._load_error = str(e)
                logger.error(f"❌ Error loading model: {e}", exc_info=True)
                raise

    def _get_folder_size(self, folder_path: str) -> int:
        """Get folder size in bytes."""
        total = 0
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                if os.path.exists(file_path):
                    total += os.path.getsize(file_path)
        return total

    def generate_questions(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Generate text with optimized settings for question generation."""
        try:
            self.ensure_loaded()

            # Tokenize input
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)

            # Generate with CPU-optimized settings
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs.input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,  # Important for speed
                )

            # Decode and return
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract only the generated part (remove input prompt)
            prompt_length = len(self.tokenizer.decode(inputs.input_ids[0], skip_special_tokens=True))
            generated = response[prompt_length:].strip()

            return generated

        except Exception as e:
            logger.error(f"Generation error: {e}")
            return ""

    def generate_json_questions(self, context: str, query: Dict) -> List[Dict]:
        """Generate questions and ensure valid JSON output."""

        # Simplified prompt for better JSON compliance
        prompt = f"""Generate {query.get('count', 2)} {query.get('question_type', 'MCQ')} questions about {query.get('concept', 'the topic')}.

Difficulty level (1-10): {query.get('difficulty', 5)}

Context: {context[:1500]}

Return ONLY a valid JSON array with these exact fields:
- text: question text
- type: "{query.get('question_type', 'MCQ')}"
- difficulty: number 1-10
- options: array of objects with "id" (A,B,C,D) and "text"
- correct_answer: string (like "A")
- explanation: string
- concept_area: "{query.get('concept', 'general')}"
- marks: 4
- expected_time: 120

JSON:
"""

        try:
            response = self.generate_questions(prompt, max_new_tokens=512)

            # Extract JSON from response
            import re
            json_match = re.search(r'\[[\s\S]*\]', response)
            if json_match:
                questions = json.loads(json_match.group())
                return questions if isinstance(questions, list) else [questions]
            else:
                logger.warning("No JSON found in response")
                return []

        except Exception as e:
            logger.error(f"JSON generation error: {e}")
            return []

    def extract_topics(self, text: str) -> List[str]:
        """Extract topics from text."""

        prompt = f"""Extract 5-10 main educational topics from this text.
Return ONLY a JSON array of strings.

Text: {text[:2000]}

Topics JSON:
"""

        try:
            response = self.generate_questions(prompt, max_new_tokens=256)

            # Extract JSON array
            import re
            json_match = re.search(r'\[[\s\S]*\]', response)
            if json_match:
                topics = json.loads(json_match.group())
                return [t for t in topics if isinstance(t, str) and len(t) > 3][:10]
            else:
                # Fallback: extract capitalized phrases
                import re
                candidates = re.findall(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', text)
                return list(set(candidates))[:10]

        except Exception as e:
            logger.error(f"Topic extraction error: {e}")
            return []

    def cleanup(self):
        """Clean up resources."""
        if self.model:
            del self.model
            self.model = None
        if self.tokenizer:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        self.is_loaded = False
        logger.info("🧹 Model resources cleaned up")

    def get_status(self) -> Dict:
        """Get service status."""
        return {
            'model': self.model_name,
            'loaded': self.is_loaded,
            'cache_dir': self.cache_dir,
            'load_time': self.load_time,
            'error': self._load_error
        }

        