# question_generator.py
"""
Question generator using GGUF quantized Mistral-7B model (Q5_K_M)
"""

import json
import logging
from typing import List, Dict, Any, Optional
import time
import hashlib
from datetime import datetime
import re

from .config import Config
from .models import Question, QuestionType, DifficultyLevel
from Services.gguf_service import GGUFChatService

logger = logging.getLogger(__name__)


class QuestionGenerator:
    """Generate questions using GGUF quantized Mistral-7B model"""

    def __init__(self, api_key: str = None):
        """
        Initialize question generator with GGUF model.

        Args:
            api_key: Kept for compatibility (not used)
        """
        self.api_key = api_key
        self.model_path = Config.GGUF_MODEL_PATH
        self.gguf_service = GGUFChatService.get_instance(self.model_path)
        self.question_cache: Dict[str, Dict] = {}
        self.cache_ttl_seconds = 3600  # 1 hour
        self._initialize()

    def _initialize(self):
        """Initialize the service."""
        try:
            # Test load (will load model if not already loaded)
            self.gguf_service.ensure_loaded()
            logger.info(f"✅ Question generator initialized with GGUF model")
        except Exception as e:
            logger.error(f"❌ Failed to initialize: {e}")

    def generate_questions(self, context: str, query: Dict[str, Any]) -> List[Question]:
        """
        Generate questions using GGUF model.

        Args:
            context: Text context from PDFs
            query: Generation parameters

        Returns:
            List of Question objects
        """
        try:
            # Extract parameters
            question_type = query.get('question_type', 'MCQ')
            difficulty = query.get('difficulty', 5)
            concept = query.get('concept', 'general')
            count = min(query.get('count', 2), 5)  # Max 5 per batch

            # Check cache
            cache_key = self._build_cache_key(context, query)
            cached = self._get_cached(cache_key)
            if cached:
                logger.info(f"📦 Cache hit: {len(cached)} questions")
                return cached[:count]

            # Generate questions
            questions_data = self.gguf_service.generate_questions(context, query)

            if not questions_data:
                logger.warning("⚠️ No questions generated, using fallback")
                return self._build_fallback_questions(query)

            # Convert to Question objects
            questions = []
            for q_data in questions_data[:count]:
                try:
                    question = self._create_question(q_data, query)
                    questions.append(question)
                except Exception as e:
                    logger.error(f"Error creating question: {e}")
                    continue

            # Cache results
            if questions:
                self._set_cached(cache_key, questions)
                logger.info(f"✅ Generated {len(questions)} {question_type} questions")

            return questions

        except Exception as e:
            logger.error(f"❌ Error generating questions: {e}")
            return self._build_fallback_questions(query)

    def _create_question(self, data: Dict, query: Dict) -> Question:
        """
        Create Question object from generated data.

        Args:
            data: Question data dictionary
            query: Original query

        Returns:
            Question object
        """
        # Generate unique ID
        content = data.get('text', '') + str(data.get('correct_answer', '')) + str(time.time())
        question_id = hashlib.md5(content.encode()).hexdigest()[:12]

        # Get difficulty
        try:
            difficulty_value = float(data.get('difficulty', query.get('difficulty', 5)))
        except (ValueError, TypeError):
            difficulty_value = 5.0
        difficulty_value = max(1.0, min(10.0, difficulty_value))

        # Get question type
        q_type = data.get('type', query.get('question_type', 'MCQ'))
        if q_type not in ['MCQ', 'MSQ', 'NAT']:
            q_type = 'MCQ'

        # Validate options
        options = data.get('options', [])
        if q_type in ['MCQ', 'MSQ'] and (not options or len(options) < 2):
            options = [
                {'id': 'A', 'text': f'Correct statement about {data.get("concept_area", "the topic")}'},
                {'id': 'B', 'text': 'Common misconception'},
                {'id': 'C', 'text': 'Related but incorrect'},
                {'id': 'D', 'text': 'Unrelated concept'}
            ]

        # Validate correct answer
        correct_answer = data.get('correct_answer', 'A')
        if q_type == 'MSQ' and not isinstance(correct_answer, list):
            correct_answer = [correct_answer] if correct_answer else ['A']

        return Question(
            id=question_id,
            text=data.get('text', f'Question about {query.get("concept", "topic")}'),
            type=QuestionType(q_type),
            difficulty=difficulty_value / 10.0,
            difficulty_level=self._map_difficulty(difficulty_value),
            options=options if q_type != 'NAT' else None,
            correct_answer=correct_answer,
            explanation=data.get('explanation', 'Explanation not available.'),
            solution_steps=data.get('solution_steps', ['Step 1', 'Step 2', 'Step 3']),
            concept_area=data.get('concept_area', query.get('concept', 'general')),
            topic=query.get('concept', 'general'),
            subtopic=None,
            marks=data.get('marks', 4),
            expected_time=data.get('expected_time', 120),
            metadata={
                'generated_at': datetime.now().isoformat(),
                'model': 'Mistral-7B-Q5_K_M',
                'fallback': False
            }
        )

    def _map_difficulty(self, difficulty: float) -> DifficultyLevel:
        """Map numeric difficulty to level."""
        if difficulty < 2:
            return DifficultyLevel.VERY_EASY
        elif difficulty < 4:
            return DifficultyLevel.EASY
        elif difficulty < 6:
            return DifficultyLevel.MEDIUM
        elif difficulty < 8:
            return DifficultyLevel.HARD
        else:
            return DifficultyLevel.VERY_HARD

    def _build_fallback_questions(self, query: Dict) -> List[Question]:
        """Build fallback questions."""
        concept = query.get('concept', 'topic')
        count = query.get('count', 2)
        questions = []

        for i in range(count):
            q_id = hashlib.md5(f"{concept}_{i}_{time.time()}".encode()).hexdigest()[:12]
            questions.append(Question(
                id=q_id,
                text=f"Which statement best describes {concept}?",
                type=QuestionType('MCQ'),
                difficulty=0.5,
                difficulty_level=DifficultyLevel.MEDIUM,
                options=[
                    {'id': 'A', 'text': f'Correct definition of {concept}'},
                    {'id': 'B', 'text': f'Common misconception about {concept}'},
                    {'id': 'C', 'text': f'Related but incorrect statement'},
                    {'id': 'D', 'text': f'Unrelated concept'}
                ],
                correct_answer='A',
                explanation=f'This is a fallback question about {concept}.',
                concept_area=concept,
                topic=concept,
                marks=4,
                expected_time=120,
                metadata={'fallback': True}
            ))
        return questions

    def generate_real_test(self, context: str, paper_structure: Dict, global_difficulty: float) -> Dict:
        """Generate complete real test."""
        try:
            prompt = f"""[INST] Generate a complete test paper based on this context.

Context:
{context[:3000]}

Paper Structure:
{json.dumps(paper_structure, indent=2)}

Global Difficulty (1-10): {int(global_difficulty * 10)}

Return a valid JSON object with this structure:
{{
  "exam_type": "Practice Test",
  "total_duration": 180,
  "sections": [
    {{
      "name": "Section 1",
      "questions": [
        {{
          "text": "Question text",
          "type": "MCQ",
          "difficulty": 5,
          "options": [{{"id": "A", "text": "Option A"}}],
          "correct_answer": "A",
          "explanation": "Explanation",
          "concept_area": "Topic",
          "marks": 4,
          "expected_time": 120
        }}
      ]
    }}
  ],
  "total_questions": 10,
  "total_marks": 40
}}

Return ONLY the JSON object. [/INST]"""

            response = self.gguf_service.generate(prompt, max_tokens=1024, temperature=0.7)

            if response:
                # Extract JSON
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    test_data = json.loads(json_match.group())
                    return test_data

            return self._build_fallback_real_test(paper_structure)

        except Exception as e:
            logger.error(f"Error generating real test: {e}")
            return self._build_fallback_real_test(paper_structure)

    def _build_fallback_real_test(self, paper_structure: Dict) -> Dict:
        """Build fallback real test."""
        sections = []
        total_questions = 0

        for section in paper_structure.get('sections', []):
            section_name = section.get('name', 'Section')
            section_count = section.get('questions_count', 5)

            questions = []
            for i in range(section_count):
                questions.append({
                    'id': hashlib.md5(f"{section_name}_{i}".encode()).hexdigest()[:12],
                    'text': f'Sample question for {section_name}',
                    'type': 'MCQ',
                    'difficulty': 5,
                    'options': [
                        {'id': 'A', 'text': 'Correct answer'},
                        {'id': 'B', 'text': 'Incorrect option'},
                        {'id': 'C', 'text': 'Incorrect option'},
                        {'id': 'D', 'text': 'Incorrect option'}
                    ],
                    'correct_answer': 'A',
                    'explanation': 'This is a fallback question.',
                    'concept_area': section_name,
                    'marks': 4,
                    'expected_time': 120
                })

            sections.append({'name': section_name, 'questions': questions})
            total_questions += section_count

        return {
            'exam_type': 'Fallback Test',
            'total_duration': paper_structure.get('total_duration', 180),
            'sections': sections,
            'total_questions': total_questions,
            'total_marks': total_questions * 4,
            'fallback': True
        }

    def _build_cache_key(self, context: str, query: Dict) -> str:
        """Build cache key."""
        content = f"{context[:500]}{json.dumps(query, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()

    def _get_cached(self, key: str) -> Optional[List[Question]]:
        """Get from cache if valid."""
        if key in self.question_cache:
            item = self.question_cache[key]
            if time.time() - item['timestamp'] < self.cache_ttl_seconds:
                return item['questions']
        return None

    def _set_cached(self, key: str, questions: List[Question]):
        """Set cache."""
        self.question_cache[key] = {
            'timestamp': time.time(),
            'questions': questions
        }
