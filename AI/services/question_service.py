# services/question_service.py
import logging
import hashlib
import json
import time
from typing import List, Dict, Any, Optional
from datetime import datetime

from models.question_models import Question, QuestionType, DifficultyLevel

logger = logging.getLogger(__name__)

class QuestionService:
    """Service for question generation and management"""

    def __init__(self, config, llm_service, rag_service):
        self.config = config
        self.llm_service = llm_service
        self.rag_service = rag_service
        self.session_questions = {}  # session_id -> generated question IDs

    def generate_practice_questions(self, student_id: str, difficulty: float,
                                     concepts: List[str], session_id: str,
                                     count: int = 2) -> List[Question]:
        """Generate practice questions"""
        try:
            all_questions = []

            # Initialize session tracking
            if session_id not in self.session_questions:
                self.session_questions[session_id] = {
                    'generated_ids': [],
                    'difficulty_history': []
                }

            # Generate for each concept
            for concept in concepts[:2]:
                # Retrieve context
                result = self.rag_service.retrieve_context(
                    student_id=student_id,
                    query=f"{concept} explanation examples problems",
                    topics=[concept],
                    k=3
                )

                if not result.context:
                    logger.warning(f"No context for concept {concept}")
                    continue

                # Generate questions
                query = {
                    'question_type': 'MCQ',
                    'difficulty': int(difficulty * 10),
                    'concept': concept,
                    'count': count
                }

                questions_data = self.llm_service.generate_questions(result.context, query)

                # Convert to Question objects
                for q_data in questions_data[:count]:
                    question = self._create_question(q_data, concept, difficulty)

                    # Check for duplicates
                    if question.id not in self.session_questions[session_id]['generated_ids']:
                        all_questions.append(question)
                        self.session_questions[session_id]['generated_ids'].append(question.id)

            # Update history
            self.session_questions[session_id]['difficulty_history'].append(difficulty)

            logger.info(f"Generated {len(all_questions)} practice questions for session {session_id}")
            return all_questions[:count]

        except Exception as e:
            logger.error(f"Question generation error: {e}")
            return []

    def generate_real_test(self, student_id: str, paper_structure: Dict,
                            topics: List[str], global_difficulty: float) -> Dict:
        """Generate complete real test"""
        try:
            # Retrieve comprehensive context
            context_parts = []

            for topic in topics[:3]:
                result = self.rag_service.retrieve_context(
                    student_id=student_id,
                    query=f"{topic} detailed explanation examples problems",
                    topics=[topic],
                    k=5
                )
                if result.context:
                    context_parts.append(result.context)

            full_context = "\n\n".join(context_parts[:5])

            if not full_context:
                logger.warning("No context for test generation")
                return self._generate_fallback_test(paper_structure, topics)

            # Build prompt
            prompt = self._build_test_prompt(full_context, paper_structure, global_difficulty)
            response = self.llm_service.generate(prompt, max_tokens=2048)

            # Parse response
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                test_data = json.loads(json_match.group())
                return test_data

            return self._generate_fallback_test(paper_structure, topics)

        except Exception as e:
            logger.error(f"Test generation error: {e}")
            return self._generate_fallback_test(paper_structure, topics)

    def _create_question(self, data: Dict, concept: str, difficulty: float) -> Question:
        """Create Question object from data"""
        # Generate ID
        content = data.get('text', '') + str(time.time())
        q_id = hashlib.md5(content.encode()).hexdigest()[:12]

        # Get question type
        q_type = data.get('type', 'MCQ')
        if q_type not in ['MCQ', 'MSQ', 'NAT']:
            q_type = 'MCQ'

        # Validate options for MCQ/MSQ
        options = data.get('options', [])
        if q_type in ['MCQ', 'MSQ'] and not options:
            options = [
                {'id': 'A', 'text': f'Correct statement about {concept}'},
                {'id': 'B', 'text': 'Common misconception'},
                {'id': 'C', 'text': 'Related but incorrect'},
                {'id': 'D', 'text': 'Unrelated concept'}
            ]

        return Question(
            id=q_id,
            text=data.get('text', f'Question about {concept}'),
            type=QuestionType(q_type),
            difficulty=difficulty,
            difficulty_level=self._map_difficulty(difficulty * 10),
            options=options if q_type != 'NAT' else None,
            correct_answer=data.get('correct_answer', 'A'),
            explanation=data.get('explanation', 'Explanation not available'),
            solution_steps=data.get('solution_steps', []),
            concept_area=concept,
            topic=concept,
            marks=data.get('marks', 4),
            expected_time=data.get('expected_time', 120),
            metadata={'generated_at': datetime.now().isoformat()}
        )

    def _map_difficulty(self, difficulty: float) -> DifficultyLevel:
        """Map numeric difficulty to level"""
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

    def _build_test_prompt(self, context: str, structure: Dict, difficulty: float) -> str:
        """Build prompt for test generation"""
        return f"""[INST] Generate a complete test paper based on this context.

CONTEXT:
{context[:3000]}

PAPER STRUCTURE:
{json.dumps(structure, indent=2)}

GLOBAL DIFFICULTY: {int(difficulty * 10)}/10

Return a JSON object with:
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
                    "options": [{{"id": "A", "text": "Option"}}],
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

Return ONLY valid JSON. [/INST]"""

    def _generate_fallback_test(self, structure: Dict, topics: List[str]) -> Dict:
        """Generate fallback test"""
        sections = []
        total_questions = 0

        for i, section in enumerate(structure.get('sections', [])):
            section_name = section.get('name', f'Section {i+1}')
            section_count = section.get('questions_count', 5)

            questions = []
            for j in range(section_count):
                topic = topics[j % len(topics)] if topics else 'general'
                questions.append({
                    'id': hashlib.md5(f"{section_name}_{j}".encode()).hexdigest()[:12],
                    'text': f'Question about {topic}',
                    'type': 'MCQ',
                    'difficulty': 5,
                    'options': [
                        {'id': 'A', 'text': f'Correct statement about {topic}'},
                        {'id': 'B', 'text': 'Common misconception'},
                        {'id': 'C', 'text': 'Related but incorrect'},
                        {'id': 'D', 'text': 'Unrelated concept'}
                    ],
                    'correct_answer': 'A',
                    'explanation': f'This is a fallback question about {topic}.',
                    'concept_area': topic,
                    'marks': 4,
                    'expected_time': 120
                })

            sections.append({'name': section_name, 'questions': questions})
            total_questions += section_count

        return {
            'exam_type': 'Fallback Test',
            'total_duration': structure.get('total_duration', 180),
            'sections': sections,
            'total_questions': total_questions,
            'total_marks': total_questions * 4,
            'fallback': True
        }

    def clear_session(self, session_id: str):
        """Clear session data"""
        if session_id in self.session_questions:
            del self.session_questions[session_id]
            