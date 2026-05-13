# services/rag_integration.py (enhanced version)
import os
import json
import logging
import hashlib
from typing import List, Dict, Any, Optional
from datetime import datetime
import numpy as np
from collections import defaultdict

from config import Config
from LLM.models import Question, QuestionBatch, PaperStructure
from LLM.ragPipeline import RAGPipeline
from LLM.models import QuestionType, DifficultyLevel

logger = logging.getLogger(__name__)

class RAGIntegrationService:
    """Enhanced RAG pipeline with robust LSTM integration"""

    def __init__(self):
        self.rag_pipeline = RAGPipeline()
        self.student_contexts = {}
        self.session_questions = {}
        self.concept_difficulty_mapping = {}  # Maps concepts to difficulty levels
        self.student_performance_history = defaultdict(list)

    def initialize_student_knowledge_base(
        self,
        student_id: str,
        selected_topics: List[str] = None,
        selected_pdfs: List[str] = None,
        rebuild: bool = False
    ) -> bool:
        """Initialize RAG with student's selected PDFs and selected topics"""
        try:
            success = self.rag_pipeline.initialize_student_knowledge_base(
                student_id,
                selected_pdfs=selected_pdfs,
                rebuild=rebuild
            )
            if success:
                # Create topic-specific context
                if selected_topics:
                    context = self._extract_topic_specific_context(student_id, selected_topics)
                else:
                    context = self.rag_pipeline.context_cache.get(student_id, {}).get('summary', '')

                self.student_contexts[student_id] = {
                    'initialized': True,
                    'selected_topics': selected_topics or [],
                    'selected_pdfs': selected_pdfs or [],
                    'context': context,
                    'timestamp': datetime.now().isoformat(),
                    'topic_difficulty_mapping': self._create_topic_difficulty_mapping(student_id)
                }
            return success
        except Exception as e:
            logger.error(f"Error initializing knowledge base: {str(e)}")
            return False

    def _extract_topic_specific_context(self, student_id: str, topics: List[str]) -> str:
        """Extract context specific to selected topics"""
        try:
            context_parts = []
            for topic in topics:
                # Retrieve context for each topic
                topic_context = self.rag_pipeline.retrieve_relevant_context(
                    student_id,
                    f"{topic} detailed explanation concepts examples",
                    k=5
                )
                if topic_context:
                    context_parts.append(f"TOPIC: {topic}\n{topic_context}")

            return "\n\n".join(context_parts)
        except Exception as e:
            logger.error(f"Error extracting topic context: {str(e)}")
            return ""

    def _create_topic_difficulty_mapping(self, student_id: str) -> Dict[str, float]:
        """Create mapping of topics to appropriate difficulty levels based on student performance"""
        try:
            # Load student performance data
            student_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'features')
            practice_features_path = os.path.join(student_dir, 'practice_features.csv')

            if os.path.exists(practice_features_path):
                import pandas as pd
                df = pd.read_csv(practice_features_path)

                if 'concept_area' in df.columns and 'accuracy' in df.columns:
                    # Calculate average difficulty for each concept based on performance
                    concept_performance = df.groupby('concept_area').agg({
                        'accuracy': 'mean',
                        'current_question_difficulty': 'mean'
                    }).to_dict('index')

                    mapping = {}
                    for concept, data in concept_performance.items():
                        # Adjust difficulty based on performance
                        base_difficulty = data.get('current_question_difficulty', 0.5)
                        accuracy = data.get('accuracy', 0.5)

                        if accuracy > 0.8:
                            # Student excels - increase difficulty
                            mapping[concept] = min(1.0, base_difficulty * 1.2)
                        elif accuracy < 0.4:
                            # Student struggles - decrease difficulty
                            mapping[concept] = max(0.1, base_difficulty * 0.8)
                        else:
                            mapping[concept] = base_difficulty

                    return mapping

            return {}

        except Exception as e:
            logger.error(f"Error creating topic difficulty mapping: {str(e)}")
            return {}

    def generate_questions_from_lstm(
        self,
        student_id: str,
        test_mode: str,
        lstm_output: Dict[str, Any],
        paper_structure: Dict[str, Any],
        session_id: str,
        previous_questions: List[str] = None
    ) -> Dict[str, Any]:
        """
        Enhanced question generation with robust LSTM integration
        """
        try:
            # Extract LSTM outputs
            practice_difficulty = lstm_output.get('practice_difficulty', 0.5)
            global_readiness = lstm_output.get('global_readiness', 0.5)
            concept_mastery = lstm_output.get('concept_mastery', {})
            stress_level = lstm_output.get('stress_level', 0.5)
            fatigue_index = lstm_output.get('fatigue_index', 0.3)

            # Get selected topics from session or paper structure
            selected_topics = paper_structure.get('topics', [])

            if not selected_topics:
                # Fallback to all topics from student context
                selected_topics = self.student_contexts.get(student_id, {}).get('selected_topics', [])

            # Adjust difficulty based on multiple factors
            adjusted_difficulty = self._robust_difficulty_adjustment(
                practice_difficulty,
                stress_level,
                fatigue_index,
                concept_mastery,
                student_id,
                selected_topics
            )

            # Get topic-specific difficulty adjustments
            topic_difficulties = self._calculate_topic_difficulties(
                selected_topics,
                adjusted_difficulty,
                concept_mastery,
                student_id
            )

            if test_mode == 'practice':
                default_batch_size = int(getattr(Config, 'BATCH_SIZE_PRACTICE', 2) or 2)
                requested_batch_size = int(paper_structure.get('batch_size', default_batch_size) or default_batch_size)
                requested_batch_size = max(1, min(requested_batch_size, 10))

                # Practice mode: Generate questions with topic-specific difficulties
                questions = self._generate_topic_specific_questions(
                    student_id=student_id,
                    topic_difficulties=topic_difficulties,
                    question_types=paper_structure.get('question_types', ['MCQ', 'MSQ', 'NAT']),
                    session_id=session_id,
                    count=requested_batch_size
                )

                if not questions:
                    questions = self._build_fallback_questions(
                        student_id=student_id,
                        topics=selected_topics,
                        difficulty=adjusted_difficulty,
                        count=requested_batch_size,
                        question_type=paper_structure.get('question_types', ['MCQ'])[0] if paper_structure.get('question_types') else 'MCQ'
                    )

                # Update performance history
                self.student_performance_history[student_id].append({
                    'timestamp': datetime.now().isoformat(),
                    'difficulty_used': adjusted_difficulty,
                    'topics': selected_topics,
                    'questions_generated': len(questions)
                })

                response = {
                    'success': True,
                    'mode': 'practice',
                    'batch_id': f"{session_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                    'questions': [q.dict() for q in questions],
                    'metadata': {
                        'difficulty_used': adjusted_difficulty,
                        'topic_difficulties': topic_difficulties,
                        'lstm_input': {
                            'practice_difficulty': practice_difficulty,
                            'global_readiness': global_readiness,
                            'stress_level': stress_level,
                            'fatigue_index': fatigue_index
                        },
                        'next_difficulty': self._robust_next_difficulty_prediction(
                            lstm_output,
                            questions,
                            student_id
                        ),
                        'timestamp': datetime.now().isoformat()
                    }
                }

            else:  # real test mode
                # Real test: Generate complete paper with balanced topic coverage
                test_data = self._generate_balanced_real_test(
                    student_id=student_id,
                    paper_structure=paper_structure,
                    global_difficulty=global_readiness,
                    topic_difficulties=topic_difficulties
                )

                response = {
                    'success': True,
                    'mode': 'real',
                    'test_id': f"{session_id}_real_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                    'test_data': test_data,
                    'metadata': {
                        'global_readiness': global_readiness,
                        'topic_difficulties': topic_difficulties,
                        'difficulty_distribution': self._analyze_difficulty_distribution(test_data),
                        'topic_coverage': self._analyze_topic_coverage(test_data, selected_topics),
                        'estimated_duration': paper_structure.get('total_duration', 180),
                        'timestamp': datetime.now().isoformat()
                    }
                }

            return response

        except Exception as e:
            logger.error(f"Error generating questions from LSTM: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }

    def _robust_difficulty_adjustment(
        self,
        base_difficulty: float,
        stress_level: float,
        fatigue_index: float,
        concept_mastery: Dict[str, float],
        student_id: str,
        selected_topics: List[str]
    ) -> float:
        """Comprehensive difficulty adjustment considering multiple factors"""
        adjusted = base_difficulty

        # Factor 1: Stress adjustment
        if stress_level > 0.7:
            adjusted *= 0.85  # Reduce difficulty when stressed
        elif stress_level < 0.3:
            adjusted *= 1.05  # Slightly increase when relaxed

        # Factor 2: Fatigue adjustment
        if fatigue_index > 0.6:
            adjusted *= 0.9  # Reduce when fatigued

        # Factor 3: Concept mastery adjustment
        if selected_topics and concept_mastery:
            # Calculate average mastery for selected topics
            topic_masteries = [concept_mastery.get(topic, 0.5) for topic in selected_topics]
            avg_mastery = sum(topic_masteries) / len(topic_masteries)

            if avg_mastery < 0.3:
                adjusted *= 0.7  # Significantly reduce for weak topics
            elif avg_mastery > 0.8:
                adjusted *= 1.15  # Increase for strong topics

        # Factor 4: Historical performance trend
        if student_id in self.student_performance_history:
            recent_history = self.student_performance_history[student_id][-5:]
            if recent_history:
                avg_performance = np.mean([h.get('questions_generated', 0) for h in recent_history])
                if avg_performance > 3:  # Good recent performance
                    adjusted *= 1.1

        # Factor 5: Topic difficulty mapping
        topic_mapping = self.student_contexts.get(student_id, {}).get('topic_difficulty_mapping', {})
        if selected_topics:
            topic_avg_difficulty = np.mean([topic_mapping.get(topic, 0.5) for topic in selected_topics])
            adjusted = (adjusted + topic_avg_difficulty) / 2  # Blend with topic-specific difficulty

        # Ensure within bounds
        return max(0.1, min(1.0, adjusted))

    def _calculate_topic_difficulties(
        self,
        topics: List[str],
        base_difficulty: float,
        concept_mastery: Dict[str, float],
        student_id: str
    ) -> Dict[str, float]:
        """Calculate individual difficulty for each topic"""
        topic_difficulties = {}
        topic_mapping = self.student_contexts.get(student_id, {}).get('topic_difficulty_mapping', {})

        for topic in topics:
            # Start with base difficulty
            difficulty = base_difficulty

            # Adjust based on concept mastery
            mastery = concept_mastery.get(topic, 0.5)
            if mastery < 0.3:
                difficulty = max(0.1, base_difficulty * 0.6)
            elif mastery < 0.5:
                difficulty = max(0.1, base_difficulty * 0.8)
            elif mastery > 0.8:
                difficulty = min(1.0, base_difficulty * 1.2)

            # Apply topic-specific mapping
            if topic in topic_mapping:
                difficulty = (difficulty + topic_mapping[topic]) / 2

            topic_difficulties[topic] = max(0.1, min(1.0, difficulty))

        return topic_difficulties

    def _generate_topic_specific_questions(
        self,
        student_id: str,
        topic_difficulties: Dict[str, float],
        question_types: List[str],
        session_id: str,
        count: int = 2
    ) -> List[Question]:
        """Generate questions with topic-specific difficulties"""
        all_questions = []

        # Initialize session tracking
        if session_id not in self.session_questions:
            self.session_questions[session_id] = {
                'generated_ids': [],
                'questions': [],
                'topic_counts': defaultdict(int)
            }

        # Determine how many questions per topic
        topics = list(topic_difficulties.keys())
        if not topics:
            return []

        questions_per_topic = max(1, count // len(topics))
        remaining_total = count

        for topic in topics:
            if remaining_total <= 0:
                break

            # Skip if we've generated enough for this topic in this session
            if self.session_questions[session_id]['topic_counts'][topic] >= questions_per_topic:
                continue

            difficulty = topic_difficulties[topic]

            # Retrieve relevant context for this topic
            context = self.rag_pipeline.retrieve_relevant_context(
                student_id,
                f"{topic} detailed explanation concepts examples",
                k=3
            )

            if not context:
                continue

            q_type = question_types[0] if question_types else 'MCQ'
            requested_count = min(questions_per_topic, remaining_total)

            query = {
                'question_type': q_type,
                'difficulty': int(difficulty * 10),
                'concept': topic,
                'count': requested_count
            }

            questions = self.rag_pipeline.question_generator.generate_questions(context, query)

            new_questions = [
                q for q in questions
                if q.id not in self.session_questions[session_id]['generated_ids']
            ]

            for q in new_questions:
                if remaining_total <= 0:
                    break

                q.metadata['topic'] = topic
                q.metadata['difficulty_adjusted'] = difficulty
                all_questions.append(q)
                self.session_questions[session_id]['generated_ids'].append(q.id)
                self.session_questions[session_id]['questions'].append(q)
                self.session_questions[session_id]['topic_counts'][topic] += 1
                remaining_total -= 1

        return all_questions[:count]

    def _generate_balanced_real_test(
        self,
        student_id: str,
        paper_structure: Dict,
        global_difficulty: float,
        topic_difficulties: Dict[str, float]
    ) -> Dict:
        """Generate a balanced real test with proper topic distribution"""
        try:
            # Ensure topic coverage
            topics = list(topic_difficulties.keys())
            if not topics:
                return {}

            # Retrieve comprehensive context for all topics
            context_parts = []
            for topic in topics:
                context = self.rag_pipeline.retrieve_relevant_context(
                    student_id,
                    f"{topic} detailed explanation examples problems",
                    k=5
                )
                if context:
                    context_parts.append(f"TOPIC: {topic}\n{context}")

            full_context = "\n\n".join(context_parts[:10])

            if not full_context:
                return {}

            # Modify paper structure to include topic-specific difficulties
            enhanced_structure = paper_structure.copy()
            enhanced_structure['topic_difficulties'] = topic_difficulties
            enhanced_structure['global_difficulty'] = global_difficulty

            # Generate test
            test_data = self.rag_pipeline.question_generator.generate_real_test(
                full_context,
                enhanced_structure,
                global_difficulty
            )

            if not test_data:
                test_data = self._build_fallback_real_test(
                    student_id=student_id,
                    paper_structure=paper_structure,
                    topic_difficulties=topic_difficulties,
                    global_difficulty=global_difficulty
                )

            # Add topic distribution analysis
            if test_data:
                test_data['topic_analysis'] = self._analyze_topic_distribution(test_data, topics)

            return test_data

        except Exception as e:
            logger.error(f"Error generating balanced test: {str(e)}")
            return self._build_fallback_real_test(
                student_id=student_id,
                paper_structure=paper_structure,
                topic_difficulties=topic_difficulties,
                global_difficulty=global_difficulty
            )

    def _build_fallback_questions(
        self,
        student_id: str,
        topics: List[str],
        difficulty: float,
        count: int,
        question_type: str = 'MCQ'
    ) -> List[Question]:
        fallback_questions = []
        safe_topics = topics or ['General Concepts']

        for index in range(count):
            topic = safe_topics[index % len(safe_topics)]
            question_text = f"Which statement is correct about {topic}?"
            unique_key = f"{student_id}:{topic}:{difficulty}:{index}:{datetime.now().isoformat()}"
            question_id = hashlib.md5(unique_key.encode()).hexdigest()[:12]

            options = [
                {'id': 'A', 'text': f'Core definition of {topic}'},
                {'id': 'B', 'text': f'Unrelated concept to {topic}'},
                {'id': 'C', 'text': f'Incorrect formula for {topic}'},
                {'id': 'D', 'text': f'Historical note not defining {topic}'}
            ]

            fallback_questions.append(Question(
                id=question_id,
                text=question_text,
                type=QuestionType(question_type if question_type in {'MCQ', 'MSQ', 'NAT'} else 'MCQ'),
                difficulty=float(max(0.1, min(1.0, difficulty))),
                difficulty_level=DifficultyLevel.MEDIUM,
                options=None if question_type == 'NAT' else options,
                correct_answer='A',
                explanation=f"This fallback question is generated from selected topic {topic}.",
                solution_steps=[f"Recall the core concept of {topic}.", "Compare option meanings.", "Choose the most accurate statement."],
                concept_area=topic,
                topic=topic,
                subtopic=None,
                marks=4,
                expected_time=90,
                metadata={
                    'generated_at': datetime.now().isoformat(),
                    'fallback': True
                }
            ))

        return fallback_questions

    def _build_fallback_real_test(
        self,
        student_id: str,
        paper_structure: Dict,
        topic_difficulties: Dict[str, float],
        global_difficulty: float
    ) -> Dict[str, Any]:
        sections_payload = []
        total_questions = 0

        sections = paper_structure.get('sections', []) or [
            {
                'name': 'Main Section',
                'topics': list(topic_difficulties.keys()) or ['General Concepts'],
                'questions_count': 10,
                'question_types': ['MCQ']
            }
        ]

        for section in sections:
            section_name = section.get('name', 'Section')
            section_topics = section.get('topics', []) or list(topic_difficulties.keys()) or ['General Concepts']
            section_count = int(section.get('questions_count', 0) or 0)
            if section_count <= 0:
                section_count = max(1, len(section_topics))

            section_questions = self._build_fallback_questions(
                student_id=student_id,
                topics=section_topics,
                difficulty=global_difficulty,
                count=section_count,
                question_type=(section.get('question_types', ['MCQ']) or ['MCQ'])[0]
            )

            total_questions += len(section_questions)
            sections_payload.append({
                'name': section_name,
                'questions': [q.dict() for q in section_questions]
            })

        return {
            'success': True,
            'sections': sections_payload,
            'total_questions': total_questions,
            'fallback': True,
            'generated_at': datetime.now().isoformat()
        }

    def _analyze_topic_distribution(self, test_data: Dict, expected_topics: List[str]) -> Dict:
        """Analyze topic distribution in generated test"""
        topic_counts = defaultdict(int)

        for section in test_data.get('sections', []):
            for question in section.get('questions', []):
                topic = question.get('concept_area', 'unknown')
                topic_counts[topic] += 1

        distribution = {}
        for topic in expected_topics:
            distribution[topic] = {
                'count': topic_counts.get(topic, 0),
                'percentage': (topic_counts.get(topic, 0) / test_data.get('total_questions', 1)) * 100
            }

        return {
            'distribution': distribution,
            'coverage_score': len([t for t in expected_topics if topic_counts.get(t, 0) > 0]) / len(expected_topics) if expected_topics else 0,
            'total_questions': test_data.get('total_questions', 0)
        }

    def _analyze_difficulty_distribution(self, test_data: Dict) -> Dict[str, Any]:
        """Analyze question difficulty distribution for real mode metadata."""
        buckets = {
            'easy': 0,
            'medium': 0,
            'hard': 0
        }
        total = 0

        for section in test_data.get('sections', []):
            for question in section.get('questions', []):
                difficulty = float(question.get('difficulty', 0.5) or 0.5)
                total += 1

                if difficulty < 0.35:
                    buckets['easy'] += 1
                elif difficulty < 0.7:
                    buckets['medium'] += 1
                else:
                    buckets['hard'] += 1

        if total == 0:
            return {
                'easy': {'count': 0, 'percentage': 0},
                'medium': {'count': 0, 'percentage': 0},
                'hard': {'count': 0, 'percentage': 0},
                'total': 0
            }

        return {
            'easy': {'count': buckets['easy'], 'percentage': round((buckets['easy'] / total) * 100, 2)},
            'medium': {'count': buckets['medium'], 'percentage': round((buckets['medium'] / total) * 100, 2)},
            'hard': {'count': buckets['hard'], 'percentage': round((buckets['hard'] / total) * 100, 2)},
            'total': total
        }

    def _analyze_topic_coverage(self, test_data: Dict, expected_topics: List[str]) -> Dict:
        """Analyze topic coverage in test"""
        covered_topics = set()

        for section in test_data.get('sections', []):
            for question in section.get('questions', []):
                topic = question.get('concept_area', 'unknown')
                covered_topics.add(topic)

        return {
            'covered_topics': list(covered_topics),
            'missing_topics': [t for t in expected_topics if t not in covered_topics],
            'coverage_ratio': len(covered_topics) / len(expected_topics) if expected_topics else 0
        }

    def _robust_next_difficulty_prediction(
        self,
        lstm_output: Dict[str, Any],
        questions: List[Question],
        student_id: str
    ) -> float:
        """Robust next difficulty prediction with fallback mechanisms"""
        try:
            base = lstm_output.get('practice_difficulty', 0.5)

            # If we have questions, analyze their difficulty
            if questions:
                avg_question_difficulty = np.mean([q.difficulty for q in questions])
                # Blend LSTM output with actual question difficulty
                base = (base + avg_question_difficulty) / 2

            # Add controlled variation
            if student_id in self.student_performance_history:
                history = self.student_performance_history[student_id]
                if len(history) > 5:
                    # Learn from recent history
                    recent_difficulties = [h.get('difficulty_used', 0.5) for h in history[-5:]]
                    trend = np.mean(recent_difficulties) - base
                    base += trend * 0.3  # Dampened trend

            # Add small random variation for exploration (±5%)
            variation = np.random.uniform(-0.05, 0.05)
            next_difficulty = base + variation

            return max(0.1, min(1.0, next_difficulty))

        except Exception as e:
            logger.error(f"Error in next difficulty prediction: {str(e)}")
            return lstm_output.get('practice_difficulty', 0.5)
