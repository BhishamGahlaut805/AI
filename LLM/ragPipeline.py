# rag_pipeline.py
import os
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import hashlib

from .config import Config
from .models import Question, QuestionBatch, PaperStructure, RetrievalQuery
from .documentProcessor import DocumentProcessor
from .vectorStore import VectorStoreManager
from .questionGenerator import QuestionGenerator

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Main RAG pipeline service for question generation"""

    def __init__(self):
        self.config = Config
        self.doc_processor = DocumentProcessor(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        self.vector_store = VectorStoreManager(
            api_key=Config.PINECONE_API_KEY,
            # environment=Config.PINECONE_ENVIRONMENT,
            index_name=Config.PINECONE_INDEX_NAME
        )
        self.question_generator = QuestionGenerator(api_key=Config.GEMINI_API_KEY)

        # Cache for student contexts
        self.context_cache = {}

        # Track generated questions per session
        self.session_questions = {}

    def initialize_student_knowledge_base(self, student_id: str, selected_pdfs: List[str] = None, rebuild: bool = False) -> bool:
        """Initialize knowledge base for a student from all or selected PDFs"""
        try:
            # Get student's PDF folder
            pdfs_folder = os.path.join(Config.STUDENTS_BASE_DIR, student_id, 'pdfs')

            if not os.path.exists(pdfs_folder):
                logger.warning(f"No PDFs folder for student {student_id}")
                return False

            # Process selected PDFs if provided, otherwise process all
            documents = self.doc_processor.process_all_student_pdfs(
                student_id,
                pdfs_folder,
                selected_pdfs=selected_pdfs
            )

            if not documents:
                logger.warning(f"No documents processed for student {student_id}")
                return False

            # Add to vector store
            namespace = self.vector_store.get_student_namespace(student_id)

            if rebuild:
                self.vector_store.delete_student_documents(student_id)

            self.vector_store.add_documents(documents, namespace=namespace)

            # Cache context summary
            self._cache_student_context(student_id, documents)

            if selected_pdfs:
                logger.info(
                    f"Initialized knowledge base for student {student_id} from selected PDFs ({len(selected_pdfs)}) with {len(documents)} chunks"
                )
            else:
                logger.info(f"Initialized knowledge base for student {student_id} with {len(documents)} chunks")
            return True

        except Exception as e:
            logger.error(f"Error initializing knowledge base: {str(e)}")
            return False

    def _cache_student_context(self, student_id: str, documents: List):
        """Cache context summary for student"""
        try:
            # Create context summary
            all_text = " ".join([doc.page_content for doc in documents[:10]])
            self.context_cache[student_id] = {
                'summary': all_text[:1000],
                'document_count': len(documents),
                'last_updated': datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error caching context: {str(e)}")

    def retrieve_relevant_context(self, student_id: str, query: str, k: int = 5) -> str:
        """Retrieve relevant context for question generation"""
        try:
            namespace = self.vector_store.get_student_namespace(student_id)

            # Create search query
            search_query = f"{query} concepts explanations examples"

            # Search vector store
            results = self.vector_store.similarity_search(
                query=search_query,
                k=k,
                namespace=namespace
            )

            if results:
                # Combine relevant chunks
                context = "\n\n".join([doc.page_content for doc in results])
                logger.info(f"Retrieved {len(results)} relevant chunks")
                return context

            # Fallback to cached summary
            if student_id in self.context_cache:
                return self.context_cache[student_id]['summary']

            return ""

        except Exception as e:
            logger.error(f"Error retrieving context: {str(e)}")
            return ""

    def generate_practice_questions(
        self,
        student_id: str,
        difficulty: float,
        concepts: List[str],
        question_types: List[str],
        session_id: str,
        count: int = 2
    ) -> List[Question]:
        """Generate practice questions based on difficulty"""
        try:
            all_questions = []

            # Initialize session tracking
            if session_id not in self.session_questions:
                self.session_questions[session_id] = {
                    'generated_ids': [],
                    'questions': [],
                    'difficulty_history': []
                }

            # Generate questions for each concept
            for concept in concepts[:2]:  # Limit to 2 concepts per batch
                # Retrieve relevant context
                context = self.retrieve_relevant_context(
                    student_id,
                    f"{concept} {difficulty} difficulty",
                    k=3
                )

                if not context:
                    logger.warning(f"No context found for concept {concept}")
                    continue

                # Generate questions for each type
                for q_type in question_types[:2]:  # Limit to 2 types per batch
                    query = {
                        'question_type': q_type,
                        'difficulty': int(difficulty * 10),
                        'concept': concept,
                        'count': min(count, 2)  # Max 2 per type per batch
                    }

                    questions = self.question_generator.generate_questions(context, query)

                    # Filter out previously generated questions
                    new_questions = [
                        q for q in questions
                        if q.id not in self.session_questions[session_id]['generated_ids']
                    ]

                    all_questions.extend(new_questions)

            # Update session tracking
            for q in all_questions:
                self.session_questions[session_id]['generated_ids'].append(q.id)
                self.session_questions[session_id]['questions'].append(q)

            self.session_questions[session_id]['difficulty_history'].append(difficulty)

            logger.info(f"Generated {len(all_questions)} practice questions for session {session_id}")
            return all_questions[:count]  # Return requested count

        except Exception as e:
            logger.error(f"Error generating practice questions: {str(e)}")
            return []

    def generate_real_test(
        self,
        student_id: str,
        paper_structure: Dict,
        global_difficulty: float
    ) -> Dict:
        """Generate complete real test"""
        try:
            # Retrieve comprehensive context
            context_parts = []

            # Get context for each major topic
            for section in paper_structure.get('sections', []):
                for topic in section.get('topics', []):
                    context = self.retrieve_relevant_context(
                        student_id,
                        f"{topic} detailed explanation examples",
                        k=5
                    )
                    if context:
                        context_parts.append(context)

            full_context = "\n\n".join(context_parts[:10])  # Limit context

            if not full_context:
                logger.warning("No context retrieved for real test")
                return {}

            # Generate test
            test_data = self.question_generator.generate_real_test(
                full_context,
                paper_structure,
                global_difficulty
            )

            logger.info(f"Generated real test with {test_data.get('total_questions', 0)} questions")
            return test_data

        except Exception as e:
            logger.error(f"Error generating real test: {str(e)}")
            return {}

    def get_question_batch(
        self,
        student_id: str,
        test_mode: str,
        difficulty: float,
        concepts: List[str],
        question_types: List[str],
        session_id: str,
        batch_number: int,
        total_needed: int
    ) -> QuestionBatch:
        """Get a batch of questions based on mode"""
        try:
            if test_mode == 'practice':
                # Practice mode: generate 2 questions at a time
                questions = self.generate_practice_questions(
                    student_id=student_id,
                    difficulty=difficulty,
                    concepts=concepts,
                    question_types=question_types,
                    session_id=session_id,
                    count=Config.BATCH_SIZE_PRACTICE
                )

                remaining = max(0, total_needed - len(questions))

            else:
                # Real test mode: generate all questions at once
                # This would be handled separately
                questions = []
                remaining = 0

            # Create batch
            batch = QuestionBatch(
                batch_id=f"{session_id}_{batch_number}",
                questions=questions,
                batch_type=test_mode,
                difficulty_range={
                    'min': max(0.1, difficulty - 0.1),
                    'max': min(1.0, difficulty + 0.1)
                },
                total_questions=len(questions),
                batch_number=batch_number,
                remaining_questions=remaining
            )

            return batch

        except Exception as e:
            logger.error(f"Error getting question batch: {str(e)}")
            return QuestionBatch(
                batch_id=f"{session_id}_{batch_number}_error",
                questions=[],
                batch_type=test_mode,
                difficulty_range={'min': 0, 'max': 0},
                total_questions=0,
                batch_number=batch_number,
                remaining_questions=0
            )

    def get_initial_questions(
        self,
        student_id: str,
        test_mode: str,
        paper_structure: PaperStructure,
        session_id: str
    ) -> QuestionBatch:
        """Get initial questions until training threshold is reached"""
        try:
            if test_mode == 'practice':
                # Generate initial batch until training threshold
                all_questions = []
                batch_count = 0

                while len(all_questions) < Config.MIN_QUESTIONS_FOR_TRAINING:
                    questions = self.generate_practice_questions(
                        student_id=student_id,
                        difficulty=0.5,  # Start with medium difficulty
                        concepts=paper_structure.topics,
                        question_types=['MCQ', 'MSQ', 'NAT'],
                        session_id=session_id,
                        count=Config.BATCH_SIZE_PRACTICE
                    )

                    if not questions:
                        break

                    all_questions.extend(questions)
                    batch_count += 1

                    # Limit to avoid infinite loop
                    if batch_count > 20:
                        break

                return QuestionBatch(
                    batch_id=f"{session_id}_initial",
                    questions=all_questions[:Config.MIN_QUESTIONS_FOR_TRAINING],
                    batch_type='practice_initial',
                    difficulty_range={'min': 0.4, 'max': 0.6},
                    total_questions=min(len(all_questions), Config.MIN_QUESTIONS_FOR_TRAINING),
                    batch_number=0,
                    remaining_questions=max(0, Config.MIN_QUESTIONS_FOR_TRAINING - len(all_questions))
                )

            else:
                # Real test mode: generate all questions at once
                test_data = self.generate_real_test(
                    student_id,
                    paper_structure.dict(),
                    global_difficulty=0.5  # Default if no model
                )

                # Convert to questions
                questions = []
                for section in test_data.get('sections', []):
                    for q_data in section.get('questions', []):
                        # This would need proper conversion
                        pass

                return QuestionBatch(
                    batch_id=f"{session_id}_real",
                    questions=questions,
                    batch_type='real',
                    difficulty_range={'min': 0, 'max': 1},
                    total_questions=len(questions),
                    batch_number=0,
                    remaining_questions=0
                )

        except Exception as e:
            logger.error(f"Error getting initial questions: {str(e)}")
            return QuestionBatch(
                batch_id=f"{session_id}_initial_error",
                questions=[],
                batch_type=test_mode,
                difficulty_range={'min': 0, 'max': 0},
                total_questions=0,
                batch_number=0,
                remaining_questions=0
            )

    def update_from_lstm_output(self, student_id: str, lstm_output: Dict):
        """Update pipeline based on LSTM model output"""
        try:
            # Store LSTM output for context
            cache_key = f"{student_id}_lstm"
            self.context_cache[cache_key] = {
                'practice_difficulty': lstm_output.get('practice_difficulty'),
                'global_readiness': lstm_output.get('global_readiness'),
                'last_updated': datetime.now().isoformat()
            }

            logger.info(f"Updated LSTM output for student {student_id}")

        except Exception as e:
            logger.error(f"Error updating from LSTM: {str(e)}")

    def clear_session(self, session_id: str):
        """Clear session data"""
        if session_id in self.session_questions:
            del self.session_questions[session_id]
            logger.info(f"Cleared session {session_id}")
