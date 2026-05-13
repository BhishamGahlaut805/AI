# blueprints/test.py
from flask import Blueprint, request, jsonify, current_app
import logging
import uuid
import time
import os
import re
from datetime import datetime
from typing import List

from services.question_service import QuestionService

test_bp = Blueprint('test', __name__)
logger = logging.getLogger(__name__)

# Active sessions
active_sessions = {}

# Suppress verbose logging during long operations
class SilenceLogger:
    def __enter__(self):
        logging.disable(logging.INFO)

    def __exit__(self, *args):
        logging.disable(logging.NOTSET)

@test_bp.route('/topics/<student_id>', methods=['GET'])
def get_topics(student_id):
    """Get filtered topics from selected PDFs using deep LLM extraction"""
    request_id = uuid.uuid4().hex[:8]
    start_time = time.time()

    try:
        selected_pdfs = request.args.getlist('selected_pdfs')

        if not selected_pdfs:
            return jsonify({'success': False, 'error': 'No PDFs selected'}), 400

        logger.info(f"[{request_id}] Getting topics for {student_id} from {len(selected_pdfs)} PDFs")

        # Step 1: Initialize knowledge base (index PDFs if needed)
        rag_service = current_app.rag_service

        with SilenceLogger():
            success, metadata = rag_service.initialize_knowledge_base(
                student_id=student_id,
                selected_pdfs=selected_pdfs,
                rebuild=False
            )

        if not success:
            return jsonify({'success': False, 'error': metadata.get('error', 'Failed to initialize knowledge base')}), 500

        # Step 2: Extract topics using deep LLM analysis
        topics_result = rag_service.extract_topics_deep(student_id, selected_pdfs)

        # Ensure we have proper structure
        filtered_topics = topics_result.get('filtered_topics', [])
        confidence_scores = topics_result.get('confidence_scores', [])

        # If still no topics, try extracting from PDF names as last resort
        if not filtered_topics:
            logger.warning(f"No topics extracted via LLM, falling back to filename extraction")
            filtered_topics, confidence_scores = extract_topics_from_filenames(selected_pdfs)

        response = {
            'success': True,
            'student_id': student_id,
            'selected_pdfs': selected_pdfs,
            'topics': filtered_topics,
            'topic_confidence': confidence_scores,
            'removed_topics': topics_result.get('removed_topics', []),
            'reasoning': topics_result.get('reasoning', 'Topics extracted from content'),
            'metadata': {
                'index_reused': metadata.get('index_reused', True),
                'indexing_time_ms': metadata.get('indexing_time_ms', 0),
                'total_chunks': metadata.get('total_chunks', 0),
                'processing_time_ms': int((time.time() - start_time) * 1000)
            }
        }

        logger.info(f"[{request_id}] Returning {len(filtered_topics)} topics in {time.time()-start_time:.2f}s")
        return jsonify(response), 200

    except Exception as e:
        logger.error(f"[{request_id}] Error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

def extract_topics_from_filenames(pdf_names: List[str]) -> tuple:
    """Extract topics from PDF filenames as fallback"""
    topics = []
    confidence = []

    for pdf_name in pdf_names:
        # Remove extension
        base = os.path.splitext(pdf_name)[0]
        # Replace underscores and hyphens with spaces
        clean = re.sub(r'[_-]', ' ', base)
        # Split into words
        words = clean.split()
        for word in words:
            # Filter out common noise
            if len(word) > 3 and word.lower() not in ['pdf', 'file', 'document', 'notes', 'lecture']:
                # Proper capitalization
                if word.isupper():
                    topics.append(word.title())
                elif word[0].isupper():
                    topics.append(word)
                else:
                    topics.append(word.capitalize())
                confidence.append(0.6)

    # Remove duplicates while preserving order
    unique_topics = []
    unique_confidence = []
    seen = set()

    for topic, conf in zip(topics, confidence):
        if topic not in seen:
            seen.add(topic)
            unique_topics.append(topic)
            unique_confidence.append(conf)

    return unique_topics[:15], unique_confidence[:15]

@test_bp.route('/start', methods=['POST'])
def start_test():
    """Start a new test session"""
    request_id = uuid.uuid4().hex[:8]

    try:
        data = request.get_json()

        # Validate required fields
        required = ['student_id', 'test_mode', 'selected_topics', 'selected_pdfs', 'paper_structure']
        for field in required:
            if field not in data:
                return jsonify({'success': False, 'error': f'Missing: {field}'}), 400

        student_id = data['student_id']
        test_mode = data['test_mode']
        selected_topics = data['selected_topics']
        selected_pdfs = data['selected_pdfs']
        paper_structure = data['paper_structure']

        # Generate session ID
        session_id = f"{student_id[-8:]}_{test_mode}_{int(time.time())}_{uuid.uuid4().hex[:4]}"

        # Initialize question service
        question_service = QuestionService(
            current_app.config,
            current_app.llm_service,
            current_app.rag_service
        )

        # Generate initial questions
        if test_mode == 'practice':
            questions = question_service.generate_practice_questions(
                student_id=student_id,
                difficulty=0.5,
                concepts=selected_topics[:2],
                session_id=session_id,
                count=current_app.config.BATCH_SIZE_PRACTICE
            )
            # Convert to dict for JSON response
            questions_data = [q.dict() for q in questions] if questions else []
        else:
            # Real test mode
            questions = question_service.generate_real_test(
                student_id=student_id,
                paper_structure=paper_structure,
                topics=selected_topics,
                global_difficulty=0.5
            )
            questions_data = questions

        # Store session
        active_sessions[session_id] = {
            'student_id': student_id,
            'test_mode': test_mode,
            'topics': selected_topics,
            'paper_structure': paper_structure,
            'started_at': datetime.now().isoformat(),
            'responses': [],
            'current_difficulty': 0.5,
            'batch_number': 1,
            'question_service': question_service
        }

        return jsonify({
            'success': True,
            'session_id': session_id,
            'test_mode': test_mode,
            'questions': questions_data,
            'session_info': {
                'started_at': active_sessions[session_id]['started_at'],
                'batch_size': current_app.config.BATCH_SIZE_PRACTICE,
                'total_topics': len(selected_topics)
            },
            'metadata': {
                'current_difficulty': 0.5,
                'next_difficulty': 0.5
            }
        }), 200

    except Exception as e:
        logger.error(f"[{request_id}] Error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@test_bp.route('/next/<session_id>', methods=['POST'])
def get_next_questions(session_id):
    """Get next batch of questions"""
    request_id = uuid.uuid4().hex[:8]

    try:
        if session_id not in active_sessions:
            return jsonify({'success': False, 'error': 'Session not found'}), 404

        session = active_sessions[session_id]
        data = request.get_json()

        if not data or 'responses' not in data:
            return jsonify({'success': False, 'error': 'No responses'}), 400

        responses = data['responses']
        session['responses'].extend(responses)

        # Calculate next difficulty based on responses
        if responses:
            correct_count = sum(1 for r in responses if r.get('correct', False))
            accuracy = correct_count / len(responses) if responses else 0.5
            # Adjust difficulty based on accuracy (target 70% accuracy)
            if accuracy > 0.7:
                # Too easy, increase difficulty
                next_difficulty = min(1.0, session['current_difficulty'] + 0.1)
            elif accuracy < 0.5:
                # Too hard, decrease difficulty
                next_difficulty = max(0.1, session['current_difficulty'] - 0.1)
            else:
                # Just right, maintain difficulty
                next_difficulty = session['current_difficulty']
        else:
            next_difficulty = session['current_difficulty']

        session['current_difficulty'] = next_difficulty

        # Generate next questions
        question_service = session['question_service']
        questions = question_service.generate_practice_questions(
            student_id=session['student_id'],
            difficulty=next_difficulty,
            concepts=session['topics'][:2],
            session_id=session_id,
            count=current_app.config.BATCH_SIZE_PRACTICE
        )

        # Convert to dict for JSON response
        questions_data = [q.dict() for q in questions] if questions else []

        session['batch_number'] += 1

        # Check if test should end
        total_questions = session['paper_structure'].get('total_questions', 30)

        if len(session['responses']) >= total_questions:
            session['completed'] = True
            return jsonify({
                'success': True,
                'completed': True,
                'summary': {
                    'total_questions': len(session['responses']),
                    'accuracy': sum(1 for r in session['responses'] if r.get('correct', False)) / len(session['responses']) if session['responses'] else 0,
                }
            })

        return jsonify({
            'success': True,
            'batch_number': session['batch_number'],
            'questions': {'questions': questions_data},
            'metadata': {
                'current_difficulty': session['current_difficulty'],
                'questions_remaining': total_questions - len(session['responses']),
                'next_difficulty': next_difficulty
            }
        }), 200

    except Exception as e:
        logger.error(f"[{request_id}] Error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@test_bp.route('/complete/<session_id>', methods=['POST'])
def complete_test(session_id):
    """Complete test session"""
    try:
        if session_id not in active_sessions:
            return jsonify({'success': False, 'error': 'Session not found'}), 404

        session = active_sessions[session_id]

        # Generate analysis
        responses = session['responses']
        analysis = {
            'overall': {
                'accuracy': sum(1 for r in responses if r.get('correct', False)) / len(responses) if responses else 0,
                'total_time': sum(r.get('time_spent', 0) for r in responses) / 1000 if responses else 0,
                'questions_attempted': len(responses)
            },
            'concept_wise': {},
            'difficulty_wise': {
                'easy': {'count': 0, 'accuracy': 0},
                'medium': {'count': 0, 'accuracy': 0},
                'hard': {'count': 0, 'accuracy': 0}
            },
            'time_analysis': {
                'average_per_question': sum(r.get('time_spent', 0) for r in responses) / len(responses) / 1000 if responses else 0,
                'fastest': min((r.get('time_spent', 0) for r in responses), default=0) / 1000,
                'slowest': max((r.get('time_spent', 0) for r in responses), default=0) / 1000
            },
            'strengths': [],
            'weaknesses': []
        }

        # Clean up
        question_service = session.get('question_service')
        if question_service:
            question_service.clear_session(session_id)

        del active_sessions[session_id]

        return jsonify({
            'success': True,
            'session_id': session_id,
            'analysis': analysis,
            'responses_summary': {
                'total_questions': len(responses),
                'correct_count': sum(1 for r in responses if r.get('correct', False)),
                'accuracy': sum(1 for r in responses if r.get('correct', False)) / len(responses) if responses else 0,
                'average_time': sum(r.get('time_spent', 0) for r in responses) / len(responses) / 1000 if responses else 0
            }
        }), 200

    except Exception as e:
        logger.error(f"Complete test error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@test_bp.route('/session/<session_id>', methods=['GET'])
def get_session_status(session_id):
    """Get session status"""
    try:
        if session_id not in active_sessions:
            return jsonify({'success': False, 'error': 'Session not found'}), 404

        session = active_sessions[session_id]

        total_questions = session['paper_structure'].get('total_questions', 30)

        return jsonify({
            'success': True,
            'session_id': session_id,
            'status': {
                'test_mode': session['test_mode'],
                'started_at': session['started_at'],
                'questions_answered': len(session['responses']),
                'current_difficulty': session['current_difficulty'],
                'batch_number': session['batch_number'],
                'completed': session.get('completed', False),
                'progress': len(session['responses']) / total_questions if total_questions > 0 else 0,
                'time_elapsed': (datetime.now() - datetime.fromisoformat(session['started_at'])).total_seconds()
            }
        }), 200

    except Exception as e:
        logger.error(f"Session status error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500
