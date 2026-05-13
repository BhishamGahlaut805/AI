# blueprints/testBlueprint.py
from flask import Blueprint, request, jsonify, current_app
import os
import logging
import json
import uuid
import time
import hashlib
from datetime import datetime
import threading
import numpy as np
from typing import List, Dict, Any

from config import Config
from Services.training_service import TrainingService
from Services.ragIntegration import RAGIntegrationService
from LLM.models import PaperStructure, QuestionBatch
from models.LSTM_Prediction_model import PracticeLSTM, GlobalLSTM
from Services.topic_extractor import TopicExtractor
import PyPDF2

logger = logging.getLogger(__name__)

test_bp = Blueprint('test', __name__)

# Store active test sessions
active_sessions = {}
rag_service = RAGIntegrationService()

# Initialize topic extractor
topic_extractor = TopicExtractor(api_key=Config.GEMINI_API_KEY)


def _flow_logger(flow: str, step: str, request_id: str, **kwargs):
    """Structured flow logger for debugging end-to-end API path."""
    payload = {
        'flow': flow,
        'step': step,
        'request_id': request_id,
        **kwargs
    }
    logger.info(f"FLOW_TRACE {json.dumps(payload, default=str)}")


def _is_valid_topics_payload(topics_data: Dict[str, Any]) -> bool:
    """Check whether topic payload contains usable topic names."""
    if not isinstance(topics_data, dict):
        return False
    topics = topics_data.get('topics', [])
    if not isinstance(topics, list) or not topics:
        return False
    for item in topics:
        if isinstance(item, dict) and str(item.get('name', '')).strip():
            return True
    return False


def _normalize_topic_name(raw_name: str) -> str:
    """Normalize topic names for cleaner frontend display."""
    if not raw_name:
        return ""
    name = str(raw_name).strip()
    name = name.strip(' .,:;|-_')
    name = ' '.join(name.split())

    if not name:
        return ""

    noise_phrases = [
        'prepared by',
        'lecture notes',
        'department of',
        'college of',
        'obvious to mention',
        'university',
        'copyright',
        'dr.',
        'prof.',
        'mr.',
        'mrs.'
    ]
    lowered = name.lower()
    if any(phrase in lowered for phrase in noise_phrases):
        return ""

    if len(name) < 3 or len(name) > 70:
        return ""

    alpha_chars = sum(1 for c in name if c.isalpha())
    if alpha_chars < max(3, int(len(name) * 0.5)):
        return ""

    return name


@test_bp.route('/start', methods=['POST'])
def start_test():
    """
    Start a new test session with topic selection (Single implementation)
    """
    try:
        request_id = uuid.uuid4().hex[:10]
        started_at = time.time()
        data = request.get_json()

        _flow_logger('start_test', 'request_received', request_id, keys=list((data or {}).keys()))

        # Validate required fields
        required_fields = ['student_id', 'test_mode']
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'success': False,
                    'error': f'Missing required field: {field}'
                }), 400

        student_id = data['student_id']
        test_mode = data['test_mode']
        selected_topics = data.get('selected_topics', [])
        selected_pdfs = data.get('selected_pdfs', [])
        paper_structure = data.get('paper_structure', {})
        session_config = data.get('session_config', {})

        _flow_logger(
            'start_test',
            'payload_parsed',
            request_id,
            student_id=student_id,
            test_mode=test_mode,
            selected_pdfs_count=len(selected_pdfs),
            selected_topics_count=len(selected_topics),
            total_questions_requested=sum(section.get('questions_count', 0) for section in paper_structure.get('sections', []))
        )

        if not selected_topics:
            return jsonify({
                'success': False,
                'error': 'Please select topics before starting test'
            }), 400

        if not selected_pdfs:
            return jsonify({
                'success': False,
                'error': 'Please select at least one PDF before starting test'
            }), 400

        # Generate session ID
        session_id = f"{student_id}_{test_mode}_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"

        # Ensure selected PDF index is ready before generating questions
        initialized = rag_service.initialize_student_knowledge_base(
            student_id=student_id,
            selected_topics=selected_topics,
            selected_pdfs=selected_pdfs,
            rebuild=False
        )

        _flow_logger('start_test', 'knowledge_base_checked', request_id, initialized=initialized)

        if not initialized:
            return jsonify({
                'success': False,
                'error': 'Failed to initialize selected PDF knowledge base'
            }), 500

        # Load student's LSTM models if available
        models_info = load_student_models(student_id)
        _flow_logger(
            'start_test',
            'models_loaded',
            request_id,
            has_practice_model=bool(models_info.get('practice')),
            has_global_model=bool(models_info.get('global'))
        )

        # Get initial LSTM output
        lstm_output = get_initial_lstm_output(student_id, models_info, paper_structure)

        # Update paper structure with selected topics
        paper_structure['topics'] = selected_topics
        paper_structure['selected_pdfs'] = selected_pdfs
        paper_structure['batch_size'] = int(session_config.get('batch_size', 2) or 2)

        # Generate initial questions
        if test_mode == 'practice':
            # Practice mode: Start with initial batch
            questions_response = rag_service.generate_questions_from_lstm(
                student_id=student_id,
                test_mode='practice',
                lstm_output=lstm_output,
                paper_structure=paper_structure,
                session_id=session_id,
                previous_questions=[]
            )
        else:
            # Real test mode: Generate complete test
            questions_response = rag_service.generate_questions_from_lstm(
                student_id=student_id,
                test_mode='real',
                lstm_output=lstm_output,
                paper_structure=paper_structure,
                session_id=session_id,
                previous_questions=[]
            )

        generated_count = 0
        if isinstance(questions_response, dict):
            if test_mode == 'practice':
                generated_count = len(questions_response.get('questions', []))
            else:
                generated_count = int(
                    questions_response.get('test_data', {}).get('total_questions', 0)
                    if isinstance(questions_response.get('test_data', {}), dict)
                    else 0
                )
        _flow_logger(
            'start_test',
            'questions_generated',
            request_id,
            generated_count=generated_count,
            elapsed_ms=int((time.time() - started_at) * 1000)
        )

        if generated_count == 0:
            return jsonify({
                'success': False,
                'error': 'Unable to generate questions right now. Please verify Gemini model access/quota and retry.'
            }), 503

        # Store session state
        active_sessions[session_id] = {
            'student_id': student_id,
            'test_mode': test_mode,
            'paper_structure': paper_structure,
            'selected_topics': selected_topics,
            'selected_pdfs': selected_pdfs,
            'session_config': session_config,
            'started_at': datetime.now().isoformat(),
            'last_activity': datetime.now().isoformat(),
            'questions_generated': questions_response.get('questions', []) if test_mode == 'practice' else [],
            'responses': [],
            'current_difficulty': lstm_output.get('practice_difficulty', 0.5),
            'models_info': models_info,
            'batch_number': 1,
            'completed': False
        }

        return jsonify({
            'success': True,
            'session_id': session_id,
            'test_mode': test_mode,
            'selected_topics': selected_topics,
            'questions': questions_response,
            'session_info': {
                'started_at': active_sessions[session_id]['started_at'],
                'batch_size': session_config.get('batch_size', 2),
                'adaptive_enabled': session_config.get('enable_adaptive', True),
                'total_topics': len(selected_topics) if selected_topics else 0
            }
        }), 200

    except Exception as e:
        logger.error(f"Error starting test: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@test_bp.route('/next/<session_id>', methods=['POST'])
def get_next_questions(session_id):
    """
    Get next set of questions based on previous responses

    Expected JSON:
    {
        "responses": [
            {
                "question_id": "q_123",
                "correct": true,
                "time_spent": 45000,
                "answer_changes": 2,
                "selected_options": ["A"],
                "confidence": 0.8,
                "behavior_data": {
                    "mouse_movements": [...],
                    "tab_switches": 1,
                    "stress_indicators": {...}
                }
            }
        ]
    }
    """
    try:
        request_id = uuid.uuid4().hex[:10]
        started_at = time.time()
        _flow_logger('next_questions', 'request_received', request_id, session_id=session_id)

        if session_id not in active_sessions:
            return jsonify({
                'success': False,
                'error': 'Session not found'
            }), 404

        session = active_sessions[session_id]
        data = request.get_json()

        if not data or 'responses' not in data:
            return jsonify({
                'success': False,
                'error': 'No responses provided'
            }), 400

        responses = data['responses']
        _flow_logger('next_questions', 'responses_received', request_id, response_count=len(responses))

        # Store responses
        session['responses'].extend(responses)
        session['last_activity'] = datetime.now().isoformat()

        # Calculate features from responses
        features = calculate_session_features(session, responses)
        _flow_logger('next_questions', 'features_calculated', request_id, has_sequence=bool(features.get('sequence')))

        # Get LSTM prediction for next difficulty
        lstm_output = predict_next_difficulty(
            student_id=session['student_id'],
            features=features,
            models_info=session['models_info']
        )
        _flow_logger('next_questions', 'lstm_predicted', request_id, difficulty=lstm_output.get('practice_difficulty'))

        # Update session difficulty
        session['current_difficulty'] = lstm_output.get('practice_difficulty', 0.5)

        # Generate next questions
        questions_response = rag_service.generate_questions_from_lstm(
            student_id=session['student_id'],
            test_mode=session['test_mode'],
            lstm_output=lstm_output,
            paper_structure=session['paper_structure'],
            session_id=session_id,
            previous_questions=[r.get('question_id') for r in session['responses']]
        )
        _flow_logger(
            'next_questions',
            'batch_generated',
            request_id,
            generated_count=len(questions_response.get('questions', [])) if isinstance(questions_response, dict) else 0,
            elapsed_ms=int((time.time() - started_at) * 1000)
        )

        # Update session
        session['questions_generated'].extend(questions_response.get('questions', []))
        session['batch_number'] += 1

        # Check if test should end
        if should_end_test(session):
            session['completed'] = True
            return jsonify({
                'success': True,
                'completed': True,
                'message': 'Test completed',
                'summary': generate_test_summary(session)
            })

        return jsonify({
            'success': True,
            'batch_number': session['batch_number'],
            'questions': questions_response,
            'metadata': {
                'current_difficulty': session['current_difficulty'],
                'questions_remaining': calculate_remaining(session),
                'lstm_output': lstm_output
            }
        }), 200

    except Exception as e:
        logger.error(f"Error getting next questions: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@test_bp.route('/complete/<session_id>', methods=['POST'])
def complete_test(session_id):
    """
    Complete test session and get final analysis
    """
    try:
        request_id = uuid.uuid4().hex[:10]
        _flow_logger('complete_test', 'request_received', request_id, session_id=session_id)

        if session_id not in active_sessions:
            return jsonify({
                'success': False,
                'error': 'Session not found'
            }), 404

        session = active_sessions[session_id]

        # Generate final analysis
        analysis = generate_test_analysis(session)
        _flow_logger('complete_test', 'analysis_generated', request_id, responses_count=len(session.get('responses', [])))

        # Train/update LSTM models with session data
        if len(session['responses']) >= 10:  # Minimum data threshold
            threading.Thread(
                target=update_models_with_session,
                args=(session['student_id'], session)
            ).start()
            _flow_logger('complete_test', 'training_thread_started', request_id, student_id=session['student_id'])

        # Clean up session
        del active_sessions[session_id]

        return jsonify({
            'success': True,
            'session_id': session_id,
            'analysis': analysis,
            'responses_summary': {
                'total_questions': len(session['responses']),
                'correct_count': sum(1 for r in session['responses'] if r.get('correct', False)),
                'accuracy': calculate_accuracy(session['responses']),
                'average_time': calculate_average_time(session['responses']),
                'difficulty_progression': [r.get('difficulty', 0.5) for r in session['responses']]
            }
        }), 200

    except Exception as e:
        logger.error(f"Error completing test: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@test_bp.route('/session/<session_id>', methods=['GET'])
def get_session_status(session_id):
    """
    Get current session status
    """
    try:
        if session_id not in active_sessions:
            return jsonify({
                'success': False,
                'error': 'Session not found'
            }), 404

        session = active_sessions[session_id]

        return jsonify({
            'success': True,
            'session_id': session_id,
            'status': {
                'test_mode': session['test_mode'],
                'started_at': session['started_at'],
                'last_activity': session['last_activity'],
                'questions_answered': len(session['responses']),
                'current_difficulty': session['current_difficulty'],
                'batch_number': session['batch_number'],
                'completed': session.get('completed', False),
                'time_elapsed': (datetime.now() - datetime.fromisoformat(session['started_at'])).total_seconds()
            }
        }), 200

    except Exception as e:
        logger.error(f"Error getting session status: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@test_bp.route('/train/<student_id>', methods=['POST'])
def train_models_from_session(student_id):
    """
    Manually trigger model training from session data

    Expected JSON:
    {
        "model_type": "both",  # or "practice" or "global"
        "force_retrain": false,
        "hyperparameters": {
            "epochs": 100,
            "batch_size": 32,
            "learning_rate": 0.001
        }
    }
    """
    try:
        request_id = uuid.uuid4().hex[:10]
        data = request.get_json() or {}
        model_type = data.get('model_type', 'both')
        force_retrain = data.get('force_retrain', False)
        hyperparameters = data.get('hyperparameters', {})

        _flow_logger(
            'train_models',
            'request_received',
            request_id,
            student_id=student_id,
            model_type=model_type,
            force_retrain=force_retrain,
            hyperparameters=hyperparameters
        )

        # Initialize training service
        training_service = TrainingService(student_id)

        # Check if we have enough data
        if not force_retrain:
            if model_type in ['practice', 'both']:
                features = training_service.prepare_practice_data()
                if not features or len(features.get('X_train', [])) < 10:
                    return jsonify({
                        'success': False,
                        'error': 'Insufficient practice data for training'
                    }), 400

            if model_type in ['global', 'both']:
                features = training_service.prepare_global_data()
                if not features or len(features.get('X_train', [])) < 5:
                    return jsonify({
                        'success': False,
                        'error': 'Insufficient global data for training'
                    }), 400

        # Start training in background
        def train_background():
            try:
                if model_type == 'practice':
                    training_service.train_practice_model(
                        training_service.prepare_practice_data()
                    )
                elif model_type == 'global':
                    training_service.train_global_model(
                        training_service.prepare_global_data()
                    )
                else:
                    training_service.train_all_models()

                logger.info(f"Model training completed for student {student_id}")
            except Exception as e:
                logger.error(f"Training error: {str(e)}")

        thread = threading.Thread(target=train_background)
        thread.daemon = True
        thread.start()

        _flow_logger('train_models', 'background_training_started', request_id, student_id=student_id, model_type=model_type)

        return jsonify({
            'success': True,
            'message': f'Training started for {model_type} model(s)',
            'student_id': student_id,
            'model_type': model_type
        }), 200

    except Exception as e:
        logger.error(f"Error starting training: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# Helper functions
def load_student_models(student_id: str) -> Dict[str, Any]:
    """Load student's trained LSTM models"""
    models_info = {'practice': None, 'global': None}

    try:
        models_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'models')

        # Load practice model
        practice_path = os.path.join(models_dir, 'practice_model.h5')
        if os.path.exists(practice_path):
            models_info['practice'] = PracticeLSTM()
            models_info['practice'].load(models_dir)

        # Load global model
        global_path = os.path.join(models_dir, 'global_model.h5')
        if os.path.exists(global_path):
            models_info['global'] = GlobalLSTM()
            models_info['global'].load(models_dir)

    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")

    return models_info

def get_initial_lstm_output(student_id: str, models_info: Dict, paper_structure: Dict) -> Dict[str, Any]:
    """Get initial LSTM output for starting the test"""
    # Default values
    output = {
        'practice_difficulty': 0.5,
        'global_readiness': 0.5,
        'concept_mastery': {},
        'stress_level': 0.3,
        'fatigue_index': 0.2
    }

    try:
        # If global model exists, use it for initial readiness
        if models_info['global']:
            # Create dummy feature sequence
            features = np.random.rand(5, 12)  # 5 time steps, 12 features
            readiness = models_info['global'].predict(features)
            output['global_readiness'] = float(readiness[0])
            output['practice_difficulty'] = float(readiness[0])

        # Adjust based on paper structure
        if 'difficulty_preferences' in paper_structure:
            pref = paper_structure['difficulty_preferences']
            if 'initial' in pref:
                output['practice_difficulty'] = pref['initial']

    except Exception as e:
        logger.error(f"Error getting initial LSTM output: {str(e)}")

    return output

def predict_next_difficulty(student_id: str, features: Dict, models_info: Dict) -> Dict[str, Any]:
    """Predict next difficulty using LSTM model"""
    output = {
        'practice_difficulty': 0.5,
        'global_readiness': 0.5,
        'concept_mastery': features.get('concept_mastery', {}),
        'stress_level': features.get('stress', 0.5),
        'fatigue_index': features.get('fatigue', 0.3)
    }

    try:
        if models_info['practice'] and len(features.get('sequence', [])) >= 10:
            # Create feature sequence for prediction
            sequence = np.array([features.get('sequence', [])[-10:]])
            prediction = models_info['practice'].predict(sequence)
            output['practice_difficulty'] = float(prediction[0])

    except Exception as e:
        logger.error(f"Error predicting next difficulty: {str(e)}")

    return output

def calculate_session_features(session: Dict, new_responses: List[Dict]) -> Dict[str, Any]:
    """Calculate features from session responses"""
    all_responses = session['responses']

    # Calculate basic features
    if len(all_responses) > 0:
        recent = all_responses[-10:] if len(all_responses) > 10 else all_responses

        accuracy = sum(1 for r in recent if r.get('correct', False)) / len(recent)
        avg_time = np.mean([r.get('time_spent', 60) for r in recent])
        answer_changes = np.mean([r.get('answer_changes', 0) for r in recent])

        # Create feature sequence (simplified)
        sequence = []
        for r in all_responses[-10:]:
            seq_features = [
                1 if r.get('correct', False) else 0,  # accuracy
                r.get('time_spent', 60) / 1000 / 60,  # normalized time
                r.get('answer_changes', 0),  # answer changes
                r.get('confidence', 0.5),  # confidence
                r.get('difficulty', 0.5)  # difficulty
            ]
            # Pad to 12 features
            while len(seq_features) < 12:
                seq_features.append(0)
            sequence.append(seq_features)

        return {
            'accuracy': accuracy,
            'avg_time': avg_time,
            'answer_changes': answer_changes,
            'stress': min(1.0, answer_changes / 3),
            'fatigue': min(1.0, len(all_responses) / 20),
            'sequence': sequence,
            'concept_mastery': {'general': accuracy}
        }

    return {
        'accuracy': 0.5,
        'avg_time': 60,
        'answer_changes': 0,
        'stress': 0.3,
        'fatigue': 0.2,
        'sequence': [],
        'concept_mastery': {}
    }

def should_end_test(session: Dict) -> bool:
    """Check if test should end"""
    paper_structure = session['paper_structure']
    total_questions = sum(
        section.get('questions_count', 0)
        for section in paper_structure.get('sections', [])
    )

    return len(session['responses']) >= total_questions

def calculate_remaining(session: Dict) -> int:
    """Calculate remaining questions"""
    paper_structure = session['paper_structure']
    total_questions = sum(
        section.get('questions_count', 0)
        for section in paper_structure.get('sections', [])
    )

    return max(0, total_questions - len(session['responses']))

def calculate_accuracy(responses: List[Dict]) -> float:
    """Calculate accuracy from responses"""
    if not responses:
        return 0.0
    return sum(1 for r in responses if r.get('correct', False)) / len(responses)

def calculate_average_time(responses: List[Dict]) -> float:
    """Calculate average response time"""
    if not responses:
        return 0.0
    return np.mean([r.get('time_spent', 0) for r in responses]) / 1000

def generate_test_summary(session: Dict) -> Dict[str, Any]:
    """Generate test completion summary"""
    responses = session['responses']

    return {
        'total_questions': len(responses),
        'correct_count': sum(1 for r in responses if r.get('correct', False)),
        'accuracy': calculate_accuracy(responses),
        'average_time': calculate_average_time(responses),
        'difficulty_progression': [r.get('difficulty', 0.5) for r in responses],
        'concept_performance': {},  # Would aggregate by concept
        'recommendations': [
            'Practice more on weak concepts',
            'Focus on time management'
        ]
    }

def generate_test_analysis(session: Dict) -> Dict[str, Any]:
    """Generate detailed test analysis"""
    responses = session['responses']

    # Group by concept
    concept_performance = {}
    for r in responses:
        concept = r.get('concept_area', 'general')
        if concept not in concept_performance:
            concept_performance[concept] = []
        concept_performance[concept].append(r.get('correct', False))

    # Calculate per-concept accuracy
    concept_accuracy = {
        concept: sum(correct_list) / len(correct_list)
        for concept, correct_list in concept_performance.items()
    }

    return {
        'overall': {
            'accuracy': calculate_accuracy(responses),
            'total_time': sum(r.get('time_spent', 0) for r in responses) / 1000,
            'questions_attempted': len(responses)
        },
        'concept_wise': concept_accuracy,
        'difficulty_wise': {
            'easy': {
                'count': sum(1 for r in responses if r.get('difficulty', 0.5) < 0.3),
                'accuracy': calculate_accuracy([r for r in responses if r.get('difficulty', 0.5) < 0.3])
            },
            'medium': {
                'count': sum(1 for r in responses if 0.3 <= r.get('difficulty', 0.5) < 0.7),
                'accuracy': calculate_accuracy([r for r in responses if 0.3 <= r.get('difficulty', 0.5) < 0.7])
            },
            'hard': {
                'count': sum(1 for r in responses if r.get('difficulty', 0.5) >= 0.7),
                'accuracy': calculate_accuracy([r for r in responses if r.get('difficulty', 0.5) >= 0.7])
            }
        },
        'time_analysis': {
            'average_per_question': calculate_average_time(responses),
            'fastest': min((r.get('time_spent', 0) for r in responses), default=0) / 1000,
            'slowest': max((r.get('time_spent', 0) for r in responses), default=0) / 1000
        },
        'strengths': [
            concept for concept, acc in concept_accuracy.items() if acc > 0.7
        ],
        'weaknesses': [
            concept for concept, acc in concept_accuracy.items() if acc < 0.4
        ]
    }

def update_models_with_session(student_id: str, session: Dict):
    """Update LSTM models with session data"""
    try:
        # Convert session data to training format
        training_data = []
        for i, response in enumerate(session['responses']):
            training_data.append({
                'timestamp': datetime.now().isoformat(),
                'correct': response.get('correct', False),
                'time_spent': response.get('time_spent', 0),
                'answer_changes': response.get('answer_changes', 0),
                'difficulty': response.get('difficulty', 0.5) * 10,
                'concept_area': response.get('concept_area', 'general'),
                'confidence': response.get('confidence', 0.5)
            })

        # Save to CSV for future training
        import pandas as pd
        df = pd.DataFrame(training_data)

        student_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'raw_data')
        os.makedirs(student_dir, exist_ok=True)

        csv_path = os.path.join(student_dir, f'session_{session["started_at"]}.csv')
        df.to_csv(csv_path, index=False)

        logger.info(f"Saved session data for student {student_id}")

    except Exception as e:
        logger.error(f"Error updating models: {str(e)}")

def _get_namespace_vector_count(student_id: str) -> int:
    """Get Pinecone vector count for student's namespace"""
    try:
        namespace = rag_service.rag_pipeline.vector_store.get_student_namespace(student_id)
        stats = rag_service.rag_pipeline.vector_store.get_stats()

        if hasattr(stats, 'to_dict'):
            stats = stats.to_dict()

        namespaces = stats.get('namespaces', {}) if isinstance(stats, dict) else {}
        namespace_stats = namespaces.get(namespace, {}) if isinstance(namespaces, dict) else {}
        return int(namespace_stats.get('vector_count', 0) or 0)
    except Exception as e:
        logger.warning(f"Unable to read namespace stats for {student_id}: {str(e)}")
        return 0


def _load_index_state(student_id: str) -> Dict[str, Any]:
    """Load cached indexing state for student"""
    try:
        metadata_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'metadata')
        state_path = os.path.join(metadata_dir, 'rag_index_state.json')
        if os.path.exists(state_path):
            with open(state_path, 'r') as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load index state: {str(e)}")

    return {
        'pdf_signatures': {},
        'last_initialized_at': None
    }


def _save_index_state(student_id: str, signatures: Dict[str, str]):
    """Persist indexing state for student"""
    try:
        metadata_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'metadata')
        os.makedirs(metadata_dir, exist_ok=True)
        state_path = os.path.join(metadata_dir, 'rag_index_state.json')

        payload = {
            'pdf_signatures': signatures,
            'last_initialized_at': datetime.now().isoformat()
        }

        with open(state_path, 'w') as f:
            json.dump(payload, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to save index state: {str(e)}")


def _extract_topics_from_pinecone(student_id: str, pdf_name: str) -> Dict[str, Any]:
    """Extract topics from Pinecone chunks + chunk metadata for selected PDF."""
    try:
        namespace = rag_service.rag_pipeline.vector_store.get_student_namespace(student_id)
        pinecone_docs = rag_service.rag_pipeline.vector_store.similarity_search(
            query=f"{pdf_name} key topics concepts syllabus chapters solved examples",
            k=8,
            filter={'source': pdf_name},
            namespace=namespace
        )

        if not pinecone_docs:
            return {'topics': [], 'source': 'pinecone_empty'}

        text_parts = []
        metadata_topics = {}

        for doc in pinecone_docs:
            if doc.page_content:
                text_parts.append(doc.page_content[:650])

            for item in doc.metadata.get('chunk_topics', []) or []:
                topic_name = str(item).strip()
                if not topic_name:
                    continue
                metadata_topics[topic_name] = max(metadata_topics.get(topic_name, 0), 0.62)

        if metadata_topics:
            ranked_metadata = sorted(metadata_topics.items(), key=lambda item: item[1], reverse=True)
            metadata_topic_items = [
                {
                    'name': topic_name,
                    'subtopics': [],
                    'confidence': confidence,
                    'page_count': 1
                }
                for topic_name, confidence in ranked_metadata[:10]
            ]

            if len(metadata_topic_items) >= 6:
                return {
                    'topics': metadata_topic_items,
                    'source': 'pinecone-metadata',
                    'chunks_used': len(pinecone_docs)
                }

        extracted = topic_extractor.extract_topics_from_text(
            text="\n\n".join(text_parts),
            source_name=pdf_name
        )

        merged_topics = list(extracted.get('topics', []) or [])

        for topic_name, confidence in metadata_topics.items():
            exists = any(
                str(t.get('name', '')).strip().lower() == topic_name.lower()
                for t in merged_topics
            )
            if not exists:
                merged_topics.append({
                    'name': topic_name,
                    'subtopics': [],
                    'confidence': confidence,
                    'page_count': 1
                })

        extracted['topics'] = merged_topics
        extracted['source'] = 'pinecone+llama2'
        extracted['chunks_used'] = len(pinecone_docs)
        return extracted
    except Exception as e:
        logger.warning(f"Pinecone topic extraction failed for {pdf_name}: {str(e)}")
        return {'topics': [], 'source': 'pinecone_error', 'error': str(e)}

@test_bp.route('/pdfs/<student_id>/topics', methods=['GET'])
def get_pdf_topics(student_id):
    """Get topics from student's PDFs"""
    try:
        request_id = uuid.uuid4().hex[:10]
        started_at = time.time()
        selected_pdfs = request.args.getlist('selected_pdfs')
        _flow_logger(
            'get_pdf_topics',
            'request_received',
            request_id,
            student_id=student_id,
            selected_pdfs=selected_pdfs,
            selected_count=len(selected_pdfs)
        )

        pdfs_folder = os.path.join(Config.STUDENTS_DIR, student_id, 'pdfs')

        if not os.path.exists(pdfs_folder):
            return jsonify({
                'success': False,
                'error': 'PDFs folder not found'
            }), 404

        # Get list of PDFs
        pdf_files = []
        for filename in os.listdir(pdfs_folder):
            if filename.endswith('.pdf'):
                pdf_path = os.path.join(pdfs_folder, filename)
                stats = os.stat(pdf_path)
                pdf_files.append({
                    'name': filename,
                    'path': pdf_path,
                    'size': stats.st_size,
                    'uploaded_at': datetime.fromtimestamp(stats.st_ctime).isoformat()
                })

        if not pdf_files:
            return jsonify({
                'success': True,
                'pdfs': [],
                'message': 'No PDFs found'
            })

        _flow_logger('get_pdf_topics', 'pdfs_discovered', request_id, total_pdfs=len(pdf_files))

        selected_set = set(selected_pdfs or [])
        target_pdfs = [pdf for pdf in pdf_files if pdf['name'] in selected_set] if selected_set else []

        rag_index_ready = False
        index_reused = True
        indexing_duration_ms = 0

        if target_pdfs:
            selected_signatures = {
                pdf['name']: f"{pdf['size']}::{pdf['uploaded_at']}"
                for pdf in target_pdfs
            }

            index_state = _load_index_state(student_id)
            previous_signatures = index_state.get('pdf_signatures', {})
            namespace_vector_count = _get_namespace_vector_count(student_id)

            signatures_match = all(
                previous_signatures.get(name) == sig
                for name, sig in selected_signatures.items()
            )

            needs_indexing = (namespace_vector_count == 0) or (not signatures_match)

            if needs_indexing:
                index_reused = False
                start_time = time.time()
                _flow_logger('get_pdf_topics', 'indexing_started', request_id, selected_target_count=len(target_pdfs))
                rag_index_ready = rag_service.initialize_student_knowledge_base(
                    student_id=student_id,
                    selected_topics=[],
                    selected_pdfs=list(selected_set),
                    rebuild=True
                )
                indexing_duration_ms = int((time.time() - start_time) * 1000)
                _flow_logger(
                    'get_pdf_topics',
                    'indexing_finished',
                    request_id,
                    rag_index_ready=rag_index_ready,
                    indexing_duration_ms=indexing_duration_ms
                )

                if rag_index_ready:
                    _save_index_state(student_id, selected_signatures)
            else:
                rag_index_ready = True
                _flow_logger('get_pdf_topics', 'index_reused', request_id, namespace_vector_count=namespace_vector_count)

        selected_signature_hash = hashlib.md5(
            json.dumps(
                {
                    'student_id': student_id,
                    'selected_pdfs': sorted(list(selected_set)),
                    'sizes': {pdf['name']: pdf['size'] for pdf in target_pdfs}
                },
                sort_keys=True
            ).encode('utf-8')
        ).hexdigest()[:12]

        selected_topics_cache_file = os.path.join(
            Config.STUDENTS_DIR,
            student_id,
            'metadata',
            f"topics_selected_{selected_signature_hash}.json"
        )

        cache_version = 3

        if os.path.exists(selected_topics_cache_file):
            with open(selected_topics_cache_file, 'r') as f:
                cached_payload = json.load(f)

            cached_has_topics = bool(cached_payload.get('recommended_topics') or cached_payload.get('all_topics'))
            cached_version_ok = int(cached_payload.get('cache_version', 0) or 0) >= cache_version
            if cached_has_topics:
                if cached_version_ok:
                    _flow_logger('get_pdf_topics', 'selected_cache_hit', request_id, cache_file=selected_topics_cache_file)
                    return jsonify({
                        'success': True,
                        'pdfs': pdf_files,
                        'pdf_topics': cached_payload.get('pdf_topics', {}),
                        'all_topics': cached_payload.get('all_topics', []),
                        'recommended_topics': cached_payload.get('recommended_topics', []),
                        'total_pdfs': len(pdf_files),
                        'selected_pdfs': list(selected_set),
                        'selected_count': len(target_pdfs),
                        'rag_index_ready': rag_index_ready,
                        'index_reused': True,
                        'indexing_duration_ms': indexing_duration_ms,
                        'topic_source': cached_payload.get('topic_source', 'cache')
                    })

                _flow_logger('get_pdf_topics', 'selected_cache_invalidated', request_id, reason='cache_version_mismatch')
                try:
                    os.remove(selected_topics_cache_file)
                except Exception:
                    pass

            _flow_logger('get_pdf_topics', 'selected_cache_invalidated', request_id, reason='empty_topics')
            try:
                os.remove(selected_topics_cache_file)
            except Exception:
                pass

        # Extract topics from each PDF
        pdf_topics = {}
        topic_scores = {}

        for pdf in target_pdfs:
            # Check if we have cached topics
            cache_file = os.path.join(
                Config.STUDENTS_DIR, student_id, 'metadata',
                f"topics_{pdf['name'].replace('.pdf', '')}.json"
            )

            topics_data = {}
            if os.path.exists(cache_file):
                with open(cache_file, 'r') as f:
                    topics_data = json.load(f)

                if not _is_valid_topics_payload(topics_data):
                    _flow_logger('get_pdf_topics', 'pdf_cache_invalidated', request_id, pdf=pdf['name'])
                    topics_data = {}

            if not _is_valid_topics_payload(topics_data):
                if rag_index_ready:
                    topics_data = _extract_topics_from_pinecone(student_id, pdf['name'])
                    _flow_logger(
                        'get_pdf_topics',
                        'pinecone_topic_attempt',
                        request_id,
                        pdf=pdf['name'],
                        topic_count=len(topics_data.get('topics', [])),
                        source=topics_data.get('source')
                    )

                if not topics_data.get('topics'):
                    topics_data = topic_extractor.extract_topics_from_pdf(pdf['path'])
                    _flow_logger(
                        'get_pdf_topics',
                        'pdf_topic_extraction_attempt',
                        request_id,
                        pdf=pdf['name'],
                        topic_count=len(topics_data.get('topics', [])),
                        has_error=bool(topics_data.get('error'))
                    )

                if not _is_valid_topics_payload(topics_data):
                    # keep explicit empty payload so frontend gets deterministic response
                    topics_data = {
                        'topics': [],
                        'error': topics_data.get('error', 'No topics extracted'),
                        'extracted_at': datetime.now().isoformat(),
                        'source': topics_data.get('source', 'fallback')
                    }

                # Cache the refreshed results
                os.makedirs(os.path.dirname(cache_file), exist_ok=True)
                with open(cache_file, 'w') as f:
                    json.dump(topics_data, f, indent=2)

            raw_topics = topics_data.get('topics', [])
            ranked_topics = sorted(
                raw_topics,
                key=lambda item: float(item.get('confidence', 0.5) or 0.5),
                reverse=True
            )

            cleaned_topics = []
            seen_names = set()
            for item in ranked_topics:
                topic_name = _normalize_topic_name(item.get('name', ''))
                if not topic_name:
                    continue
                key = topic_name.lower()
                if key in seen_names:
                    continue
                seen_names.add(key)
                cleaned_topics.append({
                    **item,
                    'name': topic_name
                })

            top_topics = cleaned_topics[:10]

            for topic_item in top_topics:
                topic_name = topic_item.get('name')
                if not topic_name:
                    continue
                confidence = float(topic_item.get('confidence', 0.5) or 0.5)
                topic_scores[topic_name] = max(topic_scores.get(topic_name, 0), confidence)

            pdf_topics[pdf['name']] = {
                'topics': [t.get('name') for t in top_topics if t.get('name')],
                'subtopics': list(set([st for t in top_topics for st in t.get('subtopics', [])])),
                'extracted_at': topics_data.get('extracted_at', datetime.now().isoformat()),
                'topic_source': topics_data.get('source', 'gemini')
            }

        recommended_topics = [
            name for name, _ in sorted(
                topic_scores.items(),
                key=lambda item: item[1],
                reverse=True
            )[:10]
        ]

        response_payload = {
            'success': True,
            'pdfs': pdf_files,
            'pdf_topics': pdf_topics,
            'all_topics': sorted(list(topic_scores.keys())),
            'recommended_topics': recommended_topics,
            'total_pdfs': len(pdf_files),
            'selected_pdfs': list(selected_set),
            'selected_count': len(target_pdfs),
            'rag_index_ready': rag_index_ready,
            'index_reused': index_reused,
            'indexing_duration_ms': indexing_duration_ms,
            'topic_source': 'pinecone+llama2' if rag_index_ready else 'llama2'
        }

        _flow_logger(
            'get_pdf_topics',
            'response_ready',
            request_id,
            selected_count=len(target_pdfs),
            recommended_count=len(recommended_topics),
            all_topics_count=len(response_payload['all_topics']),
            elapsed_ms=int((time.time() - started_at) * 1000)
        )

        os.makedirs(os.path.dirname(selected_topics_cache_file), exist_ok=True)
        with open(selected_topics_cache_file, 'w') as f:
            json.dump({
                'pdf_topics': pdf_topics,
                'all_topics': response_payload['all_topics'],
                'recommended_topics': recommended_topics,
                'topic_source': response_payload['topic_source'],
                'cache_version': cache_version,
                'cached_at': datetime.now().isoformat()
            }, f, indent=2)

        return jsonify(response_payload)

    except Exception as e:
        logger.error(f"Error getting PDF topics: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@test_bp.route('/topics/<student_id>/analyze', methods=['POST'])
def analyze_selected_topics(student_id):
    """Analyze selected topics and prepare for question generation"""
    try:
        data = request.get_json()

        if not data or 'selected_topics' not in data:
            return jsonify({
                'success': False,
                'error': 'No topics selected'
            }), 400

        selected_topics = data['selected_topics']
        selected_pdfs = data.get('selected_pdfs', [])

        # Get context for selected topics
        context_parts = []
        topic_distribution = {}

        pdfs_folder = os.path.join(Config.STUDENTS_DIR, student_id, 'pdfs')

        for pdf_name in selected_pdfs:
            pdf_path = os.path.join(pdfs_folder, pdf_name)
            if os.path.exists(pdf_path):
                # Extract relevant sections for selected topics
                text = extract_relevant_sections(pdf_path, selected_topics)
                if text:
                    context_parts.append(f"From {pdf_name}:\n{text}")

        # Store topic analysis
        analysis = {
            'student_id': student_id,
            'selected_topics': selected_topics,
            'selected_pdfs': selected_pdfs,
            'context_length': sum(len(c) for c in context_parts),
            'topic_distribution': topic_distribution,
            'estimated_questions_per_topic': {
                topic: max(5, 20 // len(selected_topics)) for topic in selected_topics
            },
            'analyzed_at': datetime.now().isoformat()
        }

        # Cache the analysis
        analysis_file = os.path.join(
            Config.STUDENTS_DIR, student_id, 'metadata',
            f'topic_analysis_{datetime.now().strftime("%Y%m%d")}.json'
        )
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2)

        return jsonify({
            'success': True,
            'analysis': analysis,
            'context_preview': context_parts[:2]  # Preview first two contexts
        })

    except Exception as e:
        logger.error(f"Error analyzing topics: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

def extract_relevant_sections(pdf_path: str, topics: List[str]) -> str:
    """Extract sections from PDF relevant to selected topics"""
    try:
        import PyPDF2
        text = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)

            # Extract text from all pages
            full_text = ""
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                full_text += page.extract_text() + "\n"

            # Find sections containing topics
            relevant_sections = []
            paragraphs = full_text.split('\n\n')

            for para in paragraphs:
                para_lower = para.lower()
                if any(topic.lower() in para_lower for topic in topics):
                    relevant_sections.append(para)

            return '\n\n'.join(relevant_sections[:10])  # Limit to 10 sections

    except Exception as e:
        logger.error(f"Error extracting sections: {str(e)}")
        return ""

def extract_context_for_topics(student_id: str, topics: List[str], pdfs: List[str]) -> str:
    """Extract context for selected topics from PDFs"""
    context_parts = []
    pdfs_folder = os.path.join(Config.STUDENTS_DIR, student_id, 'pdfs')

    for pdf_name in pdfs:
        pdf_path = os.path.join(pdfs_folder, pdf_name)
        if os.path.exists(pdf_path):
            text = extract_relevant_sections(pdf_path, topics)
            if text:
                context_parts.append(f"Source: {pdf_name}\n{text}")

    return '\n\n'.join(context_parts)
