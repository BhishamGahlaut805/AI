# blueprints/model_blueprint.py
from flask import Blueprint, request, jsonify
import os
import numpy as np
import logging
import json
from datetime import datetime
import shutil

from models.LSTM_Prediction_model import PracticeLSTM, GlobalLSTM
from config import Config

model_bp = Blueprint('models', __name__)
logger = logging.getLogger(__name__)

# Cache loaded models
model_cache = {}

@model_bp.route('/predict/practice/<student_id>', methods=['POST'])
def predict_practice(student_id):
    """Predict next difficulty using practice model"""
    try:
        data = request.get_json()

        if not data or 'features' not in data:
            return jsonify({
                'success': False,
                'error': 'No features provided'
            }), 400

        features = np.array(data['features'])

        # Load model
        model = load_practice_model(student_id)
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not found or not trained'
            }), 404

        # Make prediction
        prediction = model.predict(features)

        return jsonify({
            'success': True,
            'prediction': float(prediction[0]),
            'next_difficulty': float(prediction[0] * 10)  # Scale to 1-10
        })

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@model_bp.route('/predict/global/<student_id>', methods=['POST'])
def predict_global(student_id):
    """Predict global readiness using global model"""
    try:
        data = request.get_json()

        if not data or 'features' not in data:
            return jsonify({
                'success': False,
                'error': 'No features provided'
            }), 400

        features = np.array(data['features'])

        # Load model
        model = load_global_model(student_id)
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Global model not found or not trained'
            }), 404

        # Make prediction
        prediction = model.predict(features)

        return jsonify({
            'success': True,
            'prediction': float(prediction[0]),
            'readiness_score': float(prediction[0])
        })

    except Exception as e:
        logger.error(f"Global prediction error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@model_bp.route('/info/<student_id>', methods=['GET'])
def get_model_info(student_id):
    """Get information about student's models"""
    try:
        models_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'models')

        info = {
            'practice': {'exists': False},
            'global': {'exists': False}
        }

        # Practice model info
        practice_model_path = os.path.join(models_dir, 'practice_model.h5')
        if os.path.exists(practice_model_path):
            stats = os.stat(practice_model_path)
            info['practice'] = {
                'exists': True,
                'size': stats.st_size,
                'last_trained': datetime.fromtimestamp(stats.st_mtime).isoformat()
            }

            # Load metadata
            meta_path = os.path.join(models_dir, 'practice_metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    info['practice']['metadata'] = json.load(f)

        # Global model info
        global_model_path = os.path.join(models_dir, 'global_model.h5')
        if os.path.exists(global_model_path):
            stats = os.stat(global_model_path)
            info['global'] = {
                'exists': True,
                'size': stats.st_size,
                'last_trained': datetime.fromtimestamp(stats.st_mtime).isoformat()
            }

            meta_path = os.path.join(models_dir, 'global_metadata.json')
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    info['global']['metadata'] = json.load(f)

        return jsonify({
            'success': True,
            'student_id': student_id,
            'models': info
        })

    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

def load_practice_model(student_id):
    """Load practice model with caching"""
    cache_key = f"{student_id}_practice"

    if cache_key in model_cache:
        return model_cache[cache_key]

    models_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'models')
    model_path = os.path.join(models_dir, 'practice_model.h5')

    if not os.path.exists(model_path):
        return None

    try:
        model = PracticeLSTM()
        model.load(models_dir)
        model_cache[cache_key] = model
        return model
    except Exception as e:
        logger.error(f"Error loading practice model: {str(e)}")
        return None

def load_global_model(student_id):
    """Load global model with caching"""
    cache_key = f"{student_id}_global"

    if cache_key in model_cache:
        return model_cache[cache_key]

    models_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'models')
    model_path = os.path.join(models_dir, 'global_model.h5')

    if not os.path.exists(model_path):
        return None

    try:
        model = GlobalLSTM()
        model.load(models_dir)
        model_cache[cache_key] = model
        return model
    except Exception as e:
        logger.error(f"Error loading global model: {str(e)}")
        return None

@model_bp.route('/practice/reset/<student_id>', methods=['POST'])
def reset_practice_model(student_id):
    """Reset the practice model (delete current practice streak)"""
    try:
        models_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'models')

        # Clear model cache
        cache_key = f"{student_id}_practice"
        if cache_key in model_cache:
            del model_cache[cache_key]

        # Backup current model before deletion (optional)
        if os.path.exists(models_dir):
            backup_dir = os.path.join(models_dir, 'backups')
            os.makedirs(backup_dir, exist_ok=True)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

            # Backup practice model files
            practice_files = ['practice_model.h5', 'practice_scaler_X.pkl',
                            'practice_scaler_y.pkl', 'practice_metadata.json']

            for file in practice_files:
                src = os.path.join(models_dir, file)
                if os.path.exists(src):
                    dst = os.path.join(backup_dir, f"{file.replace('.h5', '')}_{timestamp}.h5")
                    shutil.copy2(src, dst)

            # Delete practice model files
            for file in practice_files:
                file_path = os.path.join(models_dir, file)
                if os.path.exists(file_path):
                    os.remove(file_path)

        # Create fresh practice model
        fresh_model = PracticeLSTM()
        fresh_model.build_model()
        fresh_model.save(models_dir)

        # Log the reset
        reset_log = {
            'student_id': student_id,
            'reset_at': datetime.now().isoformat(),
            'reason': 'User requested practice streak reset',
            'backup_created': os.path.exists(os.path.join(models_dir, 'backups'))
        }

        log_path = os.path.join(models_dir, 'reset_log.json')
        reset_logs = []
        if os.path.exists(log_path):
            with open(log_path, 'r') as f:
                reset_logs = json.load(f)

        reset_logs.append(reset_log)

        with open(log_path, 'w') as f:
            json.dump(reset_logs, f, indent=2)

        return jsonify({
            'success': True,
            'message': 'Practice model reset successfully',
            'reset_at': reset_log['reset_at'],
            'backup_created': reset_log['backup_created']
        })

    except Exception as e:
        logger.error(f"Error resetting practice model: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@model_bp.route('/practice/streak/<student_id>', methods=['GET'])
def get_practice_streak_info(student_id):
    """Get information about current practice streak"""
    try:
        models_dir = os.path.join(Config.STUDENTS_DIR, student_id, 'models')
        metadata_path = os.path.join(models_dir, 'practice_metadata.json')
        reset_log_path = os.path.join(models_dir, 'reset_log.json')

        streak_info = {
            'current_streak_exists': os.path.exists(os.path.join(models_dir, 'practice_model.h5')),
            'reset_history': [],
            'total_resets': 0,
            'last_reset': None
        }

        # Load reset history
        if os.path.exists(reset_log_path):
            with open(reset_log_path, 'r') as f:
                reset_logs = json.load(f)
                streak_info['reset_history'] = reset_logs
                streak_info['total_resets'] = len(reset_logs)
                if reset_logs:
                    streak_info['last_reset'] = reset_logs[-1]['reset_at']

        # Load model metadata for additional info
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                streak_info['training_history'] = {
                    'total_epochs_trained': len(metadata.get('training_history', [])),
                    'last_training': metadata.get('training_history', [])[-1] if metadata.get('training_history') else None
                }

        return jsonify({
            'success': True,
            'streak_info': streak_info
        })

    except Exception as e:
        logger.error(f"Error getting streak info: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
